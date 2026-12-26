"""Temporal isolation, shortcut exclusion and deployment contract of spatial IDM."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crrlv2.env.schema import ROOT
from crrlv2.models import registry
from crrlv2.profiles import load_profile
from crrlv2.publication import publish
from crrlv2.training import idm, ppo


def test_accepted_plays_only_inside_one_seat_bank_and_episode():
    dims = (2, 512, 3)
    b = SimpleNamespace(sequences=SimpleNamespace(length=128),
                        actions=torch.zeros(*dims, 2, dtype=torch.long),
                        accepted=torch.ones(2, 512, 2, 2, dtype=torch.bool),
                        dones=torch.zeros(2, 512, 2, dtype=torch.bool),
                        learner_valid=torch.ones(*dims, dtype=torch.bool),
                        reset_before=torch.zeros(*dims, dtype=torch.bool))
    b.actions[:, ::2, :, 0] = 1
    b.actions[:, 1::2, :, 0] = 5
    b.accepted[:, :, 0, 1] = False
    b.dones[:, 60, 0] = True
    b.reset_before[:, 116, 1] = True
    b.learner_valid[:, 160, 1] = False
    b.actions[1, :, :, 0] = 0
    rng = torch.get_rng_state()
    k = idm.horizons(b, 32)
    assert torch.equal(k, idm.horizons(b, 32)) and torch.equal(rng, torch.get_rng_state())
    assert not k[1].any() and not k[:, 1::2].any() and not k[..., 2].any()
    assert (k > 0).sum() == 4*idm.PAIR_LIMIT
    for _, start, seat in (k > 0).nonzero().tolist():
        delta = int(k[0, start, seat])
        end = start + 2*delta
        assert delta in idm.HORIZONS and end//256 == start//256
        if seat == 0:
            assert not start <= 60 < end
        else:
            assert not start < 116 <= end and not start <= 160 <= end


def test_idm_only_in_training_checkpoint_and_initial_policy_unchanged(tmp_path):
    cfg = load_profile(ROOT/'configs/board_compare/tf_idm_5080.cfg')
    with pytest.raises(ValueError, match='IDM'):
        replace(cfg, profile='board_cnn')
    a, b = [registry.build(cfg.profile, seed=cfg.seed, enabled_aux=cfg.enabled_aux, idm=x)
            for x in (False, True)]
    params = registry.parameter_map(b)
    for key, value in a.named_parameters():
        assert torch.equal(value, params[key])
    assert any(k.startswith('aux.idm.') for k in params)
    path = publish(tmp_path/'policies', b, 1)
    for file in (path, tmp_path/'analysis_heads'/path.name):
        with np.load(file) as z:
            assert not any('idm' in k for k in z.files)


def _micro():
    u = torch.zeros(32, 3712, dtype=torch.int32)
    u[0, 1] = 65536 + 11
    u[0, 104:122] = -1
    u[0, 176] = 1 | (1 << 8)  # even footprint
    u[12, 1216] = 14 | (150 << 16)
    u[12, 1217] = 2000 + (5000 << 16)
    b = dict(packed=u, action_flags=u[:, 176], idm_horizon=torch.zeros(32, dtype=torch.long),
             reset_before=torch.zeros(1, 32, dtype=torch.bool), valid=torch.ones(32, dtype=torch.bool),
             actions=torch.zeros(32, 2, dtype=torch.long), old_logp=torch.zeros(32, 2))
    b['actions'][0] = torch.tensor([1, 19])
    b['idm_horizon'][0] = 12
    return b


def test_no_action_or_visual_shortcut_and_shared_gradients():
    model = registry.build('board_tf', idm=True)
    b = _micro()
    n = ppo.actor_counts(b)[ppo.IDM]
    assert n == 1
    loss = idm.losses(model, b, n)['idm']
    loss.backward()
    for module in (model.encoder.entity, model.encoder.card, model.encoder.stem,
                   model.encoder.grid, model.aux['idm'].readout[-1]):
        assert torch.isfinite(module.weight.grad).all() and module.weight.grad.abs().sum() > 0
    for module in (model.memory, model.readout, model.before, model.after, model.encoder.effect):
        assert all(p.grad is None for p in module.parameters())
    with torch.no_grad():
        u = b['packed'][12]
        u[:1216] = -17
        u[2368:] = 12345
        u[1216] += 22 << 16  # change absolute assignment but keep air/ground
        assert torch.equal(loss, idm.losses(model, b, n)['idm'])
        u[1216:2368] = 0
        assert not torch.equal(loss, idm.losses(model, b, n)['idm'])
        for p in model.aux['idm'].parameters():
            p.zero_()
        # Uniform predictions over exactly 31 x 17 legal cells score 1.
        metrics = idm.losses(model, b, n)
        assert metrics['idm'].item() == pytest.approx(1.)
        assert metrics['idm_logp_gain'].item() == pytest.approx(-np.log(31*17))
        b['idm_horizon'].zero_()
        assert all(x.item() == 0. for x in idm.losses(model, b, n*0).values())


@pytest.mark.cuda
def test_idm_graph_replays_other_plays_and_empty_groups():
    from crrlv2.training.graphs import ActorGraphs

    actor = registry.build('board_tf', idm=True).cuda()
    graph = ActorGraphs(actor)
    b = {key: value.cuda() for key, value in _micro().items()}
    b.update(state={}, prev_actions=torch.zeros(1,32,7,device='cuda',dtype=torch.int32),
             g=torch.zeros(32,device='cuda'), adv=torch.zeros(32,device='cuda'))

    def backward(batch):
        loss = idm.losses(actor, batch, batch['counts'][ppo.IDM])['idm']
        loss.backward()
        return loss.detach()

    for i, k in enumerate((12, 8, 0)):
        b['idm_horizon'][0] = k
        b['actions'][0, 1] = 19 + i
        b['counts'] = ppo.actor_counts(b)
        actor.zero_grad(set_to_none=True)
        ref = backward(b)
        ref_grad = actor.encoder.grid.weight.grad.clone()
        assert graph.begin()
        result = graph.backward('ppo', b, b['counts'], ref.new_zeros(2), None, True, backward)
        torch.testing.assert_close(result, ref)
        torch.testing.assert_close(actor.encoder.grid.weight.grad, ref_grad)
        assert bool(ref_grad.abs().sum()) == bool(k)
