"""Local intents are available one decision before the delayed world catches up."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crrlv2.env.engine import vector
from crrlv2.evaluation import recurrent_signature
from crrlv2.models import DualLaneCritic, registry
from crrlv2.models.apex_deploy import GREEDY, sample_logits
from crrlv2.policy import clicked_hand, decision_flags, legal_masks
from crrlv2.publication import policy, publish
from crrlv2.training import ppo, ppg, sequences
from crrlv2.training.collector import Collector, RolloutConfig
from crrlv2.training.graphs import ActorGraphs
from crrlv2.training.learner import _macro
from crrlv2.training.replay import TerminalReplay
from crrlv2.training.returns import prepare_targets
from crrlv2.training.trainer import _actions, _click_audit
from web.cr.analysis import load_heads, placements


def _opening():
    with vector(1, workers=1, seed=17) as env:
        env.reset()
        wait = np.zeros(1, np.int32)
        for _ in range((90 - env.opening_ticks)//5):
            b = env.step_v4(wait, wait, wait, wait, board=True)
        return torch.from_numpy(b.packed[:1].copy().view(np.int32))


def test_same_display_other_slot_replacement_invalid_and_skills():
    u = torch.zeros((7, 177), dtype=torch.int32)
    u[:, 1:3] = 65536 + 42
    u[:, 176] = 0xf33f
    u[1, 2] += 1
    u[2, 2] = 42
    echo = torch.zeros((7, 7), dtype=torch.int32)
    echo[:, 0] = torch.tensor([2, 2, 2, 0, 5, 6, 2])
    echo[:, 2] = 42
    echo[:6, 6] = 1
    clicked = clicked_hand(u, echo)
    assert clicked.nonzero().tolist() == [[0, 1]]
    assert decision_flags(u, clicked).tolist() == [0xf33d] + [0xf33f]*6


def test_cost_echo_conditional_budget_and_preview_mapping():
    model = registry.build('board_tf')
    u = _opening()
    records = u[:, 384:1152].view(torch.bfloat16).view(1, 24, 64)
    records[0, 5, 1] = .4
    records[0, 5, 4] = 1
    records[0, 5, 10] = 1
    records[0, 5, 12] = .5
    u[0, 186] = 61000
    echo = torch.tensor([[1, 105, 3, 4, 0, 0, 1]], dtype=torch.int32)
    obs = model.decode(u, echo, torch.ones(1))
    preview = obs.attributes[0, obs.preview.item(), 32:58]
    assert obs.preview.item() >= 0
    assert preview[0].item() == pytest.approx(.4, abs=.001)
    assert preview[[1, 2, 5, 18, 20, 22]].tolist() == [0., 0., 1., 1., .5, 0.]
    torch.testing.assert_close(obs.attributes[0, 9, [3, 6]], torch.tensor([.4, .21]))
    # The estimate has no authority to remove other cards, even if nearly empty.
    u[0, 186] = 100
    tight = model.decode(u, echo, torch.ones(1))
    assert tight.attributes[0, 9, 6] == 0
    assert torch.equal(obs.legal, tight.legal)


@pytest.mark.parametrize('click', [False, True])
def test_v1_publication_retains_decoder_and_readout(tmp_path, click):
    old = registry.build('board_cnn', version=1, click_feedback=click, seed=8).eval()
    current = registry.build('board_cnn', click_feedback=click)
    assert registry.layout_digest(old) != registry.layout_digest(current)
    assert recurrent_signature(old, old.mode, GREEDY) != recurrent_signature(current, current.mode, GREEDY)
    restored = policy(publish(tmp_path / 'policies', old, 1), 'cpu').model
    assert restored.cfg == old.cfg
    u = _opening()
    echo = u.new_tensor([[1, 105, 3, 4, 0, 0, 1]])
    obs = restored.decode(u, echo, torch.ones(1))
    assert obs.attributes[0, 9, 3].item() == pytest.approx(.04)
    assert obs.attributes[0, 9, 6] == 0
    torch.testing.assert_close(registry.step(old, u)[0].tile, registry.step(restored, u)[0].tile)


@pytest.mark.parametrize('name', ['board_cnn', 'board_hybrid', 'board_tf'])
@torch.no_grad()
def test_one_decision_then_wait_reset_and_original_snapshot(name, tmp_path):
    u = _opening()
    before = u.clone()
    slot, tile = legal_masks(u)[1][0].nonzero()[0].tolist()
    action = u.new_tensor([[slot+1, tile]])
    model = registry.build(name, seed=2, enabled_aux=('value',)).eval()
    state = registry.record_action(model.initial_state(1, 'cpu'), u, action)
    seen = []
    handle = model.encoder.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    out, after = registry.step(model, u, state)
    handle.remove()
    obs = seen[0]
    assert obs.attributes[0, :8, 60].nonzero().flatten().tolist() == [obs.hand[0, slot].item()]
    assert not obs.legal[0, slot].any()
    assert torch.equal(u, before)
    assert out.act[0, slot+1] == -1e9 and (out.tile[0, slot] == -1e9).all()
    expected = legal_masks(u)[0].clone()
    expected[0, slot] = False
    assert torch.equal(out.act[:, 1:] > -1e8, expected)
    for retry in (registry.record_action(after, u, torch.zeros_like(action)), None):
        again, _ = registry.step(model, u, state if retry is None else retry,
                                 reset_before=torch.tensor([retry is None]))
        assert again.act[0, slot+1] > -1e8

    old = registry.build(name, seed=2, click_feedback=False, enabled_aux=('value',))
    assert registry.layout_digest(old) != registry.layout_digest(model)
    assert recurrent_signature(old, old.mode, GREEDY) != recurrent_signature(model, model.mode, GREEDY)
    for i, source in enumerate((old, model)):
        path = publish(tmp_path/'policies', source, i)
        loaded = policy(path, 'cpu')
        assert load_heads(path, loaded) == {'value'}
        assert loaded.model.cfg == source.cfg
        actual, _ = registry.step(loaded.model, u, state)
        assert (actual.act[0, slot+1] < -1e8).item() == bool(i)


def test_last_option_hidden_from_web_and_cpu_sampler():
    u = _opening()[0]
    slot = int(legal_masks(u[None])[0][0, :4].nonzero()[0].item())
    u[176] = (u[176] & ~63) | (1 << slot)
    packet = u.numpy().view(np.uint32)
    act = np.array([0.] + [-1e9]*6, np.float32)
    tiles = np.full((4, 576), -1e9, np.float32)
    for temps in (GREEDY, (1., .5, .5)):
        assert placements(packet, act, tiles, temps, board=True) == (0., [])
        assert sample_logits(packet, act, tiles, temps, 1, board=True)[:2] == (0, 0)


def test_audit_can_see_a_missed_retry_only_after_next_same_bank_frame():
    # Two banks, two physical games and the additional self-play seat.
    u = torch.zeros(1, 6, 3, 187, dtype=torch.int32)
    u[:, 2:4, :, 176] = 1
    u[:, 4:, :, 176] = 1
    u[:, 4:, :, 1] = 65536 + 42
    u[:, 4:, 1, 1] += 1  # a different card has filled this slot
    flags = u[..., 176].clone()
    flags[:, 2:4] = 0
    prev = torch.zeros(1, 6, 3, 7, dtype=torch.int32)
    prev[:, 2:4, :, 0] = 1
    prev[:, 2:4, :, 2] = 42
    stale = torch.zeros(1, 6, 2, 2, dtype=torch.bool)
    stale[0, 0, 0, 1] = True
    reset = torch.zeros_like(flags, dtype=torch.bool)
    reset[:, 5] = True  # the other bank crossed an episode boundary
    u[:, 4, 0, 176] = flags[:, 4, 0] = 0
    data = SimpleNamespace(packed=u, action_flags=flags, prev_actions=prev,
                           learner_valid=~torch.zeros_like(reset), reset_before=reset,
                           actions=prev[..., :2], stale_rejected=stale)
    assert _click_audit(data) == dict(masked=6, forced_wait=6, checked=3,
                                      previous_rejected=1, retry_available=1)


@pytest.mark.cuda
@pytest.mark.parametrize('name', ['board_cnn', 'board_hybrid', 'board_tf', 'board_tf_v2', *registry.VARIANTS])
@torch.no_grad()
def test_two_bank_feedback_graph_and_loss_replay_without_updates(name):
    cfg = RolloutConfig(envs_per_chip=4, ticks=32, bptt_steps=8, enabled_aux=frozenset(),
                        cuda_graphs=True, frozen_graph_rows=8, workers=2)
    actor = registry.build(name, seed=3).eval().cuda()
    with Collector(actor, DualLaneCritic(seed=7).cuda(), cfg) as collector:
        batch = collector.collect()
        assert not collector.metrics['faults']
        assert batch.valid.all()
        telemetry = _actions(batch)
        assert telemetry['click_feedback']['masked'] > 0
        assert telemetry['click_feedback']['retry_available'] == 0
        assert telemetry['repeated_slot_intents'] == 0
        assert telemetry['free'] == batch.free.sum().item()
        data, _, _ = prepare_targets(batch, TerminalReplay(), seed=11, replay_mix_frac=0.)
        assert torch.equal(data['packed'], batch.packed[:, :, :cfg.learners])
        groups = sequences.groups(cfg.ticks, 8, 8, np.random.default_rng(2), batch.sequences)
        graphs = ActorGraphs(actor)

        def evaluate(inputs):
            out = sequences.forward(actor, inputs, penalty=True)
            return out, ppo.actor_masks(inputs)

        for q in groups:
            total = 0
            for b in sequences.microbatches(data, q, 96):
                out, masks = graphs.evaluate(b, evaluate)
                eager, expected_masks = evaluate(b)
                assert all(torch.equal(a, b) for a, b in zip(masks, expected_masks))
                torch.testing.assert_close(out.act, eager.act)
                torch.testing.assert_close(out.tile, eager.tile)
                assert torch.equal(masks[0], out.act[:, 1:] > -1e8)
                assert torch.equal(masks[1], out.tile > -1e8)
                lp = ppo.logps(out, *masks)
                torch.testing.assert_close(ppo.selected(lp, b['actions']), b['old_logp'], rtol=0, atol=.02)
                counts = ppo.actor_counts(b)
                total = total + counts
                loss, _ = ppo.ppo_loss(out, b, counts, 0., .002, ema=lp, alpha=.01)
                anchor, _ = ppg.ppg_loss(out, b, counts, lp, ppg_z_weight=0.)
                assert torch.isfinite(loss) and abs(float(anchor)) < 1e-6
            assert torch.equal(total, _macro(data, q, 'ppo'))
            assert torch.equal(total, _macro(data, q, 'ppg'))
