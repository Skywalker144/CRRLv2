"""Full-width Board TF. Tests use native delayed packets and shared policy boundaries."""
from copy import deepcopy
from dataclasses import replace
from itertools import permutations
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crrlv2 import evaluation, monitoring
from crrlv2.env._tables import load_schema_v2
from crrlv2.env.decks import fixed
from crrlv2.env.engine import OpeningReaction, vector
from crrlv2.env.schema import ROOT
from crrlv2.global_elo import _protocol
from crrlv2.models import DualLaneCritic, registry
from crrlv2.models.board_actor import BoardActor, _placement_stats
from crrlv2.models.board_input import patch_masks
from crrlv2.models.primitives import BF16, FP32
from crrlv2.models.symmetry import even_hands, mirror_tiles
from crrlv2.policy import distribution
from crrlv2.profiles import load_profile
from crrlv2.publication import check_opponent, policy, publish
from crrlv2.training import checkpoint
from crrlv2.training.collector import Collector
from crrlv2.training.graphs import ActorGraphs
from crrlv2.training.league import League
from crrlv2.training.trainer import _policy_weights, shared_actor_weights

NAME = 'board_tf_v2'
CONFIG = ROOT/'configs/board_v2_ablation'
AUX = ('value', 'opp_cycle', 'opp_deck', 'opp_elixir')


@pytest.fixture(autouse=True, scope='module')
def small_cpu_batches():
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 2))
    yield
    torch.set_num_threads(threads)


@pytest.fixture(scope='module')
def threats():
    # First two seats differ only by the newly revealed 4-elixir troop.
    # Seat three deploys on the opposite side of the arena.
    with vector(3, workers=1) as env:
        for i in range(3):
            env.set_env_decks(i, fixed('xbow'), fixed('hog-cycle'))
            env.set_env_next_seed(i, 642, swap_player_words=False)
        env.reset()
        delay = OpeningReaction()
        frames = []
        z = np.zeros(3, np.int32)
        ids = load_schema_v2().name_to_v2_card
        for tick in range(80, 141, 5):
            packet = env.pack_v4(board=True)
            assert not packet.fault.any()
            frames.append(delay.push(packet.packed).packed[:3].copy())
            if tick == 95:
                hand = packet.packed[3:, 1:5] & 65535
                target = [ids[k] for k in ('HogRider', 'Musketeer', 'HogRider')]
                slots = [int(np.flatnonzero(h == k).item()+1) for h, k in zip(hand, target)]
                step = env.step_v4(z, z, slots, [266, 266, 255], board=True)
            else:
                step = env.step_v4(z, z, z, z, board=True)
            assert step.accepted.all() and not step.fault.any()
    u = torch.from_numpy(np.stack(frames, axis=1).view(np.int32))
    assert torch.equal(u[0, :9], u[1, :9]) and (u[:, 9, 177] == 120).all()
    diff = (u[0, 9] != u[1, 9]).nonzero().flatten()
    assert len(diff) and (diff >= 1216).all() and (diff < 1228).all()
    assert u[0, 9, 188] == -u[2, 9, 188] != 0
    # The two native deployments use X=3499 and 14500 (one world unit
    # short of 18000). Reflect the observed coordinate exactly for Z2.
    x = 18000 - (u[0, 9:, 1217] & 65535)
    assert ((u[2, 9:, 1217] & 65535) - x).abs().max() <= 1
    u[2, 9:, 1217] = (u[2, 9:, 1217] & -65536) | x
    return u


def _run(model, u, aux=()):
    b, t = u.shape[:2]
    state = model.initial_state(b, u.device)
    reset = torch.zeros(b, t, device=u.device, dtype=torch.bool)
    reset[:, 0] = True
    return model(u, state, state['echo'][:, None].expand(-1, t, -1), reset, aux)


def _decode(model, u):
    return model.decode(u, u.new_zeros(len(u), 7), u[:, 188])


def test_layout_recipe_and_tables():
    old, cfg = (load_profile(CONFIG/k) for k in ('tf_v1_5080', 'tf_v2_5090'))
    assert (old.profile, cfg.profile) == ('board_tf', NAME)
    # Hardware-only settings in the published 5080 and 5090 configurations.
    assert (old.actor_microbatch_size, old.frozen_graph_rows, old.frozen_graph_budget_rows) == (256, 64, 256)
    assert replace(old, profile=NAME, actor_microbatch_size=512, frozen_graph_rows=256,
                   frozen_graph_budget_rows=768) == cfg
    assert cfg.pair_by_slot and cfg.max_pending_pairs_per_queue == 8
    assert (cfg.envs_per_chip, cfg.rollout_steps_per_env, cfg.bptt_steps) == (128, 64, 32)
    assert cfg.enabled_aux == set(AUX) and cfg.card_entropy_weight == .006 and not cfg.card_uniform_kl_weight
    assert _protocol(old) == _protocol(cfg)
    assert evaluation.packet_protocol([NAME, old.profile]) == {'actor_input': 'board-public-v1'}
    assert registry.layout_digest(old.profile) == 'fd3667573e42a315d72c625ee247a52a2610e4053fae565de065af677ede7a59'
    model = registry.build(NAME, seed=642, enabled_aux=cfg.enabled_aux, wait_bias_init=.75)
    assert 2_600_000 <= model.deploy_count <= 3_200_000
    assert model.encoder.stem.weight.shape == (48, 224)
    assert model.encoder.grid.weight.shape == (192, 1632)
    assert model.memory.write.weight.count_nonzero() == 0
    assert model.readout.quality.weight.count_nonzero() == model.readout.home_half.count_nonzero() == 0
    assert shared_actor_weights(model, _policy_weights(registry.build(NAME)))['readout.wait_bias'].item() == .75
    ids = load_schema_v2().name_to_v2_card
    assert model.card_static[ids['GoblinGang'], 11] == 1
    assert (model.card_static[ids['Princess'], 6:8] > 0).all()
    assert model.card_members.shape[-1] == 33
    assert model.card_members[ids['GoblinGang'], :, 1+22].max() == 1
    assert registry.build('board_tf').card_members.shape[-1] == 16


def test_slot_pairing_matches_original_rows():
    league = League(642, 16, deck_pool='classic6', pair_by_slot=True, max_pending_pairs_per_queue=8)
    first = league.matchmaker(0, 0)
    unrelated = league.matchmaker(0, 3)
    assert first.pair_id != unrelated.pair_id
    assert league.matchmaker(0, 1).pair_id == first.pair_id
    assert league.matchmaker(0, 2).pair_id == unrelated.pair_id


@torch.no_grad()
def test_patch_boundaries_age_and_area(threats):
    model = registry.build(NAME)
    obs = _decode(model, threats[:1, 9])
    for mark in (obs.units, obs.effects, obs.areas, obs.traces):
        mark.kind.zero_()
        mark.features.zero_()
    obs.cover.zero_()
    assert not any(x.any() for x in patch_masks(obs))
    idx = 4*37 + 4
    obs.units.kind[0, 0] = 1
    obs.units.site[0, 0] = idx*2 + 1
    f = obs.units.features[0, 0]
    f[33], f[32] = 1, 5/600
    active, enemy, new = patch_masks(obs)
    assert torch.equal(active, enemy) and torch.equal(enemy, new)
    assert new[0].nonzero().flatten().tolist() == [0, 1, 9, 10]
    f[32] = 6/600
    assert not patch_masks(obs)[2].any()
    f[22] = 1
    assert torch.equal(patch_masks(obs)[2], new)
    for col in (5, 3):
        f[col] = 1
        a, b, c = patch_masks(obs)
        assert torch.equal(a, active) and not b.any() and not c.any()
        f[col] = 0
    obs.units.kind.zero_()
    for mark in (obs.effects, obs.areas, obs.traces):
        mark.kind[0, 0], mark.site[0, 0] = 1, idx
        mark.features[0, 0, 1:3] = torch.tensor([.05, 1.])
        a, b, c = patch_masks(obs)
        assert torch.equal(a, active) and not b.any()
        if mark is obs.traces:
            assert not c.any()
        else:
            assert torch.equal(c, new)
        mark.site[0, 0] = idx + 28
        assert torch.equal(patch_masks(obs)[0].view(16, 9).flip(1), active.view(16, 9))
        if mark is obs.areas:
            obs.cover[0, -1, 0] = True
            assert patch_masks(obs)[2][0, -1]
            mark.features[0, 0, 0] = 1
            assert not patch_masks(obs)[2].any()
        mark.kind.zero_()


@torch.no_grad()
def test_attention_visibility_and_unlocated_gain(threats, monkeypatch):
    model = registry.build(NAME, mode=FP32)
    obs = _decode(model, threats[0, [0, 9]])
    active, _, _ = patch_masks(obs)
    assert not active[0].any() and 0 < active[1].sum() < 144
    original = torch.nn.functional.scaled_dot_product_attention
    pending, calls = [], []

    def save_qkv(module, args, y):
        pending.append(y.view(2, 160, 3, 4, 48))

    def inspect(q, k, v, *, attn_mask):
        qkv = pending.pop()
        assert attn_mask.shape == (2, 1, 160, 160)
        mask = attn_mask[:, 0]
        assert mask[:, :144, :144].all()
        assert torch.equal(mask[:, 144:, :144], active[:, None].expand(-1, 16, -1))
        assert torch.equal(mask[:, :, 144:], obs.valid[:, None].expand(-1, 160, -1))
        assert mask.any(-1).all()
        for i, x in enumerate((q, k)):
            assert not x[:, :, 144:153, :16].any()
            expected = qkv[:, 144:153, i, :, 16:].transpose(1, 2) * (48/32)**.5
            assert torch.equal(x[:, :, 144:153, 16:], expected)
        calls.append(1)
        return original(q, k, v, attn_mask=attn_mask)

    for stage in (model.before, model.after):
        for unit in stage.units:
            unit.qkv.register_forward_hook(save_qkv)
    monkeypatch.setattr(torch.nn.functional, 'scaled_dot_product_attention', inspect)
    BoardActor.forward(model, obs, model.initial_state(2, 'cpu'), torch.ones(2, 1, dtype=torch.bool))
    assert len(calls) == 4


def test_public_economy_and_unavailable_options(threats):
    model = registry.build(NAME)
    obs = _decode(model, threats[:1, 9])
    obs.attributes[0, 8, 5] = .35
    obs.attributes[0, obs.hand[0], 32] = torch.tensor([.1, .2, .4, .5])
    playable = torch.tensor([[False, True, False, False]])
    econ = model.readout._economy(obs, playable, playable.sum(1))
    torch.testing.assert_close(econ[0, 9:], torch.tensor([.2, .5, 1., .05, 0.]))
    empty = model.readout._economy(obs, playable & False, torch.zeros(1))
    assert empty.isfinite().all() and empty[0, 9] == empty[0, -1] == 0


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.cuda)])
@torch.no_grad()
def test_z2_sequence_and_fixed_memory_response(threats, device):
    model = registry.build(NAME, seed=642, mode=FP32 if device == 'cpu' else BF16, enabled_aux=AUX).to(device)
    threats = threats.to(device)
    assert not model.memory.write.weight.any()

    def check_reflection():
        # Reflect the input at the same batch index. In particular CPU GEMM
        # can use a different reduction kernel for the last few rows.
        direct, reflected = threats[:2], threats[[2, 1]]
        raw, state = _run(model, direct, AUX)
        other, mirrored_state = _run(model, reflected, AUX)
        out = distribution(raw.flatten_time(), direct.flatten(0, 1), penalty=False)
        mirror = distribution(other.flatten_time(), reflected.flatten(0, 1), penalty=False)
        assert torch.equal(out.act, mirror.act)
        assert torch.equal(out.tile.view(2, -1, 4, 576)[0],
                           mirror_tiles(mirror.tile.view(2, -1, 4, 576)[0], even_hands(reflected[0])))
        for k in ('h', 'c', 'occupancy'):
            assert torch.equal(state[k], mirrored_state[k])
        for k in AUX:
            assert torch.equal(getattr(raw, k+'_logits'), getattr(other, k+'_logits'))
        assert torch.isfinite(raw.action_logits).all() and torch.isfinite(raw.tile_logits).all()
        return out.act.view(2, -1, 7)

    act = check_reflection()
    assert (act[:, 9, 1:5] > -1e8).all()
    conditional = act[:2, 9, 1:5].softmax(-1)
    tv = .5 * (conditional[0] - conditional[1]).abs().sum().item()
    print('fixed write conditional card TV', tv)
    assert tv > 1e-6
    # Now enable all zero-start paths and exercise symmetry again.
    rng = torch.Generator(device=device).manual_seed(56)
    model.memory.write.weight.normal_(std=.02, generator=rng)
    model.readout.quality.weight.normal_(std=.1, generator=rng)
    model.readout.home_half.normal_(std=.2, generator=rng)
    check_reflection()


@torch.no_grad()
def test_slot_and_deck_permutations(threats):
    slots = torch.tensor(list(permutations(range(4))))
    n = len(slots)
    model = registry.build(NAME, seed=642, enabled_aux=AUX)
    model.memory.write.weight.fill_(.01)
    model.readout.quality.weight.fill_(.1)
    obs = _decode(model, threats[:1, 9].expand(n, -1))
    alt = deepcopy(obs)
    order = torch.stack([torch.randperm(8, generator=torch.Generator().manual_seed(i)) for i in range(n)])
    rows = torch.arange(n)[:, None]
    for key in ('card_id', 'copy_id', 'attributes', 'components', 'valid', 'located', 'xy'):
        getattr(alt, key)[:, :8] = getattr(obs, key)[rows, order]
    inverse = order.argsort(1)
    alt.hand = inverse.gather(1, obs.hand.gather(1, slots))
    alt.preview = inverse[torch.arange(n), obs.preview]
    for key in ('legal', 'even', 'spell'):
        setattr(alt, key, getattr(obs, key)[rows, slots])
    state = model.initial_state(n, 'cpu')
    reset = torch.ones(n, 1, dtype=torch.bool)
    a, old = BoardActor.forward(model, obs, state, reset, AUX)
    b, new = BoardActor.forward(model, alt, state, reset, AUX)
    actions = torch.cat((torch.zeros(n, 1, dtype=torch.long), slots+1, torch.tensor([[5, 6]]).expand(n, 2)), 1)
    assert torch.equal(a.action_logits[:, 0][rows, actions], b.action_logits[:, 0])
    assert torch.equal(a.tile_logits[:, 0][rows, slots], b.tile_logits[:, 0])
    for k in AUX:
        assert torch.equal(getattr(a, k+'_logits'), getattr(b, k+'_logits'))
    for k in new:
        assert torch.equal(old[k], new[k])


def test_temporal_isolation_and_write_broadcast(threats):
    model = registry.build(NAME, seed=38, mode=FP32)
    with torch.no_grad():
        model.memory.write.weight.fill_(.01)
    obs = _decode(model, threats[0, [8, 9, 0, 8, 9, 10]])
    obs.attributes.requires_grad_()
    reset = torch.tensor([[True, False, True, False, False, False]])
    state = model.initial_state(1, 'cpu')
    captured = {}
    model.before.register_forward_hook(lambda _, args, out: captured.update(before=out[1]))
    model.memory.register_forward_hook(lambda _, args, out: captured.update(write=out[0]))
    model.after.register_forward_pre_hook(lambda _, args: captured.update(after=args[1], valid=args[2]))
    raw, _ = BoardActor.forward(model, obs, state, reset)
    expect = (captured['before'] + captured['write'][:, None]).masked_fill(~captured['valid'][..., None], 0)
    assert torch.equal(captured['after'], expect)
    assert not captured['write'][2].any() and captured['write'][3].abs().max() > 0
    grad, = torch.autograd.grad(raw.action_logits[:, 4].square().sum(), obs.attributes)
    assert not grad[:3].any() and not grad[5].any() and grad[3].abs().sum() > 0
    # Real public reset frame must also clear direction, echo and spatial history.
    _, state = _run(model, threats[:1, :10])
    state['echo'].fill_(1)
    raw, cleared = model(threats[:1, :1], state, state['echo'][:, None], reset[:, :1])
    assert all(not v.any() for v in cleared.values())
    assert raw.action_logits.isfinite().all()


def test_placement_statistics_and_home_prior():
    model = registry.build(NAME)
    with torch.no_grad():
        model.readout.home_half.copy_(torch.arange(288).view(32, 9))
    even = torch.tensor([[False, True, False, True]])
    spell = torch.tensor([[False, False, True, True]])
    prior = model.readout._prior(even)
    assert torch.equal(prior, mirror_tiles(prior, even))
    assert prior[0, 1, 19] == prior[0, 0, [0, 1, 18, 19]].mean()
    x = torch.randn(1, 4, 576, requires_grad=True)
    legal = torch.rand_like(x) > .4
    legal[:, :, ::18] = False
    legal[:, :, :18] = False
    legal[:, 2:] = False
    legal[:, 2, 50] = True
    actual = _placement_stats(x, legal, even, spell)
    assert not actual.requires_grad and actual.isfinite().all() and not actual[0, 3].any()
    other = _placement_stats(mirror_tiles(x, even), mirror_tiles(legal, even), even, spell)
    assert torch.equal(actual, other)
    for i in range(3):
        values = x[0, i, legal[0, i]].detach().double()
        n = len(values)
        stats = [values.max()/8, (values.logsumexp(0)-np.log(n))/8, values.mean()/8,
                 -(values.softmax(0)*values.log_softmax(0)).sum()/np.log(max(n, 2))]
        start = 4*int(spell[0, i])
        torch.testing.assert_close(actual[0, i, start:start+4], torch.tensor(stats).float())
        assert not actual[0, i, 4-start:8-start].any()


@pytest.mark.parametrize('name,version', [('board_cnn', 1), ('board_tf', 2), (NAME, 2)])
@torch.no_grad()
def test_frozen_league_preserves_click_and_version(threats, name, version):
    actor = registry.build(name, click_feedback=False, version=version)
    u = threats[0, 9].expand(4, 2, -1)
    bank = SimpleNamespace(groups={0: torch.arange(4)}, learner_state=actor.initial_state(4, 'cpu'),
                           frozen_state=actor.initial_state(4, 'cpu'))
    league = SimpleNamespace(weights=lambda oid: _policy_weights(actor))
    collector = SimpleNamespace(banks=[bank], cache={}, league=league, l=1, device='cpu',
                                learner_graph=None, frozen_graph=None, frozen_inference_rows=0,
                                frozen_inference_calls=0)
    act, tile = Collector._policy(collector, actor, bank, u)
    assert collector.cache[0].cfg == actor.cfg
    assert torch.equal(act[::2], act[1::2]) and torch.equal(tile[::2], tile[1::2])


def test_publish_duel_monitor_and_web(tmp_path, monkeypatch):
    from web.cr.analysis import load_heads
    from web.cr.play_server import PlayableMatch
    from crrlv2.env.engine import Engine
    cfg = replace(load_profile(CONFIG/'tf_v2_5090'), probe_games=4)
    actor = registry.build(NAME, seed=6, enabled_aux=cfg.enabled_aux)
    path = publish(tmp_path/'policies', actor, 1)
    check_opponent(path, actor.observation, 'board_tf')
    other = publish(tmp_path/'other'/'policies', registry.build('board_tf'), 1)
    check_opponent(other, actor.observation, NAME)
    loaded = policy(path, 'cpu')
    assert not loaded.model.enabled_aux and load_heads(path, loaded) == set(AUX)
    p = registry.parameter_map(loaded.model)
    assert all(torch.equal(v, p[k]) for k, v in registry.parameter_map(actor).items())
    with Engine(web=True) as engine:
        game = PlayableMatch(engine, loaded)
        try:
            game.new_game(dict(seed=27, human_deck='xbow', opponent_deck='xbow', sampling='greedy'))
            assert game.prediction['observed_tick'] == 85 and len(game.prediction['predicted_hand']) == 4
        finally:
            game.close()

    def opening(env, public, frame, wire, active):
        evaluation._step(env, public, frame, wire, active)
        if public.packed[0, 177] >= 100:
            public.meta['done'][:] = 1

    monkeypatch.setattr(monitoring, '_step', opening)
    assert monitoring.fixed_probe(cfg, actor, DualLaneCritic(seed=3))['belief_decisions'] == 24


@pytest.mark.cuda
def test_graph_eager_gradients(threats):
    model = registry.build(NAME, seed=4, enabled_aux=AUX).cuda()
    graph = ActorGraphs(model)
    state = model.initial_state(3, 'cuda')
    reset = torch.zeros(3, 4, device='cuda', dtype=torch.bool)
    reset[:, 0] = True
    data = dict(state=state, reset_before=reset, prev_actions=state['echo'][:, None].repeat(1, 4, 1))
    for key in ('valid', 'actions', 'old_logp', 'adv', 'g'):
        data[key] = torch.zeros(12, device='cuda')

    def backward(batch):
        raw, _ = model(batch['packed'], batch['state'], batch['prev_actions'], batch['reset_before'], AUX)
        loss = sum(x.float().square().mean() for x in vars(raw).values()
                   if x is not None and x.is_floating_point())
        loss.backward()
        return loss.detach()

    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        for start in (0, 8):
            data['packed'] = threats[:, start:start+4].contiguous().cuda()
            model.zero_grad(set_to_none=True)
            expected = backward(data)
            grads = {k: v.grad.clone() for k, v in model.named_parameters()}
            assert graph.begin()
            got = graph.backward('ppo', data, data['g'], expected.new_zeros(2), None, True, backward)
            torch.testing.assert_close(got, expected, atol=0, rtol=0)
            for k, v in model.named_parameters():
                assert torch.equal(v.grad, grads[k]), k
                assert v.grad.isfinite().all(), k
    finally:
        torch.use_deterministic_algorithms(deterministic)


@pytest.fixture
def run_root():
    # Trainer paths must remain inside the repository even for an external pytest basetemp.
    root = ROOT/'data/tmp'
    root.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root, prefix='tfv2-resume-') as directory:
        yield Path(directory)


@pytest.mark.cuda
def test_two_live_resume_branches(run_root):
    tmp_path = run_root
    config = tmp_path/'run.cfg'
    config.write_text(f'@include "{ROOT}/configs/smoke/run.cfg"\n[run]\nprofile={NAME}\n'
                      '[league]\npair_by_slot=true\nmax_pending_pairs_per_queue=8\n'
                      '[magnet]\nemagnet_weight=.01\n[learner]\nself_cycle_weight=0\n')

    def run(folder, *args):
        cmd = ['bash', 'scripts/run.sh', 'run', '--config', str(config), '--run-dir', str(folder),
               '--updates', '1', '--publish-history', *args]
        proc = subprocess.run(cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        assert proc.returncode == 0, proc.stdout
        return proc.stdout

    left, right = tmp_path/'left', tmp_path/'right'
    run(left)
    shutil.copytree(left, right)
    for folder in (left, right):
        assert 'live-games' in run(folder, '--resume')
        row = json.loads((folder/'train.jsonl').read_text().splitlines()[-1])
        assert not row['collector']['faults'] and not any(row['learn']['rollback'].values())
        assert row['collector']['state_reset_rows'] == 0 and max(row['learn']['initial_policy_kl']) < 1e-6
    heads = [checkpoint.load(d/'checkpoints', verify_only=True)[1] for d in (left, right)]
    assert heads[0] == heads[1] and heads[0]['update'] == 2
    for sub in ('policies', 'analysis_heads'):
        assert (left/sub/'actor_u000002.npz').read_bytes() == (right/sub/'actor_u000002.npz').read_bytes()
    print('both live branches', heads[0]['key'])
