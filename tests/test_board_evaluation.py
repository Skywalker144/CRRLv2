"""Board policy inputs, paired sampling, public diagnostics and the web timeline."""
from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from crrl import autoelo, eval_suite, evaluation as ev, monitoring
from crrl.env.decks import fixed
from crrl.env.engine import Engine, OpeningReaction, vector
from crrl.env.schema import ROOT, STRIDE_U32
from crrl.global_elo import _protocol
from crrl.models import DualLaneCritic, registry
from crrl.models.apex_deploy import GREEDY, init_seat_rng, sample_logits
from crrl.models.board_player import BOARD_VERSION, BoardOutput
from crrl.policy import legal_masks
from crrl.profiles import load_profile
from crrl.publication import policy, publish
from web.cr.analysis import load_heads, placements
from web.cr.play_server import PlayableMatch


@pytest.fixture(autouse=True, scope='module')
def small_cpu_batches():
    before = torch.get_num_threads()
    torch.set_num_threads(min(2, before))
    yield
    torch.set_num_threads(before)


def test_board_ladder_protocol():
    board = _protocol(load_profile(ROOT/'configs/board_classic6'))
    old = _protocol(load_profile(ROOT/'configs/baseline_classic6'))
    assert board['actor_input'] == 'board-public-v1' and 'actor_input' not in old
    assert ev.packet_protocol(['board_cnn', 'board_hybrid']) == {'actor_input': board['actor_input']}
    with pytest.raises(ValueError, match='separate public'):
        ev.packet_protocol(['board_cnn', 'rs_3m_gru'])
    mixed = ev.packet_protocol(['board_memento', 'memento_v2'], seatwise_views=True)
    assert mixed['actor_input'] == ev.SEATWISE_INPUT != board['actor_input']
    assert ev.packet_protocol(['memento_v2'], seatwise_views=True) == {}
    with pytest.raises(ValueError, match='boolean'):
        ev.packet_protocol(['board_memento', 'memento_v2'], seatwise_views='false')


def test_replay_stream_limits(tmp_path):
    cfg = tmp_path/'eval.cfg'
    cfg.write_text('[evaluation]\nrecurrent_streams = 1\nseatwise_views = true\n')
    settings = autoelo.load_evaluation(cfg)
    assert settings['recurrent_streams'] == 1 and settings['seatwise_views']
    for value in (True, 1.5, 0, ev.MAX_REPLAY_STREAMS + 1):
        with pytest.raises(ValueError, match='recurrent_streams'):
            autoelo._validate(dict(settings, recurrent_streams=value))


def test_mixed_packets_match_both_native_views_through_seat_swap():
    jobs = [dict(actors=actors, decks=(fixed('xbow'), fixed('hog-cycle')), seed=8121)
            for actors in [(0, 1), (1, 0)]]
    complete = []
    with vector(1, workers=1) as env:
        bank = ev._bank(env, jobs, lambda job, result: complete.append(result),
                        board_owners=np.array([True, False]))
        delays = [OpeningReaction(), OpeningReaction()]
        frame, owners, keys, memory = next(bank)
        for _ in range(1600):
            for index, board in enumerate([True, False]):
                expected = delays[index].push(env.pack_v4(board=board).packed)
                rows = owners == index
                np.testing.assert_array_equal(frame.packed[rows], expected.packed[rows])
            if complete and keys[0, 2] >= 8:
                break
            wire = np.zeros((2, 2), np.int32)
            if keys[0, 2] == 3:
                masks = legal_masks(torch.from_numpy(frame.packed.view(np.int32)))[1]
                for row in range(2):
                    slot, tile = masks[row].nonzero()[0].tolist()
                    wire[row] = (slot + 1, tile)
            frame, owners, keys, memory = bank.send(wire)
        assert len(complete) == 1 and owners.tolist() == [1, 0]
        assert jobs[0]['state_hash'] == jobs[1]['state_hash']
        assert (frame.packed[:, 187] == BOARD_VERSION).tolist() == [False, True]
        bank.close()


@pytest.mark.cuda
def test_mixed_elo_openings_and_cache(tmp_path):
    policies = [f'{p}={publish(tmp_path/p, registry.build(p, seed=138), 0)}'
                for p in ['board_memento', 'memento_v2']]
    with pytest.raises(ValueError, match='separate public'):
        eval_suite._entries(policies)
    entries = eval_suite._entries(policies, seatwise_views=True)
    rules = dict(pool='classic6', deck='xbow', exclude7=False, exclude8=False)
    cfg = dict(autoelo.DEFAULTS, seatwise_views=True, pairs=2, pool_envs=4, workers=2)
    edges = [tuple(entries)]

    def play(**overrides):
        result, _, stats = autoelo._matches(tmp_path, entries, edges, [], dict(cfg, **overrides), rules, None)
        data = json.loads((tmp_path/'cache_v2'/result[0]['cache']).read_bytes())
        assert data['key']['actor_input'] == ev.SEATWISE_INPUT
        return data['games'], stats

    games, stats = play()
    assert stats['simulated_games'] == 4 and sum(sum(g['plays']) for g in games)
    assert play()[1]['cache_hits'] == 1
    assert play(pool_envs=2, force_recompute=True)[0] == games


@pytest.mark.cuda
@torch.inference_mode()
def test_parallel_replay_preserves_actions_and_seat_state(tmp_path):
    profiles = ['board_memento', 'memento_v2', 'memento_v2']
    paths = [f'p{i}={publish(tmp_path, registry.build(p, seed=172+i), i)}'
             for i, p in enumerate(profiles)]
    entries = list(eval_suite._entries(paths, seatwise_views=True).values())
    n = 2 * ev.RECURRENT_BLOCK + 5
    jobs = [dict(actors=(i % 2, 1 - i % 2), decks=(fixed('xbow'), fixed('hog-cycle')),
                 seed=8192+i) for i in range(n)]
    settings = dict(autoelo.DEFAULTS, pool_envs=n, recurrent_cuda_graphs=True)
    with torch.cuda.stream(torch.cuda.Stream()), vector(n, workers=4) as env:
        serial = ev.InferencePool(entries, dict(settings, recurrent_streams=1))
        parallel = ev.InferencePool(entries, dict(settings, recurrent_streams=2))
        other = ev.SeatMemory(n)
        bank = ev._bank(env, jobs, None, board_owners=np.array([True, False, False]))
        frame, owners, keys, memory = next(bank)
        for t, count in enumerate((n, n, n, 49, 7, n, 96, n)):
            active = owners.copy().reshape(2, n)
            active[:, count:] = -1
            active[(active == 1) & ((np.arange(n) + t) % 3 == 0)] = 2
            if t == 5:
                for row in (0, 7, n-1):
                    memory.begin(row)
                    other.begin(row)
            wire = serial.act(frame, active.ravel(), keys, memory)
            np.testing.assert_array_equal(wire, parallel.act(frame, active.ravel(), keys, other))
            assert memory.states.keys() == other.states.keys()
            for profile, state in memory.states.items():
                for key, value in state.items():
                    assert torch.equal(value, other.states[profile][key]), (t, profile, key)
            frame, owners, keys, memory = bank.send(wire)
        assert parallel.replicas and parallel.forwards == serial.forwards
        bank.close()


def test_greedy_mirror_tie_uses_tile_rng_without_changing_wait_stream():
    packet = np.zeros(STRIDE_U32, np.uint32)
    packet[176], packet[1], packet[104] = 1, 65537, (1 << 1) | (1 << 16)
    act = np.full(7, -1e9, np.float32)
    act[1] = 0.
    tiles = np.full((4, 576), -1e9, np.float32)
    tiles[0, [1, 16]] = 0.
    rows, sampled = [], []
    for side in (0, 1):
        rng = init_seat_rng(121, side)
        for step in range(20):
            _, old_tile, expected = sample_logits(packet, act, tiles, GREEDY, rng)
            slot, tid, rng = sample_logits(packet, act, tiles, GREEDY, rng, board=True)
            assert rng == expected and old_tile == 1
            rows.append([121, side, step])
            sampled.append([slot, tid])
    assert {tuple(x) for x in sampled} == {(1, 1), (1, 16)}
    gpu_math = ev.sample_gpu(torch.from_numpy(act).expand(len(rows), -1),
                            torch.from_numpy(tiles).expand(len(rows), -1, -1),
                            torch.tensor(rows), GREEDY, board=True)
    np.testing.assert_array_equal(gpu_math.numpy(), sampled)
    assert placements(packet, act, tiles, GREEDY, board=True)[1] == [(16.5, .5, .5), (1.5, .5, .5)]


def test_anchor_bank_and_bot_observe_same_pre_submit_frame():
    jobs = [dict(actors=(0, 1), decks=(fixed('xbow'), fixed('hog-cycle')), seed=25)]
    with vector(1, workers=1, seed=25) as env:
        bank = ev._bank(env, jobs, None, board=True)
        frame = next(bank)[0]
        bot = OpeningReaction()
        for i in range(7):
            public = bot.push(env.pack_v4().packed)
            np.testing.assert_array_equal(frame.packed[:, 104:179], public.packed[:, 104:179])
            assert (public.packed[:, 187] != BOARD_VERSION).all()
            if i:
                assert (frame.packed[:, 187] == BOARD_VERSION).all()
                np.testing.assert_array_equal(frame.packed, previous)
            previous = env.pack_v4(board=True).packed.copy()
            frame = bank.send(np.zeros((2, 2), np.int32))[0]


def test_centerline_probe_uses_only_symmetric_legal_even_buildings():
    obs = torch.zeros(1, 2, STRIDE_U32, dtype=torch.int32)
    obs[..., 1:3] = 65537
    obs[..., 176] = 3 | 256
    obs[..., 104] = (1 << 26) | (1 << 27) | (1 << 28)
    obs[..., 122] = (1 << 26) | (1 << 27)
    tile = torch.zeros(1, 2, 4, 576)
    tile[..., 0, 27] = 1.
    raw = BoardOutput(torch.zeros(1, 2, 7), tile, symmetric=torch.tensor([[True, False]]))
    for temperature in (0., .5):
        result = monitoring._centerline(raw, obs, temperature)
        assert result['even_slots'].nonzero().tolist() == [[0, 0, 0]]
        assert 0 < result['centerline'][0, 0, 0] < result['centerline_eval'][0, 0, 0] <= 1


def test_probe_delays_only_public_board_input(monkeypatch):
    # End the fixture after four decisions. The real Actor, Critic and native
    # packets are exercised without playing four full games on the CPU.
    cfg = replace(load_profile(ROOT/'configs/board_classic6'), probe_games=4)
    actor = registry.build(cfg.profile, seed=1, enabled_aux=cfg.enabled_aux)
    critic = DualLaneCritic(seed=2)
    seen = []
    actor.register_forward_pre_hook(lambda _, args: seen.append(args[0].clone()))

    def opening(env, public, frame, wire, active):
        ev._step(env, public, frame, wire, active)
        if public.packed[0, 177] >= 100:
            public.meta['done'][:] = 1

    monkeypatch.setattr(monitoring, '_step', opening)
    report = monitoring.fixed_probe(cfg, actor, critic)
    assert len(seen) == 1
    assert (seen[0][:, 1:, 187] == BOARD_VERSION).all()
    assert (seen[0][:, :, 178] & (1 << 20)).all()
    assert seen[0][0, :, 177].tolist() == [0, 80, 85, 90]
    assert report['valid_decisions'] == report['belief_decisions'] == 24
    assert report['symmetric_even_buildings']['slots'] >= 0


def test_web_board_rewind_restores_delayed_packet_lstm_and_heads(tmp_path):
    enabled = {'value', 'opp_cycle', 'opp_deck', 'opp_elixir', 'self_cycle'}
    model = registry.build('board_hybrid', seed=14, enabled_aux=enabled)
    path = publish(tmp_path/'policies', model, 6)
    actor = policy(path, 'cpu')
    assert not actor.model.enabled_aux and load_heads(path, actor) == enabled
    restored = registry.parameter_map(actor.model)
    for key, param in registry.parameter_map(model).items():
        assert torch.equal(restored[key], param)

    def fingerprint(game):
        return (game.battle.state_hash(), game.rng, game.prediction,
                game.prepared[0].tobytes(), game.delay.previous.packed.tobytes(),
                [x.numpy().tobytes() for x in game.memory.values()])

    with Engine(web=True) as engine:
        game = PlayableMatch(engine, actor)
        try:
            game.new_game(dict(seed=27, human_deck='xbow', opponent_deck='xbow', sampling='greedy'))
            assert game.frame['tick'] == 90 and game.prediction['observed_tick'] == 85
            assert game.view.strict(game.battle, game.seat)[187] != BOARD_VERSION
            assert game.prepared[0][0, 187] == BOARD_VERSION
            assert len(game.prediction['predicted_hand']) == 4
            assert 0 <= game.prediction['predicted_elixir'] <= 10
            assert 0 <= game.prediction['win_probability'] <= 1
            slot, y, x = map(int, np.argwhere(game.mask)[0])
            game.action(dict(slot=slot, col=x, row=y))
            for _ in range(9):
                game.step()
            assert game.accepted[game.seat] == 1
            first = fingerprint(game)
            for _ in range(20):
                game.step()
            game.rewind(dict(game_id=game.id))
            assert first == fingerprint(game)
        finally:
            game.close()
