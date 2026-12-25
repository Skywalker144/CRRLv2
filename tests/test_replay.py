"""Cross-engine public replay and exact terminal sampling accounting."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from crrlv2.env.decks import fixed
from crrlv2.env.engine import Battle, Engine, vector
from crrlv2.env.schema import OPENING_TICKS
from crrlv2.models import registry
from crrlv2.models.apex_deploy import _splitmix64, init_seat_rng
from crrlv2.models.primitives import BF16
from crrlv2.publication import policy, publish
from crrlv2.training.replay import TerminalReplay, mix_replay
from crrlv2.training.returns import compute_returns
from web.cr.play_server import Match


def test_archived_trace_integrity():
    # The original reference archive stays immutable. Its retired policy is
    # not a loadable opponent under the new observation/manifest contract.
    raw = Path(__file__).with_name('xbow.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '60594cbb8365ebb0a6b2ef370df359024931c165ba5691eb599da3fcf0a18d60'
    traces = json.loads(raw)
    assert len(traces) == 16 and sum(t for t, _ in traces.values()) == 79060


def replay(main, web, actor, seed):
    game = Match(web, actor)
    game.new_game(dict(seed=seed, human_seat=seed % 2, human_deck='xbow', opponent_deck='xbow'))
    rng = init_seat_rng(seed, game.ai)
    with game.battle, Battle(main) as ref, vector(1, workers=1) as vec:
        ref.init_paired_deck(pair_seed=seed, blue_deck=fixed(), red_deck=fixed())
        ref.step(OPENING_TICKS)
        vec.set_env_decks(0, fixed(), fixed())
        vec.set_env_next_seed(0, seed)
        vec.reset()
        packet = vec.pack_v4()
        submitted = []
        submit = game.battle.submit_action

        def record(side, slot, tid):
            result = submit(side, slot, tid)
            submitted.append((side, slot, tid, result))
            return result

        game.battle.submit_action = record
        for tick in range(OPENING_TICKS, 7000, 5):
            assert game.frame['tick'] == tick and game.rng == rng
            assert ref.state_hash() == game.battle.state_hash() == vec.get_env_state_hash(0)
            for seat in (0, 1):
                words = game.view.strict(game.battle, seat)
                assert int(words[177]) == tick
                np.testing.assert_array_equal(words, packet.packed[seat])
            if game.mask.any():
                slot, row, col = map(int, np.argwhere(game.mask)[0])
                card = game.frame['human']['hand'][slot]
                assert game.action(dict(slot=slot, card=card, col=col, row=row, game_id=game.id))['accepted']
            submitted.clear()
            game.step()
            rng = _splitmix64(rng)[0]
            assert game.rng == rng and [s[0] for s in submitted] == [0, 1]
            assert np.array_equal(game.delay.previous.packed[0], packet.packed[game.ai])
            wire = []
            for seat, slot, tid, expected in submitted:
                assert ref.submit_action(seat, slot, tid) == expected
                wire.extend(([slot], [tid]))
            ref.step(5)
            assert game.battle.state_hash() == ref.state_hash()
            packet = vec.step_v4(*wire)
            assert not packet.fault.any()
            assert packet.accepted[0].tolist() == [int(s[3][0]) for s in submitted]
            assert bool(packet.meta['done'][0]) == game.frame['ended']
            if game.frame['ended']:
                assert packet.meta['tick'][0] == game.frame['tick']
                assert min(game.accepted) > 0
                return
        raise AssertionError('Web match exceeded the native time limit')


def test_full_replay(tmp_path):
    torch.set_num_threads(1)
    path = publish(tmp_path, registry.build('rs_3m_gru', seed=42), 0)
    actor = policy(path, 'cuda', mode=BF16)
    actor.model._rollout_weights = registry.expand_frozen_weights(actor.model)
    with Engine() as main, Engine(web=True) as web:
        assert main.lib._handle != web.lib._handle
        for seed in (8100, 8101):
            replay(main, web, actor, seed)


def _episodes():
    # Three matches in each bank. The two banks see reversed physical seats.
    shape = (1, 4, 3)
    pair = np.zeros((*shape, 2, 3712), np.uint32)
    pair[..., 0] = np.arange(24).reshape(*shape, 2) + 1
    data = dict(fault=np.zeros(shape, np.uint8), accepted=np.ones((*shape, 2), bool),
                done=np.zeros(shape, bool), winner=np.zeros(shape, np.int32),
                first_side=np.zeros(shape, bool), v=np.zeros(shape), tail_v=np.ones((1, 2, 3)),
                decision_index=np.zeros(shape, np.int32),
                is_self_play=np.broadcast_to([True, False, True], shape),
                episode_id=np.tile(np.arange(6).reshape(1, 2, 3), (1, 2, 1)))
    data['done'][:, 2:] = True
    data['winner'][:, 2:] = [-1, 0, 1]
    data['first_side'][:, 1::2] = True
    data['decision_index'][:, 2:] = 1
    return data, pair


def test_terminal_sampling_across_rollouts():
    data, pair = _episodes()
    ret = compute_returns(data, gamma=.9, lam_policy=.5)
    final = np.array([[[-1, 0, 1], [1, 0, -1]]])
    np.testing.assert_array_equal(ret.g[:, 2:], final)
    np.testing.assert_allclose(ret.g[:, :2], .9 * final)
    np.testing.assert_allclose(ret.adv[:, :2], .45 * final)
    replay = TerminalReplay(capacity=12, stride=1, seed=5)
    for i in (0, 2):
        part = {k: x[:, i:i+2] if k != 'tail_v' else x for k, x in data.items()}
        n = replay.observe(part, compute_returns(part), lambda ix: pair[:, i:i+2][ix])
        assert n == len(replay) == (12 if i else 0)

    records = replay.state_dict()['data']
    np.testing.assert_array_equal(records['winner'], np.repeat(final.ravel(), 2))
    np.testing.assert_array_equal(records['steps_to_terminal'], np.tile([1, 0], 6))
    np.testing.assert_array_equal(records['decision_index'], np.tile([0, 1], 6))
    np.testing.assert_array_equal(records['u'], pair.reshape(2, 2, 3, 2, -1).transpose(
        1, 2, 0, 3, 4).reshape(12, 2, -1))
    np.testing.assert_array_equal(records['is_self_play'], np.repeat(data['is_self_play'][:, :2].ravel(), 2))
    with pytest.raises(ValueError, match="geometry"):
        TerminalReplay(capacity=12).load_state_dict(replay.state_dict())
    restored = TerminalReplay(capacity=12, stride=1)
    restored.load_state_dict(replay.state_dict())

    shape = (1, 4, 100)
    def mix(source):
        online = dict(u=np.zeros((*shape, 2, 3712), np.uint32), y=np.zeros(shape, np.float32),
                      valid=np.ones(shape, bool), win_loss=np.zeros(shape, np.float32),
                      win_loss_valid=np.zeros(shape, bool), is_replay=np.zeros(shape, bool))
        assert mix_replay(online, source, 7, max_frac=0.) is None
        assert not online['is_replay'].any()
        idx, draws, _ = mix_replay(online, source, 7, ramp_samples=len(source), gamma=.9)
        # The requested 20 samples are capped by the 12 available records.
        assert online['is_replay'].sum() == len(np.unique(draws)) == 12
        assert online['win_loss_valid'].sum() == 8
        np.testing.assert_array_equal(online['win_loss_valid'][idx], records['is_self_play'][draws])
        np.testing.assert_array_equal(online['u'][idx], records['u'][draws])
        winners = records['winner'][draws]
        assert set(winners) == {-1, 0, 1}
        np.testing.assert_array_equal(online['win_loss'][idx], .5 * (1 + winners))
        np.testing.assert_allclose(online['y'][idx], winners * .9**records['steps_to_terminal'][draws])
        return online

    actual, expected = mix(restored), mix(replay)
    for key in actual:
        np.testing.assert_array_equal(actual[key], expected[key])


def test_terminal_sampling_drops_faulted_episodes_and_retains_fifo():
    data, pair = _episodes()
    data['fault'][0, 0, 1] = 1
    replay = TerminalReplay(capacity=5, stride=1)
    assert replay.observe(data, compute_returns(data), pair) == 10
    assert len(replay) == 5 and not replay._pending
    np.testing.assert_array_equal(replay.state_dict()['data']['winner'], [1, 0, 0, -1, -1])
    restored = TerminalReplay(capacity=5, stride=1)
    restored.load_state_dict(replay.state_dict())
    for obj in (restored, replay):
        draw = obj._draw(5, np.random.default_rng(12))
        assert len(set(draw)) == 5
        if obj is restored:
            expected = obj._data['u'][draw]
        else:
            np.testing.assert_array_equal(obj._data['u'][draw], expected)


def test_random_phase_covers_overtime_and_is_independent_of_rollout_cuts():
    # 26 complete 48-decision periods, with a final partial rollout.
    n = 26 * 48
    shape = (1, 2*n, 1)
    decision = (np.arange(2*n)//2).reshape(shape)
    leg = (np.arange(2*n)%2).reshape(shape)
    done = decision == n-1
    zeros = np.zeros(shape)
    game = dict(decision_index=decision, episode_id=leg, first_side=zeros, is_self_play=leg == 0,
                fault=zeros, accepted=np.ones((*shape, 2), bool), done=done, winner=done,
                v=zeros, tail_v=zeros[:, :2])

    def collect(chunk, seed, resume=False):
        replay = TerminalReplay(capacity=80, seed=seed)
        for i in range(0, n, chunk):
            part = {k: x[:, 2*i:2*(i+chunk)] if k != 'tail_v' else x for k, x in game.items()}
            def fetch(ix):
                return np.broadcast_to(part['decision_index'][ix][:, None, None], (len(ix[0]), 2, 3712))
            count = replay.observe(part, compute_returns(part), fetch)
            if i+chunk < n:
                assert count == len(replay) == 0
                assert not replay.state_dict()['data']
                if resume and i == 2*chunk:
                    restored = TerminalReplay(capacity=80)
                    restored.load_state_dict(replay.state_dict())
                    replay = restored
        assert count == len(replay) == 52 and not replay._pending
        return replay.state_dict()['data']

    data = collect(64, 642, resume=True)
    other = collect(n, 642)
    for key in data:
        np.testing.assert_array_equal(data[key], other[key])
    index = data['decision_index'].reshape(2,-1)
    assert (index[:, 0] < 48).all() and (index[:, -1] >= 1200).all()
    assert (np.diff(index) == 48).all()
    np.testing.assert_array_equal(n-1-index.ravel(), data['steps_to_terminal'])
    np.testing.assert_array_equal(index.ravel(), data['u'][:, 0, 0])
    np.testing.assert_array_equal(data['is_self_play'], np.repeat([True,False],26))
    assert not np.array_equal(data['decision_index'], collect(64, 643)['decision_index'])


def test_broken_game_discards_pending_samples_even_after_rollout_cut():
    data, pair = _episodes()
    replay = TerminalReplay(capacity=12, stride=1)
    for i in (0, 2):
        part = {k: x[:, i:i+2] if k != 'tail_v' else x for k, x in data.items()}
        if i:
            part['fault'][0, 0, 1] = 1
            part['decision_index'][0, 1, 0] += 1
        replay.observe(part, compute_returns(part), pair[:, i:i+2])
    assert len(replay) == 8 and not replay._pending
    np.testing.assert_array_equal(replay.state_dict()['data']['winner'], [-1,-1,1,1,0,0,-1,-1])


@pytest.mark.parametrize('stored, expected', [(100,80), (2048,1638), (4096,3277), (12288,3277)])
def test_default_replay_ramp_unique_sources_and_balanced_time_slices(stored, expected):
    shape = (4, 128, 128)
    replay = TerminalReplay()
    replay._count = stored
    replay._head = stored % replay.capacity
    replay._data = dict(winner=np.ones(stored, np.int8), steps_to_terminal=np.zeros(stored, np.int32),
                        u=None, is_self_play=np.arange(stored) % 2 == 0)
    online = dict(u=None, y=np.zeros(shape), valid=np.ones(shape, bool), win_loss=np.zeros(shape),
                  win_loss_valid=np.zeros(shape, bool), is_replay=np.zeros(shape, bool))
    idx, draws, _ = mix_replay(online, replay, 42, write_u=False)
    assert len(draws) == len(set(draws)) == online['is_replay'].sum() == expected
    assert np.ptp(online['is_replay'].sum(axis=(0,2))) <= 1
    np.testing.assert_array_equal(online['win_loss_valid'][idx], draws % 2 == 0)
    assert (online['y'][idx] == 1).all()
