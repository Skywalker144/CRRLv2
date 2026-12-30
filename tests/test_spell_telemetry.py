"""Spell diagnostics use only actual learner submissions and complete same-bank futures."""
from types import SimpleNamespace

import numpy as np
import torch

from crrlv2.env._tables import load_schema_v2
from crrlv2.training.health import opening
from crrlv2.training.spells import estimate_coverage, spell_groups, _sample_times


def _ids(*names):
    mapping = load_schema_v2().name_to_v2_card
    return np.array([mapping[name] for name in names])


def _batch(t=40, envs=1):
    return SimpleNamespace(transition_mask=torch.ones((1,t,envs), dtype=torch.bool),
                           critic_packed=torch.zeros((1,t,2*envs,3712), dtype=torch.int32))


def _target(batch, t, slot=0, *, tower=False, own=False, air=False, seat=0, x=8500, y=11500,
            projectile=False, radius=0.):
    packet = batch.critic_packed[0,t,seat]
    packet[40+slot] = 65536 + 1
    packet[192+slot] = x + (y << 16)
    fields = packet[384+40*32:3200].view(torch.bfloat16).view(48,64)[slot]
    fields[0], fields[9], fields[12], fields[14], fields[63] = (
        float(own), float(not projectile), float(tower), float(air), radius / 2000)


def _estimate(batch, name='Zap', *, seat=0, t=0):
    pos = (np.array([0]), np.array([t]), np.array([seat]))
    return estimate_coverage(batch, pos, _ids(name), np.array([11*18+8]))


def test_six_mana_bins_intents_and_excluded_spells():
    values = [0, 19999, 20000, 40000, 60000, 79999, 80000, 94999, 95000, 96500, 100000]
    n = len(values)
    info = np.zeros((1, n, 1, 2), int)
    info[...,0] = 1 | (1 << 12)
    info[0,:,0,1] = values
    actions = np.zeros_like(info)
    actions[0,1::2,0] = [1,33]
    hand = np.zeros((1,n,1,4), int)
    hand[...,0] = _ids('Zap')[0]
    hand[0,1,0,0] = _ids('GoblinBarrel')[0]
    stale = np.zeros((1,n,1,2), bool)
    stale[0,3,0,0] = True
    r = dict(actions=actions, action_info=info, hand_ids=hand, stale=stale,
             fault=np.zeros((1,n,1), int), accepted=np.ones_like(stale))
    out = opening(r, batch=_batch(n))
    assert out['play_by_mana'] == {'0_2':[.5,2], '2_4':[0,1], '4_6':[1,1], '6_8':[.5,2],
                                   '8_95':[.5,2], 'ge95':[1/3,3]}
    assert out['full'] == 2 and out['full_play'] == 1
    assert len(out['spell_tile_histogram']) == 576 and out['spell_tile_histogram'][33] == 4
    assert out['accepted_cards'] == 4 and out['spell_coverage']['candidates'] == 3
    assert out['spell_coverage']['outside_window'] == 3


def test_enemy_only_mutually_exclusive_both_seats_and_bank_alignment():
    batch = _batch()
    _target(batch, 7, tower=True)  # wrong bank
    _target(batch, 8, own=True)
    _target(batch, 8, 1, projectile=True)
    _target(batch, 8, 2, x=12000)
    _target(batch, 8, 0, seat=1, tower=True)
    assert _estimate(batch)['empty'] == 1
    assert _estimate(batch, seat=1)['tower'] == 1
    _target(batch, 8, 3, air=True)
    assert _estimate(batch)['unit'] == 1
    _target(batch, 8, 4, tower=True, x=11400, radius=1200)
    assert _estimate(batch)['both'] == 1
    batch.transition_mask[0,5,0] = False
    assert _estimate(batch)['both'] == 1
    batch.transition_mask[0,6,0] = False
    for seat in (0,1):
        out = _estimate(batch, seat=seat)
        assert out['interrupted'] == 1 and out['sampled'] == 0 and out['empty'] == 0
    assert _estimate(batch, t=32)['outside_window'] == 1


def test_flight_area_and_rolling_path():
    batch = _batch()
    groups = spell_groups()
    assert [groups[k] for k in ['Fireball', 'Log', 'GoblinBarrel']] == ['heavy', 'utility', 'summon']
    assert 'Xbow' not in groups
    assert _estimate(batch, 'GoblinBarrel')['candidates'] == 0
    assert _estimate(batch, 'Rage')['candidates'] == 0
    ids = _ids('Fireball','Poison','Log','BarbLog')
    start, first, last = _sample_times(ids, np.full(4,8500),np.full(4,11500))
    assert start.tolist() == [35,25,29,29]
    assert first.tolist() == [7,5,5,5] and last.tolist() == [7,5,16,10]
    _target(batch, 8)
    assert _estimate(batch, 'Fireball')['empty'] == 1
    _target(batch, 14, y=11500, air=True)
    assert _estimate(batch, 'Fireball')['unit'] == 1
    _target(batch, 12, y=20200)  # late position, too early for the log
    assert _estimate(batch, 'Log')['empty'] == 1
    _target(batch, 12, y=12000)
    _target(batch, 30, tower=True, y=21000)
    assert _estimate(batch, 'Log')['both'] == 1
    assert _estimate(batch, 'BarbLog')['unit'] == 1
