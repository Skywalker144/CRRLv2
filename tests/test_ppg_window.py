"""Mixed PPG reuses intact recurrent sequences and newly evaluated anchors."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crrlv2.env.schema import ROOT
from crrlv2.profiles import load_profile
from crrlv2.provenance import effective_config, manifest_config, matches_planned_config
from crrlv2.training.ppg_window import Window
from crrlv2.training.sequences import microbatches


def test_control_and_treatment():
    base = ROOT/'configs/actor_compare/legacy_v2'
    k = load_profile(base/'rtx5090_constant.cfg')
    p = load_profile(base/'rtx5090_ppg.cfg')
    d = load_profile(base/'rtx5090_ppg_dynamics.cfg')
    assert replace(d, ppg_dynamics_weight=0.) == p
    assert p.ppg_every == p.ppg_window == 4
    assert d.dynamics_weight == 0. and d.ppg_dynamics_weight == .2
    assert p.enabled_aux == d.enabled_aux == k.enabled_aux
    assert not p.predict_dynamics and d.predict_dynamics
    for key in ('actor_value_weight', 'opp_elixir_weight', 'opp_cycle_weight', 'opp_deck_weight'):
        assert getattr(p, key) == .25*getattr(p,'ppg_'+key)
    assert matches_planned_config(manifest_config(k), effective_config(k))
    assert 'ppg_window' not in manifest_config(k)
    assert not matches_planned_config(manifest_config(p), effective_config(d))
    for kwargs in (dict(ppg_every=0), dict(ppg_window=2), dict(ppg_window=0), dict(ppg_dynamics_weight=-.1)):
        with pytest.raises(ValueError):
            replace(d, **kwargs)


def _rollout(u):
    # Every time, seat, bank, chip, and source rollout has a distinct integer.
    chip, tick, row = torch.meshgrid(torch.arange(4),torch.arange(32),torch.arange(6),indexing='ij')
    ident = u*100000 + chip*10000 + row*100 + tick
    starts = {i: {'h_inv': ident[:,i].flatten()[:,None], 'b': ident[:,i].flatten().bfloat16()}
              for i in (0,1,16,17)}
    seq = SimpleNamespace(starts=starts,length=8,prev_actions=ident[...,None]+1,reset_before=ident%11==0)
    return dict(sequences=seq, packed=ident[...,None],valid=ident%9>0,
                old_logp=ident,adv=ident,g=ident+2,dynamics_horizon=ident%3)


def _batches(win):
    data, groups = win.take(3, 4)
    assert 'adv' not in data and 'old_logp' not in data
    seen=[]
    for shard in groups:
        phase=[]
        for b in microbatches(data,shard,32):
            ids = b['packed'].reshape(-1,8)
            assert torch.all(ids.diff(dim=1)==2)
            assert torch.equal(b['state']['h_inv'].flatten(), ids[:,0])
            assert torch.equal(b['state']['b'],ids[:,0].bfloat16())
            assert torch.equal(b['prev_actions'][...,0],ids+1)
            assert torch.equal(b['reset_before'],ids%11==0)
            assert torch.equal(b['g'], ids.flatten()+2)
            assert torch.equal(b['valid'], ids.flatten()%9>0)
            assert torch.equal(b['dynamics_horizon'], ids.flatten()%3)
            phase.extend(ids[:,0].tolist())
        assert np.bincount(np.array(phase)//100000).tolist()==[6]*4
        seen.extend(phase)
    assert len(set(seen))==len(seen)==96 and not win.parts
    return seen


def test_sampling_and_partial_window_recovery():
    win = Window(4,642)
    before = torch.get_rng_state()
    for i in range(2):
        r = _rollout(i)
        win.append(r,i)
        r['packed'].zero_()
        for part in r['sequences'].starts.values():
            part['h_inv'].zero_()
    restored = Window(4,642)
    with pytest.raises(ValueError):
        restored.load_state_dict(win.state_dict(),3,'cpu')
    restored.load_state_dict(win.state_dict(),2,'cpu')
    for i in (2,3):
        win.append(_rollout(i),i)
        restored.append(_rollout(i),i)
    assert _batches(win)==_batches(restored)
    assert torch.equal(torch.get_rng_state(),before)
