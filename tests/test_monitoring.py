"""Metrics use only labeled decisions; zero samples stay missing."""
from types import SimpleNamespace
import json
import numpy as np
import pytest

from crrlv2 import monitoring
from crrlv2.training.health import opening
from crrlv2.training.trainer import _probe


def positions():
    cycle = np.full((1,3,124),-1)
    cycle[0,0,:8] = [0,0,0,0,1,2,3,4]
    cycle[0,1:,:8] = [4,0,0,0,0,1,2,3]
    valid = np.array([[True,True,False]])
    deck = (cycle>=0)
    return dict(valid=valid,belief_valid=valid.copy(),tick=np.array([[200,1200,2400]]),
                rate=np.array([[1,2,3]]),winner=np.array([1]),outcome=np.array([[.5,1,0]]),
                value=np.zeros((1,3)),critic_value=np.array([[.1,-.2,.8]]),
                opp_deck=deck,opp_cycle=cycle,deck=deck.astype(float),
                cycle=np.eye(5)[cycle],opp_elixir=np.array([[2,7,5]]),elixir=np.array([[2.5,5,10]]))


def test_perfect_hand_and_queue_have_correct_denominators():
    result = monitoring.analyze(positions())
    for k in ('deck_recall_at_8','hand_recall_at_4','known_deck_hand_recall_at_4','hand_exact_match',
              'next_card_accuracy','return_to_hand_recall','cycle_macro_f1','queue_position_accuracy'):
        assert result[k]==1
    assert result['return_events']==1 and result['full_hands']==2
    assert result['elixir_mae']==1.25 and result['elixir_bias']==-.75
    assert result['elixir_mae_by_rate']=={'1x':.5,'2x':2.,'3x':None}
    assert result['off_by_two_elixir']==result['within_half_elixir']==.5
    assert result['outcome_brier']==.125 and len(result['calibration'])==2
    assert result['actor_critic_mae']==pytest.approx(.15)


def test_wrong_deck_and_gapped_hand():
    a = positions()
    a['opp_cycle'][0,0,3]=-1
    a['deck'][0,1,4]=0
    a['deck'][0,1,15]=1
    a['cycle'][0,1,15]=[1,0,0,0,0]
    result = monitoring.analyze(a)
    assert result['full_hands']==1 and result['out_of_deck_rate']==.25
    assert result['known_deck_hand_recall_at_4']==1 and result['hand_recall_at_4']==.75
    assert result['return_to_hand_recall']==0
    a['belief_valid'][:]=False
    result = monitoring.analyze(a)
    for k in ('return_to_hand_recall','cycle_macro_f1','elixir_mae','deck_exact_match'):
        assert result[k] is None
    assert result['outcome_brier']==.125


def test_probe_is_idempotent_and_rejects_drift(tmp_path,monkeypatch):
    stamps = iter(('a','b'))
    monkeypatch.setattr(monitoring,'fixed_probe',lambda *_:dict(trajectory_sha256=next(stamps),seconds=0))
    args=(tmp_path,SimpleNamespace(),None,None)
    _probe(*args,1)
    _probe(*args,1)
    with pytest.raises(ValueError,match='trajectory changed'):
        _probe(*args,2)
    assert json.loads((tmp_path/'probe_metrics.jsonl').read_text())['update']==1


def test_count_only_learner_intents_and_distinguish_acceptance():
    r = dict(actions=np.array([[[[1,3],[1,4],[0,0]]]]),
             action_info=np.array([[[[1,50000],[1,60000],[0,70000]]]]),
             hand_ids=np.array([[[[5,0,0,0]]*3]]),
             fault=np.zeros((1,1,2),int),accepted=np.ones((1,1,2,2),bool),
             stale=np.array([[[[True,False],[False,True]]]]),
             previous_slots=np.array([[[1,0,0]]]))
    out = opening(r)
    assert out['played']==2 and out['accepted_cards']==1 and out['forced_wait']==1
    assert out['stale_repeated_slot']==1 and out['rejected_intent_rate']==.5
    assert list(out['card_counts'].values())==[dict(in_hand=3,legal=2,attempts=2,accepted=1)]


def test_ablation_still_measures_isolated_cycle_and_value_clock():
    data = positions()
    data['tick'][0,0] = 1195  # Frame at 59.75 s, both values describe t=60.
    del data['deck']
    result = monitoring.analyze(data)
    assert 'hand_recall_at_4' not in result and result['known_deck_hand_recall_at_4']==1.
    assert result['outcome_brier_by_stage']['early'] is None
    assert result['outcome_brier_by_stage']['middle']==.125
    assert result['elixir_mae_by_stage']['early']==.5


@pytest.mark.cuda
def test_fixed_probe_cuda_is_read_only_and_reproducible():
    from dataclasses import replace
    import torch
    from crrlv2.env.schema import ROOT
    from crrlv2.models import registry, DualLaneCritic
    from crrlv2.profiles import load_profile

    cfg = replace(load_profile(ROOT/'configs/baseline_classic6'),probe_games=4)
    actor = registry.build(cfg.profile,seed=1,enabled_aux=cfg.enabled_aux).cuda()
    critic = DualLaneCritic(seed=2).cuda()
    params = [*actor.parameters(),*critic.parameters()]
    saved = [p.detach().clone() for p in params]
    state = torch.cuda.get_rng_state()
    first = monitoring.fixed_probe(cfg,actor,critic)
    second = monitoring.fixed_probe(cfg,actor,critic)
    for result in (first,second):
        assert result.pop('seconds')>0
        assert 0 < result['self_cycle_decisions'] < result['valid_decisions']
        assert 0 <= result['self_cycle_accuracy'] <= 1
        assert result['valid_decisions']==result['belief_decisions']>1000
        assert result['return_events']>0 and result['full_hands']>0
        assert sum(b['samples'] for b in result['calibration'])==result['valid_decisions']
    assert first==second and all(torch.equal(a,b) for a,b in zip(params,saved))
    assert torch.equal(torch.cuda.get_rng_state(),state)
