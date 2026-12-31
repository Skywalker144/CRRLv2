"""Read-only longitudinal probes. Both seats always follow the frozen bot."""
from collections import defaultdict
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch

from . import heuristic_bot
from .env.decks import sample_pair
from .env.engine import OpeningReaction, vector
from .env.schema import OPENING_TICKS
from .eval_suite import check_seeds
from .evaluation import _step
from .models import registry
from .models.apex_deploy import temperatures
from .models.distribution import expectation
from .models.recurrent_state import action_echo
from .models.symmetry import even_hands
from .policy import distribution, legal_masks
from .training.auxiliary import BeliefDelay, belief_labels, BELIEFS


def _mean(x):
    return float(np.mean(x)) if x.size else None


def _top(scores, n):
    # Same base-ID tie break as the web interface.
    return np.argsort(-scores, axis=-1, kind='stable')[..., :n]


def _hits(labels, choices):
    return np.take_along_axis(labels, choices, axis=-1).sum(-1)


def _bins(values, valid, cuts, labels):
    indices = np.searchsorted(cuts, values, side='right')
    return {name: valid & (indices == i) for i,name in enumerate(labels)}


def _centerline(raw, obs, temperature):
    """Compare P(x=9 | even building, symmetric history) before/after evaluation sharpening."""
    u = obs.flatten(0, 1)
    z = distribution(raw.flatten_time(), u, penalty=False).tile
    flags = getattr(raw, 'action_flags', None)
    playable, _ = legal_masks(u, None if flags is None else flags.flatten())
    legal = even_hands(u) & playable[:, :4] & raw.symmetric.reshape(-1, 1)
    if temperature == 0:
        ties = z == z.amax(-1, keepdim=True)
        p = ties / ties.sum(-1, keepdim=True)
    else:
        p = (z / temperature).softmax(-1)
    def middle(x):
        return x[..., 9::18].sum(-1).view(*obs.shape[:2], 4)
    return dict(even_slots=legal.view(*obs.shape[:2], 4),
                centerline=middle(z.softmax(-1)), centerline_eval=middle(p))


def analyze(a):
    """Inputs have axes [physical seat, decision, ...]. A seat has a single episode."""
    valid = a['valid'].astype(bool)
    belief = valid & a['belief_valid'].astype(bool)
    seconds = a['tick']/20.
    stages = _bins(seconds,belief,[60,120],['early','middle','late'])
    # Opponent truth follows the visible frame. Critic and Actor value both
    # refer to submission time, including when it crosses a stage boundary.
    value_stages = _bins(seconds+.25,valid,[60,120],['early','middle','late'])
    result = dict(valid_decisions=int(valid.sum()), belief_decisions=int(belief.sum()))
    if 'even_slots' in a:
        slots = a['even_slots'] & valid[..., None]
        before = a['centerline'][slots]
        after = a['centerline_eval'][slots]
        result['symmetric_even_buildings'] = dict(slots=int(slots.sum()), train=_mean(before),
                                                   evaluation=_mean(after), delta=_mean(after-before))
    if 'self_cycle_pred' in a:
        target = a['self_cycle']
        known = valid & (target >= 0)
        result.update(self_cycle_decisions=int(known.sum()),
                      self_cycle_accuracy=_mean(a['self_cycle_pred'][known] == target[known]))
    if 'deck' in a or 'cycle' in a:
        deck = a['opp_deck'].astype(bool)
    if 'deck' in a:
        hits = _hits(deck,_top(a['deck'],8))
        result.update(deck_recall_at_8=_mean(hits[belief]/8), deck_exact_match=_mean(hits[belief]==8))
        result['deck_recall_by_second'] = {str(s):_mean(hits[belief & (seconds==s)]/8)
                                           for s in (10,30,60,120)}
    if 'cycle' in a:
        y = a['opp_cycle']
        live = (y>=0) & belief[...,None]
        predicted = a['cycle'].argmax(-1)
        confusion = np.bincount((5*y[live]+predicted[live]).astype(int),minlength=25).reshape(5,5)
        denom = confusion.sum(0)+confusion.sum(1)
        f1 = 2*np.diag(confusion)[denom>0]/denom[denom>0]
        queue = live & (y>0)
        result.update(cycle_macro_f1=_mean(f1), cycle_confusion=confusion.tolist(),
                      queue_position_accuracy=_mean(predicted[queue]==y[queue]))
        # Even without a deck head we can test cycle memory in isolation.
        hand = y==0
        four = belief & (hand.sum(-1)==4)
        in_hand = a['cycle'][...,0]
        known = _top(np.where(deck,in_hand,-1.),4)
        result.update(full_hands=int(four.sum()),
                      known_deck_hand_recall_at_4=_mean(_hits(hand,known)[four]/4))
        if 'deck' in a:
            best = _top(a['deck']*in_hand,4)
            hits = _hits(hand,best)
            result.update(hand_recall_at_4=_mean(hits[four]/4),
                          hand_exact_match=_mean(hits[four]==4),
                          out_of_deck_rate=_mean(1-_hits(deck,best)[four]/4))
            next_card = _top(a['deck']*a['cycle'][...,1],1)
            has_next = belief & ((y==1).sum(-1)==1)
            result['next_card_accuracy'] = _mean(_hits(y==1,next_card)[has_next])
            # Score a real queue -> hand transition once, including across chunks.
            returned = hand[:,1:] & queue[:,:-1] & four[:,1:,None]
            result['return_events'] = int(returned.sum())
            result['return_to_hand_recall'] = (float(_hits(returned,best[:,1:]).sum()/returned.sum())
                                                if returned.any() else None)
    if 'elixir' in a:
        actual = a['opp_elixir']
        delta = a['elixir']-actual
        error = np.abs(delta)
        result.update(elixir_mae=_mean(error[belief]),elixir_bias=_mean(delta[belief]),
                      elixir_rmse=(_mean(delta[belief]**2)**.5 if belief.any() else None),
                      within_half_elixir=_mean(error[belief]<=.5),within_one_elixir=_mean(error[belief]<=1),
                      off_by_two_elixir=_mean(error[belief]>=2))
        for key, masks in [('stage',stages),
                           ('rate',_bins(a['rate'],belief,[1.5,2.5],['1x','2x','3x'])),
                           ('amount',_bins(actual,belief,[3,7],['low','medium','high']))]:
            result['elixir_mae_by_'+key] = {name:_mean(error[mask]) for name,mask in masks.items()}

    score = (1+a['winner'][:,None])/2
    diff = a['outcome']-score
    result['outcome_brier'] = _mean(diff[valid]**2)
    result['outcome_brier_by_stage'] = {name:_mean(diff[mask]**2) for name,mask in value_stages.items()}
    result['calibration'] = []
    for i in range(10):
        selected = valid & (np.minimum((10*a['outcome']).astype(int),9)==i)
        if selected.any():
            result['calibration'].append(dict(samples=int(selected.sum()), predicted=_mean(a['outcome'][selected]),
                                              observed=_mean(np.broadcast_to(score,valid.shape)[selected])))
    if 'value' in a:
        error = np.abs(a['value']-a['critic_value'])
        result['actor_critic_mae'] = _mean(error[valid])
        result['actor_critic_mae_by_stage'] = {name:_mean(error[mask]) for name,mask in value_stages.items()}
    return result


@torch.inference_mode()
def fixed_probe(cfg, actor, critic):
    """Replay the same bot intents through each checkpoint with no gradient or game control."""
    start = perf_counter()
    n, seed = cfg.probe_games, cfg.probe_seed
    check_seeds(seed,n)
    rng = np.random.default_rng(seed)
    device = next(actor.parameters()).device
    delay = OpeningReaction()
    is_board = registry.is_board(actor)
    visible_age = registry.uses_visible_age(actor)
    board_delay = OpeningReaction() if is_board or visible_age else None
    board = None
    labels = BeliefDelay(n//2)
    lane = heuristic_bot.DelayedLane(2*n)
    state = actor.initial_state(2*n,device)
    previous = torch.zeros((2*n,1,7),device=device,dtype=torch.int32)
    active, winners = np.ones(n,bool), np.zeros(n,np.int32)
    rows = np.arange(2*n)
    chunks, outputs = [],defaultdict(list)
    signature = sha256()
    with vector(n, seed=seed,include_privileged=True) as env:
        for i in range(n):
            pair = sample_pair(cfg.pool,rng,deck=cfg.deck,exclude7=cfg.exclude7,exclude8=cfg.exclude8)
            env.set_env_decks(i,*pair)
            env.set_env_next_seed(i,seed+i,swap_player_words=False)
        env.reset()
        public = env.pack_v4()
        for step in range(1600):
            frame = delay.push(public.packed)
            # Both seats remain controlled by the V4 bot. The board policy
            # observes the very same public time through a separate delay.
            actor_words = frame.packed
            if board_delay is not None:
                board = env.pack_v4(board=is_board, visible_age=visible_age, out=board)
                if board.fault[active].any():
                    raise RuntimeError('Fixed probe board observation fault')
                actor_words = board_delay.push(board.packed).packed
            private = env.pack_v4(include_privileged=True)
            if public.fault[active].any() or private.fault[active].any():
                raise RuntimeError('Fixed probe observation fault')
            pair = private.packed.reshape(2,n,-1)
            compact = np.empty((4,n//2,labels.WIDTH),np.float32)
            labels.push(pair.reshape(2,4,n//4,-1).swapaxes(0,1),compact)
            truth = compact.reshape(4,2,n//4,-1).swapaxes(0,1).reshape(2*n,-1)
            # Policy inputs consist only of public packets and our own intent history.
            wire = lane.step(frame.packed,rows).reshape(2,n,2)
            wire[:,~active] = 0
            signature.update(actor_words.tobytes())
            signature.update(wire.tobytes())
            chunks.append((actor_words,wire.reshape(-1,2),pair.copy(),truth,active.copy()))
            _step(env,public,frame,wire,active)
            stop = active & public.meta['done'].astype(bool)
            winners[stop] = public.meta['winner'][stop]
            active[stop] = False
            if len(chunks) < max(1,256//(2*n)) and active.any():
                continue
            def batch(i):
                return torch.as_tensor(np.stack([c[i] for c in chunks],axis=-2),device=device)
            obs = batch(0).view(torch.int32)
            intent = batch(1)
            privileged = batch(2).view(torch.int32)
            valid = torch.as_tensor(np.stack([c[4] for c in chunks],axis=1),device=device).repeat(2,1)
            valid &= obs[...,177]>=OPENING_TICKS
            targets = belief_labels(batch(3),valid,BELIEFS)
            echo = action_echo(obs.flatten(0,1),intent.flatten(0,1)).reshape(2*n,len(chunks),7)
            history = torch.cat([previous,echo[:,:-1]],dim=1)
            previous = echo[:,-1:]
            raw,state = actor(obs,state,history,torch.zeros_like(valid),actor.enabled_aux)
            values = critic(privileged.permute(1,2,0,3).reshape(-1,2,3712))
            v = values.value.reshape(n,-1)
            z = values.win_loss.reshape(n,-1)
            data = dict(valid=valid,tick=obs[...,177],rate=(obs[...,384] & -65536).view(torch.float32)*3,
                        critic_value=torch.cat([v,-v]),outcome=torch.cat([z,-z]).sigmoid(),**targets)
            if is_board:
                data.update(_centerline(raw, obs, temperatures(cfg.eval_temperature)[2]))
            if raw.value_logits is not None:
                data['value'] = expectation(raw.value_logits.float()).clamp(-1,1)
            if raw.opp_deck_logits is not None:
                data['deck'] = raw.opp_deck_logits.float().sigmoid()
            if raw.opp_cycle_logits is not None:
                data['cycle'] = raw.opp_cycle_logits.float().softmax(-1)
            if raw.self_cycle_logits is not None:
                data['self_cycle_pred'] = raw.self_cycle_logits.argmax(-1)
            if raw.opp_elixir_logits is not None:
                p = raw.opp_elixir_logits.float().softmax(-1)
                data['elixir'] = (p*torch.linspace(0,10,21,device=device)).sum(-1)
            for name,x in data.items():
                outputs[name].append(x.cpu().numpy())
            chunks.clear()
            if not active.any():
                break
        if active.any():
            raise RuntimeError('Incomplete fixed probe')
    arrays = {k:np.concatenate(v,axis=1) for k,v in outputs.items()}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise FloatingPointError('Nonfinite probe output')
    report = analyze(dict(arrays,winner=np.r_[winners,-winners]))
    return dict(report, games=n,seed=seed,bot=heuristic_bot.VERSION,trajectory_sha256=signature.hexdigest(),
                seconds=perf_counter()-start)
