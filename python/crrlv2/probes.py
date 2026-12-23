"""Offline diagnostics for published A1 policies. No probe data enters a learner."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import softmax
from scipy.stats import rankdata

from .env._tables import load_schema_v2
from .env import _tables
from .env.decks import CLASSIC6, sample_pair
from .env.engine import CrSimVecEnvV2, Engine
from .env.reaction import Reaction
from .env.schema import ROOT
from .eval_suite import HOLDOUT_SEEDS
from .evaluation import _step
from .models import anci, registry, rs_loop
from .models.apex_deploy import STANDARD, apply_eval_temp_7way, extract_legal_masks, init_seat_rng, sample_logits
from .models.primitives import COMPENSATED
from .publication import policy, split_depth
from .training.ppo import legal_masks
from .training.auxiliary import _f, belief_labels
from .training.checkpoint import atomic, digest

PROBES = ('memory_zeroing','effect_oracle','r_stale','belief_probe','anci_residual')
PARTS = {'macro': ('h_inv','h_l','h_r'),
         'micro': ('g_prev','g_ema_fast','g_ema_slow','g_init'), 'echo': ('echo',), 'mem': ('mem',)}
STRICT = dict(strict_human_obs=True,include_privileged=False,oracle_mode=0)


def _ratio(a,b):
    return float(a)/b if b else 0.


def intervene(state, part, rows=None):
    if state is None:
        return None
    def zero(x):
        if rows is None:
            return torch.zeros_like(x)
        return torch.where(rows.view(-1,*([1]*(x.ndim-1))),torch.zeros_like(x),x)
    fields = sum(PARTS.values(),()) if part=='all' else PARTS[part]
    return replace(state,**{k:zero(getattr(state,k)) for k in fields if getattr(state,k) is not None})


def _js(a,b):
    p,q = softmax(a.astype(float)),softmax(b.astype(float))
    m = .5*(p+q)
    return .5*sum(float((r*np.log(r.clip(1.e-30)/m.clip(1.e-30))).sum()) for r in (p,q))


def _sensitivity(items, packet, a, tiles, other, other_tiles):
    legal,cells = extract_legal_masks(packet)
    if not legal.any():
        return
    act = np.r_[True,legal]
    av,bv = a[act],other[act]
    items['count'] += 1
    items['wait_abs'] += abs(float(softmax(av)[0])-float(softmax(bv)[0]))
    items['card_js'] += _js(av[1:],bv[1:])
    items['top1_agree'] += int(av.argmax()==bv.argmax())
    for k in np.flatnonzero(legal[:4]):
        items['tile_count'] += 1
        left,right = tiles[k,cells[k]],other_tiles[k,cells[k]]
        items['tile_js'] += _js(left,right)
        items['tile_flips'] += int(left.argmax()!=right.argmax())


def _memory_report(x,applicable):
    return dict(applicable=applicable, decisions=x['count'],hands=x['tile_count'],
                **{k:_ratio(x[k],x['tile_count' if k=='tile_js' else 'count'])
                   for k in ('wait_abs','card_js','tile_js','top1_agree')})


def _oracle(stats,u,tiles,reference,schema,*,ranks=None,act=None):
    # Channels are defined in oracle_v4.hpp. Spell tower damage uses a
    # different scale. Unit and building maps measure target cost, not damage.
    opts,cells = extract_legal_masks(u)
    # Standard Arena sharpens the conditional choice, preserving total play mass.
    probabilities = (softmax(apply_eval_temp_7way(act,opts,STANDARD[1]).double().numpy())
                     if act is not None else None)
    effects = reference.view(np.int8).reshape(4,576,16).astype(float)/32
    for k in np.flatnonzero(opts[:4]):
        a = effects[k,cells[k]]
        card = u[1+k]&65535
        if int(u[176]) & (1<<(12+k)):
            kind = 'spell'
            score = a[:,0]+.5*a[:,2]+a[:,10]
        elif schema.v2_card_is_building[card]:
            kind = 'building'
            score = a[:,1]
        else:
            kind = 'unit'
            score = a[:,7]
        s = stats[kind]
        s['hands'] += 1
        if len(score)<2 or np.ptp(score)==0:
            s['flat_oracle'] += 1
            continue
        pred = tiles[k,cells[k]]
        best = score==score.max()
        rank = np.argsort(-pred,kind='stable')
        s['count'] += 1
        s['top1'] += int(best[rank[0]])
        s['top5'] += int(best[rank[:5]].any())
        s['chance'] += float(best.mean())
        if probabilities is not None:
            mass = float(probabilities[k+1])
            expected = float(softmax(pred.astype(float)/STANDARD[2]) @ score)
            s['expected'] += expected
            s['mass'] += mass
            s['weighted_expected'] += mass*expected
            s['weighted_top1'] += mass*int(best[rank[0]])
        if np.ptp(pred)>0:
            s['rho_n'] += 1
            rho = float(np.corrcoef(rankdata(pred),rankdata(score))[0,1])
            s['rho'] += rho
            if probabilities is not None:
                s['rho_mass'] += mass
                s['weighted_rho'] += mass*rho
            if ranks is not None:
                ranks[kind,int(k)] = rho


def _oracle_report(stats):
    result = {}
    for key in ('spell','building','unit'):
        v = stats[key]
        result[key] = dict(hands=v['hands'],informative=v['count'],flat=v['flat_oracle'],
                           top1=_ratio(v['top1'],v['count']),top5=_ratio(v['top5'],v['count']),
                           chance_top1=_ratio(v['chance'],v['count']),rho_n=v['rho_n'],
                           spearman=_ratio(v['rho'],v['rho_n']),
                           expected_score=_ratio(v['expected'],v['count']),
                           option_mass=v['mass'], rho_option_mass=v['rho_mass'],
                           option_weighted_expected_score=_ratio(v['weighted_expected'],v['mass']),
                           option_weighted_top1=_ratio(v['weighted_top1'],v['mass']),
                           option_weighted_spearman=_ratio(v['weighted_rho'],v['rho_mass']))
    return result


class _PairedOracle:
    """Replay the driver's submitted intentions on every peer, including forced WAIT."""
    def __init__(self,peers,openings):
        self.peers = peers
        self.seeds = [seed for seed,_ in openings]
        self.n = len(openings)
        self.states = {name:registry.initial_state(p.model,2*self.n) for name,p in peers.items()}
        self.stats = {name:defaultdict(Counter) for name in peers}
        # Count and sum ranks per opening. Keep both physical seats together.
        self.totals = {k:np.zeros((self.n,2+len(peers))) for k in ('spell','building','unit')}

    def advance(self,u,intent,measure):
        actions = torch.from_numpy(intent).to(u.device)
        self.tiles,self.acts = {},{}
        for name,p in self.peers.items():
            out,state = registry.step(p.model,u,u[:,:0],self.states[name],auxiliary=False)
            self.states[name] = registry.record_action(state,u,actions)
            if measure:
                self.tiles[name] = out.tile.cpu().numpy()
                self.acts[name] = out.act.cpu().numpy()

    def score(self,row,packet,reference,schema,driver):
        ranks = [driver]
        for name,tile in self.tiles.items():
            if not np.isfinite(tile[row]).all():
                raise FloatingPointError(f'Nonfinite tile scores from {name}')
            peer = {}
            _oracle(self.stats[name],packet,tile[row],reference,schema,ranks=peer,act=self.acts[name][row])
            ranks.append(peer)
        for key in driver:
            if all(key in scores for scores in ranks):
                self.totals[key[0]][row%self.n] += [1.,*(scores[key] for scores in ranks)]

    def report(self):
        # Compute mean per-hand Spearman only on the intersection of non-flat
        # predictions. Each bootstrap draw resamples complete paired openings.
        common = {}
        draws = np.random.default_rng(0).integers(self.n,size=(4096,self.n))
        for kind,rows in self.totals.items():
            total = rows.sum(0)
            count = int(total[0])
            means = total[1:]/max(count,1)
            sampled = rows[draws].sum(1)
            sampled = sampled[sampled[:,0]>0]
            deltas = {}
            for i,name in enumerate(self.peers,1):
                ci = None
                if np.count_nonzero(rows[:,0])>1:
                    diff = (sampled[:,1]-sampled[:,1+i])/sampled[:,0]
                    ci = np.quantile(diff,[.025,.975]).tolist()
                deltas[name] = dict(spearman=float(means[i]) if count else None,
                                    driver_minus_peer=float(means[0]-means[i]) if count else None,
                                    opening_bootstrap_ci95=ci)
            common[kind] = dict(hands=count,driver_spearman=float(means[0]) if count else None,
                                peers=deltas,counts_by_opening=rows[:,0].astype(int).tolist())
        return dict(history='driver public frames and submitted intentions',seeds=self.seeds,
                    bootstrap_draws=len(draws),common=common,
                    peers={k:_oracle_report(v) for k,v in self.stats.items()})


class Stale:
    def __init__(self,n):
        self.last = np.zeros((n,2),np.int32)
        self.previous_play = np.zeros(n,bool)
        self.total = Counter()
        self.bands = [Counter() for _ in range(5)]

    def add(self,u,actions,stale,active):
        # _step already checked every intent against the exact delayed mask.
        slot = actions[:,0]
        hand = np.clip(slot,1,4)
        word = u[np.arange(len(u)),384+32*hand+11]
        card = ((word&65535)<<16).astype(np.uint32).view(np.float32)*256
        ids = np.where((slot>0)&(slot<=4),card,0).astype(np.int32)
        eligible = active & (slot!=0)
        prev,old = self.last.T
        pair = active & (ids>0) & (old>0)
        diff = pair & (ids!=old)
        for key,mask in dict(intents=eligible,stale=eligible&stale,
                             repeat_slot=eligible&(slot==prev),repeat_card=pair&(ids==old),
                             adjacent_cards=pair,different=diff,success=diff&~stale,
                             both_success=diff&self.previous_play&~stale,
                             plays=active&(ids>0)&~stale).items():
            self.total[key] += int(mask.sum())
        for i,s in enumerate(self.bands):
            hit = eligible & (np.minimum(4,u[:,186]//20000)==i)
            s['n'] += int(hit.sum())
            s['stale'] += int((hit&stale).sum())
        self.previous_play = active & (ids>0) & ~stale
        self.last[:] = np.stack((slot,ids),-1)

    def report(self):
        c = self.total
        return dict(eligible_non_wait_intents=c['intents'],stale_rejected=c['stale'],
                    r_stale=_ratio(c['stale'],c['intents']),effective_plays=c['plays'],
                    same_slot_repeat_rate=_ratio(c['repeat_slot'],c['intents']),
                    same_card_repeat_rate=_ratio(c['repeat_card'],c['intents']),
                    adjacent_cards=c['adjacent_cards'],different_card_intents=c['different'],
                    different_card_success_rate=_ratio(c['success'],c['different']),
                    both_cards_accepted_rate=_ratio(c['both_success'],c['different']),
                    available_elixir=[dict(low=2*i,**s,r_stale=_ratio(s['stale'],s['n']))
                                      for i,s in enumerate(self.bands)])


def _ridge(x,y,train,val,penalty=10.):
    """Standardize and fit only on training openings, including the intercept."""
    a,b = x[train].astype(float),x[val].astype(float)
    center,scale = a.mean(0),a.std(0).clip(.01)
    a,b = (a-center)/scale,(b-center)/scale
    mean = y[train].mean(0)
    w = np.linalg.solve(a.T@a+penalty*np.eye(a.shape[1]),a.T@(y[train]-mean))
    return b@w+mean


def _matrix_ridge(x,y,train,val,penalty=10.):
    """Linear decoder on all 8,192 FP32 entries, with the same split and ridge prior.

    Solve the smaller system. For long games accumulate sufficient statistics
    in FP64 blocks instead of keeping several full standardized feature copies.
    """
    from scipy.linalg import solve
    n,d = int(train.sum()),x.shape[1]
    mean = y[train].mean(0)
    if n < d:
        a = x[train].astype(float)
        center,scale = a.mean(0),a.std(0).clip(.01)
        a -= center
        a /= scale
        gram = a@a.T
        gram.flat[::n+1] += penalty
        w = a.T@solve(gram,y[train]-mean,assume_a='pos',overwrite_a=True)
        w /= scale[:,None]
    else:
        gram = np.zeros((d,d))
        cross = np.zeros((d,y.shape[1]))
        total = np.zeros(d)
        for start in range(0,len(x),1024):
            idx = slice(start,start+1024)
            a = x[idx][train[idx]].astype(float)
            if not len(a):
                continue
            total += a.sum(0)
            gram += a.T@a
            cross += a.T@(y[idx][train[idx]]-mean)
        center = total/n
        gram -= np.outer(total,center)
        # In original coordinates, standardized ridge has penalty*scale²
        # on the diagonal. The centered labels already sum to zero.
        gram.flat[::d+1] += penalty*(gram.diagonal()/n).clip(.0001)
        w = solve(gram,cross,assume_a='pos',overwrite_a=True)
    return (x[val]@w-center@w)+mean


def _top(scores,k):
    pred = np.zeros_like(scores,dtype=bool)
    np.put_along_axis(pred,np.argsort(-scores,axis=1,kind='stable')[:,:k],True,axis=1)
    return pred


def _ap_rows(scores,truth):
    order = np.argsort(-scores,axis=1,kind='stable')
    hits = np.take_along_axis(truth,order,axis=1)
    precision = hits.cumsum(1)/np.arange(1,hits.shape[1]+1)
    return (hits*precision).sum(1)/hits.sum(1).clip(1)


def _average_precision(scores,truth):
    return float(_ap_rows(scores,truth).mean())


def _opening_ci(game, **metrics):
    """Resample entire validation openings, keeping both players and all frames.

    The ridge fit is fixed. Ratio of resampled sums reproduces frame weighting.
    """
    _, group = np.unique(game,return_inverse=True)
    sizes = np.bincount(group)
    draw = np.random.default_rng(642).integers(len(sizes),size=(2000,len(sizes)))
    n = sizes[draw].sum(1)
    return {key:np.quantile(np.bincount(group,weights=rows)[draw].sum(1)/n,[.025,.975]).tolist()
            for key,rows in metrics.items()}


def _calibration(pred,truth,elixir):
    # A single fixed nonnegative projection for the ridge outputs of all arms.
    prob = pred[:,:16].clip(1.e-4)
    prob /= prob.sum(1,keepdims=True)
    return dict(mae=float(abs(pred[:,16].clip(0,10)-elixir).mean()),
                nll=float(-np.log(prob[np.arange(len(prob)),truth]).mean()))


def _belief_report(records,seeds,*,fixed_ids=None):
    values = {k:np.concatenate(v,axis=0) for k,v in records.items()}
    split = max(1,min(len(seeds)-1,2*len(seeds)//3))
    train = values['game']<split
    val = ~train
    if not train.any() or not val.any():
        raise ValueError('Both opening partitions require observed frames')
    deck,hand = values['deck'],values['hand']
    y = np.column_stack((deck,hand,np.eye(16)[values['bucket']],values['elixir']))
    truth = values['bucket'][val]
    mana = values['elixir'][val]
    base = np.broadcast_to(y[train,248:].mean(0),(int(val.sum()),17))
    prior = base[0,:16].clip(1.e-30)
    marginal = _calibration(base,truth,mana)
    marginal['entropy'] = float(-(prior*np.log(prior)).sum())
    time = values['time'][:,None]/6000.
    public = _ridge(np.column_stack((time,time**2,time**3)),y[:,248:],train,val)
    result = dict(train_seeds=seeds[:split],validation_seeds=seeds[split:],
                  train_rows=int(train.sum()),validation_rows=int(val.sum()),
                  marginal=marginal,public_time=_calibration(public,truth,mana))
    witnessed = values['seen'][val]
    # Disappeared evidence isolates recall after the identifying entity left
    # the public packet, as distinct from recognizing what is on screen now.
    remembered = witnessed & ~values['on_board'][val] if 'on_board' in values else witnessed
    # Both members of an indistinguishable WAIT / empty spell pair must get
    # the same mask. Never use a private spend or a true hand exit to select rows.
    certain = _public_balance_mask(values['time'][val])
    opening_mana = values['opening_mana'][val] if 'opening_mana' in values else None
    if opening_mana is None:
        certain[:] = False
    visible = dict(rows=int(val.sum()),balance_rows=int(certain.sum()),
                   balance_coverage=float(certain.mean()),
                   seen_rows=int(witnessed.any(1).sum()),
                   seen_row_coverage=float(witnessed.any(1).mean()),
                   seen_count=int(witnessed.sum()),remembered_count=int(remembered.sum()),
                   hand_coverage=0., hand_ap=None,
                   balance_rule='opening before earliest possible D20 execution only')
    def balance(x):
        return float(abs(x[certain].clip(0,10)-opening_mana[certain]).mean()) if certain.any() else None
    visible['public_time'] = dict(elixir_mae=balance(public[:,16]))
    if len(seeds)>=24:
        games = values['game'][val]
        result['public_time']['ci95'] = _opening_ci(games,mae=abs(public[:,16].clip(0,10)-mana))
    for field in ('planner','hidden','mem'):
        if field not in values:
            continue
        decode = _matrix_ridge if field=='mem' else _ridge
        p = decode(values[field],y,train,val)
        pred = _top(p[:,:124],8)
        actual = deck[val]
        seen = values['seen'][val] & actual
        unseen = actual & ~seen
        visible[field] = dict(recall_seen=_ratio((pred&witnessed).sum(),witnessed.sum()),
                              recall_remembered=_ratio((pred&remembered).sum(),remembered.sum()),
                              elixir_mae=balance(p[:,-1]))
        hands = hand[val]
        hand_scores = p[:,124:248]
        if fixed_ids is not None:
            # Known matchup, not a per-frame private deck filter. Exclude
            # constant zero columns even if a ridge prediction is negative.
            known = np.isin(np.arange(1,125),fixed_ids)
            hand_scores = np.where(known,hand_scores,-np.inf)
        chosen = _top(hand_scores,4)
        ap = _ap_rows(hand_scores,hands)
        scores = dict(recall_at_8=float((pred&actual).sum()/actual.sum()),
                      seen_count=int(seen.sum()),unseen_count=int(unseen.sum()),
                      recall_seen=_ratio(int((pred&seen).sum()),int(seen.sum())),
                      recall_unseen=_ratio(int((pred&unseen).sum()),int(unseen.sum())),
                      hand_ap=float(ap.mean()),
                      hand_f1=_ratio(2*int((chosen&hands).sum()),int(hands.sum()+chosen.sum())),
                      elixir=_calibration(p[:,248:],truth,mana))
        if len(seeds)>=24:
            scores['ci95'] = _opening_ci(games,recall_at_8=(pred&actual).sum(1)/8,
                    hand_ap=ap,elixir_mae=abs(p[:,-1].clip(0,10)-mana))
        ret = {}
        for j,seconds in enumerate((10,20,30)):
            due = values['due'][val,j]
            n = int(due.sum())
            ret[str(seconds)] = dict(samples=n,
                accuracy=_ratio(int(((chosen==hands)&due).sum()),n),
                hand_rate=_ratio(int((hands&due).sum()),n))
            per_card = {}
            for col in np.flatnonzero(due.any(0)):
                present = due[:,col]
                per_card[str(col+1)] = dict(samples=int(present.sum()),
                    accuracy=float((chosen[present,col]==hands[present,col]).mean()),
                    hand_rate=float(hands[present,col].mean()))
            ret[str(seconds)]['by_base_id'] = per_card
        scores['hand_return_seconds'] = ret
        result[field] = scores
    if 'mem' in result:
        result['gru'] = result['hidden']
    # Keep the flat reader contract for older Arena tools.
    result['obs_truth'] = result.copy()
    result['visible_only'] = visible
    return result


def _public_balance_mask(tick):
    # The first 90 ticks are locked. Even ignoring reaction lag, nothing
    # can execute before tick 110. Later a silent spell can change the
    # balance without changing *any* S0 word. Certify only the safe prefix.
    return tick < 90 + 20


def _public_witnesses(schema):
    """Conservative inverse of Standard card -> visible body / spell projectile.

    No hidden event ledger. Ignore ambiguous bodies, indirect spawns, areas,
    transformations and ability effects. A copied body witnesses the original
    base card, never Mirror. This deliberately undercounts observations.
    """
    table = _tables._CRTBData(_tables.DEFAULT_TABLES_BIN_PATH)
    owners = defaultdict(set)
    for base in range(1, _tables.N_STANDARD_CARDS+1):
        card = table.cards[schema.v2_card_to_table_card[base]]
        for key in ('unit_id','secondary_unit_id'):
            if card[key] >= 0:
                owners[_tables.ENT_UNIT_OFFSET+card[key]].add(base)
        if card['proj_id'] >= 0:
            owners[_tables.ENT_PROJ_OFFSET+card['proj_id']].add(base)
    for row in (*table.units,*table.projectiles,*table.area_effects):
        for key in ('spawn_unit_id','death_spawn_unit_id','morph_unit_id'):
            if row.get(key,-1) >= 0:
                owners.pop(_tables.ENT_UNIT_OFFSET+row[key],None)
        for key in ('projectile_id','spawn_proj_id','proj_id'):
            if row.get(key,-1) >= 0:
                owners.pop(_tables.ENT_PROJ_OFFSET+row[key],None)
    lookup = np.zeros(256+_tables.V_ENTITY,np.uint8)
    for entity,ids in owners.items():
        if len(ids)==1:
            lookup[256+entity] = next(iter(ids))
    return lookup


class _Beliefs:
    def __init__(self,n):
        from collections import deque
        self.seen = np.zeros((2*n,124),bool)
        self.previous = None
        self.pending = self.lookup = None
        self.exits = deque(maxlen=121)
        self.records = defaultdict(list)

    def observe(self,packed,u,active,out,state,schema):
        # _games has one fixed opening per row, no auto-reset. Carry only
        # the preceding compact truth, never a reference to a native ring.
        raw = torch.from_numpy(packed.view(np.int32))
        n = len(raw)//2
        labels = belief_labels(raw,raw.roll(n,0))
        old = self.pending
        self.pending = (packed[:,177].copy(),labels,10*_f(raw,100,0).numpy())
        if old is None:
            self.lookup = _public_witnesses(schema)
            return
        tick,labels,mana = old
        valid = active & ((u[:,0]&65536)!=0)
        if (valid & ~labels['bv_valid'].numpy()).any():
            raise RuntimeError('Missing opponent deck truth')
        if np.any(valid & (tick != u[:,177])):
            raise RuntimeError('Belief truth and consumed frame timestamps differ')
        head = u[:,46:88]
        own = u[:,384+46*32:384+88*32:32] & 65535
        row,col = np.nonzero(valid[:,None] & ((head&65536)!=0) & (own==0))
        ids = self.lookup[head[row,col]&65535]
        present = np.zeros_like(self.seen)
        present[row[ids>0],ids[ids>0]-1] = True
        self.seen |= present
        hand = labels['bv_cycle'].numpy()==0
        self.exits.append((self.previous & ~hand) if self.previous is not None else np.zeros_like(hand))
        self.previous = hand
        due = np.stack([self.exits[-k-1] if len(self.exits)>k else np.zeros_like(hand)
                        for k in (40,80,120)],1)
        # Both players start with the same mana and regenerate identically
        # before D20 can execute. Use the *public own* meter for that bound.
        opening_mana = 10*_f(torch.from_numpy(u.view(np.int32)),0,4).numpy()
        data = dict(game=np.arange(len(raw))%n, deck=labels['bv_deck'].numpy().astype(bool),
                    opening_mana=opening_mana,on_board=present,
                    hand=hand,bucket=labels['bv_elixir'].numpy().astype(int),
                    elixir=mana,seen=self.seen,
                    time=u[:,177],due=due,planner=out.features['decision'][:,0].cpu().numpy())
        if state is not None and state.h_inv.numel():
            data['hidden'] = torch.cat((state.h_inv,state.h_l,state.h_r),-1).cpu().numpy()
            if state.mem is not None:
                data['mem'] = state.mem.flatten(1).cpu().numpy()
        if (data['bucket'][valid]<0).any():
            raise RuntimeError('Missing private probe label')
        for key,value in data.items():
            self.records[key].append(value[valid])


def _play(actor,packets,state,rng,active,*,features=False,**options):
    u = torch.from_numpy(packets.view(np.int32)).to(actor.device)
    out,updated = registry.step(actor.model,u,u[:,:0],state,auxiliary=False,return_features=features,**options)
    act,tile = out.act.cpu().numpy(),out.tile.cpu().numpy()
    intent = np.zeros((len(u),2),np.int32)
    for i in np.flatnonzero(active):
        s,x,rng[i] = sample_logits(packets[i],act[i],tile[i],'standard',rng[i])
        intent[i] = (s,x)
    if updated is not None:
        updated = registry.record_action(updated,u,torch.from_numpy(intent).to(actor.device))
    return out,updated,u,act,tile,intent


def _depths(value):
    if value is None:
        return ()
    if isinstance(value,str):
        value = tuple(int(n) for n in value.split(','))
    if (len(value)<2 or any(type(d) is not int or d<1 for d in value)
            or len(set(value))!=len(value)):
        raise ValueError('Expected at least two distinct positive loop depths')
    return tuple(value)


def _policy_sums(a,b,free,multi):
    """Forward KL chain rule. Conditional tile averages count each legal multi-cell hand."""
    def logps(out,standard):
        act = out.act.double().log_softmax(-1)
        if standard:
            options = act[:,1:]
            choices = (options/STANDARD[1]).log_softmax(-1)
            act = torch.cat((act[:,:1],choices+options.logsumexp(-1,keepdim=True)),1)
        tile = out.tile.double()/(STANDARD[2] if standard else 1.)
        return act,tile.log_softmax(-1)
    def kl(x,y):
        return (x.exp()*(x-y)).sum(-1).clamp_min(0.)
    values = [free.sum(),multi.sum(),((a.act.argmax(-1)!=b.act.argmax(-1))&free).sum(),
              ((a.tile.argmax(-1)!=b.tile.argmax(-1))&multi).sum()]
    for standard in (False,True):
        p,t = logps(a,standard)
        q,u = logps(b,standard)
        slot,tiles = kl(p,q),kl(t,u)
        joint = slot+(p[:,1:5].exp()*tiles).sum(-1)
        values.extend(((joint*free).sum(),(slot*free).sum(),(tiles*multi).sum()))
    return torch.stack(values)


def _policy_report(total):
    n,m,s,t,*values = total.tolist()
    result = dict(decisions=int(n),multi_cell_cards=int(m),slot_flip_rate=_ratio(s,n),
                  tile_argmax_flip_rate=_ratio(t,m))
    for i,prefix in enumerate(('','standard_')):
        joint,slot,tiles = values[i*3:i*3+3]
        result[prefix+'policy_kl'] = _ratio(joint,n)
        result[prefix+'slot_kl'] = _ratio(slot,n)
        result[prefix+'conditional_tile_kl'] = _ratio(tiles,m)
        result[prefix+'weighted_tile_kl'] = _ratio(joint-slot,n)
    return result


def _pass_sums(trace,free):
    """RMS and saturation over active token channels. Relative change per free row."""
    hidden = trace['hidden']
    valid = trace['valid'] & free[:,None]
    count = valid.sum()*hidden.size(-1)
    if trace['previous'] is None:
        return torch.stack((count,free.sum(),*[count*0 for _ in range(5)])).double()
    gate = trace['gate'].abs()
    ratio = gate/rs_loop.GATE_BOUND
    mask = valid[...,None]
    prev = trace['previous']
    relative = (hidden-prev).flatten(1).norm(dim=1)/prev.flatten(1).norm(dim=1).clamp_min(1.e-12)
    return torch.stack((count,free.sum(),(trace['message'].square()*mask).sum(),
                        (gate*mask).sum(),(ratio*mask).sum(),((ratio>=.95)&mask).sum(),
                        (relative*free).sum())).double()


def _pass_report(total):
    channels,n,message,gate,ratio,saturated,delta = total.tolist()
    return dict(decisions=int(n),message_rms=_ratio(message,channels)**.5,
                gate_abs=_ratio(gate,channels),gate_saturation=_ratio(ratio,channels),
                gate_saturated_fraction=_ratio(saturated,channels),relative_delta=_ratio(delta,n))


def _loop_deltas(before, after, free):
    """Sums over matched decisions, card slots and live tokens. Compare raw policies."""
    a,b = before['output'],after['output']
    def kl(x,y):
        lp = x.double().log_softmax(-1)
        return (lp.exp()*(lp-y.double().log_softmax(-1))).sum(-1)
    joint = kl(a.act,b.act)+(a.act.double().softmax(-1)[:,1:5]*kl(a.tile,b.tile)).sum(-1)
    live = (before['candidates']>=0)&free[:,None,None]
    multi = live.sum(-1)>1
    rank = before['scores'].argsort(dim=-1,descending=True,stable=True)
    other = after['scores'].argsort(dim=-1,descending=True,stable=True)
    changed = (rank!=other).any(-1)
    entities = before['valid']&free[:,None]
    hidden = (before['entities']-after['entities']).norm(dim=-1)
    queries = (before['queries']-after['queries']).norm(dim=-1)
    return torch.stack((free.sum(),multi.sum(),entities.sum(),live.sum(),
                        (changed&multi).sum(),((a.tile.argmax(-1)!=b.tile.argmax(-1))&multi).sum(),
                        ((a.act.argmax(-1)!=b.act.argmax(-1))&free).sum(),
                        (joint.clamp_min(0)*free).sum(),(hidden*entities).sum(),
                        (queries*live.flatten(1)).sum()))


def _loop_report(totals):
    n,m,e,q,r,t,s,k,h,d = totals.tolist()
    return dict(decisions=int(n),multi_cell_cards=int(m),entity_tokens=int(e),candidates=int(q),
                candidate_rank_flip_rate=_ratio(r,m),tile_argmax_flip_rate=_ratio(t,m),
                slot_flip_rate=_ratio(s,n),policy_kl=_ratio(k,n),
                hidden_delta_l2=_ratio(h,e),candidate_delta_l2=_ratio(d,q))


@torch.inference_mode()
def _games(actor,openings,workers,steps,stride,belief,*,duel_every=0,part='all',selected=PROBES,multiplier=0.,
           oracle_peers=None,loop_sweep=(),fixed_ids=None):
    """Replay one physical table per opening, or two identical seats-swapped matchups."""
    games = [v for v in openings for _ in range(2 if duel_every else 1)]
    n = len(games)
    loops = {(a,b):torch.zeros(10,device=actor.device,dtype=torch.float64)
             for a,b in zip(loop_sweep,loop_sweep[1:])}
    primary = actor.model.cfg.name == rs_loop.PROFILE
    messages = primary and not duel_every and (loops or 'loop_messages' in selected)
    sweep = tuple(range(1,max(loop_sweep)+1)) if loops and primary else loop_sweep
    passes = {i:torch.zeros(7,device=actor.device,dtype=torch.float64) for i in sweep} if primary else {}
    if messages:
        message_kl = torch.zeros(10,device=actor.device,dtype=torch.float64)
    rng = [init_seat_rng(seed,side) for side in range(2) for seed,_ in games]
    memory,oracle = defaultdict(Counter),defaultdict(Counter)
    residual = 'anci_residual' in selected and actor.model.cfg.name in anci.PROFILES and not duel_every
    need_oracle = not duel_every and ('effect_oracle' in selected or residual)
    paired = _PairedOracle(oracle_peers,openings) if oracle_peers and need_oracle else None
    need_memory = not duel_every and 'memory_zeroing' in selected
    need_stale = not duel_every and 'r_stale' in selected
    proposal_oracle,changes = defaultdict(Counter),Counter()
    stale = Stale(2*n)
    state = registry.initial_state(actor.model,2*n)
    enabled = {key:state is not None and getattr(state,fields[0]).numel()>0
               for key,fields in PARTS.items() if key!='mem' or getattr(state,'mem',None) is not None}
    labels = _Beliefs(n) if belief and 'belief_probe' in selected and not duel_every else None
    schema = load_schema_v2()
    delay = Reaction()
    done = np.zeros(n,bool)
    verdict = np.zeros(n,np.int32)
    zero_seat = np.arange(n)%2
    rows = torch.as_tensor(np.concatenate((zero_seat==0,zero_seat==1)),device=actor.device)
    # The paired proposal ablation disables only the residuals. Both seats
    # maintain their own intact recurrent states and action histories.
    ablate = part=='anci_residual'
    message_duel = part=='loop_messages'
    options = {}
    if ablate:
        options['anci_residual'] = ~rows if multiplier == 0 else torch.where(rows,multiplier,1.)
    if message_duel:
        options = dict(disable_loop_messages=rows)
    reference = stamp = None
    start = perf_counter()
    with Engine() as tables, CrSimVecEnvV2(
            n,tables_handle=tables,num_threads=workers,seed=games[0][0],decision_ticks=5,
            command_delay_ticks=20,auto_reset=False,include_privileged=labels is not None,
            ghost_horizon=60,ghost_idle_mode=1,enable_god_ghost=False) as env:
        for i,(seed,decks) in enumerate(games):
            env.set_env_decks(i,*decks)
            env.set_env_next_seed(i,seed)
        env.reset()
        if duel_every:
            for i in range(0,n,2):
                if env.get_env_state_hash(i)!=env.get_env_state_hash(i+1):
                    raise RuntimeError('Inconsistent paired opening')
        batch = env.pack_v4(**STRICT)
        if batch.fault.any():
            raise RuntimeError('Initial strict observation fault')
        for t in range(1600 if duel_every else steps):
            active = np.tile(~done,2)
            frame = delay.push(batch.packed,None)
            if duel_every and not (ablate or message_duel) and t%duel_every==0:
                state = intervene(state,part,rows)
            if (residual or loops) and t%stride==0:
                options = dict(residual_stats=dict(sweep=sweep) if loops else {})
            elif residual or loops:
                options = {}
            out,updated,u,act,tile,intent = _play(actor,frame.packed,state,rng,active,features=labels is not None,**options)
            if (loops or messages) and t%stride==0:
                free = torch.as_tensor(active,device=u.device)&((u[:,176]&63)!=0)
                if primary:
                    multi = free[:,None] & (legal_masks(u)[1].sum(-1)>1)
                if messages:
                    off,_ = registry.step(actor.model,u,None,state,auxiliary=False,disable_loop_messages=True)
                    message_kl.add_(_policy_sums(out,off,free,multi))
                if loops:
                    exits = options['residual_stats']['exits']
                    for i,total in passes.items():
                        total.add_(_pass_sums(exits[i],free))
                    for (a,b),counts in loops.items():
                        if primary:
                            counts.add_(_policy_sums(exits[a]['output'],exits[b]['output'],free,multi))
                        else:
                            counts.add_(_loop_deltas(exits[a],exits[b],free))
            if not (np.isfinite(act).all() and np.isfinite(tile).all()):
                raise FloatingPointError('Nonfinite public logits')
            if paired:
                paired.advance(u,intent,t%stride==0)
            if labels is not None:
                truth = env.pack_v4(oracle_mode=0,include_privileged=True)
                if truth.fault[~done].any():
                    raise RuntimeError('Private diagnostic packet fault')
                labels.observe(truth.packed,frame.packed,active,out,updated,schema)
            if (need_memory or need_oracle) and t%stride==0:
                legal_rows = np.flatnonzero(active & ((frame.packed[:,176]&63)!=0))
                if len(legal_rows):
                    if need_oracle:
                        if reference is None or not np.array_equal(stamp[legal_rows],frame.packed[legal_rows,177]):
                            raise RuntimeError('Oracle and consumed frame timestamps differ')
                        for i in legal_rows:
                            ranks = {} if paired else None
                            _oracle(oracle,frame.packed[i],tile[i],reference[i],schema,ranks=ranks,act=act[i])
                            if paired:
                                paired.score(i,frame.packed[i],reference[i],schema,ranks)
                    if residual:
                        norms = options['residual_stats']['norms'].cpu().numpy()[legal_rows].astype(float)
                        changes['tile_norm'] += float(norms[:,0].sum())
                        changes['card_norm'] += float(norms[:,1].sum())
                        changes['norm'] += float(np.linalg.norm(norms,axis=1).sum())
                        base,_ = registry.step(actor.model,u,u[:,:0],state,auxiliary=False,anci_residual=False)
                        aa,tt = base.act.cpu().numpy(),base.tile.cpu().numpy()
                        for i in legal_rows:
                            _sensitivity(changes,frame.packed[i],act[i],tile[i],aa[i],tt[i])
                            _oracle(proposal_oracle,frame.packed[i],tt[i],reference[i],schema,act=aa[i])
                    for key in enabled if need_memory else ():
                        aa,tt = act,tile
                        if enabled[key]:
                            other,_ = registry.step(actor.model,u,u[:,:0],intervene(state,key),auxiliary=False)
                            aa,tt = other.act.cpu().numpy(),other.tile.cpu().numpy()
                        for i in legal_rows:
                            _sensitivity(memory[key],frame.packed[i],act[i],tile[i],aa[i],tt[i])
            if need_oracle and (t+1)%stride==0 and t+1<steps:
                # Offline read of the state that will be consumed at the next decision.
                # The policy never gets this buffer, including on forced WAIT rows.
                ref = env.pack_v4(oracle_mode=1,include_privileged=False)
                if ref.fault[~done].any():
                    raise RuntimeError('Offline Oracle fault')
                reference,stamp = ref.oracle.copy(),ref.packed[:,177].copy()
            state = updated
            wire = intent.reshape(2,n,2)
            rejected = _step(env,batch,frame,wire,~done,STRICT,True)
            if need_stale:
                stale.add(frame.packed,intent,rejected.T.flatten(),active)
            ended = batch.meta['done'].astype(bool) & ~done
            verdict[ended] = batch.meta['winner'][ended]
            done |= ended
            if done.all():
                break
    elapsed = perf_counter()-start
    if duel_every:
        if not done.all():
            raise RuntimeError('Incomplete paired memory intervention')
        scores = np.where(zero_seat==0,verdict,-verdict)
        normal = float((scores<0).mean())
        reset = float((scores>0).mean())
        if message_duel:
            return dict(seconds=elapsed,games=n,full_win_rate=normal,disabled_win_rate=reset,
                        draw_rate=float((scores==0).mean()),win_rate_gap=normal-reset,
                        full_score=float((1-scores.mean())/2),full_verdicts=(-scores).tolist())
        if ablate:
            return dict(seconds=elapsed,games=n,full_win_rate=normal,proposal_win_rate=reset,
                        draw_rate=float((scores==0).mean()),win_rate_gap=normal-reset,
                        full_score=float((1-scores.mean())/2),full_verdicts=(-scores).tolist())
        return dict(seconds=elapsed,period=duel_every,component=part,games=n,
                    normal_win_rate=normal,reset_win_rate=reset,draw_rate=float((scores==0).mean()),
                    reset_score=float((1+scores.mean())/2),score_drop_from_half=float(-scores.mean()/2),
                    win_rate_gap=normal-reset,reset_verdicts=scores.tolist())
    results = dict(seconds=elapsed,decisions=t+1,completed=int(done.sum()))
    if loops:
        summarize = _policy_report if primary else _loop_report
        results['loop_sweep'] = {f'{a}->{b}':summarize(x) for (a,b),x in loops.items()}
    if passes:
        results['loop_passes'] = {str(i):_pass_report(x) for i,x in passes.items()}
    if messages:
        results['loop_messages'] = _policy_report(message_kl)
    if need_memory:
        results['memory'] = {k:_memory_report(memory[k],enabled[k]) for k in enabled}
    if need_oracle:
        results['oracle'] = _oracle_report(oracle)
    if paired:
        results['paired_oracle'] = paired.report()
    if need_stale:
        results['stale'] = stale.report()
    if residual:
        baseline = _oracle_report(proposal_oracle)
        delta = {}
        for kind,stats in results['oracle'].items():
            ref = baseline[kind]
            if stats['informative'] != ref['informative']:
                raise RuntimeError('Mismatched ANCI probe samples')
            delta[kind] = {key:stats[key]-ref[key] for key in ('top1','top5','spearman')}
        n_decisions = changes['count']
        results['anci_residual'] = dict(
            policy=_memory_report(changes,True),proposal_oracle=baseline,oracle_delta=delta,
            residual_norm=_ratio(changes['norm'],n_decisions),
            tile_norm=_ratio(changes['tile_norm'],n_decisions),
            card_norm=_ratio(changes['card_norm'],n_decisions),
            flip_rate=_ratio(n_decisions-changes['top1_agree'],n_decisions),
            tile_flip_rate=_ratio(changes['tile_flips'],changes['tile_count']))
    if labels is not None:
        results['linear_belief'] = _belief_report(labels.records,[seed for seed,_ in games],fixed_ids=fixed_ids)
    return results


def _markdown(report):
    lines = ['# A1 机理探针','',f"策略 `{report['profile']}`，开发种子 {report['seeds'][0]} 至 {report['seeds'][-1]}。",
             f"每局最多 {report['steps']} 拍，记忆和 Oracle 每 {report['stride']} 拍采样。对照对局打至终局。",
             f"策略 SHA-256 为 `{report['policy_sha256']}`。", '',
             '策略只接收延迟 Strict 公包。obs_truth 对齐所读帧，包含对手真实手牌、圣水和全八卡。已见仅计严格公包可辨识的敌方实体，未见指尚无这类证据。',
             'recall_remembered 只计曾经可辨、当前已离开可见列表的牌。未见组可能含无法唯一归属的实体。',
             'visible_only 在相同解码器上按公开证据计分。空放法术可与 WAIT 完全同观测，圣水只认证开局前 110 tick，含双方对照一律同掩码。完整手牌不可认证，覆盖率为零。',
             'Top-5 统计前五个合法格与 Oracle 最优格集合有交集的比例。常量图单列。JS 和 NLL 使用自然对数。',
             '不同牌成功率按连续出牌中第二张被接受计，both_cards_accepted_rate 要求两张都被接受。',
             '10、20、30 秒以卡牌离开对手手牌为起点。各基础卡 ID 的样本量和准确率见 JSON。',
             '无样本时比率记为 0，须结合样本数和 applicable 解读。','']
    lines.append('Oracle 期望按标准温度落点分布计算。选项加权统计按有效手牌的实际选中概率归一化。')
    if 'fixed' in report['pools']:
        lines.append('固定同卡组对战的手牌评估为已知八选四，整副卡组 Recall@8 为常量，不能衡量记牌能力。')
    if report['profile'] == rs_loop.PROFILE:
        lines.append('消息干预保留记忆并逐拍关闭跨遍消息。门饱和度为绝对门值除以 0.5，饱和比例统计达到 95% 的通道。')
    if report['profile'] in anci.PROFILES:
        lines.extend(['ANCI 的 oracle_delta 和 win_rate_gap 均按完整策略减去仅提议头计算。'
                      '换边对照整局关闭两条残差，保留记忆。',''])
    if 'think_loops' in report:
        lines.append(f"轨迹策略推演深度为 {report['think_loops']}。")
    if 'loop_sweep' in report and report['profile'] == rs_loop.PROFILE:
        lines.append('KL 按相同历史从前一深度到后一深度计算，standard 使用标准对局温度。条件落点 KL 在多格手牌上等权平均。')
    elif 'loop_sweep' in report:
        lines.extend(['在相同观测和动作历史上比较连续深度。KL 为原始联合策略的前向 KL，单位为 nat。'
                      '候选排名变化率按至少有两个合法格的牌统计，任意名次改变计一次。'
                      '隐藏表示和候选表示的差值按有效 token 的 L2 范数取均值。',''])
    def add(obj,prefix=''):
        for key,v in obj.items():
            if key in ('by_base_id','decks') or ('obs_truth' in obj and key not in ('obs_truth','visible_only')):
                continue
            label = prefix+key
            if isinstance(v,dict):
                add(v,label+'.')
            elif isinstance(v,list) and v and isinstance(v[0],dict):
                for i,it in enumerate(v):
                    add(it,f'{label}[{i}].')
            else:
                value = f'{v:.6g}' if isinstance(v,float) else str(v)
                lines.append(f'| {label} | {value} |')
    for name,body in report['pools'].items():
        lines.extend([f'## {name}','','| 指标 | 数值 |','| --- | ---: |'])
        add(body)
        lines.append('')
    return '\n'.join(lines)


def run_probes(path,work_dir,*,pool='both',deck='xbow',seed=7301,openings=12,steps=1200,stride=8,
               workers=8,device='cuda',duel_every=0,duel_part='all',probes=None,oracle_peers=(),anci_sweep=False,
               think_loops=None,loop_sweep=None,message_duel=False):
    depths = _depths(loop_sweep)
    selected = (() if depths and not (oracle_peers or anci_sweep) else PROBES) if probes is None else tuple(probes)
    if message_duel and 'loop_messages' not in selected:
        selected = (*selected,'loop_messages')
    if (not selected and not depths) or set(selected)-set((*PROBES,'loop_messages')):
        raise ValueError('Unknown or empty probe selection')
    if (seed<0 or openings<2 or seed+openings>2**64
            or any(seed<=x<seed+openings for x in HOLDOUT_SEEDS)):
        raise ValueError('Invalid development openings or overlap with reserved holdout')
    if (pool not in ('both','core80','classic6','fixed') or deck not in CLASSIC6 or not 2<=steps<=1600
            or min(stride,workers)<1 or duel_every<0 or duel_part not in (*PARTS,'all')):
        raise ValueError('Invalid probe configuration')
    folder = Path(work_dir).resolve()
    if not folder.is_relative_to(ROOT) or folder in (ROOT,ROOT/'data'):
        raise ValueError('Specify an isolated repository output directory')
    source,override = split_depth(path)
    if override is not None and think_loops is not None:
        raise ValueError('Specify think_loops only once')
    path = Path(source).resolve()
    actor = policy(path,device,mode=COMPENSATED,think_loops=override if override is not None else think_loops)
    if depths and actor.model.cfg.name not in registry.LOOP_DEPTHS:
        raise ValueError('Loop sweep requires a loop profile')
    if (message_duel or 'loop_messages' in selected) and actor.model.cfg.name != rs_loop.PROFILE:
        raise ValueError('Cross-pass message probes require rs_loop_10m')
    if actor.observation != registry.A1 or actor.manifest['format'] not in (
            'crrlv2_research_policy_v3','crrlv2_research_policy_v4'):
        raise ValueError('Expected a published v3/v4 A1 policy')
    if duel_part=='mem' and 'mem' not in registry.state_schema(actor.model):
        raise ValueError('The selected policy has no associative memory')
    seeds = list(range(seed,seed+openings))
    result = dict(profile=actor.model.cfg.name,policy_sha256=digest(path),
                  layout=registry.layout_digest(actor.model),seeds=seeds,device=str(device),
                  precision=COMPENSATED,stride=stride,steps=steps,temperature='standard',pools={})
    if actor.model.cfg.name in registry.LOOP_DEPTHS:
        result['think_loops'] = actor.model.think_loops_eval
    if depths:
        result['loop_sweep'] = list(depths)
    if probes is not None or depths:
        result['probes'] = list(selected)
    peers = {}
    for arg in oracle_peers:
        name,sep,source = str(arg).partition('=')
        if ('effect_oracle' not in selected or not sep or not name.strip() or name in peers
                or any(c in name for c in '|\n\r')):
            raise ValueError('Use distinct NAME=POLICY.npz peers with effect_oracle')
        peer = policy(Path(source).resolve(),device,mode=COMPENSATED)
        if peer.observation!=registry.A1 or peer.manifest['format'] not in (
                'crrlv2_research_policy_v3','crrlv2_research_policy_v4'):
            raise ValueError('Oracle peers must be A1 policies')
        peers[name] = peer
    if peers:
        result['oracle_peers'] = {}
        for name,peer in peers.items():
            info = dict(profile=peer.model.cfg.name,update=peer.manifest['update'],
                        policy_sha256=peer.manifest['npz_sha256'])
            if info['profile'] in registry.LOOP_DEPTHS:
                info['think_loops'] = peer.model.think_loops_eval
            result['oracle_peers'][name] = info
    for name in (('classic6','core80') if pool=='both' else (pool,)):
        games = [(k,sample_pair(name,np.random.default_rng(k),deck=deck)) for k in seeds]
        fixed_ids = games[0][1][0].card_ids if name=='fixed' else None
        data = _games(actor,games,workers,steps,stride,name in ('core80','fixed'),selected=selected,
                      oracle_peers=peers,loop_sweep=depths,fixed_ids=fixed_ids)
        if name=='fixed':
            data['deck'] = deck
        data['decks'] = [[list(map(int,d.card_ids)) for d in ds] for _,ds in games]
        if message_duel:
            data['loop_messages']['duel'] = _games(actor,games,workers,steps,stride,False,
                                                    duel_every=1,part='loop_messages')
        if 'anci_residual' in data:
            data['anci_residual']['duel'] = _games(actor,games,workers,steps,stride,False,
                                                    duel_every=1,part='anci_residual')
            if anci_sweep:
                # Full vs scaled policy, with identical seeds and both physical assignments.
                sweep = {}
                for scale in (0.,.25,.5,1.):
                    duel = data['anci_residual']['duel'] if scale == 0 else _games(
                        actor,games,workers,steps,stride,False,duel_every=1,part='anci_residual',
                        multiplier=scale)
                    sweep[str(scale)] = dict(games=duel['games'],full_score=duel['full_score'],
                                             scaled_win_rate=duel['proposal_win_rate'],
                                             full_verdicts=duel['full_verdicts'])
                data['anci_residual']['sweep'] = sweep
        if duel_every and 'memory_zeroing' in selected:
            data['duel'] = _games(actor,games,workers,steps,stride,False,
                                  duel_every=duel_every,part=duel_part)
            if 'mem' in data['memory']:
                data['memory']['mem']['duel'] = (data['duel'] if duel_part=='mem' else
                    _games(actor,games,workers,steps,stride,False,duel_every=duel_every,part='mem'))
        result['pools'][name] = data
    folder.mkdir(parents=True,exist_ok=True)
    atomic(folder/'probes.json',json.dumps(result,indent=2,allow_nan=False).encode())
    atomic(folder/'probes.md',_markdown(result).encode())
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('policy',type=Path)
    p.add_argument('--think-loops',type=int,help='Inference depth of the driving loop policy')
    p.add_argument('--loop-sweep',help='Compare exits on the same history, e.g. 1,2,4,6,8. '
                   'By itself runs just this diagnostic. Add --probes to include other measurements.')
    p.add_argument('--anci-sweep',action='store_true',help='Pair full ANCI against 0, .25, .5 and 1 residual strength')
    p.add_argument('--message-duel',action='store_true',
                   help='Swap seats against the same RS loop with all inter-pass messages disabled')
    p.add_argument('--probes',nargs='+',choices=(*PROBES,'loop_messages'))
    p.add_argument('--oracle-peer',dest='oracle_peers',action='append',default=[],metavar='NAME=POLICY.npz',
                   help='Score another A1 model on identical observations and action history. Repeatable.')
    p.add_argument('--work-dir','--output',required=True,type=Path)
    p.add_argument('--pool',choices=('classic6','core80','both','fixed'),default='both')
    p.add_argument('--deck',choices=tuple(CLASSIC6),default='xbow')
    p.add_argument('--device',default='cuda')
    p.add_argument('--duel-part',choices=(*PARTS,'all'),default='all')
    for name,default in dict(seed=7301,openings=12,steps=1200,stride=8,workers=8,duel_every=0).items():
        p.add_argument('--'+name.replace('_','-'),type=int,default=default)
    args = vars(p.parse_args(argv))
    path = args.pop('policy')
    torch.set_num_threads(1)
    print(json.dumps(run_probes(path,**args),allow_nan=False))


if __name__=='__main__':
    main()
