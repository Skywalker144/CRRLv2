"""Seat-level OOF losses, paired stratified opening bootstrap and common-state policy JS."""
from itertools import combinations

import numpy as np
from scipy.special import rel_entr, softmax

from ..models.apex_deploy import STANDARD
from ..publication import policy
from . import TIMES, region

PAIRS = dict(existing=('S0','S1'), history=('S1','S2'), context=('S2','S3'), total_hist=('S1','S3'))


def bootstrap(meta, repeats):
    strata = {}
    for g in meta['games']:
        strata.setdefault(g['match'], set()).add(g['opening'])
    rng = np.random.default_rng(meta['seed'])
    w = np.ones((repeats+1, sum(map(len,strata.values()))))
    for ids in strata.values():
        w[1:, sorted(ids)] = rng.multinomial(len(ids), np.full(len(ids),1/len(ids)), repeats)
    return w


def ratio(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=np.abs(b)>1.e-12)


def interval(x):
    if not np.isfinite(x[0]):
        return None
    ok = x[1:][np.isfinite(x[1:])]
    return dict(value=float(x[0]), ci95=np.percentile(ok,[2.5,97.5]).tolist() if len(ok) else None)


def distribution(w, act, tile):
    """STANDARD preserves p(WAIT); compare conditional tiles for the SAME card."""
    legal = ((w[:, 176, None] >> np.arange(4)) & 1).astype(bool)
    mask = np.unpackbits(w[:,104:176].copy().view(np.uint8),axis=1,bitorder='little').reshape(-1,4,576)
    if not np.array_equal(legal,mask.any(2)) or not legal.any(1).all():
        raise ValueError('Invalid state bank')
    opt = np.where(legal, act[:,1:5], -np.inf).astype(float)
    wait = softmax(np.column_stack((act[:,0],opt)),1)[:,0]
    p = softmax(opt/STANDARD[1],1)
    q = softmax(np.where(mask,tile.astype(float)/STANDARD[2],-1e30),2)
    # Same 3x4 grid as the submitted targets, in the acting seat's frame.
    r = region(np.arange(576)%18*1000, np.arange(576)//18*1000)
    return wait,p,q @ np.eye(12)[r]


def js(p,q):
    m = (p+q)/2
    return (rel_entr(p,m)+rel_entr(q,m)).sum(-1)/(2*np.log(2))


def divergence(args, meta, weights):
    with np.load(args.out/'states.npz') as z:
        w,h,oid,source = (z[k] for k in ('packed','h1','opening','official'))
    predictions = []
    for path, spec in zip(args.actors,meta['policies'],strict=True):
        actor = policy(path,args.device)
        if actor.manifest['npz_sha256'] != spec['sha256']:
            raise ValueError(f'Actor mismatch for {path}')
        parts = []
        for i in range(0,len(w),128):
            s = slice(i,i+128)
            parts.append(distribution(w[s],*actor.forward_batch(w[s],h[s])))
        predictions.append(tuple(map(np.concatenate,zip(*parts))))
        del actor
    metrics = ('wait_abs','card_js','region_js','lane_js')
    p = len(predictions)
    matrices = {k:np.zeros((p,p,3)) for k in metrics}
    counts = weights @ np.bincount(oid,minlength=weights.shape[1])
    for i,j in combinations(range(p),2):
        a,b,c = predictions[i]
        x,y,z = predictions[j]
        def lanes(t):
            return t.reshape(len(w),4,4,3).sum(2)
        values = (abs(a-x),js(b,y), (js(c,z)*(b+y)/2).sum(1),
                  (js(lanes(c),lanes(z))*(b+y)/2).sum(1))
        for k,v in zip(metrics,values):
            ci = interval(ratio(weights @ np.bincount(oid,v,weights.shape[1]), counts))
            matrices[k][i,j] = matrices[k][j,i] = [ci['value'], *(ci['ci95'] or [None,None])]

    def subset(idx):
        return dict(policies=[meta['policies'][i]['name'] for i in idx],
                    **{k:dict(value=m[idx][:,idx,0].tolist(),ci95=m[idx][:,idx,1:].tolist())
                       for k,m in matrices.items()})
    return dict(full=subset(list(range(p))),local=subset([i for i in range(p) if i not in meta['official']]),
                source_official=int(source.sum()), states=len(w))


def average_precision(oid, score, truth, weights):
    """Pooled tie-aware step PR area. Bound bootstrap cost using 512 pooled score bins."""
    order = np.argsort(-score)
    s, y, g = score[order], truth[order], oid[order]
    if not y.any():
        return np.full(len(weights),np.nan)
    ends = np.r_[np.flatnonzero(s[:-1]!=s[1:]), len(s)-1]
    tp = y.cumsum()[ends]
    ap = np.sum(np.diff(tp,prepend=0)*tp/(ends+1))/tp[-1]
    cuts = s[np.linspace(0,len(s)-1,513,dtype=int)]
    b = np.searchsorted(-cuts,-s)
    def cumulative(v):
        hist = np.bincount(g*514+b,weights=v,minlength=weights.shape[1]*514)
        return np.cumsum(weights @ hist.reshape(-1,514),axis=1)
    hits, total = cumulative(y), cumulative(None)
    areas = ratio((np.diff(hits,axis=1,prepend=0)*hits/total.clip(min=1)).sum(1),hits[:,-1])
    areas[0] = ap
    return areas


class Scores:
    def __init__(self, data, records, bounds, meta):
        self.oid = np.repeat([g['opening'] for g in records],np.diff(bounds))
        self.local = np.repeat([not {g['blue'],g['red']}.intersection(meta['official'])
                                for g in records],np.diff(bounds))
        step = np.arange(bounds[-1])-np.repeat(bounds[:-1],np.diff(bounds))
        self.bucket = np.searchsorted(np.array(TIMES)*4,step,side='right')
        self.play = data['action'][:,0].cpu().numpy() > 0
        self.queue = data['queue'][:,:,0].cpu().numpy() > 0
        self.valid = data['valid'].cpu().numpy()
        self.rows = {}

    def add(self, idx, out):
        for key, values in out.items():
            x = {k:v.cpu().numpy() for k,v in values.items()}
            if key[0] == 'Q2':
                mask = self.queue[idx]
                p, y = x['score'], mask.any(1)
                x.update(nll=-np.log2(np.where(y,p,1-p).clip(min=1.e-12)), brier=(p-y)**2)
                for k in ('card','region'):
                    x[k] = (x[k]*mask).sum(1)
            table = self.rows.setdefault(key,{})
            for k,v in x.items():
                if k not in table:
                    table[k] = np.full(len(self.oid),np.nan,np.float32)
                table[k][idx] = v

    def summarize(self, weights):
        if not all(np.isfinite(v).all() for x in self.rows.values() for v in x.values()):
            raise ValueError('Missing or nonfinite OOF score')
        result = {}
        for name,select in [('all',np.ones_like(self.play)), ('local',self.local),
                            *[(f'from_{t}s',self.bucket==i) for i,t in enumerate((0,*TIMES))]]:
            if not select.any():
                continue
            oid = self.oid[select]
            play, queue = self.play[select], self.queue[select]
            valid = self.valid[select]
            group = dict(seats=len(oid),plays=int(play.sum()),openings=len(np.unique(oid)),
                         pending=int(queue.any(1).sum()),k4=int(valid[:,0].sum()),k8=int(valid[:,1].sum()))
            def total(v):
                hist = np.bincount(oid, v, weights.shape[1])
                return np.einsum('ij,j->i',weights,hist)
            n, np_play, nq = total(None), total(play), total(queue.sum(1))
            raw = {}
            for (task,mode),values in self.rows.items():
                if task != 'Q1' and name not in ('all','local'):
                    continue
                r = raw.setdefault(task,{}).setdefault(mode,{})
                tab = group.setdefault(task,{}).setdefault(mode,{})
                for k,v in values.items():
                    value = v[select]
                    den = n
                    if task.startswith('Q4'):
                        mask = valid[:,int(task=='Q4_8')]
                        value, den = value*mask, total(mask)
                    elif k in ('card','region'):
                        if task == 'Q1':
                            value, den = value*play, np_play
                        else:
                            den = nq
                    elif k == 'score':
                        r['pr_auc'] = average_precision(oid,value,queue.any(1),weights)
                        tab['pr_auc'] = interval(r['pr_auc'])
                        continue
                    r[k] = ratio(total(value),den)
                    tab[k] = interval(r[k])
            for key,(a,b) in PAIRS.items():
                left,right = raw['Q1'][a],raw['Q1'][b]
                delta = {k:interval(v-right[k]) for k,v in left.items()}
                delta['joint_relative'] = interval(ratio(left['joint']-right['joint'],left['joint']))
                group.setdefault('delta',{})[key] = delta
            d = group['delta']['total_hist']
            group['passes_point_threshold'] = bool((d['card'] and d['card']['value'] >= .10)
                or (d['joint_relative'] and d['joint_relative']['value'] >= .03))
            if 'Q2' in raw:
                q = raw['Q2']
                group['Q2_gain'] = {baseline:{k:interval((v-q['S3'][k])*(-1 if k=='pr_auc' else 1))
                                     for k,v in q[baseline].items()} for baseline in ('S1','P4')}
            for task in ('Q4_4','Q4_8'):
                if task not in raw:
                    continue
                q = raw[task]
                for k,v in q['W_hist'].items():
                    gap = v-q['W_true_pending'][k]
                    gain = v-q['W_pred_pending'][k]
                    gap_ci = interval(gap)
                    group[task].setdefault('recovery',{})[k] = dict(
                        history_gain=interval(q['W_base'][k]-v),
                        oracle_gap=gap_ci, predicted_gain=interval(gain),
                        vs_shuffle=interval(q['W_shuffled'][k]-q['W_pred_pending'][k]),
                        ratio=interval(ratio(gain,gap)),
                        identified=bool(gap_ci and gap_ci['ci95'] and gap_ci['ci95'][0]>0))
            result[name] = group
        return result
