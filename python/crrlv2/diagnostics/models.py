"""Independent small supervised probes. Splits and minibatches contain entire seat episodes."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import EVENT_WIDTH, HORIZONS

BITS = np.log(2.)
QUESTIONS = ('S0','S1','S2','S3','Oracle')
WORLDS = ('W_base','W_hist','W_pred_pending','W_shuffled','W_true_pending','T2')
SCALE = (3,1,2000,2000,500,500,500,500,500,500)


def splits(opening, fold, seed):
    """Never train the stack on features produced by a model that saw outer test labels."""
    for f in np.unique(fold):
        train, test = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        ids = np.unique(opening[train])
        if len(ids) < 2 or np.intersect1d(ids, opening[test]).size:
            raise ValueError('Need disjoint outer folds with at least two training openings')
        half = np.isin(opening[train], np.random.default_rng(seed+int(f)).permutation(ids)[::2])
        a, b = train[half], train[~half]
        yield train, test, ((a,b),(b,a))


def load(args, meta):
    data, records, lengths, history = {}, [], [], []
    offset = unit_offset = 0
    unit_count = sum(s['units'] for s in meta['shards'])
    for shard in meta['shards']:
        start = shard['start']
        games = meta['games'][start:start+shard['games']]
        records.extend(games*2)
        with np.load(args.out/shard['name']) as z:
            size = z['lengths']
            if not np.array_equal(size, [g['length'] for g in games]*2):
                raise ValueError('Invalid episode lengths')
            lengths.extend(size)
            history.extend(np.split(z['history'], np.cumsum(z['sizes'])[:-1]))
            for k in ('base','cards','ledger','grid','oracle','count','own','action','risk','hit',
                      'queue','state','valid','masks','units','nunit'):
                v = z[k]
                if k not in data:
                    rows = unit_count if k=='units' else meta['seats']
                    data[k] = np.empty((rows, *v.shape[1:]), v.dtype)
                i = unit_offset if k=='units' else offset
                data[k][i:i+len(v)] = v
            unit_offset += shard['units']
            offset += size.sum()
    if offset != meta['seats'] or data['nunit'].sum() != unit_count:
        raise ValueError('Incomplete data')
    data['count'] = data['count'][:, 1].copy()
    # Keep large runs in host RAM, transfer only the current batch.
    resident = args.device if sum(x.nbytes for x in data.values()) < 10*2**30 else 'cpu'
    arrays = {k:torch.from_numpy(x).to(resident) for k,x in data.items()}
    h = nn.utils.rnn.pad_sequence([torch.from_numpy(x).float() for x in history], batch_first=True)
    return arrays, h.to(args.device), records, np.cumsum([0,*lengths])


def occupancy(grid):
    shifts = torch.arange(7,-1,-1, device=grid.device, dtype=torch.uint8)
    return ((grid[..., None] >> shifts) & 1).flatten(-2).float()


def hot(a):
    card, region = a.long().unbind(-1)
    play = (card > 0).float()[..., None]
    return torch.cat((play, F.one_hot(card,39)[..., 1:], F.one_hot(region,12)*play), -1)


def soft(z):
    play = z[..., :1].sigmoid()
    return torch.cat((play, play*z[..., 1:39].softmax(-1), play*z[..., 39:].softmax(-1)), -1)


class Probe(nn.Module):
    def __init__(self, data, history, width, mode):
        super().__init__()
        self.embedding = nn.Embedding(39, 8, padding_idx=0)
        self.entity = nn.Embedding(1704, 8)
        self.unit = nn.Sequential(nn.Linear(data['units'].size(1)+7, 32), nn.SiLU())
        self.mask = nn.Linear(576, 8)
        dim = data['base'].size(1)+data['ledger'].size(1)+36*8+576+64+width//2
        world = mode in WORLDS
        self.net = nn.Sequential(nn.Linear(dim+(6*51+1 if world else 39), width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 2*586 if world else 32+50+1+4*51))
        # Capacity-matched static control. Same input width (64 globals + 36 IDs)
        # and weight count as the GRU, apart from two extra GRU bias vectors.
        self.static = mode in ('S0','S1','W_base')
        self.hidden = width//2
        if self.static:
            self.context = nn.Sequential(nn.Linear(100,3*self.hidden),nn.SiLU(),nn.Linear(3*self.hidden,self.hidden))
        else:
            self.context = nn.GRU(history.shape[-1], self.hidden, batch_first=True)

    def forward(self, b, h, episode, mode, pending):
        ids = b['cards'].long()
        ledger = b['ledger'].float()
        if mode == 'S0':
            ids[:, 12:] = 0
            ledger = torch.zeros_like(ledger)
        u = b['units'].float()
        token = self.unit(torch.cat((self.entity(u[:,0].long()),u[:,1:]),1))
        pooled = token.new_zeros(len(ids),32).index_add_(0, b['unit_row'], token)
        masks = occupancy(b['masks']).view(-1,4,72,8).flip(-1).reshape(-1,4,576)
        x = [b['base'].float(), ledger, self.embedding(ids).flatten(1), occupancy(b['grid']),
             pooled/4, self.mask(masks).flatten(1)]
        if self.static:
            x.append(self.context(torch.cat((x[0][:,:64],ids/38.),1)))
        elif not h.size(1):
            x.append(ledger.new_zeros(len(ids), self.hidden))
        else:
            if mode == 'S2':
                h = F.pad(h[:, :, :EVENT_WIDTH], (0, h.size(-1)-EVENT_WIDTH))
            # Causal gather: padded suffixes and later events can never reach earlier decisions.
            memory = F.pad(self.context(h)[0], (0,0,1,0))
            x.append(memory[episode, b['count'].long()])
        if mode in QUESTIONS:
            extra = ledger.new_zeros(len(ids),39)
            if mode == 'Oracle':
                o = b['oracle']
                extra[:, :38] = F.one_hot(o[:, :4].long(),39).sum(1)[:, 1:]
                extra[:, 38] = o[:, 4]
        else:
            extra = ledger.new_zeros(len(ids),307)
            if mode in ('W_pred_pending','W_shuffled'):
                extra[:, :205] = pending
            if mode in ('W_true_pending','T2'):
                extra[:, :204] = hot(b['queue']).flatten(1)
                extra[:, 204] = (b['queue'][:, :, 0] > 0).any(1)
            if mode == 'T2':
                extra[:, 205:] = torch.cat((hot(b['own']), hot(b['action'])), 1)
        return self.net(torch.cat((*x, extra), 1))


def categorical(z, y):
    return -z.log_softmax(-1).gather(-1, y.long().clamp_min(0)[...,None]).squeeze(-1)/BITS


def choices(z, a):
    card, area = a.long().unbind(-1)
    return categorical(z[..., :38], card-1), categorical(z[..., 38:], area)


def binary(z, y):
    return F.binary_cross_entropy_with_logits(z, y.float(), reduction='none')/BITS


def conditional(x, y, valid):
    return ((x+y)*valid).sum()/valid.sum().clamp_min(1)


def behavior(z, b, mode, evaluate, result):
    a, u = b['action'], b['queue']
    play, occupied = a[:, 0] > 0, u[:, :, 0] > 0
    any_u = occupied.any(1)
    t = torch.arange(32, device=z.device)
    risk = b['risk'][:, None].long()
    hazards = binary(z[:, :32], (t == risk-1) & b['hit'][:, None]) * (t < risk)
    card, area = choices(z[:, 32:82], a)
    q = z[:, 83:].reshape(-1,4,51)
    qc, qr = choices(q[..., 1:], u)
    loss = (hazards.sum(1).mean()/8 + conditional(card, area, play)
            + binary(z[:, 82], any_u).mean() + binary(q[..., 0], occupied).mean()
            + conditional(qc, qr, occupied))
    if evaluate:
        result['Q1',mode] = dict(wait=hazards[:,0], joint=hazards.sum(1), card=card, region=area)
        if mode in ('S1','S3'):
            result['Q2',mode] = dict(score=z[:,82].sigmoid(), card=qc, region=qr)
        if mode == 'S3':
            result['current'] = torch.cat((z[:, :1], z[:, 32:82]), 1)
            result['pending'] = torch.cat((soft(q).flatten(1), z[:,82:83].sigmoid()),1)
    return loss


def transition(z, b, mode, evaluate, result):
    loss = 0
    scale = z.new_tensor(SCALE)
    for j,k in enumerate(HORIZONS):
        if mode == 'T2' and k == 4:
            continue
        valid = b['valid'][:, j]
        v = z[:, j*586:(j+1)*586]
        state = b['state'].float()
        target = (state.roll(-k,0)-state)/scale
        cells = occupancy(b['grid'].roll(-k,0))
        err = v[:, :10]-target
        logits = v[:, 10:]-4 + 6*occupancy(b['grid'])
        ce = binary(logits, cells).mean(1)
        row = F.smooth_l1_loss(err, torch.zeros_like(err), reduction='none').mean(1)+ce
        loss = loss + (row*valid).sum()/valid.sum().clamp_min(1)
        if evaluate:
            mae = err.abs()*scale
            result[f'Q4_{k}',mode] = dict(troops=mae[:,0], buildings=mae[:,1], hp=mae[:,2:4].mean(1),
                                          tower=mae[:,4:].mean(1), bce=ce,
                                          brier=(logits.sigmoid()-cells).square().mean(1))
    return loss


def shifted(current, lengths):
    """P4 uses only the last four OOF predictions in the same game and seat."""
    age = torch.cat([torch.arange(n) for n in lengths]).to(current.device)
    valid = age[:, None] >= torch.arange(4,0,-1,device=age.device)
    q = torch.stack([current.roll(i,0) for i in (4,3,2,1)],1)
    p = q[..., 0].sigmoid()*valid
    return dict(score=1-(1-p).prod(1), card=q[..., 1:39], region=q[..., 39:])


def shuffle(opening, bounds, groups, seed):
    """Random unrelated donor opening in the same partition, never the other seat/leg."""
    rng = np.random.default_rng(seed)
    perm = np.arange(bounds[-1])
    for group in groups:
        ids = rng.permutation(np.unique(opening[group]))
        for src,dst in zip(ids, np.roll(ids,1)):
            if src == dst:
                raise ValueError('Need at least two held-out openings for shuffle')
            def rows(oid):
                return np.concatenate([np.arange(bounds[i],bounds[i+1]) for i in group if opening[i]==oid])
            to = rows(src)
            perm[to] = rng.choice(rows(dst), len(to))
    return perm


def crossfit(args, data, history, records, bounds, scores):
    opening = np.array([g['opening'] for g in records])
    fold = np.array([g['fold'] for g in records])
    pending = torch.empty((bounds[-1],205), dtype=torch.float16, device=data['base'].device)
    units = data['units']
    counts = data['nunit'].cpu().numpy()
    frames = {k:v for k,v in data.items() if k not in ('units', 'nunit')}
    offsets = np.r_[0, counts.cumsum(dtype=int)][bounds]

    def fit(mode, train, test, inner=False, donor=None):
        # Identical initialization and episode order for each paired comparison.
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        model = Probe(data, history, args.width, mode).to(args.device)
        opt = torch.optim.AdamW(model.parameters(), lr=.002)
        objective = transition if mode in WORLDS else behavior
        for epoch in range(args.epochs+1):
            evaluate = epoch == args.epochs
            episodes = test if evaluate else rng.permutation(train)
            for start in range(0,len(episodes),args.batch):
                ids = episodes[start:start+args.batch]
                sizes = bounds[ids+1]-bounds[ids]
                idx = np.concatenate([np.arange(bounds[i],bounds[i+1]) for i in ids])
                episode = torch.as_tensor(np.repeat(np.arange(len(ids)),sizes), device=args.device)
                index = torch.as_tensor(idx, device=pending.device)
                b = {k:v[index].to(args.device) for k,v in frames.items()}
                rows = np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in ids])
                b['units'] = units[torch.as_tensor(rows, device=units.device)].to(args.device)
                b['unit_row'] = torch.as_tensor(np.repeat(np.arange(len(idx)),counts[idx]), device=args.device)
                p = None
                if mode in ('W_shuffled','W_pred_pending'):
                    p = pending[index if donor is None else donor[index]].to(args.device)
                out = {}
                with torch.set_grad_enabled(not evaluate):
                    z = model(b, history[ids], episode, mode, p)
                    loss = objective(z, b, mode, evaluate, out)
                    if not evaluate:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
                        opt.step()
                        continue
                if mode == 'S3':
                    pending[index] = out.pop('pending').to(pending)
                    current = out.pop('current')
                    if not inner:
                        q = shifted(current, sizes)
                        c, r = choices(torch.cat((q['card'],q['region']),-1), b['queue'])
                        out['Q2','P4'] = dict(score=q['score'],card=c,region=r)
                if not inner:
                    scores.add(idx, out)

    for i,(train,test,inner) in enumerate(splits(opening,fold,args.seed)):
        for mode in QUESTIONS:
            fit(mode, train, test)
        for a,b in inner:
            fit('S3',a,b,inner=True)
        donor = torch.as_tensor(shuffle(opening,bounds,(train,test),args.seed+i),device=pending.device)
        for mode in WORLDS:
            fit(mode,train,test,donor=donor if mode=='W_shuffled' else None)
        print(f'finished outer fold {i+1}/{len(np.unique(fold))}', flush=True)
