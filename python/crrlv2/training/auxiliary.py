"""Wave 3 labels and losses. All clocks are interleaved [chip, tick, logical seat]."""
import torch
from torch.nn import functional as F

from ..env._tables import load_schema_v2
from ..models import world_model as wm
from ..models.distribution import cross_entropy
from ..models.recurrent_state import action_echo
from .ppo import mean
from .ppg import bce


def _f(u, token, column):
    word = u[...,384+32*token+column//2]
    return (((word >> (16*(column%2))) & 65535) << 16).contiguous().view(torch.float32)


def opposite(x, seats):
    """Both_actions and packets have already been permuted by first_side."""
    return x.unflatten(2,(2,-1)).flip(2).flatten(2,3)[:,:,:seats]


def rotate_intents(packed, actions):
    """Opponent's raw intent, with evenness from the submitter's delayed hand."""
    slot,tile = actions.int().unbind(-1)
    card = (slot>0)&(slot<=4)
    even = ((packed[...,176] >> (slot+7)) & 1)*card
    cell = (31+even-tile//18)*18 + 17+even-tile%18
    return torch.stack((slot,torch.where(card,cell,0),even),-1)


def belief_labels(u, other=None, *, rows=None):
    """Own privileged packet plus opposite deck metadata. Missing cycle positions are -1."""
    # In a rollout exchange nine scalar fields, never a slice of the packet ring.
    source = u if other is None else other
    ids = torch.stack([(_f(source,23,j)*256).round().long() for j in range(2,10)],-1)
    metadata = source[...,23]
    if other is None:
        l = 3*u.size(2)//4 if rows is None else rows
        u,ids,metadata = u[:,:,:l],opposite(ids,l),opposite(metadata,l)
    good = (metadata&65536!=0) & ((ids>=1)&(ids<=124)).all(-1)
    deck = u.new_zeros((*ids.shape[:-1],124),dtype=torch.uint8)
    deck.scatter_(-1,(ids-1).clamp(0,123),1)
    good &= deck.sum(-1)==8
    slots = torch.stack([(_f(u,i,22)*256).round().long() for i in range(88,92)],-1)
    raw = (u[...,92:96]&65535).long()
    base = torch.as_tensor(load_schema_v2().v2_card_to_base.copy(),device=u.device)
    queue = base[raw.clamp_max(255)].long()
    # Mirror's effective ID may be its previous card. f12 carries the MIRRORED form.
    form = torch.stack([_f(u,i,12) for i in range(92,96)],-1)
    queue = torch.where(form==.75,123,queue)
    queue = torch.where((raw>0)&(raw<256),queue,0)
    pos = torch.cat((slots,queue),-1)
    pos = torch.where(u[...,88:96]&65536!=0,pos,0)
    unique = (pos[...,None]==pos[...,None,:]).sum(-1)==1
    ok = (pos>0)&(pos<=124)&unique
    index = torch.where(ok,pos,0)
    cycle = u.new_full((*ids.shape[:-1],125),-1,dtype=torch.int8)
    for i in range(8):
        cycle.scatter_(-1,index[...,i:i+1],max(0,i-3))
    cycle = cycle[...,1:].masked_fill(~deck.bool() | ~good[...,None],-1)
    elx = _f(u,100,30)
    elx_valid = (u[...,100]&65536!=0)&(elx>=0)&(elx<=15)&(elx==elx.round())
    return dict(bv_deck=deck,bv_valid=good,bv_cycle=cycle,
                bv_elixir=torch.where(elx_valid,elx,-1).to(torch.int8))


def _learners(x, rows):
    return torch.cat((x,x[...,:rows-x.size(2)]),2)


def _future(x,h):
    # h is measured in decisions of the same bank. Never wrap a rollout tail.
    target = torch.zeros_like(x)
    target[:,:-2*h] = x[:,2*h:]
    return target


def _paths(batch, u):
    valid = batch.learner_valid & ((u[...,0]&65536)!=0)
    links = _learners(batch.transition_mask & ~batch.dones,u.size(2))
    eid,idx = (_learners(v,u.size(2)) for v in (batch.episode_id,batch.decision_index))
    tick = u[...,177]
    # Count broken edges in [k,k+h). tick==0 is a legitimate delayed opening.
    edge = (valid & links & _future(valid,1) & (_future(eid,1)==eid)
            & (_future(idx,1)==idx+1) & (_future(tick,1)==tick+5))
    if batch.reset_before is not None:
        edge &= ~_future(batch.reset_before,1)
    path = torch.ones_like(edge)
    paths = []
    for _ in range(max(wm.HORIZONS)):
        path = edge & _future(path,1)
        paths.append(path)
    return paths


def valid_horizons(batch, u):
    paths = _paths(batch,u)
    return torch.stack([paths[h-1] for h in wm.HORIZONS+wm.BOARD_HORIZONS],-1)


def visible(u):
    """Current occupancy, approximate visible HP+shield by side, enemy class and lane."""
    shape = u.shape[:-1]
    hdr = u[...,40:88]
    xy = u[...,192:240]
    x,y = xy&65535,(xy>>16)&65535
    tokens = torch.arange(40,88,device=u.device)
    def f(i):
        return _f(u,tokens,i)
    live = (hdr&65536!=0)&(x<=18000)&(y<=32000)
    enemy = (f(0)==0).long()
    unit = live & (f(9)==1)
    tower = f(12)==1
    cell = (9*(y//2000).clamp_max(15)+(x-(x>9000).int())//2000).long().clamp(0,143)
    hp = (torch.expm1(10*f(6))+torch.expm1(10*f(8))).round().clamp(0,100000)
    # Towers use the exact public integer HP, in the same six self-relative slots.
    hp[...,:6] = u[...,179:185].float() + torch.expm1(10*f(8)[...,:6]).round()
    total = u.new_zeros((*shape,288))
    total.scatter_add_(-1,cell*2+enemy,torch.where(unit,hp,0.).int())
    occ = u.new_zeros((*shape,576))
    occ.scatter_add_(-1,cell*4+enemy*2+(f(14)==1).long(),(unit & ~tower & (hp>0)).int())
    event = live & enemy.bool() & ((unit & ~tower) | (f(10)==1))
    code = (hdr&65535)-256
    cls = torch.where(event,code,0)
    lane = (x>9000).int()
    return occ.bool().unflatten(-1,(144,4)),total.unflatten(-1,(144,2)),cls,lane


def arrivals(cls,lane):
    # A multiset difference discards movement and entity-slot permutations.
    # Assign the lane with an increased count when a class gained visible members.
    result = torch.zeros_like(cls,dtype=torch.int16)
    order = torch.arange(cls.size(-1),device=cls.device)
    previous_slot = order[:,None]>order[None,:]
    for t in range(2,cls.size(1),8):
        now = cls[:,t:t+8]
        old = cls[:,t-2:t-2+now.size(1)]
        side = lane[:,t:t+8]
        before = lane[:,t-2:t-2+now.size(1)]
        a = now[...,None]==now[...,None,:]
        b = now[...,None]==old[...,None,:]
        gain = a.sum(-1)>b.sum(-1)
        same_lane = a & (side[...,None]==side[...,None,:])
        gain &= same_lane.sum(-1) > (b & (side[...,None]==before[...,None,:])).sum(-1)
        # One positive per new class/lane, even for large groups of the same unit.
        gain &= ~(same_lane & previous_slot).any(-1)
        result[:,t:t+8] = torch.where(gain & (now!=0),now+side*wm.ENTITY_CLASSES,0).short()
    return result


def _window(actions, allowed):
    window = torch.stack([actions]+[_future(actions,h) for h in range(1,max(wm.HORIZONS))],-2)
    return window.masked_fill_(~allowed[...,None],0)


@torch.no_grad()
def public_targets(batch, both=False):
    # Deliberately separate from Critic packets, rewards and private label builders.
    l = batch.actions.size(2)
    u = batch.packed[:,:,:l]
    paths = _paths(batch,u)
    allowed = torch.stack(paths,-1)
    mask = torch.stack([paths[h-1] for h in wm.HORIZONS+wm.BOARD_HORIZONS],-1)
    occ,hp,cls,lane = visible(u)
    changes = arrivals(cls,lane)
    self_echo = action_echo(u,batch.actions)
    out = dict(wm_valid=mask,wm_self=_window(self_echo[...,[0,1,5,2]].short(),allowed),
               wm_occ=torch.stack([_future(occ,h) for h in wm.BOARD_HORIZONS],3),
               visible_hp_delta=torch.stack([(_future(hp,h)-hp).float()/1000
                                              for h in wm.BOARD_HORIZONS],3),
               wm_arrivals=_future(changes,2))
    for key in ('wm_occ','visible_hp_delta'):
        out[key].masked_fill_(~mask[...,len(wm.HORIZONS):,None,None],0)
    out['wm_arrivals'].masked_fill_(~mask[...,0,None],0)
    if both:
        intent = rotate_intents(batch.packed,batch.both_actions)
        out['wm_opp'] = _window(opposite(intent,l).short(),allowed)
    return out


@torch.no_grad()
def teacher_targets(teacher, actor):
    targets = wm.encode_targets(teacher,actor['packed'])
    z = torch.stack([_future(targets,h) for h in wm.HORIZONS],3)
    actor['wm_z'] = z.masked_fill_(~actor['wm_valid'][...,:len(wm.HORIZONS),None],0)


def labels(batch,mode):
    out = public_targets(batch,mode=='spr_both') if mode in wm.SPR else {}
    if mode in wm.BELIEF:
        out.update(belief_labels(batch.critic_packed,rows=batch.actions.size(2)))
    return out


def extra_counts(data,idx):
    def take(key):
        return data[key][idx] if isinstance(idx,tuple) else data[key].index_select(1,idx)
    valid = take('valid')
    counts = []
    if 'bv_cycle' in data:
        counts += [valid & take('bv_valid'),valid[...,None] & (take('bv_cycle')>=0),
                   valid & (take('bv_elixir')>=0)]
    if 'wm_valid' in data:
        mask = take('wm_valid') & valid[...,None]
        counts += [mask[...,:4],mask[...,4:],mask[...,0],
                   mask[...,0] & (take('wm_arrivals')>0).any(-1)]
    return torch.stack([m.sum(dtype=torch.float32) for m in counts])


def loss(actor, out, b, counts, weights):
    p = actor.p
    valid = b['valid']
    n = iter(counts.unbind())
    terms = {}
    total = out.act.new_zeros(())
    if 'bv_cycle' in b:
        deck,cycle,elixir = wm.belief_logits(p,out.features['decision'][:,0])
        dn,cn,en = next(n),next(n),next(n)
        mask = valid & b['bv_valid']
        truth = b['bv_deck'].float()
        d = mean(bce(deck,truth,14.5).mean(-1),mask,dn)
        c = b['bv_cycle'].long()
        ce = cross_entropy(cycle,c.clamp_min(0))
        cyc = mean(ce,valid[:,None] & (c>=0),cn)
        y = b['bv_elixir'].long()
        elx = mean(cross_entropy(elixir,y.clamp_min(0)),valid & (y>=0),en)
        with torch.no_grad():
            hits = truth.gather(1,deck.topk(8,1).indices).sum(1)
            terms.update(recall_at_8=mean(hits/8,mask,dn),precision_at_8=mean(hits/8,mask,dn),
                         deck_exact=mean((hits==8).float(),mask,dn),
                         cycle_acc=mean((cycle.argmax(-1)==c).float(),valid[:,None] & (c>=0),cn))
        terms.update(deck_bce=d,cycle_ce=cyc,elixir_ce=elx)
        total = total + weights['belief_v2_weight']*(.08*d+.08*cyc+.04*elx)
    if 'wm_valid' in b:
        z,cells,event,arrival = wm.predict(p,out.features,b)
        mask = b['wm_valid'] & valid[:,None]
        spr = mean(2-2*F.cosine_similarity(z,b['wm_z'].detach(),dim=-1),mask[:,:4],next(n))
        physical = next(n)
        occ = mean(bce(cells[...,:4],b['wm_occ'],12.).mean((-2,-1)),mask[:,4:],physical)
        hp = F.smooth_l1_loss(cells[...,4:],b['visible_hp_delta'],reduction='none')
        hp = mean(hp.mean((-2,-1)),mask[:,4:],physical)
        codes = b['wm_arrivals'].long()
        exists = (codes>0).any(-1)
        new = mean(bce(arrival,exists,4.),mask[:,0],next(n))
        # Average log probability of the new class/lane pairs in each frame.
        scores = -event.log_softmax(-1).gather(1,codes)
        logp = ((codes>0)*scores).sum(-1)/(codes>0).sum(-1).clamp_min(1)
        event_ce = mean(logp,mask[:,0] & exists,next(n))
        terms.update(spr=spr,pub_spatial=occ,visible_hp_delta=hp,arrival=new,event_ce=event_ce)
        total = total + weights['spr_weight']*spr + weights['pub_hp_weight']*hp
        total = total + weights['pub_spatial_weight']*(occ+.1*(new+event_ce))
    return total,terms
