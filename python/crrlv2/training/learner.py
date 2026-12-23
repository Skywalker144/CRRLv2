"""Single-device implementation of the four-shard CR-Clean optimizer transactions."""
from copy import deepcopy
import random
from time import perf_counter
from contextlib import nullcontext

import numpy as np
import torch

from . import ppo, ppg, sequences
from ..models import world_model as wm
from .schedules import training_schedule, thinking_depth, option_entropy
from ..models.primitives import precision, BF16


def seed_for(seed, purpose):
    return int(np.random.SeedSequence([int(seed), purpose]).generate_state(1, dtype=np.uint64)[0])


def normalize_advantages(adv, free):
    count = free.float().sum()
    den = count.clamp_min(1.)
    mu = torch.where(free, adv, 0.).sum()/den
    centered = torch.where(free, adv-mu, 0.)
    sd = (centered.square().sum()/den).sqrt()
    return (centered/sd.clamp_min(.02)).detach(), torch.stack((count, mu, sd))


def finite(arrays):
    return torch.stack([x.detach().abs().amax() for x in arrays]).isfinite().all()


def host_params(model):
    return {k: p.detach().cpu().numpy() for k, p in model.p.items()}


def load_params(model, tree):
    model.p.load_state_dict({k: torch.from_numpy(v) for k, v in tree.items()})


class AdamW:
    """Dense FP32 AdamW, including zero gradients on inactive AUX heads as in JAX."""
    def __init__(self, model, anci_lr_mult=1.):
        self.model = model
        self.anci_lr_mult = anci_lr_mult
        self.anci_slices = []
        if anci_lr_mult != 1.:
            offset = 0
            for name,p in model.named_parameters():
                if name in ('p.anci/tile','p.anci/card'):
                    self.anci_slices.append(slice(offset,offset+p.numel()))
                offset += p.numel()
            if len(self.anci_slices)!=2:
                raise ValueError("ANCI multiplier requires both output projections")
        self.m = torch.zeros_like(self.vector())
        self.v = torch.zeros_like(self.m)
        self.t = 0

    def vector(self):
        return torch.nn.utils.parameters_to_vector(self.model.parameters()).detach()

    @torch.no_grad()
    def set_vector(self, data):
        for p, vec in self.parts(data):
            p.copy_(vec)

    def parts(self, data):
        for p, v in zip(self.model.parameters(), data.split([x.numel() for x in self.model.parameters()])):
            yield p, v.view_as(p)

    def state_dict(self, params=True):
        tree = dict(t=np.asarray(self.t, np.int32))
        for key in ('m', 'v'):
            flat = getattr(self, key).cpu()
            tree[key] = {k: x.numpy() for k, (_, x) in zip(self.model.p, self.parts(flat))}
        if params:
            tree['p'] = host_params(self.model)
        return tree

    def load_state_dict(self, state):
        self.t = int(state['t'])
        if 'p' in state:
            load_params(self.model, state['p'])
        for key in ('m', 'v'):
            arrays = state[key]
            if set(arrays) != set(self.model.p):
                raise ValueError('optimizer keys changed')
            for k, (_, part) in zip(self.model.p, self.parts(getattr(self, key))):
                if arrays[k].shape != part.shape or arrays[k].dtype != np.float32:
                    raise ValueError('optimizer tensor layout changed')
                part.copy_(torch.from_numpy(arrays[k]))

    @torch.no_grad()
    def step(self, lr):
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                       for p in self.model.parameters()])
        norm = g.norm()
        g.mul_((2./norm.clamp_min(1.e-12)).clamp_max(1.))
        self.t += 1
        self.m.mul_(.9).add_(g, alpha=.1)
        self.v.mul_(.99).addcmul_(g, g, value=.01)
        bc1 = 1.-np.float32(.9)**np.float32(self.t)
        bc2 = 1.-np.float32(.99)**np.float32(self.t)
        direction = (self.m/float(bc1))/((self.v/float(bc2)).sqrt()+1.e-7)
        p = self.vector()
        direction.add_(p, alpha=1.e-4)
        for span in self.anci_slices:
            direction[span].mul_(self.anci_lr_mult)
        p.sub_(direction, alpha=float(lr))
        self.set_vector(p)
        return norm, finite((norm, p, self.m, self.v))


def random_state():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state())


def restore_random(state):
    py, np_state, cpu, gpu = state
    random.setstate(py)
    np.random.set_state(np_state)
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(gpu)


class Transaction:
    def __init__(self, learner, phase):
        self.owner, self.phase = learner, phase
        self.opt = learner.optimizers[phase]
        self.reference = None
        if phase != 'critic' and learner.magnet == 'rnad':
            self.reference = [w.detach().clone() for w in learner.ema.parameters()]
        self.spr = None
        if phase != 'critic' and learner.spr_ema is not None:
            self.spr = {k:v.clone() for k,v in learner.spr_ema.items()}
        self.saved = (self.opt.vector(), self.opt.m.clone(), self.opt.v.clone(), self.opt.t)
        self.rng = learner.rng, learner.critic_rng, random_state()

    def reject(self, nonfinite):
        p, self.opt.m, self.opt.v, self.opt.t = self.saved
        self.opt.set_vector(p)
        if self.reference is not None:
            torch._foreach_copy_(list(self.owner.ema.parameters()), self.reference)
        if self.spr is not None:
            for k,v in self.spr.items():
                self.owner.spr_ema[k].copy_(v)
        self.opt.model.zero_grad(set_to_none=True)
        self.owner.rng, self.owner.critic_rng, state = self.rng
        restore_random(state)
        self.owner.rollbacks[self.phase] += 1
        self.owner.rollbacks['nonfinite'] += int(nonfinite)


def _records(rows):
    if not rows:
        return {}
    # Loss terms describe the average optimizer step. Conditional diagnostics
    # are population means and need the corresponding per-step sample counts.
    means = {k: np.mean([s[k] for s in rows], axis=0).tolist() for k in rows[0]
             if k not in ('ev_sums', 'signal', 'good')}
    for k, index in (('h_gate', ppo.FREE), ('h_opt', ppo.MULTI_OPT), ('h_tile', ppo.MULTI_TILE),
                     ('h_chosen', ppo.CHOSEN_MULTI), ('online_long', 3), ('replay_long', 4),
                     ('online_wdl', 5), ('replay_wdl', 6)):
        if k in means:
            total = sum(r['counts'][index] for r in rows)
            means[k] = sum(r[k]*r['counts'][index] for r in rows)/max(total, 1.)
    if 'ev_sums' in rows[0]:
        n, y, y2, e, e2 = np.sum([r['ev_sums'] for r in rows], axis=0, dtype=np.float64)
        ev = 1.-max(e2/n-(e/n)**2, 0.)/max(y2/n-(y/n)**2, 1.e-6) if n else 0.
        means['online_ev' if 'online_long' in means else 'actor_val_ev'] = float(ev)
    return means


def _macro(data, q, phase):
    if phase == 'critic':
        keys = ('valid', 'short_valid', 'wdl_valid', 'is_replay')
    else:
        keys = ('packed', 'actions', 'valid')
        if phase == 'ppg' and 'wdl_valid' in data:
            keys += ('wdl_valid', 'delta_valid', 'spatial_valid')
            if 'belief_valid' in data:
                keys += ('belief_valid',)
    idx = q.index if isinstance(q,sequences.SeatShard) else torch.as_tensor(q, device=data['valid'].device)
    b = {}
    for key in keys:
        x = data[key][...,:177] if key=='packed' and 'sequences' in data else data[key]
        b[key] = x[idx] if isinstance(idx,tuple) else x.index_select(1,idx)
    return ppo.critic_counts(b) if phase == 'critic' else ppo.actor_counts(b, phase == 'ppg' and 'wdl_valid' in b)


def microbatches(data, q, size):
    """Gather only the ticks needed for a chunk, preserving tick/shard/seat order."""
    if 'sequences' in data:
        yield from sequences.microbatches(data,q,size)
        return
    c, _, e = data['valid'].shape
    width = max(1, size//(c*e))
    for i in range(0, len(q), width):
        ticks = q[i:i+width]
        if len(ticks) == 1:
            tick = {k: v[:, int(ticks[0])].flatten(0, 1) for k, v in data.items()}
        else:
            ix = torch.as_tensor(ticks, device=data['valid'].device)
            tick = {k: v.transpose(0, 1).index_select(0, ix).flatten(0, 2) for k, v in data.items()}
        for start in range(0, len(tick['valid']), size):
            yield {k: v[start:start+size] for k, v in tick.items()}


class Learner:
    def __init__(self, actor, critic, *, seed=642, macro_ticks=16, total_frames=6_000_000_000,
                 lr_scale=1., anci_lr_mult=1., anci_diagnostics=False, critic_epochs=1, ppg_every=None, actor_micro=384,
                 critic_micro=512, magnet='none', alpha=.01, decay=.99, compile=False,
                 cuda_graphs=False, fast_embedding=False, refresh_updates=50,
                 think_loops_mode='fixed', think_loops_max=None, think_loops_eval=None,
                 aux_mode='legacy', aux_phase='ppg',
                 spr_ema_decay=.99, spr_weight=.25, pub_spatial_weight=.20,
                 pub_hp_weight=.10, belief_v2_weight=1.,
                 seq_len=16, schedule_options=None, ppo_options=None, ppg_options=None,
                 critic_options=None, ppo_limits=ppo.KL_LIMITS, ppg_limits=ppg.KL_LIMITS,
                 critic_lr_mult=2., ppo_aux_weight=.1, gate_entropy_beta=0., opt_entropy_beta=0.,
                 opt_entropy_floor=0., opt_entropy_decay_start=0, opt_entropy_decay_end=0,
                 opt_entropy_mode='legacy'):
        self.schedule_options = schedule_options or {}
        self.ppo_limits, self.ppg_limits = ppo_limits, ppg_limits
        self.critic_lr_mult, self.ppo_aux_weight = critic_lr_mult, ppo_aux_weight
        self.critic_options = critic_options or {}
        self.ppg_options = ppg_options or {}
        self.aux_mode, self.aux_phase = aux_mode, aux_phase
        self.aux_weights = dict(spr_weight=spr_weight, pub_spatial_weight=pub_spatial_weight,
                                pub_hp_weight=pub_hp_weight, belief_v2_weight=belief_v2_weight)
        self.spr_decay, self.spr_ema = spr_ema_decay, None
        if aux_mode != 'legacy' or getattr(actor,'aux_mode','legacy') != 'legacy':
            wm.install(actor,aux_mode,seed)
        if aux_mode in wm.SPR:
            self.spr_ema = {k:actor.p[k].detach().clone() for k in wm.TEACHER}
        self.opt_schedule = (opt_entropy_beta,opt_entropy_floor,opt_entropy_decay_start,opt_entropy_decay_end)
        self.scheduled_opt = opt_entropy_decay_end > 0
        self.loss_options = dict(ppo_options or {},
                                 gate_entropy_beta=gate_entropy_beta, opt_entropy_beta=opt_entropy_beta,
                                 opt_entropy_mode=opt_entropy_mode)
        self.actor, self.critic = actor, critic
        self.thinking = None
        if hasattr(actor,'think_loops_max'):
            if think_loops_max is None:
                think_loops_max = actor.think_loops_max
            if think_loops_eval is None:
                think_loops_eval = actor.think_loops_eval
            self.thinking = seed,think_loops_mode,think_loops_max
            actor.think_loops_max = think_loops_max
            actor.think_loops_eval = think_loops_eval
        self.seq_len = seq_len
        self.compile = compile
        actor.fast_embedding = critic.fast_embedding = fast_embedding
        self.graphs = None
        if cuda_graphs:
            from .graphs import ActorGraphs
            if compile or not next(actor.parameters()).is_cuda:
                raise ValueError('CUDA graphs require an eager CUDA actor')
            self.graphs = ActorGraphs(actor)
        # Keep parameter ownership, snapshot copies, RNG and optimizer transactions eager.
        self.train_actor = torch.compile(actor, dynamic=False, fullgraph=True) if compile else actor
        self.train_critic = torch.compile(critic, dynamic=False, fullgraph=True) if compile else critic
        self.K, self.total_frames, self.lr_scale = macro_ticks, total_frames, lr_scale
        self.epochs, self.ppg_every = critic_epochs, ppg_every
        self.micro = dict(ppo=actor_micro, ppg=actor_micro, critic=critic_micro)
        self.anci_diagnostics = anci_diagnostics
        self.actor_ppo_opt = AdamW(actor,anci_lr_mult)
        self.actor_ppg_opt = AdamW(actor,anci_lr_mult)
        self.critic_opt = AdamW(critic)
        self.optimizers = dict(ppo=self.actor_ppo_opt, ppg=self.actor_ppg_opt, critic=self.critic_opt)
        self.rng, self.critic_rng = seed, seed_for(seed, 20)
        self.frames = self.update_index = 0
        self.rollbacks = dict(ppo=0, ppg=0, critic=0, nonfinite=0)
        if magnet not in ('none', 'emagnet_fwd', 'rnad') or type(refresh_updates) is not int or refresh_updates < 1:
            raise ValueError('Invalid magnet or refresh period')
        if not alpha:
            magnet = 'none'
        self.magnet, self.refresh_updates = magnet, refresh_updates
        self.ema = None if magnet == 'none' else deepcopy(actor).eval().requires_grad_(False)
        self.alpha, self.decay = alpha, decay

    @torch.no_grad()
    def _refresh_reference(self):
        # Called after all transactions, using the completed update count. Keep
        # storage addresses stable for already captured forward KL graphs.
        if self.magnet != 'rnad' or not self.update_index or self.update_index % self.refresh_updates:
            return False
        torch._foreach_copy_(list(self.ema.parameters()),list(self.actor.parameters()))
        return True

    @torch.no_grad()
    def _spr_commit(self):
        if self.spr_ema is not None:
            for k,v in self.spr_ema.items():
                v.lerp_(self.actor.p[k],1-self.spr_decay)

    def next_depth(self):
        if self.thinking is not None:
            seed,mode,maximum = self.thinking
            return thinking_depth(seed,self.update_index+1,mode,maximum)

    def schedule(self):
        sch = training_schedule(self.update_index, self.frames, self.total_frames, **self.schedule_options)
        sch['lr'] *= self.lr_scale
        if self.scheduled_opt:
            sch['beta_opt'] = option_entropy(self.update_index+1,*self.opt_schedule)
        if self.thinking is not None:
            sch['think_loops'] = self.next_depth()
        if self.ppg_every:
            sch['ppg_every'] = self.ppg_every
        return sch

    def need_aux(self):
        if (self.update_index+1) % self.schedule()['ppg_every']:
            return False
        # A zero loss would still advance AdamW and decay the policy.
        if self.aux_mode == 'legacy' and self.ppg_options:
            return any(v for k, v in self.ppg_options.items() if not k.endswith('_pos_weight'))
        return True

    def state_dict(self):
        state = dict(actor=self.actor_ppo_opt.state_dict(), critic=self.critic_opt.state_dict(),
                     ppg_opt=self.actor_ppg_opt.state_dict(False), rng=self.rng, critic_rng=self.critic_rng,
                     frames=self.frames, update=self.update_index, rollbacks=dict(self.rollbacks),
                     schedule=self.schedule())
        if self.spr_ema is not None:
            state['spr_ema'] = {k:v.cpu().numpy().copy() for k,v in self.spr_ema.items()}
        if self.ema is not None:
            state['ema'] = host_params(self.ema)
        if self.magnet == 'rnad':
            # On CPU host_params may alias a live frozen reference.
            state['ema'] = {k:v.copy() for k,v in state['ema'].items()}
            state['rnad_refresh_updates'] = self.refresh_updates
        return state

    def load_state_dict(self, state):
        expected = self.refresh_updates if self.magnet == 'rnad' else None
        if state.get('rnad_refresh_updates') != expected:
            raise ValueError('Magnet reference schedule mismatch')
        if self.magnet == 'rnad':
            anchor = state.get('ema',{})
            if (set(anchor) != set(self.ema.p) or any(
                    v.dtype != np.float32 or v.shape != self.ema.p[k].shape or not np.isfinite(v).all()
                    for k,v in anchor.items())):
                raise ValueError('Invalid periodic reference')
        self.actor_ppo_opt.load_state_dict(state['actor'])
        self.actor_ppg_opt.load_state_dict(state['ppg_opt'])
        self.critic_opt.load_state_dict(state['critic'])
        self.frames, self.update_index = state['frames'], state['update']
        self.rng, self.critic_rng = state['rng'], state['critic_rng']
        self.rollbacks = dict(state['rollbacks'])
        if self.ema is not None:
            load_params(self.ema, state['ema'])
        if self.spr_ema is not None:
            source = state['spr_ema']
            if set(source) != set(self.spr_ema):
                raise ValueError('SPR target keys changed')
            for k,v in self.spr_ema.items():
                a = source[k]
                if a.dtype != np.float32 or a.shape != v.shape or not np.isfinite(a).all():
                    raise ValueError('Invalid SPR target')
                v.copy_(torch.from_numpy(a))
        if state['schedule'] != self.schedule():
            raise ValueError('schedule mismatch')

    @torch.no_grad()
    def _evaluate(self, model, b):
        def evaluate(batch):
            out = sequences.forward(model,batch,False)
            masks = ppo.legal_masks(batch['packed'])
            return ppo.logps(out,*masks), masks
        if self.graphs is not None and model is self.actor:
            return self.graphs.evaluate(b,evaluate)
        return evaluate(b)

    @torch.no_grad()
    def _logp(self, model, b):
        lp,_ = self._evaluate(model,b)
        # A frozen anchor must outlive every replay, including final KL.
        if self.graphs is not None and model is self.actor:
            return tuple(t.clone() for t in lp)
        return lp

    @torch.no_grad()
    def _score(self, data, q):
        n = _macro(data, q, 'ppo')
        result = 0.
        for b in microbatches(data, q, self.micro['ppo']):
            lp, masks = self._evaluate(self.actor,b)
            _, k3 = ppo.policy_stats(lp,b,masks[0],n)
            result = result+torch.where(finite((*lp, b['old_logp'])), k3, torch.nan)
        return result.cpu().numpy()

    def _grad(self, phase, data, q, sch, anchors=None):
        with precision(BF16) if self.compile else nullcontext():
            return self._accumulate(phase, data, q, sch, anchors)

    def _backward(self, phase, b, n, beta_prior, beta_tile, anchor, beta_opt=None):
        if phase == 'critic':
            out = self.train_critic(b['u'])
            loss, terms = ppo.critic_loss(out, b, n, **self.critic_options)
            tensors = [out.long_51, out.short_51, out.wdl]
        else:
            out = sequences.forward(self.train_actor,b,True)
            tensors = [out.act, out.tile, out.aux_val, out.zloss_act, out.zloss_tile]
            if phase == 'ppo':
                ema = self._logp(self.ema, b) if self.ema is not None else None
                options = self.loss_options
                if self.scheduled_opt:
                    options = dict(options,opt_entropy_beta=beta_opt,use_opt_entropy=True)
                if not self.schedule_options.get('mana_prior_kl_weight', .04):
                    beta_prior = 0.
                loss, terms = ppo.ppo_loss(out, b, n, beta_prior, beta_tile,
                                           ema=ema, alpha=self.alpha, **options)
                tensors.extend((b['old_logp'], b['adv']))
            else:
                loss, terms = ppg.ppg_loss(out, b, n, anchor, aux_mode=self.aux_mode,
                                           **self.ppg_options)
                tensors.extend((out.aux_belief, out.aux_spatial, *anchor))
            if self.aux_mode != 'legacy' and self.aux_phase == phase:
                from .auxiliary import loss as auxiliary_loss
                base = 10 if phase=='ppg' and 'wdl_valid' in b else 7
                extra, info = auxiliary_loss(self.actor,out,b,n[base:],self.aux_weights)
                # PPO is deliberately lighter. The surrogate and its ratio are untouched.
                loss = loss + extra*(self.ppo_aux_weight if phase=='ppo' else 1.)
                terms.update(info,aux_loss=extra)
        ok = finite(tensors)
        loss.backward()
        return ok, {k:x.detach() for k,x in dict(terms,loss=loss).items()}

    def _accumulate(self, phase, data, q, sch, anchors):
        opt = self.optimizers[phase]
        n = _macro(data, q, phase)
        if self.aux_mode != 'legacy' and phase == self.aux_phase:
            from . import auxiliary
            if self.spr_ema is not None and 'wm_z' not in data:
                auxiliary.teacher_targets(self.spr_ema,data)
            idx = q.index if isinstance(q,sequences.SeatShard) else torch.as_tensor(q,device=n.device)
            n = torch.cat((n,auxiliary.extra_counts(data,idx)))
        opt.model.zero_grad(set_to_none=True)
        if not bool(n[ppo.VALID if phase == "ppg" else 0]):
            return dict(good=True, signal=False)
        stats = {}
        ok = torch.ones((), dtype=torch.bool, device=n.device)
        graph = self.graphs if phase != 'critic' else None
        if graph is not None and not graph.begin():
            graph = None
        rates = (sch['beta_prior'], sch['beta_tile']) if phase == 'ppo' else (0., 0.)
        dynamic = self.scheduled_opt and phase == 'ppo'
        if graph is not None:
            betas = n.new_tensor((*rates,sch['beta_opt']) if dynamic else rates)
            def captured(batch):
                anchor = (batch['ref_act'],batch['ref_tile']) if phase=='ppg' else None
                if dynamic:
                    prior,tile,opt_beta = batch['betas'].unbind()
                    return self._backward(phase,batch,batch['counts'],prior,tile,anchor,opt_beta)
                prior,tile = batch['betas'].unbind() if phase=='ppo' else (0.,0.)
                return self._backward(phase,batch,batch['counts'],prior,tile,anchor)
        for i, b in enumerate(microbatches(data, q, self.micro[phase])):
            anchor = anchors[i] if anchors is not None else None
            result = None
            if graph is not None:
                result = graph.backward(phase,b,n,betas,anchor,i==0,captured)
            if result is None:
                result = self._backward(phase,b,n,*rates,anchor,sch.get('beta_opt'))
            good, values = result
            ok &= good
            for k,x in values.items():
                stats[k] = stats.get(k, 0.)+x
        norm, good = opt.step(sch['lr']*(self.critic_lr_mult if phase == 'critic' else 1))
        opt.model.zero_grad(set_to_none=True)
        signal = n[ppo.VALID if phase == 'ppg' else 0] > 0
        stats.update(grad_norm=norm, counts=n)
        good = good & ok & finite(stats.values())
        # One synchronization per candidate for all decisions and telemetry.
        stats.update(good=good.float(), signal=signal.float())
        flat = torch.cat([v.reshape(-1) for v in stats.values()]).cpu()
        parts = flat.split([v.numel() for v in stats.values()])
        result = {k: x.view(v.shape).tolist() for (k, v), x in zip(stats.items(), parts)}
        result.update(good=bool(result['good']), signal=bool(result['signal']))
        return result

    @torch.no_grad()
    def _anci_sample(self, data, q):
        # One matched microbatch per candidate, outside capture and autograd.
        b = next(microbatches(data,q,self.micro['ppo']))
        stats = {}
        sequences.forward(self.actor,b,False,residual_stats=stats)
        return stats

    def _ppo(self, data, groups, sch, metrics):
        records = []
        metrics['k3_pre'],metrics['k3_post'] = [],[]
        if self.anci_diagnostics:
            metrics['anci_candidates'] = []
        peak = np.zeros(3)
        for q in groups:
            tx = Transaction(self, 'ppo')
            if self.anci_diagnostics:
                before = self._anci_sample(data,q)['candidates']
            result = self._grad('ppo', data, q, sch)
            if not result['good']:
                tx.reject(True)
                break
            if not result['signal']:
                # A forced-WAIT macro has no candidate and advances no clock.
                continue
            k3 = np.asarray(result['k3'])
            if np.isfinite(k3).all() and np.all(k3 <= self.ppo_limits):
                post = self._score(data,q)
            else:
                post = None
            metrics['k3_pre'].append(k3.tolist() if np.isfinite(k3).all() else None)
            metrics['k3_post'].append(post.tolist() if post is not None and np.isfinite(post).all() else None)
            if post is not None:
                k3 = np.maximum(k3,post)
            if self.anci_diagnostics and np.isfinite(k3).all():
                after = self._anci_sample(data,q)
                kept = (before[...,None]==after['candidates'][...,None,:]).any(-1)
                count = (before>=0).sum().clamp_min(1)
                metrics['anci_candidates'].append(dict(
                    turnover=float(((before>=0)&~kept).sum()/count),
                    tile_rms=float((after['tile_sq']/count).sqrt())))
            if np.isfinite(k3).all():
                peak = np.maximum(peak, k3)
            if not np.isfinite(k3).all() or np.any(k3 > self.ppo_limits):
                if np.isfinite(k3).all():
                    metrics['ppo_rejected_k3'] = k3.tolist()
                tx.reject(not np.isfinite(k3).all())
                break
            self._spr_commit()
            result['k3'] = k3.tolist()
            self.rng = seed_for(self.rng, 11)
            if self.magnet == 'emagnet_fwd':
                with torch.no_grad():
                    torch._foreach_lerp_(list(self.ema.parameters()), list(self.actor.parameters()), 1-self.decay)
            records.append(result)
        metrics['actor_steps'] = len(records)
        metrics['ppo'] = _records(records)
        metrics['k3_max'] = peak.tolist()

    @torch.no_grad()
    def _anchors(self, data, groups):
        return [[self._logp(self.actor, b) for b in microbatches(data, q, self.micro['ppg'])]
                for q in groups]

    @torch.no_grad()
    def _post_kl(self, data, groups, anchors):
        total = count = 0.
        for q, reference in zip(groups, anchors):
            for b, anchor in zip(microbatches(data, q, self.micro['ppg']), reference):
                lp, masks = self._evaluate(self.actor,b)
                sums, n = ppg.ppg_kl_sums(anchor,lp,*masks,b['valid'])
                total = total+torch.where(finite((*lp, *anchor)), sums.double(), torch.nan)
                count = count+n
        return (total/count.clamp_min(1.)).cpu().numpy()

    def _ppg(self, data, groups, sch, metrics):
        tx = Transaction(self, 'ppg')
        metrics['ppg_attempted'] = True
        anchors = self._anchors(data, groups)
        records = []
        for q, reference in zip(groups, anchors):
            result = self._grad('ppg', data, q, sch, reference)
            if not result['good']:
                tx.reject(True)
                return
            if result['signal']:
                self._spr_commit()
                self.rng = seed_for(self.rng, 12)
                records.append(result)
        kl = self._post_kl(data, groups, anchors)
        if not np.isfinite(kl).all():
            tx.reject(True)
            return
        metrics['ppg_kl_heads'] = kl.tolist()
        metrics['ppg_kl'] = float(self.ppg_options.get('ppg_action_kl_weight', 1.)*kl[0]
                                  + self.ppg_options.get('ppg_tile_kl_weight', .5)*kl[1])
        metrics['ppg'] = _records(records)
        if np.any(kl > self.ppg_limits):
            tx.reject(False)
            return
        metrics['ppg_steps'] = len(records)

    def _critic(self, data, sch, metrics):
        tx = Transaction(self, 'critic')
        records = []
        base = np.arange(data['valid'].size(1)).reshape(-1, self.K//2)
        for _ in range(self.epochs):
            rng = np.random.default_rng(seed_for(self.critic_rng, 20))
            for group in rng.permutation(base):
                result = self._grad('critic', data, rng.permutation(group), sch)
                if not result['good']:
                    tx.reject(True)
                    return
                if result['signal']:
                    self.critic_rng = seed_for(self.critic_rng, 21)
                    records.append(result)
        metrics['critic_steps'] = len(records)
        metrics['critic'] = _records(records)

    def update(self, actor, critic):
        c, t, _ = actor['valid'].shape
        if c != 4 or t % self.K:
            raise ValueError('Incomplete four-shard macro')
        sch = self.schedule()
        if getattr(actor.get('sequences'),'think_loops',None) != sch.get('think_loops'):
            raise ValueError('Rollout think_loops differs from the learner update')
        before = self.rollbacks.copy()
        metrics = dict(actor_steps=0, ppg_steps=0, critic_steps=0, ppg_attempted=False,
                       ppg_kl_heads=[0., 0.], **sch)
        if 'beta_opt' not in metrics and self.loss_options['opt_entropy_beta']:
            metrics['beta_opt'] = self.loss_options['opt_entropy_beta']
        torch.cuda.synchronize()
        start = perf_counter()
        # pack_v4 sets each card bit only after filtering even-footprint cells.
        # capi_v4_worker also flags any slot/mask inconsistency as a fault.
        free = actor['valid'] & ((actor['packed'][..., 176] & 63) != 0)
        actor['adv'], moments = normalize_advantages(actor['adv'], free)
        metrics['adv_moments'] = moments.tolist()
        rng = np.random.default_rng(seed_for(self.rng, 10))
        # Separate target dictionaries once per update. In particular PPO's graph
        # signature is constant across PPG boundaries and never stages PPG labels.
        policy_data = auxiliary_data = actor
        if self.aux_mode != 'legacy':
            keys = ('packed','oracle','actions','old_logp','valid','adv','g','sequences')
            policy_data = {k:actor[k] for k in keys if k in actor}
            if self.aux_phase=='ppo':
                for k,v in actor.items():
                    if k.startswith(('wm_','bv_')) or k=='visible_hp_delta':
                        policy_data[k] = v
                auxiliary_data = {k:v for k,v in actor.items() if k not in policy_data or k in keys}
        if 'sequences' in actor:
            if min(t//2,actor['sequences'].length) != min(t//2,self.seq_len):
                raise ValueError('Collector and learner sequence lengths differ')
            groups = sequences.groups(t,self.K,actor['sequences'].length,rng,actor['sequences'])
            probe = self._score(policy_data, groups[0])
        else:
            groups = [rng.permutation(g) for g in rng.permutation(np.arange(t).reshape(-1, self.K))]
            probe = self._score(actor, groups[0][:1])
        metrics['mb0_k3'] = probe.tolist() if np.isfinite(probe).all() else None
        if metrics['mb0_k3'] is None:
            self.rollbacks['ppo'] += 1
            self.rollbacks['nonfinite'] += 1
        else:
            self._ppo(policy_data, groups, sch, metrics)
        torch.cuda.synchronize()
        first = perf_counter()
        if self.need_aux() and metrics['actor_steps']:
            self._ppg(auxiliary_data, groups, sch, metrics)
        torch.cuda.synchronize()
        second = perf_counter()
        if not self.critic_options or any(self.critic_options.values()):
            self._critic(critic, sch, metrics)
        torch.cuda.synchronize()
        if self.aux_mode != 'legacy':
            metrics.update(aux_mode=self.aux_mode,aux_phase=self.aux_phase,
                           PrivStateAux=self.aux_mode in wm.BELIEF,
                           OppActionCond=self.aux_mode=='spr_both',
                           ppo_value_weight=self.loss_options.get('ppo_value_weight', .08),
                           ppg_value_weight=self.ppg_options.get('ppg_value_weight', 1.))
        metrics.update(ppo_s=first-start, ppg_s=second-first if metrics['ppg_attempted'] else 0.,
                       critic_s=perf_counter()-second)
        self.update_index += 1
        if self.magnet == 'rnad':
            metrics['rnad_refreshed'] = self._refresh_reference()
        self.frames += int(actor['valid'].sum())
        metrics.update(update=self.update_index, frames=self.frames,
                       rollback={k: v-before[k] for k, v in self.rollbacks.items()})
        return metrics
