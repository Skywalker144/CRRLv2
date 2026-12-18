"""Single-device implementation of the four-shard CR-Clean optimizer transactions."""
from copy import deepcopy
import random
from time import perf_counter
from contextlib import nullcontext

import numpy as np
import torch

from . import ppo, ppg
from .schedules import training_schedule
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
    def __init__(self, model):
        self.model = model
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
        p.sub_(direction.add_(p, alpha=1.e-4), alpha=float(lr))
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
        self.saved = (self.opt.vector(), self.opt.m.clone(), self.opt.v.clone(), self.opt.t)
        self.rng = learner.rng, learner.critic_rng, random_state()

    def reject(self, nonfinite):
        p, self.opt.m, self.opt.v, self.opt.t = self.saved
        self.opt.set_vector(p)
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
        if phase == 'ppg':
            keys += ('wdl_valid', 'delta_valid', 'spatial_valid')
    idx = torch.as_tensor(q, device=data['valid'].device)
    b = {k: data[k].index_select(1, idx) for k in keys}
    return ppo.critic_counts(b) if phase == 'critic' else ppo.actor_counts(b, phase == 'ppg')


def microbatches(data, q, size):
    """Gather only the ticks needed for a chunk, preserving tick/shard/seat order."""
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
                 lr_scale=1., critic_epochs=1, ppg_every=None, actor_micro=384,
                 critic_micro=512, magnet='none', alpha=.01, decay=.99, compile=False):
        self.actor, self.critic = actor, critic
        self.compile = compile
        # Keep parameter ownership, snapshot copies, RNG and optimizer transactions eager.
        self.train_actor = torch.compile(actor, dynamic=False, fullgraph=True) if compile else actor
        self.train_critic = torch.compile(critic, dynamic=False, fullgraph=True) if compile else critic
        self.K, self.total_frames, self.lr_scale = macro_ticks, total_frames, lr_scale
        self.epochs, self.ppg_every = critic_epochs, ppg_every
        self.micro = dict(ppo=actor_micro, ppg=actor_micro, critic=critic_micro)
        self.actor_ppo_opt = AdamW(actor)
        self.actor_ppg_opt = AdamW(actor)
        self.critic_opt = AdamW(critic)
        self.optimizers = dict(ppo=self.actor_ppo_opt, ppg=self.actor_ppg_opt, critic=self.critic_opt)
        self.rng, self.critic_rng = seed, seed_for(seed, 20)
        self.frames = self.update_index = 0
        self.rollbacks = dict(ppo=0, ppg=0, critic=0, nonfinite=0)
        if magnet not in ('none', 'emagnet_fwd'):
            raise ValueError(magnet)
        self.ema = None if magnet == 'none' else deepcopy(actor).eval().requires_grad_(False)
        self.alpha, self.decay = alpha, decay

    def schedule(self):
        sch = training_schedule(self.update_index, self.frames, self.total_frames)
        sch['lr'] *= self.lr_scale
        if self.ppg_every:
            sch['ppg_every'] = self.ppg_every
        return sch

    def need_aux(self):
        return (self.update_index+1) % self.schedule()['ppg_every'] == 0

    def state_dict(self):
        state = dict(actor=self.actor_ppo_opt.state_dict(), critic=self.critic_opt.state_dict(),
                     ppg_opt=self.actor_ppg_opt.state_dict(False), rng=self.rng, critic_rng=self.critic_rng,
                     frames=self.frames, update=self.update_index, rollbacks=dict(self.rollbacks),
                     schedule=self.schedule())
        if self.ema is not None:
            state['ema'] = host_params(self.ema)
        return state

    def load_state_dict(self, state):
        self.actor_ppo_opt.load_state_dict(state['actor'])
        self.actor_ppg_opt.load_state_dict(state['ppg_opt'])
        self.critic_opt.load_state_dict(state['critic'])
        self.frames, self.update_index = state['frames'], state['update']
        self.rng, self.critic_rng = state['rng'], state['critic_rng']
        self.rollbacks = dict(state['rollbacks'])
        if self.ema is not None:
            load_params(self.ema, state['ema'])
        if state['schedule'] != self.schedule():
            raise ValueError('schedule mismatch')

    @torch.no_grad()
    def _logp(self, model, b):
        out = model(b['packed'], b['oracle'], auxiliary=False)
        return ppo.logps(out, *ppo.legal_masks(b['packed']))

    @torch.no_grad()
    def _score(self, data, q):
        n = _macro(data, q, 'ppo')
        result = 0.
        for b in microbatches(data, q, self.micro['ppo']):
            lp = self._logp(self.actor, b)
            _, k3 = ppo.policy_stats(lp, b, ppo.legal_masks(b['packed'])[0], n)
            result = result+torch.where(finite((*lp, b['old_logp'])), k3, torch.nan)
        return result.cpu().numpy()

    def _grad(self, phase, data, q, sch, anchors=None):
        with precision(BF16) if self.compile else nullcontext():
            return self._accumulate(phase, data, q, sch, anchors)

    def _accumulate(self, phase, data, q, sch, anchors):
        opt = self.optimizers[phase]
        n = _macro(data, q, phase)
        opt.model.zero_grad(set_to_none=True)
        if not bool(n[ppo.VALID if phase == "ppg" else 0]):
            return dict(good=True, signal=False)
        stats = {}
        ok = torch.ones((), dtype=torch.bool, device=n.device)
        for i, b in enumerate(microbatches(data, q, self.micro[phase])):
            if phase == 'critic':
                out = self.train_critic(b['u'])
                loss, terms = ppo.critic_loss(out, b, n)
                tensors = [out.long_51, out.short_51, out.wdl]
            else:
                out = self.train_actor(b['packed'], b['oracle'], auxiliary=True)
                tensors = [out.act, out.tile, out.aux_val, out.zloss_act, out.zloss_tile]
                if phase == 'ppo':
                    ema = self._logp(self.ema, b) if self.ema is not None else None
                    loss, terms = ppo.ppo_loss(out, b, n, sch['beta_prior'], sch['beta_tile'],
                                               ema=ema, alpha=self.alpha)
                    tensors.extend((b['old_logp'], b['adv']))
                else:
                    loss, terms = ppg.ppg_loss(out, b, n, anchors[i])
                    tensors.extend((out.aux_belief, out.aux_spatial, *anchors[i]))
            ok &= finite(tensors)
            loss.backward()
            for k, x in dict(terms, loss=loss).items():
                stats[k] = stats.get(k, 0.)+x.detach()
            del out, loss, terms, tensors
        norm, good = opt.step(sch['lr']*(2 if phase == 'critic' else 1))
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

    def _ppo(self, data, groups, sch, metrics):
        records = []
        peak = np.zeros(3)
        for q in groups:
            tx = Transaction(self, 'ppo')
            result = self._grad('ppo', data, q, sch)
            if not result['good']:
                tx.reject(True)
                break
            if not result['signal']:
                # A forced-WAIT macro has no candidate and advances no clock.
                continue
            k3 = np.asarray(result['k3'])
            if np.isfinite(k3).all() and np.all(k3 <= ppo.KL_LIMITS):
                k3 = np.maximum(k3, self._score(data, q))
            if np.isfinite(k3).all():
                peak = np.maximum(peak, k3)
            if not np.isfinite(k3).all() or np.any(k3 > ppo.KL_LIMITS):
                if np.isfinite(k3).all():
                    metrics['ppo_rejected_k3'] = k3.tolist()
                tx.reject(not np.isfinite(k3).all())
                break
            result['k3'] = k3.tolist()
            self.rng = seed_for(self.rng, 11)
            if self.ema is not None:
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
                lp = self._logp(self.actor, b)
                sums, n = ppg.ppg_kl_sums(anchor, lp, *ppo.legal_masks(b['packed']), b['valid'])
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
                self.rng = seed_for(self.rng, 12)
                records.append(result)
        kl = self._post_kl(data, groups, anchors)
        if not np.isfinite(kl).all():
            tx.reject(True)
            return
        metrics['ppg_kl_heads'] = kl.tolist()
        metrics['ppg_kl'] = float(kl[0]+.5*kl[1])
        metrics['ppg'] = _records(records)
        if np.any(kl > ppg.KL_LIMITS):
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
        before = self.rollbacks.copy()
        metrics = dict(actor_steps=0, ppg_steps=0, critic_steps=0, ppg_attempted=False,
                       ppg_kl_heads=[0., 0.], **sch)
        torch.cuda.synchronize()
        start = perf_counter()
        # pack_v4 sets each card bit only after filtering even-footprint cells.
        # capi_v4_worker also flags any slot/mask inconsistency as a fault.
        free = actor['valid'] & ((actor['packed'][..., 176] & 63) != 0)
        actor['adv'], moments = normalize_advantages(actor['adv'], free)
        metrics['adv_moments'] = moments.tolist()
        rng = np.random.default_rng(seed_for(self.rng, 10))
        groups = [rng.permutation(g) for g in rng.permutation(np.arange(t).reshape(-1, self.K))]
        probe = self._score(actor, groups[0][:1])
        metrics['mb0_k3'] = probe.tolist() if np.isfinite(probe).all() else None
        if metrics['mb0_k3'] is None:
            self.rollbacks['ppo'] += 1
            self.rollbacks['nonfinite'] += 1
        else:
            self._ppo(actor, groups, sch, metrics)
        torch.cuda.synchronize()
        first = perf_counter()
        if self.need_aux() and metrics['actor_steps']:
            self._ppg(actor, groups, sch, metrics)
        torch.cuda.synchronize()
        second = perf_counter()
        self._critic(critic, sch, metrics)
        torch.cuda.synchronize()
        metrics.update(ppo_s=first-start, ppg_s=second-first if metrics['ppg_attempted'] else 0.,
                       critic_s=perf_counter()-second)
        self.update_index += 1
        self.frames += int(actor['valid'].sum())
        metrics.update(update=self.update_index, frames=self.frames,
                       rollback={k: v-before[k] for k, v in self.rollbacks.items()})
        return metrics
