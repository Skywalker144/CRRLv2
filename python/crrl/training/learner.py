"""Single-device implementation of the four-shard CR-Clean optimizer transactions."""
from copy import deepcopy
import random
from time import perf_counter
from contextlib import nullcontext

import numpy as np
import torch

from . import ppo, ppg, sequences, idm, dynamics
from ..models.registry import parameter_map, load_parameters
from .auxiliary import AUX_TASKS, AUX_WEIGHT_KEYS
from .schedules import TargetKL, training_schedule
from .ppg_window import Window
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
    return {k: p.detach().cpu().numpy() for k, p in parameter_map(model).items()}


def load_params(model, tree):
    load_parameters(model, tree)


class AdamW:
    """Dense FP32 AdamW, with phase-specific head ownership."""
    def __init__(self, model, *, enabled_aux=(), max_grad_norm=2., adam_beta1=.9, adam_beta2=.99,
                 adam_epsilon=1.e-7, adam_weight_decay=1.e-4):
        self.max_norm, self.eps, self.weight_decay = max_grad_norm, adam_epsilon, adam_weight_decay
        self.beta1, self.beta2 = adam_beta1, adam_beta2
        self.model = model
        self.keys = tuple(parameter_map(model))
        # A phase must not decay a head owned exclusively by the other optimizer.
        self.inactive = []
        offset = 0
        self.norm_end = None
        for name,p in parameter_map(model).items():
            # A head can be a single legacy tensor or a tree of named modules.
            if name.startswith(('aux/', 'aux.')) and name[4:].partition('.')[0] not in enabled_aux:
                self.inactive.append(slice(offset,offset+p.numel()))
                # The optional forecast is appended after all Legacy parameters.
                # Even trailing zeros change CUDA's reduction order for clipping.
                if name.startswith('aux.dynamics.') and self.norm_end is None:
                    self.norm_end = offset
            if self.norm_end is not None and not name.startswith('aux.dynamics.'):
                raise ValueError('Inactive forecast must be the final parameter group')
            offset += p.numel()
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
            tree[key] = {k: x.numpy() for k, (_, x) in zip(self.keys, self.parts(flat))}
        if params:
            tree['p'] = host_params(self.model)
        return tree

    def load_state_dict(self, state):
        self.t = int(state['t'])
        if 'p' in state:
            load_params(self.model, state['p'])
        for key in ('m', 'v'):
            arrays = state[key]
            if set(arrays) != set(self.keys):
                raise ValueError('optimizer keys changed')
            for k, (_, part) in zip(self.keys, self.parts(getattr(self, key))):
                if arrays[k].shape != part.shape or arrays[k].dtype != np.float32:
                    raise ValueError('optimizer tensor layout changed')
                part.copy_(torch.from_numpy(arrays[k]))

    @torch.no_grad()
    def step(self, lr):
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                       for p in self.model.parameters()])
        norm = g[:self.norm_end].norm()
        g.mul_((self.max_norm/norm.clamp_min(1.e-12)).clamp_max(1.))
        self.t += 1
        self.m.mul_(self.beta1).add_(g, alpha=1-self.beta1)
        self.v.mul_(self.beta2).addcmul_(g, g, value=1-self.beta2)
        bc1 = 1.-np.float32(self.beta1)**np.float32(self.t)
        bc2 = 1.-np.float32(self.beta2)**np.float32(self.t)
        direction = (self.m/float(bc1))/((self.v/float(bc2)).sqrt()+self.eps)
        p = self.vector()
        direction.add_(p, alpha=self.weight_decay)
        for span in self.inactive:
            direction[span].zero_()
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
             if k not in ('ev_sums', 'signal', 'good', 'card_kl_sums', 'clip_counts')}
    for k, index in (('clip_fraction',ppo.FREE), ('card_entropy',ppo.MULTI_CARD),
                     ('replay_brier',1), ('h_gate', ppo.FREE), ('h_opt', ppo.MULTI_OPT), ('h_tile', ppo.MULTI_TILE),
                     ('h_chosen', ppo.CHOSEN_MULTI), ('online_main',2), ('replay_main',3),
                     ('replay_win_loss',1), ('cycle_accuracy',ppo.CYCLE),
                     ('self_cycle_accuracy',ppo.SELF_CYCLE),
                     ('idm',ppo.IDM), ('idm_accuracy',ppo.IDM), ('idm_logp_gain',ppo.IDM),
                     ('dynamics',ppo.DYNAMICS), ('dynamics_copy',ppo.DYNAMICS), ('dynamics_linear',ppo.DYNAMICS),
                     ('deck_recall',ppo.BELIEF), ('elixir_mae',ppo.BELIEF)):
        if k in means:
            total = sum(r['counts'][index] for r in rows)
            means[k] = sum(r[k]*r['counts'][index] for r in rows)/total if total else None
    if 'dynamics' in means:
        for h in [key.removeprefix('dyn_sse_') for key in means if key.startswith('dyn_sse_')]:
            # Pool squared errors over valid pairs, not per-microbatch ratios.
            den = means.pop(f'dyn_copy_{h}')
            err = means.pop(f'dyn_sse_{h}')
            means[f'dynamics_gain_{h}'] = 1. - err / den if den else None
            means[f'dyn_count_{h}'] = int(sum(r[f'dyn_count_{h}'] for r in rows))
    if 'ev_sums' in rows[0]:
        n, y, y2, e, e2 = np.sum([r['ev_sums'] for r in rows], axis=0, dtype=np.float64)
        ev = 1.-max(e2/n-(e/n)**2, 0.)/max(y2/n-(y/n)**2, 1.e-6) if n else 0.
        means['online_ev' if 'online_main' in means else 'actor_val_ev'] = float(ev)
    if 'card_kl_sums' in rows[0]:
        from ..env._tables import load_schema_v2
        names = load_schema_v2().card_names
        counts, sums = np.sum([r['card_kl_sums'] for r in rows],axis=0,dtype=np.float64)
        for name, start, end in [('card',0,124),('cost',124,135)]:
            means['tile_kl_by_'+name] = {
                (names[i+1] if name=='card' else str(i-start)): dict(samples=int(counts[i]), kl=float(sums[i]/counts[i]))
                for i in range(start,end) if counts[i] > 0}
    if 'counts' in means:
        counts = np.sum([s['counts'] for s in rows],axis=0).astype(int)
        actor_labels = ('free_decisions','card_plays','valid_decisions','multi_tile_cards',
                        'legal_cards','chosen_multi_tile','non_wait_with_choice',
                        'valid_beliefs','valid_cycle_cards','multi_card_decisions','valid_self_cycles','idm_pairs',
                        'dynamics_pairs')
        critic_labels = ('valid_positions','known_outcomes','online_positions','replay_positions')
        labels = critic_labels if 'online_main' in means else actor_labels
        means['sample_counts'] = dict(zip(labels,counts.tolist()))
        if 'clip_counts' in rows[0]:
            waits, wait_hits, card_hits, tile_hits = np.sum([s['clip_counts'] for s in rows], axis=0).astype(int)
            cards = counts[ppo.CARD]
            means['sample_counts']['wait_decisions'] = int(waits)
            for key, hits, total in (('wait', wait_hits, waits), ('card', card_hits, cards),
                                     ('tile', tile_hits, cards)):
                means[key + '_clip_fraction'] = float(hits / total) if total else None
        del means['counts']
        if 'online_main' in means:
            if not counts[1]:
                means['win_loss'] = None
            means['outcome_label_fraction'] = float(counts[1]/max(counts[0],1))
    names = dict(pg='policy_loss', k3='mean_accepted_policy_kl', z='z_loss',
                 magnet='emagnet_kl', slow_magnet='slow_emagnet_kl',
                 h_gate='wait_entropy', h_opt='non_wait_action_entropy',
                 h_tile='legal_card_tile_entropy', h_chosen='chosen_card_tile_entropy',
                 tile_entropy='weighted_tile_entropy', chain_card_entropy='weighted_card_entropy',
                 online_ev='critic_value_explained_variance',actor_val_ev='actor_value_explained_variance')
    return {names.get(k,k):v for k,v in means.items()}


def _macro(data, q, phase):
    if phase == 'critic':
        keys = ('valid','win_loss_valid','is_replay')
    else:
        keys = ('packed','actions','valid') + tuple(k for k in (
            'action_flags','belief_valid','opp_cycle','self_cycle','idm_horizon','dynamics_horizon') if k in data)
    idx = q.index if isinstance(q,sequences.SeatShard) else torch.as_tensor(q, device=data['valid'].device)
    b = {}
    for key in keys:
        x = data[key][...,:177] if key=='packed' and 'sequences' in data else data[key]
        b[key] = x[idx] if isinstance(idx,tuple) else x.index_select(1,idx)
    return ppo.critic_counts(b) if phase == 'critic' else ppo.actor_counts(b)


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
                 lr_scale=1., critic_epochs=1, critic_minibatches=None, ppg_every=0, actor_micro=256, critic_micro=256,
                 emagnet_weight=0., emagnet_decay=.995, compile=False, cuda_graphs=False, fast_embedding=False,
                 slow_emagnet_weight=0., slow_emagnet_decay=.9995,
                 optimizer_options=None, bptt_steps=32, schedule_options=None, ppo_options=None, kl_options=None,
                 ppg_options=None, critic_options=None, ppo_limits=ppo.KL_LIMITS, ppg_limits=ppg.KL_LIMITS,
                 critic_lr_mult=2., aux_grad_every=0, opp_elixir_sigma=.35, opp_deck_pos_weight=1.,
                 idm_weight=0., dynamics_weight=0., ppg_dynamics_weight=0., ppg_window=1):
        self.schedule_options = schedule_options or {}
        self.kl = TargetKL(**kl_options) if kl_options else None
        self.ppo_limits, self.ppg_limits = ppo_limits, ppg_limits
        self.critic_lr_mult = critic_lr_mult
        self.critic_options = critic_options or {}
        self.loss_options, self.ppg_options = dict(ppo_options or {}),dict(ppg_options or {})
        self.aux_grad_every = aux_grad_every
        self.idm_weight = idm_weight
        self.dynamics_weight = dynamics_weight
        self.ppg_dynamics_weight = ppg_dynamics_weight
        self.window = Window(ppg_window, seed) if ppg_window > 1 else None
        if bool(dynamics_weight or ppg_dynamics_weight) != ('dynamics' in getattr(actor, 'aux', {})):
            raise ValueError('Dynamics head and weight must be enabled together')
        if bool(idm_weight) != ('idm' in getattr(actor, 'aux', {})):
            raise ValueError('IDM head and weight must be enabled together')
        self.labels = dict(sigma=opp_elixir_sigma,pos_weight=opp_deck_pos_weight)
        self.weights = {}
        for phase, options in (('ppo',self.loss_options),('ppg',self.ppg_options)):
            weights = {}
            prefix = 'ppg_' if phase == 'ppg' else ''
            for key in sorted(AUX_TASKS):
                w = options.pop(prefix + AUX_WEIGHT_KEYS[key], 0.)
                if w and (phase=='ppo' or ppg_every):
                    weights[key] = w
            if not getattr(actor,'enabled_aux',AUX_TASKS).issuperset(weights):
                raise ValueError('Missing requested auxiliary heads')
            self.weights[phase] = weights
        self.actor, self.critic = actor, critic
        self.bptt_steps = bptt_steps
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
        self.critic_minibatches = critic_minibatches
        self.epochs, self.ppg_every = critic_epochs, ppg_every
        self.micro = dict(ppo=actor_micro, ppg=actor_micro, critic=critic_micro)
        opts = optimizer_options or {}
        ppo_heads = set(self.weights['ppo'])
        if idm_weight:
            ppo_heads.add('idm')
        if dynamics_weight:
            ppo_heads.add('dynamics')
        self.actor_ppo_opt = AdamW(actor,enabled_aux=ppo_heads,**opts)
        self.critic_opt = AdamW(critic,**opts)
        self.optimizers = dict(ppo=self.actor_ppo_opt,critic=self.critic_opt)
        self.actor_ppg_opt = None
        if ppg_every:
            ppg_heads = set(self.weights['ppg'])
            if ppg_dynamics_weight:
                ppg_heads.add('dynamics')
            self.actor_ppg_opt = AdamW(actor,enabled_aux=ppg_heads,**opts)
            self.optimizers['ppg'] = self.actor_ppg_opt
        self.rng, self.critic_rng = seed, seed_for(seed, 20)
        self.frames = self.update_index = 0
        self.rollbacks = dict(ppo=0, ppg=0, critic=0, nonfinite=0)
        self.ema = deepcopy(actor).eval().requires_grad_(False) if emagnet_weight else None
        self.alpha, self.decay = emagnet_weight, emagnet_decay
        self.slow_ema = deepcopy(actor).eval().requires_grad_(False) if slow_emagnet_weight else None
        self.slow_alpha, self.slow_decay = slow_emagnet_weight, slow_emagnet_decay

    def schedule(self):
        sch = training_schedule(self.update_index,self.frames,self.total_frames,**self.schedule_options)
        sch['lr'] *= self.lr_scale
        sch['ppg_every'] = self.ppg_every
        return sch

    def state_dict(self):
        state = dict(actor=self.actor_ppo_opt.state_dict(), critic=self.critic_opt.state_dict(),
                     rng=self.rng, critic_rng=self.critic_rng, frames=self.frames, update=self.update_index,
                     rollbacks=dict(self.rollbacks),schedule=self.schedule())
        if self.ppg_every:
            state['ppg_opt'] = self.actor_ppg_opt.state_dict(False)
        if self.window is not None:
            state['ppg_window'] = self.window.state_dict()
        if self.ema is not None:
            state['ema'] = host_params(self.ema)
        if self.slow_ema is not None:
            state['slow_ema'] = host_params(self.slow_ema)
        if self.kl is not None:
            state['target_kl'] = self.kl.state_dict()
        return state

    def load_state_dict(self, state):
        if ('target_kl' in state) != (self.kl is not None):
            raise ValueError('PPO KL controller layout mismatch')
        if self.kl is not None:
            self.kl.load_state_dict(state['target_kl'])
        if (('ppg_opt' in state) != bool(self.ppg_every) or ('ema' in state) != (self.ema is not None)
                or ('slow_ema' in state) != (self.slow_ema is not None)):
            raise ValueError('Optimizer or reference layout mismatch')
        self.actor_ppo_opt.load_state_dict(state['actor'])
        if self.ppg_every:
            self.actor_ppg_opt.load_state_dict(state['ppg_opt'])
        self.critic_opt.load_state_dict(state['critic'])
        self.frames, self.update_index = state['frames'], state['update']
        if ('ppg_window' in state) != (self.window is not None):
            raise ValueError('PPG window layout mismatch')
        if self.window is not None:
            self.window.load_state_dict(state['ppg_window'], self.update_index, next(self.actor.parameters()).device)
        self.rng, self.critic_rng = state['rng'], state['critic_rng']
        self.rollbacks = dict(state['rollbacks'])
        if self.ema is not None:
            load_params(self.ema, state['ema'])
        if self.slow_ema is not None:
            load_params(self.slow_ema, state['slow_ema'])
        if state['schedule'] != self.schedule():
            raise ValueError('schedule mismatch')

    @torch.no_grad()
    def _evaluate(self, model, b):
        def evaluate(batch):
            out = sequences.forward(model,batch)
            masks = ppo.actor_masks(batch)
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

    def _backward(self, phase, b, n, beta_prior, beta_tile, anchor, beta_kl=None):
        if phase == 'critic':
            out = self.train_critic(b['u'])
            loss, terms = ppo.critic_loss(out, b, n, **self.critic_options)
            tensors = [out.value_main_51,out.win_loss]
        else:
            weights = self.weights[phase]
            options = self.loss_options if phase=='ppo' else self.ppg_options
            forecast = self.dynamics_weight if phase == 'ppo' else self.ppg_dynamics_weight
            out = sequences.forward(self.train_actor,b,tuple(weights),penalty=bool(options.get(phase+'_z_weight',.001)),
                                    return_features=bool(forecast))
            if forecast:
                out, features = out
            tensors = [x for x in vars(out).values() if x is not None]
            if phase == 'ppo':
                ema = self._logp(self.ema,b) if self.ema is not None else None
                slow_ema = self._logp(self.slow_ema,b) if self.slow_ema is not None else None
                if not self.schedule_options.get('elixir_prior_kl_weight',0.):
                    beta_prior = 0.
                loss, terms = ppo.ppo_loss(out,b,n,beta_prior,beta_tile,ema=ema,alpha=self.alpha,
                                           slow_ema=slow_ema, slow_alpha=self.slow_alpha, beta_kl=beta_kl, **options)
                if self.idm_weight:
                    terms.update(idm.losses(self.actor, b, n[ppo.IDM]))
                    loss = loss + self.idm_weight*terms['idm']
                tensors.extend((b['old_logp'],b['adv']))
            else:
                loss, terms = ppg.ppg_loss(out,b,n,anchor,**options)
                tensors.extend(anchor)
            if forecast:
                terms.update(dynamics.losses(self.actor, features, b, n[ppo.DYNAMICS]))
                loss = loss + forecast*terms['dynamics']
            terms.update(ppo.auxiliary_losses(out,b,n,**self.labels))
            for key,w in weights.items():
                loss = loss+w*terms[key]
        ok = finite(tensors)
        loss.backward()
        return ok, {k:x.detach() for k,x in dict(terms,loss=loss).items()}

    def _accumulate(self, phase, data, q, sch, anchors):
        opt = self.optimizers[phase]
        n = _macro(data, q, phase)
        opt.model.zero_grad(set_to_none=True)
        if not bool(n[ppo.VALID if phase == "ppg" else 0]):
            return dict(good=True, signal=False)
        stats = {}
        ok = torch.ones((), dtype=torch.bool, device=n.device)
        graph = self.graphs if phase != 'critic' else None
        if graph is not None and not graph.begin():
            graph = None
        rates = (sch['beta_prior'], sch['beta_tile']) if phase == 'ppo' else (0., 0.)
        beta_kl = self.kl.beta if phase == 'ppo' and self.kl is not None else None
        if graph is not None:
            betas = n.new_tensor(rates if beta_kl is None else (*rates, beta_kl))
            def captured(batch):
                anchor = (batch['ref_act'],batch['ref_tile']) if phase=='ppg' else None
                prior, tile, *kl = batch['betas'].unbind() if phase=='ppo' else (0.,0.)
                return self._backward(phase,batch,batch['counts'],prior,tile,anchor,*kl)
        for i, b in enumerate(microbatches(data, q, self.micro[phase])):
            anchor = anchors[i] if anchors is not None else None
            result = None
            if graph is not None:
                result = graph.backward(phase,b,n,betas,anchor,i==0,captured)
            if result is None:
                result = self._backward(phase,b,n,*rates,anchor,beta_kl)
            good, values = result
            ok &= good
            for k,x in values.items():
                stats[k] = stats.get(k, 0.)+x
        norm, good = opt.step(sch['lr']*(self.critic_lr_mult if phase == 'critic' else 1))
        opt.model.zero_grad(set_to_none=True)
        signal = n[ppo.VALID if phase == 'ppg' else 0] > 0
        stats.update(grad_norm=norm, gradient_clipped=(norm > opt.max_norm).float(), counts=n)
        good = good & ok & finite(stats.values())
        # One synchronization per candidate for all decisions and telemetry.
        stats.update(good=good.float(), signal=signal.float())
        flat = torch.cat([v.reshape(-1) for v in stats.values()]).cpu()
        parts = flat.split([v.numel() for v in stats.values()])
        result = {k: x.view(v.shape).tolist() for (k, v), x in zip(stats.items(), parts)}
        result.update(good=bool(result['good']), signal=bool(result['signal']))
        return result

    def _diagnose(self, data, groups, *, regularizers=False):
        """Use a microbatch with an actual choice. Opening WAITs have no policy gradient."""
        for group in groups:
            for b in microbatches(data,group,self.micro['ppo']):
                n = ppo.actor_counts(b)
                if bool(n[ppo.FREE]):
                    break
            else:
                continue
            break
        else:
            return {'policy_norm':0., 'skipped':'no_free_actions'}
        active = () if regularizers else tuple(self.weights['ppo'])
        dynamics_active = bool(self.dynamics_weight) and not regularizers
        out = sequences.forward(self.actor,b,active,return_features=dynamics_active)
        if dynamics_active:
            out, features = out
        masks = ppo.actor_masks(b)
        lp = ppo.logps(out,*masks)
        joint,k3 = ppo.policy_stats(lp,b,masks[0],n)
        free = b['valid'] & masks[0].any(-1)
        pg = ppo.mean(ppo.joint_surrogate(joint,b['adv'],self.loss_options.get('clip_ratio',.2),
                                        self.loss_options.get('ppo_log_ratio_limit',15.)),free,n[ppo.FREE])
        if regularizers:
            losses = {'old': self.kl.beta * k3[0]}
            for name, model, weight in (('fast', self.ema, self.alpha), ('slow', self.slow_ema, self.slow_alpha)):
                if model is not None:
                    losses[name] = weight * ppo.emagnet_fwd(self._logp(model, b), lp, free, n[ppo.FREE])
            active = tuple(losses)
        else:
            losses = ppo.auxiliary_losses(out,b,n,**self.labels)
        if self.idm_weight and not regularizers:
            losses.update(idm.losses(self.actor, b, n[ppo.IDM]))
            active += ('idm',)
        if dynamics_active:
            losses.update(dynamics.losses(self.actor, features, b, n[ppo.DYNAMICS]))
            active += ('dynamics',)
        shared = [p for k,p in parameter_map(self.actor).items() if not k.startswith(('aux/', 'aux.'))]
        def grad(loss):
            parts = torch.autograd.grad(loss,shared,retain_graph=True,allow_unused=True)
            return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for g,p in zip(parts,shared)])
        base = grad(pg)
        result = {'policy_norm':float(base.norm())}
        combined = torch.zeros_like(base)
        weights = dict(self.weights['ppo'], idm=self.idm_weight, dynamics=self.dynamics_weight)
        for name in active:
            g = grad(losses[name])
            combined.add_(g, alpha=1. if regularizers else weights[name])
            norm = float(g.norm())
            cosine = float(torch.cosine_similarity(g,base,dim=0)) if norm and result['policy_norm'] else None
            result[name] = dict(norm=norm,cosine=cosine)
            if regularizers:
                result[name]['ratio'] = norm/result['policy_norm'] if result['policy_norm'] else None
        aux_norm = float(combined.norm())
        result['combined'] = dict(norm=aux_norm,
            ratio=aux_norm/result['policy_norm'] if result['policy_norm'] else None,
            cosine=float(torch.cosine_similarity(combined,base,dim=0)) if aux_norm and result['policy_norm'] else None)
        return result

    def _ppo(self, data, groups, sch, metrics):
        records = []
        metrics['policy_kl_before_step'],metrics['policy_kl_after_step'] = [],[]
        peak = np.zeros(3)
        dropped = 0
        for index, q in enumerate(groups):
            tx = Transaction(self, 'ppo')
            result = self._grad('ppo', data, q, sch)
            if not result['good']:
                tx.reject(True)
                dropped = len(groups)-index
                break
            if not result['signal']:
                # A forced-WAIT macro has no candidate and advances no clock.
                continue
            k3 = np.asarray(result['k3'])
            if np.isfinite(k3).all() and np.all(k3 <= self.ppo_limits):
                post = self._score(data,q)
            else:
                post = None
            metrics['policy_kl_before_step'].append(k3.tolist() if np.isfinite(k3).all() else None)
            metrics['policy_kl_after_step'].append(post.tolist() if post is not None and np.isfinite(post).all() else None)
            if post is not None:
                k3 = np.maximum(k3,post)
            if np.isfinite(k3).all():
                peak = np.maximum(peak, k3)
            if not np.isfinite(k3).all() or np.any(k3 > self.ppo_limits):
                if np.isfinite(k3).all():
                    metrics['ppo_rejected_k3'] = k3.tolist()
                dropped = len(groups)-index
                tx.reject(not np.isfinite(k3).all())
                break
            result['k3'] = k3.tolist()
            self.rng = seed_for(self.rng, 11)
            records.append(result)
        metrics['actor_steps'] = len(records)
        metrics['ppo_planned_steps'] = len(groups)
        metrics['ppo_rollback_fraction'] = dropped/len(groups)
        metrics['ppo'] = _records(records)
        metrics['peak_policy_kl'] = peak.tolist()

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
        steps = data['valid'].size(1)
        base = np.arange(steps).reshape(self.critic_minibatches or (steps // (self.K//2)), -1)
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
        metrics['card_entropy_weight'] = self.loss_options.get('card_entropy_weight',0.)
        metrics['card_uniform_kl_weight'] = self.loss_options.get('card_uniform_kl_weight',.002)
        metrics['wait_entropy_weight'] = self.loss_options.get('wait_entropy_weight',0.)
        metrics['tile_entropy_weight'] = metrics.pop('beta_tile')
        metrics['elixir_prior_kl_weight'] = metrics.pop('beta_prior')
        metrics['critic_lr'] = metrics['lr'] * self.critic_lr_mult
        torch.cuda.synchronize()
        start = perf_counter()
        # pack_v4 sets each card bit only after filtering even-footprint cells.
        # capi_v4_worker also flags any slot/mask inconsistency as a fault.
        flags = actor.get('action_flags', actor['packed'][..., 176])
        free = actor['valid'] & ((flags & 63) != 0)
        actor['adv'], moments = normalize_advantages(actor['adv'], free)
        metrics['advantage'] = dict(zip(('samples','mean','std'),moments.tolist()))
        rng = np.random.default_rng(seed_for(self.rng, 10))
        tape = actor['sequences']
        if min(t//2,tape.length) != min(t//2,self.bptt_steps):
            raise ValueError('Collector and learner sequence lengths differ')
        groups = sequences.groups(t,self.K,tape.length,rng,tape)
        if tape.adaptive and tape.length > self.K:
            groups = sequences.compact_shards(groups, actor['valid'], self.micro['ppo'])
        ppg_actor = actor
        if self.ppg_dynamics_weight and not self.dynamics_weight:
            actor = {k:v for k,v in actor.items() if k != 'dynamics_horizon'}
        probe = self._score(actor,groups[0])
        diagnose = self.aux_grad_every and (self.update_index+1) % self.aux_grad_every == 0
        if diagnose:
            metrics['aux_grad'] = self._diagnose(actor,groups)
        metrics['initial_policy_kl'] = probe.tolist() if np.isfinite(probe).all() else None
        if metrics['initial_policy_kl'] is None:
            metrics.update(ppo_planned_steps=len(groups),ppo_rollback_fraction=1.)
            self.rollbacks['ppo'] += 1
            self.rollbacks['nonfinite'] += 1
        else:
            self._ppo(actor, groups, sch, metrics)
            if self.kl is not None and diagnose and metrics['actor_steps']:
                metrics['regularization_grad'] = self._diagnose(actor, groups, regularizers=True)
            # PPO-EMAg, Algorithm 1. All minibatches see the same reference.
            # A rejected tail leaves only the accepted prefix in the Actor.
            if metrics['actor_steps']:
                with torch.no_grad():
                    for model, decay in ((self.ema, self.decay), (self.slow_ema, self.slow_decay)):
                        if model is not None:
                            torch._foreach_lerp_(list(model.parameters()), list(self.actor.parameters()), 1-decay)
        if self.kl is not None:
            complete = metrics['actor_steps'] == len(groups)
            final = metrics['policy_kl_after_step'][-1][0] if complete else None
            metrics['target_kl'] = self.kl.observe(
                final, warmup=self.update_index < self.schedule_options.get('warmup_updates', 50))
            if metrics['actor_steps']:
                terms = metrics['ppo']
                terms['weighted_old_policy_kl'] = metrics['target_kl']['beta'] * terms['old_policy_kl']
                for name, weight in (('emagnet_kl', self.alpha), ('slow_emagnet_kl', self.slow_alpha)):
                    if name in terms:
                        terms['weighted_' + name] = weight * terms[name]
        torch.cuda.synchronize()
        first = perf_counter()
        if self.window is not None:
            self.window.append(ppg_actor, self.update_index)
        if self.ppg_every and (self.update_index+1)%self.ppg_every==0:
            ppg_groups = groups
            if self.window is not None:
                ppg_actor, ppg_groups = self.window.take(self.update_index, len(groups))
                metrics['ppg_source_updates'] = list(range(self.update_index+2-self.window.size, self.update_index+2))
                metrics['ppg_sequences_per_update'] = actor['valid'].numel()//(self.window.size*tape.length)
            if metrics['actor_steps']:
                self._ppg(ppg_actor, ppg_groups, sch, metrics)
        torch.cuda.synchronize()
        second = perf_counter()
        if not self.critic_options or any(self.critic_options.values()):
            self._critic(critic, sch, metrics)
        torch.cuda.synchronize()
        metrics.update(ppo_s=first-start, ppg_s=second-first if metrics['ppg_attempted'] else 0.,
                       critic_s=perf_counter()-second)
        for phase, opt in self.optimizers.items():
            if metrics.get(phase):
                metrics[phase]['gradient_clip_fraction'] = metrics[phase].pop('gradient_clipped')
        self.update_index += 1
        self.frames += int(actor['valid'].sum())
        metrics.update(update=self.update_index, frames=self.frames,
                       rollback={k: v-before[k] for k, v in self.rollbacks.items()})
        return metrics
