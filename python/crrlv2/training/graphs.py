"""Bounded CUDA graph storage for repeated, fixed-shape actor microbatches.

Only a forward or a single loss+backward is captured. No optimizer, RNG,
transaction, schedule, environment state or per-update anchor lives in a graph.
"""
import torch

from ..cuda_graph import capture
from ..models.recurrent_state import State


_OBS = ('packed', 'oracle', 'reset_before', 'prev_actions')
_TARGET = ('valid', 'actions', 'old_logp', 'adv', 'g')
_AUX = ('wdl', 'wdl_valid', 'opp_hand', 'opp_elx', 'delta_hp', 'delta_valid',
        'spatial', 'spatial_valid')


def _inputs(batch, keys):
    if 'state' not in batch:
        return {k:batch[k] for k in keys if k not in ('reset_before','prev_actions')}
    inputs = {**{k:batch[k] for k in keys}, **vars(batch['state'])}
    if 'think_loops' in batch:
        inputs['think_loops'] = batch['think_loops']
    return inputs


def _arguments(slots):
    # Rebuild only the state tensors present in this profile's static slots.
    args = slots.copy()
    # All recurrent states include echo. Frozen rollout graphs have no reset mask.
    if 'echo' in slots:
        args['state'] = State(**{k:args.pop(k) for k in State.__annotations__ if k in args})
    return args


class _Graph:
    def __init__(self, fn, inputs):
        self.slots = {k:v.detach().clone(memory_format=torch.contiguous_format) for k,v in inputs.items()}
        self.signature = self.key(inputs)
        args = _arguments(self.slots)
        self.graph, self.outputs = capture(lambda: fn(args), warmup=2)

    @staticmethod
    def key(inputs):
        return tuple((k,v.shape,v.dtype,v.device) for k,v in inputs.items())

    def replay(self, inputs):
        for k,v in inputs.items():
            self.slots[k].copy_(v)
        self.graph.replay()
        return self.outputs


class ActorGraphs:
    def __init__(self, actor):
        self.actor = actor
        self.params = tuple(actor.parameters())
        self.flat = self.params[0].new_empty(sum(p.numel() for p in self.params))
        self.views = [v.view_as(p) for v,p in zip(self.flat.split([p.numel() for p in self.params]), self.params)]
        self.inference = self.training = self.phase = None

    def evaluate(self, batch, fn):
        inputs = _inputs(batch,_OBS)
        if self.inference is None:
            self.inference = _Graph(fn,inputs)
        if self.inference.signature != _Graph.key(inputs):
            return fn(batch)
        # Borrowed views. Consumers either reduce immediately or clone.
        return self.inference.replay(inputs)

    def begin(self):
        # Hooks must execute on every microbatch, including injected faults.
        if any(p._backward_hooks or p._post_accumulate_grad_hooks for p in self.params):
            return False
        self.flat.zero_()
        for p,g in zip(self.params,self.views):
            p.grad = g
        return True

    def backward(self, phase, b, counts, betas, anchor, first, fn):
        keys = _TARGET if phase=='ppo' else ('valid','g')+_AUX
        if phase=='ppg' and 'belief_valid' in b:
            keys += ('belief_valid',)
        if getattr(self.actor,'aux_mode','legacy') != 'legacy':
            keys = tuple(k for k in keys if k in b)
            keys += tuple(k for k in b if k.startswith(('wm_','bv_')) or k=='visible_hp_delta')
        inputs = _inputs(b,_OBS+keys)
        inputs['counts'] = counts
        if phase=='ppo':
            # Shape is part of the graph signature. Only scheduled PPO adds slot 2.
            inputs['betas'] = betas
        else:
            inputs['ref_act'],inputs['ref_tile'] = anchor
        # At most one backward workspace. Evict it on phase changes, before
        # allocating the next one. Never interrupt an accumulation for capture.
        if first and (self.training is None or self.phase != phase or self.training.signature != _Graph.key(inputs)):
            if self.training is not None:
                # Replays run on this stream. Drain them before releasing the
                # old graph, its private pool and its capture-stream lease.
                torch.cuda.current_stream().synchronize()
                self.training = None
                torch.cuda.empty_cache()
            self.training = _Graph(fn,inputs)
            self.phase = phase
            self.flat.zero_()  # discard stream warmup gradients
        if self.training.signature != _Graph.key(inputs):
            return None
        return self.training.replay(inputs)


class FrozenGraph:
    """Bank-independent scratch space. Every replay uploads *all* input state."""
    def __init__(self, rows):
        self.rows = rows
        self.model = self.owner = self.capture = None

    def step(self, model, packed, state):
        from copy import deepcopy
        from weakref import ref
        from ..models import registry
        inputs = dict(packed=packed,**vars(state))
        # A different batch size may select different BF16 kernels. Never pad
        # recurrent rows: small rounding errors compound across decisions.
        if self.capture is not None and (
                self.model.cfg != model.cfg or self.model.mode != model.mode
                or getattr(self.model,'think_loops_eval',None) != getattr(model,'think_loops_eval',None)
                or self.capture.signature != _Graph.key(inputs)):
            return registry.step(model,packed,None,state,auxiliary=False)
        if self.model is None:
            self.model = deepcopy(model)
            self.owner = ref(model)
        if self.owner() is not model:
            # Only the private graph slot changes. The sources stay immutable.
            dst, src = self.model._rollout_weights, model._rollout_weights
            torch._foreach_copy_(list(dst.values()),[src[k] for k in dst])
            self.model.p['0_input/ids'].copy_(model.p['0_input/ids'])
            self.owner = ref(model)
        if self.capture is None:
            def forward(b):
                return registry.step(self.model,b['packed'],None,b['state'],auxiliary=False)
            self.capture = _Graph(forward,inputs)
        # The caller scatters these borrowed views before the next invocation.
        return self.capture.replay(inputs)
