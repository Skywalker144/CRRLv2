"""Bounded CUDA graph storage for repeated, fixed-shape actor microbatches.

Only a forward or a single loss+backward is captured. No optimizer, RNG,
transaction, schedule, environment state or per-update anchor lives in a graph.
"""
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from weakref import ref

import torch

from ..cuda_graph import capture
from ..models import registry

_OBS = ('packed','reset_before','prev_actions')
_TARGET = ('valid','actions','old_logp','adv','g')
_AUX = ('belief_valid','opp_deck','opp_cycle','opp_elixir','self_cycle','idm_horizon','dynamics_horizon')


def _inputs(batch, keys):
    if 'packed' in keys and 'action_flags' in batch:
        keys = (*keys, 'action_flags')
    return {**{k:batch[k] for k in keys}, **{'state.'+k:v for k,v in batch['state'].items()}}


def _arguments(slots):
    args = slots.copy()
    args['state'] = {k[6:]:args.pop(k) for k in slots if k.startswith('state.')}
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
        self.buckets = {}

    def _entity_graph(self, key, inputs, fn):
        from ..models.entity_memento.frames import capacity, graph_bucket
        bucket = graph_bucket(inputs['packed'], _arguments(inputs)['state'])
        if bucket is None:
            return None
        graph = self.buckets.get((key, bucket))
        if graph is None:
            # The first dense scene can occur halfway through a minibatch.
            # Capture warmup must not erase or duplicate preceding gradients.
            saved = None if key == 'inference' else self.flat.clone()
            with capacity(bucket):
                graph = _Graph(fn, inputs)
            if saved is not None:
                self.flat.copy_(saved)
            self.buckets[key, bucket] = graph
        return graph if graph.signature == _Graph.key(inputs) else None

    def evaluate(self, batch, fn):
        inputs = _inputs(batch,_OBS)
        if 'objects' in batch['state']:
            graph = self._entity_graph('inference', inputs, fn)
            return fn(batch) if graph is None else graph.replay(inputs)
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
        keys = (_TARGET if phase=='ppo' else ('valid','g')) + tuple(k for k in _AUX if k in b)
        inputs = _inputs(b,_OBS+keys)
        inputs['counts'] = counts
        if phase=='ppo':
            inputs['betas'] = betas
        else:
            inputs['ref_act'],inputs['ref_tile'] = anchor
        if 'objects' in b['state']:
            graph = self._entity_graph(phase, inputs, fn)
            return None if graph is None else graph.replay(inputs)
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


class _FrozenSlot:
    def __init__(self, model):
        self.model = deepcopy(model)
        self.owner = ref(model)

    def select(self, model):
        if self.owner() is model:
            return
        if registry.is_board(model):
            dst, src = registry.parameter_map(self.model), registry.parameter_map(model)
            keys = [k for k in dst if not k.startswith('aux.')]
            torch._foreach_copy_([dst[k] for k in keys], [src[k] for k in keys])
        else:
            dst, src = self.model._rollout_weights, model._rollout_weights
            torch._foreach_copy_(list(dst.values()), [src[k] for k in dst])
        self.owner = ref(model)


class FrozenGraph:
    """Exact-size captures share a cache budget. Each stream owns its weight addresses."""
    def __init__(self, rows, budget_rows=0, *, workers=1):
        self.rows, self.budget = rows, budget_rows
        self.workers = workers
        self.slots = {}
        self.streams = {}
        self.graphs = {}
        self.sizes = Counter()
        self.hits = self.misses = 0
        self.preferred = None

    @property
    def capture(self):
        return next(iter(self.graphs.values()), None)

    def begin_rollout(self):
        # The preceding collect has synchronized. Evict only at this boundary,
        # never on a live graph output. A small batch saves roughly as much
        # dispatch time as a large one at a fraction of its memory cost.
        self.hits = self.misses = 0
        if not self.budget:
            return
        sizes = self.sizes
        self.sizes = Counter()
        if sum(sizes.keys() | self.graphs.keys()) <= self.budget:
            self.preferred = None
            return
        left = self.budget
        self.preferred = set()
        for n in sorted(sizes, key=lambda n: (sizes[n]/n, n in self.graphs), reverse=True):
            if n <= left:
                self.preferred.add(n)
                left -= n
        for n in self.graphs.keys() - self.preferred:
            del self.graphs[n]

    def _admit(self, n):
        if not self.budget:
            return not self.graphs
        if self.preferred is not None:
            return n in self.preferred
        return sum(self.graphs) + n <= self.budget

    def step(self, model, packed, state, indices=None, *, fits=None):
        n = len(packed) if indices is None else len(indices)
        lane = n % self.workers
        slot = self.slots.get(lane)
        # Padding changes GEMM dimensions and can alter recurrent BF16 decisions.
        compatible = slot is None or (slot.model.cfg == model.cfg and slot.model.mode == model.mode)
        graph = self.graphs.get(n)
        if compatible and n <= self.rows:
            self.sizes[n] += 1
        if fits is None:
            fits = registry.fits_graph(packed, state)
        if not compatible or n > self.rows or (graph is None and not self._admit(n)) or not fits:
            self.misses += 1
            if indices is not None:
                packed, state = packed[indices], registry.gather_rows(state,indices)
            return registry.step(model,packed,state)
        if slot is None:
            slot = self.slots[lane] = _FrozenSlot(model)
        slot.select(model)
        if graph is None:
            x, sub = packed, state
            if indices is not None:
                x, sub = packed[indices], registry.gather_rows(state,indices)
            def forward(b):
                return registry.step(slot.model,b['packed'],b['state'])
            graph = _Graph(forward,_inputs(dict(packed=x,state=sub),('packed',)))
            self.graphs[n] = graph
        self.hits += 1
        if indices is None:
            return graph.replay(_inputs(dict(packed=packed,state=state),('packed',)))
        torch.index_select(packed,0,indices,out=graph.slots['packed'])
        for key,x in state.items():
            torch.index_select(x,0,indices,out=graph.slots['state.'+key])
        graph.graph.replay()
        return graph.outputs


@contextmanager
def frozen_groups(graph, groups, step, device):
    """Run disjoint opponent rows alongside the learner and join before sampling."""
    if graph is None or graph.workers == 1 or len(groups) < 2:
        for oid, rows in groups.items():
            step(oid, rows)
        yield
        return
    parent = torch.cuda.current_stream(device)
    used = set()
    try:
        for oid, rows in groups.items():
            lane = len(rows) % graph.workers
            if lane not in graph.streams:
                graph.streams[lane] = torch.cuda.Stream(device=device)
            stream = graph.streams[lane]
            if lane not in used:
                stream.wait_stream(parent)
                used.add(lane)
            with torch.cuda.stream(stream):
                step(oid, rows)
        yield
    finally:
        for lane in used:
            parent.wait_stream(graph.streams[lane])
