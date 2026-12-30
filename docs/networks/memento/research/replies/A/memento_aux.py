"""One-step auxiliary weight sensitivity for a recurrent PPO actor (PyTorch 2.x).

Run separately before learning on a rollout. Single-device, dense FP32/FP64
Actor + Adam(W), global L2 clip, one auxiliary per call. No writes to the
training optimizer, gradients, model parameters or buffers. Requires pure
forward functions and an actor with no forward-time parameter mutation.
See the companion memo for sampling, interpretation and integration.
"""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Callable, Mapping

import torch
from torch.func import functional_call

# The only proposed change vs the original fixed losses is cycle .003 -> .03.
# Replace this anchor if the controlled static comparison favors another choice.
ANCHOR = dict(own=.01, cycle=.03, deck=.01, elixir=.001, value=.0015, dyn=.04)


def _dot(x, y):
    return torch.stack([(a * b).sum() for a, b in zip(x, y)]).sum()


@torch.no_grad()
def _step_jvp(opt, params, G, Q, max_norm):
    """Return virtual parameters and d(new parameters)/d(log weight).

    G is the full gradient before clipping. Q is the *weighted* task
    gradient, including the private head. None means grad is absent.
    """
    if type(opt) not in (torch.optim.Adam, torch.optim.AdamW):
        raise TypeError("Only ordinary torch.optim.Adam or AdamW supported")
    groups = {}
    for group in opt.param_groups:
        if any(group.get(k, False) for k in ("amsgrad", "maximize", "differentiable")):
            raise ValueError("Unsupported Adam mode")
        if not group["eps"] > 0:
            raise ValueError("Adam eps must be positive")
        for p in group["params"]:
            if p.requires_grad:
                if id(p) in groups:
                    raise ValueError("Repeated optimizer parameter")
                groups[id(p)] = group
    if set(groups) != {id(p) for p in params}:
        raise ValueError("Expected one optimizer covering all trainable actor parameters only")
    ids = [j for j, g in enumerate(G) if g is not None]
    if not ids or any(g is None and q is not None for g, q in zip(G, Q)):
        raise ValueError("Empty or inconsistent gradient lists")
    if any(x is not None and x.layout != torch.strided for x in (*G, *Q)):
        raise ValueError("Sparse gradients unsupported")
    gs = [G[j].detach() for j in ids]
    qs = [Q[j].detach() if Q[j] is not None else torch.zeros_like(G[j]) for j in ids]
    n = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gs]))
    c = n.new_ones(())
    dc = n.new_zeros(())
    if max_norm is not None:
        if not (math.isfinite(max_norm) and max_norm > 0):
            raise ValueError("Specify a positive norm or None")
        ratio = max_norm / (n + 1.e-6)
        c = ratio.clamp(max=1.)
        # PyTorch clip_grad_norm_ convention. At the kink take the unclipped side.
        dc = torch.where(ratio < 1., -c * _dot(gs, qs) /
                         (n.clamp_min(torch.finfo(n.dtype).tiny) * (n + 1.e-6)), dc)
    new = [p.detach() for p in params]
    tangents = [None] * len(params)
    for j, g, q in zip(ids, gs, qs):
        p = params[j]
        group = groups[id(p)]
        state = opt.state.get(p, {})
        t = int(state.get("step", 0)) + 1
        b1, b2 = map(float, group["betas"])
        lr, eps, wd = map(float, (group["lr"], group["eps"], group["weight_decay"]))
        decoupled = isinstance(opt, torch.optim.AdamW) or group.get("decoupled_weight_decay", False)
        u, du = c * g, c * q + dc * g
        if wd and not decoupled:
            u = u + wd * p
        # Keep optimizer moments read-only, including for never-updated heads.
        m = (1 - b1) * u
        v = (1 - b2) * u.square()
        if state:
            m = m + b1 * state["exp_avg"]
            v = v + b2 * state["exp_avg_sq"]
        a1, a2 = 1 - b1 ** t, 1 - b2 ** t
        mh, root = m / a1, (v / a2).sqrt()
        denom = root + eps
        base = p * (1. - lr * wd) if decoupled and wd else p
        new[j] = torch.addcdiv(base, mh, denom, value=-lr)
        # At v=0 with valid zero moments, d(mh/denom) = dmh/eps.
        dr = ((1 - b2) / a2) * (u / root.masked_fill(root == 0, 1.)) * du
        dm = ((1 - b1) / a1) * du
        tangents[j] = (-lr / denom) * (dm - (mh / denom) * dr)
    return new, tangents, n, c


def probe_one(actor: torch.nn.Module, opt, batch_a, batch_b,
              losses: Callable, policy_loss: Callable, weights: Mapping[str, float],
              task: str, *, max_norm: float | None, game_ids_a, game_ids_b,
              block: Callable[[str], str] | None = None):
    """Estimate minus derivative of validation policy loss w.r.t. log weight.

    losses(call, A) -> (scalar actor objective excluding auxiliaries, dict
    of unweighted scalar auxiliary losses). policy_loss(call, B) -> scalar
    *minimized* PPO surrogate. Use call(*args, **kwargs) in place of actor.
    Supply immutable precomputed old log probs, advantages, state and masks.
    IDs are the underlying matches, not side/fragment/view IDs. Run outside
    inference_mode and outside training AMP. No updating running stats in callbacks.
    """
    ga, gb = set(game_ids_a), set(game_ids_b)
    if not ga or not gb or ga & gb:
        raise ValueError("Provide two nonempty, disjoint sets of match IDs")
    named = {k: p for k, p in actor.named_parameters() if p.requires_grad}
    ps = tuple(named.values())
    device, dtype = ps[0].device, ps[0].dtype
    if dtype not in (torch.float32, torch.float64) or any(
            p.device != device or p.dtype != dtype for p in ps):
        raise ValueError("Expected one device and FP32 or FP64 parameters")
    if not all(0 < w < math.inf for w in weights.values()):
        raise ValueError("Expected positive finite weights")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Reference RNG handling supports CPU and CUDA")
    def make_call(params):
        buffers = {k: b.detach().clone() for k, b in actor.named_buffers()}
        def call(*args, **kwargs):
            return functional_call(actor, (params, buffers), args, kwargs)
        return call

    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.enable_grad(), \
            torch.autocast(device_type=device.type, enabled=False):
        main, aux = losses(make_call(named), batch_a)
        if set(weights) != set(aux):
            raise ValueError("Task keys must match all actor auxiliary losses")
        weighted = {k: v * weights[k] for k, v in aux.items()}
        total = main + sum(weighted.values())
        Q = torch.autograd.grad(weighted[task], ps, allow_unused=True, retain_graph=True)
        G = torch.autograd.grad(total, ps, allow_unused=True)
        new, J, n, clip = _step_jvp(opt, ps, G, Q, max_norm)
        del Q, G, main, aux, total, weighted
        # Important: the outer gradient is evaluated at the candidate, not at theta.
        fresh = {k: p.detach().requires_grad_(True) for k, p in zip(named, new)}
        loss_b = policy_loss(make_call(fresh), batch_b)
        P = torch.autograd.grad(loss_b, tuple(fresh.values()), allow_unused=True)
    contributions = {}
    for key, p, j in zip(named, P, J):
        if p is None or j is None:
            continue
        name = block(key) if block else "actor"
        contributions.setdefault(name, []).append(-(p * j).sum())
    parts = {key: float(torch.stack(vals).sum()) for key, vals in contributions.items()}
    score = math.fsum(parts.values())
    if not all(map(math.isfinite, (score, float(n), float(clip), float(loss_b.detach())))):
        raise FloatingPointError("Invalid probe, discard this measurement")
    return dict(score=score, by_block=parts, grad_norm=float(n), clip=float(clip),
                games_a=len(ga), games_b=len(gb))


class SlowWeights:
    """Bounded, anchor-relative schedule. Call once per completed rollout.

    Start the schedule at the end of LR warmup. Sample in a round robin.
    pass None to finish() for missing/invalid probes. Use .weights() at the
    next rollout only. In shadow mode always train/probe with anchor instead.
    """
    def __init__(self, anchor=None, tasks=("cycle", "own", "dyn"), every=4, horizon=8):
        self.anchor = dict(ANCHOR if anchor is None else anchor)
        self.tasks = tuple(tasks)
        if not self.tasks or len(set(tasks)) != len(tasks) or not set(tasks) <= self.anchor.keys():
            raise ValueError("Invalid task list")
        if not all(0 < w < math.inf for w in self.anchor.values()):
            raise ValueError("Expected finite positive anchor weights")
        if type(every) is not int or every < 1 or type(horizon) is not int or horizon < 2:
            raise ValueError("Invalid cadence or horizon")
        self.every, self.horizon = every, horizon
        self.rollouts = 0
        self.stats = {k: dict(n=0, m=0., q=0., x=0.) for k in self.tasks}

    def due(self):
        if self.rollouts % self.every:
            return None
        return self.tasks[(self.rollouts // self.every) % len(self.tasks)]

    def weights(self):
        return {k: w * 2. ** self.stats[k]["x"] if k in self.stats else w
                for k, w in self.anchor.items()}

    def finish(self, score=None):
        k = self.due()
        if score is not None and k is None:
            raise ValueError("No probe scheduled")
        if k is not None and score is not None and math.isfinite(score):
            s, h, a = self.stats[k], self.horizon, 1. / self.horizon
            score = float(score)
            s["m"] = (1 - a) * s["m"] + a * score
            s["q"] = (1 - a) * s["q"] + a * score * score
            s["n"] += 1
            if s["n"] >= h:
                z = s["m"] / math.sqrt(s["q"]) if s["q"] > 0 else 0.
                noise = 1. / math.sqrt(2 * h - 1)
                target = math.copysign(max(0., min(1., abs(z)) - noise) / (1. - noise), z)
                s["x"] += max(-a, min(a, target - s["x"]))
                s["x"] = max(-1., min(1., s["x"]))
        self.rollouts += 1

    def state_dict(self):
        return deepcopy(dict(version=1, anchor=self.anchor, tasks=self.tasks,
                             every=self.every, horizon=self.horizon,
                             rollouts=self.rollouts, stats=self.stats))

    @classmethod
    def restore(cls, state):
        if state["version"] != 1:
            raise ValueError("Unknown controller checkpoint version")
        out = cls(state["anchor"], state["tasks"], state["every"], state["horizon"])
        out.rollouts = state["rollouts"]
        out.stats = deepcopy(state["stats"])
        if set(out.stats) != set(out.tasks):
            raise ValueError("Inconsistent controller state")
        return out


def _self_test():
    """CPU regression against finite differences of real torch optimizer steps."""
    import torch.nn as nn
    from torch.nn.utils import clip_grad_norm_

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.mem = nn.GRU(4, 5, batch_first=True)
            self.pi = nn.Linear(5, 3)
            self.cycle = nn.Linear(5, 5)
            self.own = nn.Linear(5, 6)
            self.unused = nn.Parameter(torch.zeros(1))
            self.register_buffer("calls", torch.zeros(()))

        def forward(self, x):
            self.calls.add_(1.)
            h, _ = self.mem(x)
            return self.pi(h), self.cycle(h), self.own(h)

    torch.manual_seed(269)
    torch.set_num_threads(1)
    data = []
    for _ in range(2):
        data.append((torch.randn(8, 6, 4, dtype=torch.double),
                     torch.randint(0, 3, (8, 6, 1)), torch.randn(8, 6, dtype=torch.double),
                     torch.randint(0, 5, (8, 6)), torch.randint(0, 6, (8, 6))))
    A, B = data

    def losses(f, batch):
        x, action, adv, y1, y2 = batch
        pi, c, o = f(x)
        ratio = 3. * pi.softmax(-1).gather(-1, action).squeeze(-1)
        policy = -torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).mean()
        return policy, dict(cycle=nn.functional.cross_entropy(c.transpose(1, 2), y1),
                            own=nn.functional.cross_entropy(o.transpose(1, 2), y2))

    def val(f, b):
        return losses(f, b)[0]

    def real_step(net, opt, shift, limit):
        opt.zero_grad(set_to_none=True)
        base, a = losses(net, A)
        (base + math.exp(shift) * .3 * a["cycle"] + .2 * a["own"]).backward()
        if limit is not None:
            clip_grad_norm_(net.parameters(), limit)
        opt.step()
        with torch.no_grad():
            return float(val(net, B))

    errors = []
    for optim in (torch.optim.Adam, torch.optim.AdamW):
        for limit in (None, .01):
            for history in (0, 4):
                net = Tiny().double()
                opt = optim([{"params": list(net.mem.parameters()), "lr": .002},
                             {"params": [p for k, p in net.named_parameters()
                                         if not k.startswith("mem.")]}],
                            lr=.003, eps=1.e-5, weight_decay=.012)
                for _ in range(history):
                    real_step(net, opt, 0., limit)
                before = deepcopy((net.state_dict(), opt.state_dict()))
                grad = [p.grad.clone() if p.grad is not None else None for p in net.parameters()]
                rng = torch.get_rng_state()
                result = probe_one(net, opt, A, B, losses, val, {"cycle": .3, "own": .2},
                                   "cycle", max_norm=limit, game_ids_a=range(8),
                                   game_ids_b=range(8, 16), block=lambda k: k.split(".")[0])
                assert torch.equal(rng, torch.get_rng_state())
                torch.testing.assert_close((net.state_dict(), opt.state_dict()), before, atol=0., rtol=0.)
                torch.testing.assert_close([p.grad for p in net.parameters()], grad, atol=0., rtol=0.)
                assert (result["clip"] < 1) == (limit is not None)
                d = 1.e-6
                lo = real_step(*deepcopy((net, opt)), -d, limit)
                hi = real_step(*deepcopy((net, opt)), d, limit)
                fd = (lo - hi) / (2 * d)
                error = abs(fd - result["score"])
                assert error < 2.e-10 + 2.e-5 * abs(fd), (optim, limit, history, result, fd)
                errors.append(error)
    try:
        probe_one(net, opt, A, B, losses, val, {"cycle": .3, "own": .2},
                  "cycle", max_norm=None, game_ids_a=[7], game_ids_b=[7])
        raise AssertionError("Overlap was not detected")
    except ValueError as exc:
        assert "disjoint" in str(exc)
    ctl = SlowWeights()
    for _ in range(650):
        task = ctl.due()
        ctl.finish(None if task is None else dict(cycle=1., own=-1., dyn=0.)[task])
    w = ctl.weights()
    assert .059 < w["cycle"] <= .06 and .005 <= w["own"] < .0051 and w["dyn"] == .04
    other = SlowWeights.restore(ctl.state_dict())
    for t in range(650):
        for ctrl in (ctl, other):
            ctrl.finish(((-1.) ** (t // 12)) if ctrl.due() else None)
        assert ctl.state_dict() == other.state_dict()
    assert ctl.weights() == ANCHOR
    print(f"{len(errors)} optimizer checks passed. Max absolute error {max(errors):.3g}.")
    print("Passed isolation, overlap, weight bounds, return to anchor and resume checks.")


if __name__ == "__main__":
    _self_test()

