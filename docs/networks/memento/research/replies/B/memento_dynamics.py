"""Training-only paired physical-effect prediction for a delayed PPO Actor.

No simulator or actor is bundled. Float coordinates use tile units with board edges
(0,0)..(18,32), centers (.5,.5)..(17.5,31.5). Adapt to the actor's coordinate system.
R = number of decision roots, C = packed non-WAIT candidate count, N = public slots.
Run 'python memento_dynamics.py' to check on CPU, or add '--bench' on a CUDA host.
"""
from __future__ import annotations
import argparse
from typing import NamedTuple
import torch
from torch import Tensor, nn
import torch.nn.functional as F

HORIZONS = (8, 13, 21)  # future *received* packets, first execution visible at h=5
START = 5


class Labels(NamedTuple):
    y: Tensor       # [B,3,N,5] delta hp, delta alive, dx/4, dy/4, mean delta hp
    valid: Tensor   # [B,3,N], bool


class Predictions(NamedTuple):
    wait: Tensor    # [R,3,N,5] natural change from original packet
    effect: Tensor  # [C,3,N,5] signed change relative to WAIT
    logits: Tensor  # [C,3,N,3] less / equal / more hp than WAIT


@torch.no_grad()
def labels(track: Tensor, known: Tensor) -> Labels:
    """Reference for C++ label extraction. Each branch tracks *root* IDs only.

    track[B,22,N,4] = public hp fraction, alive 0/1, x, y at received offsets
    0..21. Offset 0 is P(S_{t-1}), 1 is P(S_t), 21 is P(S_{t+20}).
    known[B,22,N]: true for valid values or confirmed death, false for missing
    observations, untracked objects and padding. No ID reuse or resurrection.
    Death is absorbing for this identity. Repeat the last terminal board on end.
    A missing sample conservatively invalidates the rest of this track.
    """
    assert track.shape[1] == max(HORIZONS)+1 and track.shape[-1] == 4
    assert known.shape == track.shape[:-1]
    x = torch.where(known[..., None], track.float(), 0.)
    alive = x[..., 1] > .5
    hp = torch.where(alive, x[..., 0], 0.)
    offsets = torch.arange(x.shape[1], device=x.device)[None, :, None]
    last = (offsets * alive.long()).cummax(dim=1).values
    xy = x[..., 2:4].gather(1, last[..., None].expand(-1, -1, -1, 2))
    good = known.long().cumprod(dim=1).bool() & alive[:, :1]
    result = []
    for h in HORIZONS:
        result.append(torch.cat((
            (hp[:, h] - hp[:, 0])[..., None],
            alive[:, h, :, None].float() - 1.,
            (xy[:, h] - xy[:, 0]) / 4.,
            (hp[:, START:h+1].mean(1) - hp[:, 0])[..., None]
        ), dim=-1))
    y = torch.stack(result, dim=1)
    valid = good[:, list(HORIZONS)]
    return Labels(torch.where(valid[..., None], y, 0.), valid)


def sample_board(board: Tensor, root: Tensor, xy: Tensor) -> Tensor:
    """Bilinear lookup on [R,32,18,D] in NHWC order, with border padding.
    root[M] int64 indexes rows, xy[M,2] in tiles. Positions have no gradient.
    Uses four indexed reads, avoiding a [C,32,18,D] copy. Use the actor's
    corresponding sampler instead when its grid geometry differs.
    """
    _, height, width, _ = board.shape
    px, py = (xy.detach().float() - .5).unbind(-1)
    px, py = px.clamp(0., width-1.), py.clamp(0., height-1.)
    x, y = px.long(), py.long()
    x1, y1 = (x+1).clamp_max(width-1), (y+1).clamp_max(height-1)
    wx, wy = (px-x).unsqueeze(-1).to(board), (py-y).unsqueeze(-1).to(board)
    row0 = torch.lerp(board[root,y,x], board[root,y,x1], wx)
    row1 = torch.lerp(board[root,y1,x], board[root,y1,x1], wx)
    return torch.lerp(row0, row1, wy)


class Interaction(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1 = nn.LayerNorm(64)
        self.qkv = nn.Linear(64, 192)
        self.proj = nn.Linear(64, 64)
        self.ff = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 128),
                                nn.SiLU(), nn.Linear(128, 64))

    def forward(self, x: Tensor, valid: Tensor) -> Tensor:
        b, n, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(b,n,3,4,16).permute(2,0,3,1,4).unbind(0)
        # A fully empty row is discarded by the loss. Keep one finite dummy key.
        key = valid | ((~valid.any(1, keepdim=True)) &
                       (torch.arange(n, device=x.device)[None] == 0))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=key[:,None,None,:])
        x = x + self.proj(a.transpose(1,2).reshape(b,n,64))
        return x + self.ff(x)


class PairedHead(nn.Module):
    """Feed only pre-action, player-visible features recomputed under BPTT.

    Dimensions 128 and 192 for entity and hand features are examples.
    For the no-message control pass messages=False. It retains the same FFN.
    """
    def __init__(self, d_entity=128, d_card=192, d_place=32, messages=True):
        super().__init__()
        self.entity = nn.Linear(d_entity+32+2, 64)
        self.hist = nn.Linear(160+192, 64)
        self.norm = nn.LayerNorm(64)
        self.natural = nn.Linear(64, len(HORIZONS)*5)
        self.action = nn.Linear(d_card+d_place+2, 128)
        self.geo = nn.Linear(8, 64)
        self.block = Interaction()
        self.messages = messages
        if not messages:
            del self.block.qkv, self.block.n1, self.block.proj
        self.out = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, len(HORIZONS)*8))
        # Fixed scales, no EMA target. Calibrate from a disjoint pilot if needed.
        self.register_buffer("s_wait", torch.tensor([.4,.6,1.,1.,.4]))
        self.register_buffer("s_effect", torch.tensor([.2,.35,.5,.5,.2]))
        self.register_buffer("w_measure", torch.tensor([.35,.2,.125,.125,.2]))
        self.register_buffer("w_time", torch.tensor([.2,.4,.4]))
        self.register_buffer("board_size", torch.tensor([18.,32.]))
        with torch.no_grad():
            self.out[-1].weight.mul_(.1)
            self.out[-1].bias.zero_()
            self.out[-1].bias.view(-1,8)[:,6] = 3.5  # initial prior for no HP effect

    def forward(self, entity: Tensor, at_entity: Tensor, xy: Tensor, valid: Tensor,
                hidden: Tensor, planner: Tensor, root: Tensor, card: Tensor,
                at_place: Tensor, place: Tensor) -> Predictions:
        """
        entity[R,N,De], at_entity[R,N,32], xy[R,N,2], valid[R,N] bool (context)
        hidden[R,160], planner[R,192], root[C] int64, card[C,Dc],
        at_place[C,Dp], place[C,2]. All padding must be finite.
        Context mask may include projectiles. Labels select only tracked old objects.
        card and at_place must correspond to the candidate, never a cached actual card.
        """
        r, n = valid.shape
        c = root.numel()
        z = self.entity(torch.cat((entity, at_entity, (xy/self.board_size).to(entity)), -1))
        z = self.norm(z + self.hist(torch.cat((hidden, planner), -1))[:, None])
        w = self.natural(F.silu(z)).reshape(r,n,len(HORIZONS),5).transpose(1,2)
        w = w.float() * self.s_wait
        if c == 0:
            return Predictions(w, w[:0], w[:0,...,:3])
        scale, shift = self.action(torch.cat(
            (card, at_place, (place/self.board_size).to(card)), -1)).chunk(2, dim=-1)
        d = xy[root].float() - place[:,None].float()
        r2 = d.square().sum(-1,keepdim=True)
        phi = torch.cat((d/self.board_size, d.asinh(), r2.log1p(),
                         (-r2/2).exp(), (-r2/8).exp(), (-r2/32).exp()), -1)
        v = F.silu((1+scale.tanh()[:,None])*z[root] + shift[:,None] + self.geo(phi.to(z)))
        v = self.block(v, valid[root]) if self.messages else v+self.block.ff(v)
        out = self.out(v).reshape(c,n,len(HORIZONS),8).transpose(1,2).float()
        return Predictions(w, out[...,:5]*self.s_effect, out[...,5:])

    def loss(self, pred: Predictions, wait: Labels, played: Labels, root: Tensor,
             *, sign_weight=.1, wait_weight=.2, hp_tol=1e-5,
             direct=False) -> tuple[Tensor, dict[str,Tensor]]:
        """Use exact same branch data for the direct vs difference ablation.
        In direct mode pred.effect is an absolute change from O_t. Set sign_weight=0
        in BOTH arms. Convert direct predictions to effects by subtracting pred.wait.
        Use root-specific masks for censoring. One vote per valid branch, not per slot.
        """
        def reduce(value, valid):
            den = valid.sum(-1)
            wt = self.w_time[None] * (den>0)
            per_h = (value * valid.float()).sum(-1) / den.clamp_min(1)
            per_branch = (per_h * wt).sum(-1) / wt.sum(-1).clamp_min(1e-7)
            return per_branch.sum() / (wt.sum(-1)>0).sum().clamp_min(1)
        def regression(residual, ref, valid):
            return reduce(((residual/ref).square()*self.w_measure).sum(-1),valid)

        with torch.autocast(device_type=pred.wait.device.type, enabled=False):
            base = regression(pred.wait-wait.y, self.s_wait, wait.valid)
            mask = played.valid & wait.valid[root]
            delta = played.y - wait.y[root]
            y = played.y if direct else delta
            main = regression(pred.effect-y, self.s_effect, mask)
            if sign_weight and not direct and root.numel():
                hp = delta[...,0]
                cls = 1+(hp>hp_tol).long()-(hp < -hp_tol).long()
                ce = -F.log_softmax(pred.logits,-1).gather(-1,cls[...,None]).squeeze(-1)
                event = reduce(ce, mask)
            else:
                event = base.new_zeros(())
            total = main + wait_weight*base + sign_weight*event
        return total, {"physical":main.detach(), "wait":base.detach(),"sign":event.detach()}


@torch.no_grad()
def effect_sums(pred: Tensor, target: Tensor, valid: Tensor):
    """Accumulate sums over games BEFORE computing skill = 1-SSE/energy.
    Inputs [B,H,N,D], valid[B,H,N]. Can also pass a-minus-b, both non-WAIT.
    Return [H,D]. Report zero-energy groups separately without using epsilon skill.
    """
    keep = valid[...,None]
    return ((pred-target).square()*keep).sum((0,2)), (target.square()*keep).sum((0,2))


@torch.no_grad()
def grid_support_energy(truth: Tensor, support: Tensor, valid: Tensor | None = None):
    """For the legacy head, truth = grid_A - grid_B in the SAME 16x9x8 units.
    truth [pairs,H,16,9,8], support [pairs,16,9] union of both action footprints.
    Return two [H,8] sums. Divide after aggregation. The ratio is an upper bound
    on the zero-relative skill of any predictor identically zero outside support.
    """
    assert truth.ndim == 5 and support.shape == truth.shape[:1]+truth.shape[2:4]
    energy = truth.double().square()
    if valid is not None:
        energy = torch.where(valid, energy, 0.)
    inside = torch.where(support[:,None,:,:,None],energy,0.)
    return inside.sum((0,2,3)), energy.sum((0,2,3))


@torch.no_grad()
def paired_skill_ci(sse_a: Tensor, sse_b: Tensor, energy: Tensor,
                    draws=2000, seed=13):
    """Paired cluster bootstrap for one predeclared contrast, e.g. enemy HP at h=13.
    Each input is a 1D vector of sums by independent GAME (or independent block).
    Use identical targets and masks. Positive means A improves over B.
    No extrapolation to unseen opponent distributions. Near-zero groups need review.
    """
    s1,s2,en = (x.detach().double().cpu() for x in (sse_a,sse_b,energy))
    assert en.ndim == 1 and s1.shape == s2.shape == en.shape and len(en) > 0
    if en.sum() <= 0:
        raise ValueError("No true effects. Report absolute false response instead.")
    gap = s2 - s1
    rng = torch.Generator().manual_seed(seed)
    parts = []
    for start in range(0,draws,64):
        idx = torch.randint(len(en),(min(64,draws-start),len(en)),generator=rng)
        den = en[idx].sum(1)
        parts.append(gap[idx].sum(1)[den>0] / den[den>0])
    samples = torch.cat(parts)
    if not len(samples):
        raise ValueError("Bootstrap sample has no nonzero effects.")
    q = samples.quantile(torch.tensor([.025,.975],dtype=torch.float64))
    return dict(skill_a=float(1-s1.sum()/en.sum()), skill_b=float(1-s2.sum()/en.sum()),
                gap=float(gap.sum()/en.sum()), ci95=q.tolist(),
                zero_energy_resamples=draws-len(samples))


def macs(r=192, c=240, n=48, de=128, dc=192, dp=32):
    """Linear and attention matmuls only. One multiply-add counts as one MAC."""
    wait = r*(n*(de+32+2)*64 + (160+192)*64 + n*64*15)
    act = c*((dc+dp+2)*128 + n*8*64 + n*64*24)
    attn_ff = c*(8*n*64**2 + 2*n*n*64)
    return wait+act+attn_ff


def example(device, r=8, c=10, n=48):
    def leaf(*shape):
        return torch.randn(*shape, device=device, requires_grad=True)
    root = torch.arange(c,device=device) % r
    xy = torch.rand(r,n,2,device=device)*torch.tensor([18.,32.],device=device)
    place = torch.rand(c,2,device=device)*torch.tensor([18.,32.],device=device)
    valid = torch.ones(r,n,dtype=torch.bool,device=device)
    valid[:,-2:] = False
    if r > 1:
        valid[-1,:] = False
    args = (leaf(r,n,128), leaf(r,n,32), xy, valid, leaf(r,160), leaf(r,192),
            root, leaf(c,192), leaf(c,32), place)
    track = torch.zeros(r+c,22,n,4,device=device)
    track[...,:2] = 1.
    track[...,2:] = torch.cat((xy, xy[root]))[:,None]
    track[r:,7:,1,0] = .5
    track[r:,10:,1,1] = 0.
    track[r:,7:,2,2] += 1.
    known = torch.cat((valid, valid[root]))[:,None].expand(-1,22,-1).clone()
    known[r:,12:,3] = False
    lab = labels(track, known)
    return args, Labels(lab.y[:r],lab.valid[:r]), Labels(lab.y[r:],lab.valid[r:])


def check():
    torch.manual_seed(137)
    net = PairedHead()
    args, w, p = example("cpu")
    root = args[6]
    assert w.y.abs().max().item() == 0
    assert p.y[0,0,1,0].item() == -.5 and p.y[0,1,1,1].item() == -1
    assert abs(p.y[0,0,2,2].item() - .25) < 1e-6 and p.y[0,0,1,4].item() == -.25
    assert p.valid[0,:,3].tolist() == [True,False,False]
    pred = net(*args)
    assert pred.effect.shape == (10,3,48,5)
    loss, _ = net.loss(pred,w,p,root)
    loss.backward()
    for j in (0,1,4,5,7,8):
        grad = args[j].grad
        assert grad is not None and grad.isfinite().all() and grad.abs().sum()>0
    with torch.no_grad():
        # Same roots with changed padding, swapped candidates and a permuted board.
        args[0][~args[3]] += 100
        args[2][~args[3]] -= 50
        q = net(*args)
        mask = p.valid[...,None].expand_as(pred.effect)
        torch.testing.assert_close(q.effect[mask],pred.effect[mask])
        order = torch.randperm(len(root))
        q = net(*args[:6],*(a[order] for a in args[6:]))
        torch.testing.assert_close(q.effect[mask[order]],pred.effect[order][mask[order]])
        perm = torch.randperm(48)
        q = net(*(a[:,perm] for a in args[:4]),*args[4:])
        m = mask[:,:,perm]
        torch.testing.assert_close(q.effect[m], pred.effect[:,:,perm][m],atol=1e-5,rtol=1e-4)
        # The architecture permits action dependence for distant slots even at init.
        altered = net(*args[:7],args[7]+1.,*args[8:])
        far = ((args[2][root]-args[9][:,None]).norm(dim=-1)>8) & args[3][root]
        assert (altered.effect-pred.effect)[:,0][far].abs().max()>0
        a0 = (*args[:6],*(a[:0] for a in args[6:]))
        p0 = Labels(p.y[:0],p.valid[:0])
        assert torch.isfinite(net.loss(net(*a0),w,p0,root[:0])[0])
        small = PairedHead(messages=False)
        assert torch.isfinite(small.loss(small(*args),w,p,root,direct=True)[0])
        zero = torch.zeros_like(p.y)
        sse, energy = effect_sums(zero,p.y,p.valid)
        assert torch.allclose(sse,energy)
    truth = torch.ones(2,3,16,9,8)
    support = torch.zeros(2,16,9,dtype=torch.bool)
    support[:,:4,:] = True
    inside, energy = grid_support_energy(truth,support)
    assert torch.all(inside/energy == .25)
    ci = paired_skill_ci(torch.zeros(6),torch.ones(6),torch.ones(6),draws=128)
    assert ci["gap"] == 1. and ci["ci95"] == [1.,1.]
    board = torch.arange(4.).view(1,2,2,1).requires_grad_()
    vals = sample_board(board,torch.tensor([0,0]),torch.tensor([[.5,.5],[1.,1.]]))
    torch.testing.assert_close(vals.flatten(),torch.tensor([0.,1.5]))
    vals.sum().backward()
    assert board.grad.sum() == 2
    print("CPU synthetic checks passed. Parameters:",sum(x.numel() for x in net.parameters()))
    print("Forward MACs (R=192,C=240,N=48):",macs())


def bench(r,c,iters):
    """Incremental CUDA peak + forward/loss/backward. No actor, optimizer or CPU sim."""
    if not torch.cuda.is_available():
        raise SystemExit("Benchmark requires a CUDA GPU")
    model = PairedHead().cuda()
    args, w, p = example("cuda",r,c)
    def reset():
        model.zero_grad(set_to_none=True)
        for x in args:
            x.grad = None
    def step():
        reset()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pred = model(*args)
            loss = model.loss(pred,w,p,args[6])[0]
        loss.backward()
    for _ in range(20):
        step()
    reset()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    initial = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start.record()
    for _ in range(iters):
        step()
    end.record()
    torch.cuda.synchronize()
    print(f"R={r}, C={c}, mean={start.elapsed_time(end)/iters:.3f} ms, "
          f"peak delta={(torch.cuda.max_memory_allocated()-initial)/2**20:.2f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench",action="store_true")
    parser.add_argument("--roots",type=int,default=16)
    parser.add_argument("--candidates",type=int,default=20)
    parser.add_argument("--iters",type=int,default=100)
    opt = parser.parse_args()
    check()
    if opt.bench:
        bench(opt.roots,opt.candidates,opt.iters)
