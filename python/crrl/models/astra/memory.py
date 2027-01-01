"""Causal retrieval on physical time and two differentiable, learned time scales."""
import torch
from torch import nn
from torch.nn import functional as F

from .encode import linear, mean, norm


WINDOW = 192
STATE = {
    'h': ([384], torch.float32),
    'history': ([WINDOW - 1, 256], torch.bfloat16),
    'length': ([], torch.int32),
    'types': ([364], torch.int32),
    'density': ([2, 32, 18, 8], torch.float32),
}


def gather_time(x, index):
    return x.flatten(2).gather(1, index[..., None].expand(-1, -1, x.flatten(2).size(-1))).view(
        *index.shape, *x.shape[2:])


class Timeline:
    """Index valid frames, including right-aligned history. A reset precedes its frame."""
    def __init__(self, reset, visible, length):
        self.reset, self.visible = reset, visible
        self.pos = visible.int().cumsum(1)
        self.floor = torch.where(reset, self.pos - visible.long(), -length[:, None].long()).cummax(1).values
        length = self.pos - self.floor
        self.before = length - visible.long()
        self.end = length[:, -1].clamp_max(WINDOW - 1).int()

    def shifts(self, x, old):
        """Return lag 1..K and the updated suffix. Never advance on padding."""
        b, t = self.visible.shape
        k = old.shape[1]
        seq = torch.cat((old, x), 1)
        if t == 1:
            suffix = torch.where(self.visible[:, :, None], seq[:, 1:].flatten(2), old.flatten(2))
            suffix = suffix.view_as(old)
            lags = [old[:, k-i:k-i+1] for i in range(1, k+1)]
        else:
            past = torch.arange(1-k, 1, device=x.device).expand(b, -1)
            rank = torch.cat((past, self.pos), 1)
            requested = torch.cat([self.pos - i for i in range(1, k+1)] + [past + self.pos[:, -1:]], 1)
            indices = torch.searchsorted(rank, requested)
            batches = gather_time(seq, indices)
            suffix = batches[:, -k:]
            lags = batches[:, :-k].split(t, 1)
        keep = self.end[:, None] + torch.arange(1-k, 1, device=x.device) > 0
        suffix = suffix.flatten(2).masked_fill(~keep[..., None], 0).view_as(old)
        return lags, suffix

    def movement(self, density, old):
        b, t = self.visible.shape
        d = density.view(b, t, 32, 18, 8)
        (prev, older), tail = self.shifts(d, old)
        valid = (self.before[..., None] >= torch.arange(1, 3, device=d.device)) & self.visible[..., None]
        pair = valid[:, :, None, None].expand(-1, -1, 32, 18, -1)
        delta = (d - prev).masked_fill(~pair[..., :1], 0)
        prev_delta = (prev - older).masked_fill(~pair[..., 1:], 0)
        signals = torch.cat((d, delta, prev_delta, pair), -1)
        return F.pad(signals, (0, 6)).flatten(0, 1), tail

    def archive(self, evidence, old):
        """Share one [B,191+T,256] matrix across all T queries."""
        b, t = self.visible.shape
        times = torch.arange(2-WINDOW, 1, device=evidence.device).expand(b, -1)
        rank = torch.cat((times, self.pos), 1)
        source = torch.cat((old, evidence.view(b, t, -1).bfloat16()), 1)
        age = self.pos[:, :, None] - rank[:, None]
        present = torch.cat((torch.ones_like(times, dtype=torch.bool), self.visible), 1)
        allowed = ((age >= 0) & (age < WINDOW) & (rank[:, None] > self.floor[..., None])
                   & present[:, None] & self.visible[..., None])
        if t == 1:
            tail = torch.where(self.visible[..., None], source[:, 1:], old)
        else:
            indices = torch.searchsorted(rank, times + self.pos[:, -1:])
            tail = gather_time(source, indices)
        tail = tail.masked_fill((times + self.end[:, None] <= 0)[..., None], 0)
        return source.float(), age, allowed, tail


class Observe(nn.Module):
    def __init__(self):
        super().__init__()
        self.record = linear(9*128, 96)
        self.scene = linear(8*128 + 160, 256)

    def forward(self, timeline, types, codes, old, patches, tokens, valid, held, preview):
        b, t = timeline.visible.shape
        codes = codes.view(b, t, -1)
        _, tail = timeline.shifts(codes, old[:, None])
        # Embed each multiset exactly once, including the one-frame raw prefix.
        all_types = types(torch.cat((old[:, None], codes), 1))
        current = all_types[:, 1:]
        (prior,), _ = timeline.shifts(current, all_types[:, :1])
        delta = (current-prior).masked_fill((timeline.before < 1)[..., None], 0)
        facts = self.record(torch.cat((tokens[:, 8], tokens[:, 16:].flatten(1)), 1))
        evidence = torch.cat((torch.asinh(delta).flatten(0, 1), norm(facts).float()), 1)
        scene = torch.cat((tokens[:, 8], mean(tokens[:, :8], held), mean(tokens[:, :8], preview),
                           tokens[:, 9], mean(tokens[:, 10:12], valid[:, 10:12]),
                           mean(tokens[:, 12:16], valid[:, 12:16]), patches.mean(1), patches.amax(1),
                           torch.asinh(current).flatten(0, 1).to(tokens.dtype)), 1)
        return evidence, norm(F.silu(self.scene(scene))), tail[:, 0]


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRUCell(512, 384)
        self.query = linear(384, 6*256)
        self.rate = nn.Linear(256, 2)
        self.relative = nn.Parameter(torch.zeros(6, 17))
        self.null = nn.Parameter(torch.zeros(6))
        self.read = linear(256, 128)
        self.roles = nn.Parameter(.1 * torch.randn(6, 128))
        self.hidden = linear(384, 256)

    def recurrent(self, timeline, x, h):
        # Precompute all input gates. Only the hidden projection is serial.
        gru = self.gru
        inputs = F.linear(x, gru.weight_ih, gru.bias_ih).unflatten(0, timeline.reset.shape)
        states = []
        for i, gates in enumerate(inputs.unbind(1)):
            h = h.masked_fill(timeline.reset[:, i, None], 0)
            ir, iz, iv = gates.chunk(3, -1)
            hr, hz, hv = F.linear(h, gru.weight_hh, gru.bias_hh).chunk(3, -1)
            candidate = (iv + (ir + hr).sigmoid()*hv).tanh()
            update = candidate + (iz + hz).sigmoid() * (h - candidate)
            h = torch.where(timeline.visible[:, i, None], update, h)
            states.append(h)
        return torch.stack(states, 1).flatten(0, 1), h

    def distances(self, source, age, allowed):
        logits = self.rate(source)
        rate = logits.sigmoid().transpose(1, 2)
        # Mask first. Whole-episode prefix subtraction lets roundoff depend on
        # unrelated games. A triangular product also supports deterministic CUDA.
        steps = rate[:, :, None] * allowed[:, None]
        n = source.size(1)
        index = torch.arange(n, device=source.device)
        after = (index[:, None] > index[None]).float()
        progress = steps @ after
        # Two heads use elapsed time, two heads share each learned clock.
        elapsed = age.clamp(0, WINDOW-1).float()[:, None]
        dist = torch.cat((elapsed, progress), 1).repeat_interleave(2, dim=1)
        logmass = F.pad(F.logsigmoid(logits).transpose(1, 2), (0, 0, 1, 0))
        logmass = logmass.repeat_interleave(2, dim=1)
        x = 2 * torch.log2(1 + dist.clamp(0, WINDOW-1))
        left = x.long()
        head = torch.arange(6, device=source.device)[None, :, None, None]
        bias = torch.lerp(self.relative[head, left], self.relative[head, left+1], x-left)
        return bias + logmass[:, :, None]

    def retrieve(self, timeline, evidence, queries, old):
        source, age, allowed, tail = timeline.archive(evidence, old)
        b, t = timeline.reset.shape
        # Fold heads into the query axis, so matmul never copies the archive six times.
        q = queries.reshape(b, t*6, 256)
        scores = (q @ norm(source).transpose(1, 2) / 16).view(b, t, 6, -1).transpose(1, 2)
        scores = scores + self.distances(source, age, allowed)
        scores = scores.masked_fill(~allowed[:, None], -torch.inf)
        empty = self.null[None, :, None, None].expand(b, -1, t, 1)
        weights = torch.cat((scores, empty), -1).softmax(-1)[..., :-1]
        values = weights.transpose(1, 2).reshape(b, t*6, -1) @ source
        return values.reshape(b*t, 6, 256), tail

    def forward(self, timeline, evidence, scene, state):
        with torch.autocast(device_type=evidence.device.type, enabled=False):
            h, last = self.recurrent(timeline, torch.cat((evidence, scene.float()), 1), state['h'])
            reads, history = self.retrieve(timeline, evidence, self.query(norm(h)), state['history'])
        tokens = self.read(reads)
        tokens = tokens + self.roles.to(tokens.dtype)
        hidden = self.hidden(h).view(-1, 2, 128)
        memory = norm(torch.cat((hidden, tokens), 1))
        belief = torch.cat((norm(h), memory[:, 2:].flatten(1).float()), 1)
        return memory, belief, last, history
