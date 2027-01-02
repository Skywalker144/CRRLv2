"""Board networks. Public packet adapter in board_player."""
from itertools import permutations
import math

import torch
from torch import nn
from torch.nn import functional as F

from ._parameters import AUX_DIMS
from .apex import ActorOutput
from .board_input import BoardEncoder, BoardFrames, motion, patch_masks
from .board_trunks import BoardStage, FullBoardStage
from .primitives import even_pool_2d
from .symmetry import mirror_tiles


def _gather(rows, index):
    return rows.gather(1, index[..., None].expand(-1, -1, rows.size(-1)))


def _unit(x):
    """Bound the gain near zero, preserving spatial and card differences."""
    return F.rms_norm(x, (x.size(-1),), eps=1e-4).to(x.dtype)


def _unpatch(x):
    # Within a patch the four child cells are TL, TR, BL, BR.
    grid = x.view(len(x), 16, 9, 2, 2, 32)
    return grid.transpose(2, 3).reshape(len(x), 32, 18, 32)


class PlayerMemory(nn.Module):
    """A single FP32 LSTM per player. The input gates are batched over time."""
    def __init__(self, summary_width=992):
        super().__init__()
        self.summary = nn.Sequential(nn.RMSNorm(summary_width, eps=1e-5),
                                     nn.Linear(summary_width, 256), nn.SiLU())
        self.gates = nn.Linear(256, 4*256)
        self.recurrent = nn.Linear(256, 4*256, bias=False)
        self.write = nn.Linear(256, 192, bias=False)
        with torch.no_grad():
            self.gates.bias[256:512].fill_(1.)

    def forward(self, board, tokens, events, state, reset, visible):
        # Keep clicks and rare, spatially local events visible to both trunks.
        # Empty skill and pending rows were masked to zero by the first stage.
        actions = tokens[:, 9] + tokens[:, 10:12].mean(1) + tokens[:, 12:].mean(1)
        x = torch.cat((tokens[:, 8], tokens[:, :8].mean(1), actions,
                       board.mean(1), board.amax(1), events), -1)
        return self._recur(x, state, reset, visible)

    def _recur(self, x, state, reset, visible):
        x = self.summary(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            gates = self.gates(x.float()).unflatten(0, reset.shape)
            h, c = state['h'], state['c']
            history = []
            for t, sample in enumerate(gates.unbind(1)):
                clear = reset[:, t, None]
                h = h.masked_fill(clear, 0)
                c = c.masked_fill(clear, 0)
                i, f, g, o = (sample + self.recurrent(h)).chunk(4, -1)
                c = torch.where(visible[:, t, None], f.sigmoid()*c + i.sigmoid()*g.tanh(), c)
                h = torch.where(visible[:, t, None], o.sigmoid()*c.tanh(), h)
                history.append(h)
        writes = self.write(torch.stack(history, 1).flatten(0, 1))
        return writes, h, c


class EnemyMemory(PlayerMemory):
    """Keep enemy deployments distinct from persistent units and from expired effects."""
    def __init__(self):
        super().__init__(7 * 192 + 32)
        nn.init.zeros_(self.write.weight)

    def forward(self, board, tokens, events, state, reset, visible, masks, held, preview):
        active, enemy, new = masks

        def pool(x, mask, *, mean=False):
            count = mask.sum(1, keepdim=True).float().clamp_min(1)
            total = x.masked_fill(~mask[..., None], 0).sum(1, dtype=torch.float32)
            return total / count if mean else total * count.rsqrt()

        maximum = board.masked_fill(~active[..., None], -torch.inf).amax(1)
        maximum = maximum.masked_fill(~active.any(1, keepdim=True), 0)
        actions = tokens[:, 9] + tokens[:, 10:12].mean(1) + tokens[:, 12:].mean(1)
        x = torch.cat((tokens[:, 8], pool(tokens[:, :8], held, mean=True),
                       pool(tokens[:, :8], preview), actions, pool(board, enemy),
                       pool(board, new), maximum, events), -1)
        return self._recur(x, state, reset, visible)


class _Placement(nn.Module):
    """Score ordinary cell centres and even-footprint intersections separately."""
    def __init__(self, *, patches, version, fine_width):
        super().__init__()
        self.patches = patches
        self.version = version
        self.coarse = nn.Linear(192, 128 if patches else 32)
        if patches:
            # Start without an artificial 2x2 checkerboard. Children learn independently.
            with torch.no_grad():
                for p in (self.coarse.weight, self.coarse.bias):
                    p.copy_(p[:32].repeat((4,) + (1,)*(p.ndim-1)))
        self.fuse = nn.Linear(32 + fine_width, 32)
        self.film = nn.Linear(384, 96)

    def anchors(self, board, fine):
        coarse = self.coarse(board)
        coarse = _unpatch(coarse) if self.patches else coarse.unflatten(1, (32, 18))
        fine_centres = fine[:, 1::2, 1::2]
        fine_corners = fine[:, 2:-1:2, 2:-1:2]
        pairs = coarse[:, :, 1:] + coarse[:, :, :-1]
        adjacent = (pairs[:, 1:] + pairs[:, :-1]) * .25
        if self.version == 2:
            coarse, adjacent = _unit(coarse), _unit(adjacent)
            fine_centres, fine_corners = _unit(fine_centres), _unit(fine_corners)
        centres = torch.cat((coarse, fine_centres), -1)
        corners = torch.cat((adjacent, fine_corners), -1)
        corners = F.pad(corners, (0, 0, 1, 0, 1, 0))
        return self.fuse(torch.stack((centres, corners), 1).flatten(2, 3))

    def _placement(self, obs, board, fine, tokens, context):
        hands = _gather(tokens[:, :8], obs.hand.clamp_min(0))
        hands = hands.masked_fill((obs.hand < 0)[..., None], 0)
        query = torch.cat((hands, context[:, None].expand_as(hands)), -1)
        scale, bias, key = self.film(query).chunk(3, -1)
        cells = self.anchors(board, fine)
        feat = torch.where(obs.even[..., None, None], cells[:, 1:2], cells[:, 0:1])
        if self.version == 2:
            # Normalize along channels only. No mixing across hands, tiles or episodes.
            local = _unit(F.silu(feat*(1 + .5*scale.tanh()[:, :, None]) + .5*bias[:, :, None]))
            key = key * torch.rsqrt(1 + key.square().mean(-1, keepdim=True))
        else:
            local = F.silu(feat*(1 + scale.tanh()[:, :, None]) + bias[:, :, None])
        tiles = (local @ key.unsqueeze(-1)).squeeze(-1).float() * (32 ** -.5)
        return query, local, tiles


class PlacementHead(_Placement):
    def __init__(self, *, patches=False, version=2):
        super().__init__(patches=patches, version=version, fine_width=48)
        self.card = nn.Sequential(nn.Linear(416, 128), nn.SiLU(), nn.Linear(128, 1))
        self.skill = nn.Sequential(nn.Linear(384, 64), nn.SiLU(), nn.Linear(64, 1))
        self.wait = nn.Linear(192, 1)

    def forward(self, obs, board, fine, tokens, context):
        query, local, tiles = self._placement(obs, board, fine, tokens, context)
        # Placement evidence is internal. Policy normalisation stays external.
        mask = obs.tile_mask()
        weights = tiles.detach().masked_fill(~mask, -1e9).softmax(-1) * mask
        evidence = (weights[:, :, None].to(local.dtype) @ local).squeeze(2)
        cards = self.card(torch.cat((query, evidence), -1)).squeeze(-1)
        skills = tokens[:, 10:12]
        skill = self.skill(torch.cat((skills, context[:, None].expand_as(skills)), -1))
        act = torch.cat((self.wait(context), cards, skill.squeeze(-1)), -1)
        return act.float(), tiles


def _placement_stats(tiles, mask, even, spell):
    """Detached legal placement statistics in separate troop and spell channels."""
    def total(x):
        # Intersection column zero is excluded. Its reflection has a one-cell shift.
        return (x + mirror_tiles(x, even)).sum(-1) * .5

    raw = tiles.detach().float()
    has = mask.any(-1)
    n = mask.sum(-1).float().clamp_min(1)
    peak = raw.masked_fill(~mask, -torch.inf).amax(-1).masked_fill(~has, 0)
    shift = (raw - peak[..., None]).masked_fill(~mask, -1e9)
    exp = shift.exp()
    denom = total(exp).clamp_min(1e-8)
    log_z = denom.log()
    excess = (peak + log_z - n.log()).masked_fill(~has, 0)
    mean = total(raw.masked_fill(~mask, 0)) / n
    entropy = -total((exp / denom[..., None]) * (shift - log_z[..., None]))
    entropy = (entropy / n.clamp_min(2).log()).masked_fill(n <= 1, 0)
    stats = torch.cat(((torch.stack((peak, excess, mean), -1) / 8).clamp(-2, 2),
                       entropy.clamp(0, 1)[..., None]), -1)
    return torch.cat((stats * ~spell[..., None], stats * spell[..., None]), -1)


class ComparisonHead(_Placement):
    """Joint WAIT/card/skill comparison with a slot-independent public budget."""
    def __init__(self):
        super().__init__(patches=True, version=2, fine_width=64)
        self.home_half = nn.Parameter(torch.zeros(32, 9))
        self.evidence = nn.Linear(32, 192, bias=False)
        self.quality = nn.Linear(8, 192, bias=False)
        nn.init.zeros_(self.quality.weight)
        self.wait_in = nn.Linear(3*192 + 14, 192)
        self.compare = nn.Linear(384, 192, bias=False)
        self.norm = nn.RMSNorm(192, eps=1e-5)
        self.out = nn.Linear(192, 1, bias=False)
        self.wait_bias = nn.Parameter(torch.zeros(1))

    def _prior(self, even):
        home = torch.cat((self.home_half, self.home_half.flip(1)), 1)[None, ..., None]
        return torch.where(even[..., None], even_pool_2d(home).reshape(1, 1, 576),
                           home.reshape(1, 1, 576))

    @staticmethod
    def _economy(obs, playable, count):
        # Columns 0:9 contain time, rate, OT, tiebreak, elixir, free, promised and crowns.
        g = obs.attributes[:, 8, :9]
        cost = obs.attributes[:, :8, 32].gather(1, obs.hand.clamp_min(0))
        held = obs.hand >= 0
        deficit = cost - g[:, 5:6]
        short = held & (deficit > 0)

        def minimum(x, valid):
            return x.masked_fill(~valid, torch.inf).amin(1).masked_fill(~valid.any(1), 0)

        derived = torch.stack((minimum(cost, playable), cost.masked_fill(~held, 0).amax(1),
                               short.any(1), minimum(deficit, short),
                               count.float().clamp_min(1).log() / math.log(6)), 1)
        return torch.cat((g, derived), 1)

    def forward(self, obs, board, fine, tokens, context):
        query, local, tiles = self._placement(obs, board, fine, tokens, context)
        tiles = tiles + self._prior(obs.even)
        mask = obs.tile_mask()
        weights = tiles.detach().masked_fill(~mask, -1e9).softmax(-1) * mask
        evidence = (weights[:, :, None].to(local.dtype) @ local).squeeze(2)
        quality = _placement_stats(tiles, mask, obs.even, obs.spell)
        cards = query[..., :192] + self.evidence(evidence) + self.quality(quality)

        # Canonical base-card order makes both floating-point reductions independent
        # of display slots, even when Mirror displays the same ID as its source.
        order = obs.card_id[:, :8].gather(1, obs.hand.clamp_min(0)).masked_fill(obs.hand < 0, 256).argsort(1)
        playable = mask.any(-1)
        avail = torch.cat((playable.gather(1, order), obs.skills & obs.valid[:, 10:12]), 1)
        options = torch.cat((_gather(cards, order), tokens[:, 10:12]), 1)
        count = avail.sum(1)
        total = options.masked_fill(~avail[..., None], 0).sum(1)
        mean = total / count[:, None].clamp_min(1)
        maximum = options.masked_fill(~avail[..., None], -torch.inf).amax(1)
        maximum = maximum.masked_fill(count[:, None] == 0, 0)
        econ = self._economy(obs, playable, count)
        # The 590-wide BF16 projection can round differently at rollout (768)
        # and replay (256) batch sizes. Keep this small budget comparison in FP32.
        with torch.autocast(device_type=context.device.type, enabled=False):
            budget = torch.cat((context, mean, maximum, econ), 1).float()
            wait = context.float() + F.silu(self.wait_in(budget))
        tok7 = torch.cat((wait[:, None], options), 1)
        mean7 = (wait + total) / (count[:, None] + 1)
        compared = self.compare(torch.cat((tok7, tok7 - mean7[:, None]), -1))
        scores = self.out(self.norm(tok7 + F.silu(compared))).squeeze(-1).float()
        action = torch.cat((scores[:, :1] + self.wait_bias, scores[:, 1:5].gather(1, order.argsort(1)),
                            scores[:, 5:]), 1)
        return action, tiles


class CycleHead(nn.Module):
    """Shared scorer of complete hypotheses in ABC, ACB, BAC, BCA, CAB, CBA order."""
    def __init__(self, width=192):
        super().__init__()
        self.register_buffer('orders', torch.tensor(list(permutations(range(3)))))
        self.score = nn.Sequential(nn.Linear(4*width, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, obs, cards, context):
        held, preview = obs.visible_cards()
        hidden = obs.valid[:, :8] & ~(held | preview)
        ids = obs.card_id[:, :8].masked_fill(~hidden, 256)
        top = _gather(cards, ids.argsort(-1)[:, :3])
        hypotheses = top[:, self.orders].flatten(2)
        features = torch.cat((hypotheses, context[:, None].expand(-1, 6, -1)), -1)
        scores = self.score(features).squeeze(-1)
        # Public coverage only. Deployment count and true queue validity
        # remain separate, delayed training-label checks.
        ready = (hidden.sum(1) == 3) & (held.sum(1) == 4) & preview.any(1)
        return scores.masked_fill(~ready[:, None], 0)


class BoardActor(nn.Module):
    """The input already contains the delayed observation and public action echo."""
    def __init__(self, kind, enabled_aux=(), *, version=2):
        super().__init__()
        if version not in (1, 2) or (version == 1 and kind in ('tf', 'tf_v2')):
            raise ValueError('Unsupported board architecture version')
        enabled = frozenset(enabled_aux)
        if enabled - AUX_DIMS.keys():
            raise ValueError('Unexpected auxiliary head')
        self.tf_v2 = kind == 'tf_v2'
        self.encoder = BoardEncoder(patches=kind in ('tf', 'tf_v2'), version=version, tf_v2=self.tf_v2)
        self.memory = EnemyMemory() if self.tf_v2 else PlayerMemory()
        self.readout = ComparisonHead() if self.tf_v2 else PlacementHead(patches=kind == 'tf', version=version)
        self.board_norm = nn.RMSNorm(192, eps=1e-5)
        self.token_norm = nn.RMSNorm(192, eps=1e-5)
        self.context = nn.Sequential(nn.Linear(384, 192), nn.SiLU())
        self.before = FullBoardStage() if self.tf_v2 else BoardStage(kind)
        self.after = FullBoardStage() if self.tf_v2 else BoardStage(kind)
        self.aux = nn.ModuleDict({
            name: CycleHead() if name == 'self_cycle' else nn.Linear(192, width)
            for name, width in AUX_DIMS.items() if name in enabled
        })

    @staticmethod
    def initial_state(batch_size, device):
        return dict(h=torch.zeros(batch_size, 256, device=device),
                    c=torch.zeros(batch_size, 256, device=device),
                    occupancy=torch.zeros(batch_size, 32, 18, 8, device=device),
                    ready=torch.zeros(batch_size, device=device, dtype=torch.bool))

    def forward(self, obs: BoardFrames, state, reset_before, enabled_aux=()):
        b, t = reset_before.shape
        if not t or b*t != len(obs.maps):
            raise ValueError('Expected [batch,time] reset mask and batch-major frames')
        visible = obs.valid[:, :8].any(1).view(b, t)
        delta, last = motion(obs.occupancy, state['occupancy'], state['ready'], reset_before, visible)
        board, tokens, fine, events = self.encoder(obs, delta)
        if self.encoder.version == 2:
            card_input = tokens[:, :8]
        meta = obs.valid, obs.xy, obs.located
        if self.tf_v2:
            # Canonicalize the eight unpositioned rows for exact attention and
            # pooling reductions. Restore caller indexing before hand selection.
            order = obs.card_id[:, :8].argsort(1)
            tokens = torch.cat((_gather(tokens[:, :8], order), tokens[:, 8:]), 1)
            valid = torch.cat((obs.valid[:, :8].gather(1, order), obs.valid[:, 8:]), 1)
            held, preview = (x.gather(1, order) for x in obs.visible_cards())
            masks = patch_masks(obs)
            meta = valid, obs.xy, obs.located, masks[0]
            board, tokens = self.before(board, tokens, *meta)
            write, h, c = self.memory(board, tokens, events, state, reset_before, visible,
                                      masks, held, preview)
            tokens = (tokens + write[:, None]).masked_fill(~valid[..., None], 0)
        else:
            board, tokens = self.before(board, tokens, *meta)
            write, h, c = self.memory(board, tokens, events, state, reset_before, visible)
            tokens = torch.cat((tokens[:, :8], tokens[:, 8:9] + write[:, None], tokens[:, 9:]), 1)
        board, tokens = self.after(board, tokens, *meta)
        if self.tf_v2:
            tokens = torch.cat((_gather(tokens[:, :8], order.argsort(1)), tokens[:, 8:]), 1)
        board = self.board_norm(board)
        tokens = self.token_norm(tokens)
        if self.encoder.version == 2:
            # Retain a direct card-identity path alongside the contextualized tokens.
            cards = _unit(tokens[:, :8] + .5 * _unit(card_input))
            tokens = torch.cat((cards, tokens[:, 8:]), 1)
        context = self.context(torch.cat((tokens[:, 8], write), -1))
        action, tiles = self.readout(obs, board, fine, tokens, context)
        aux = {}
        for name in enabled_aux:
            head = self.aux[name]
            x = head(obs, tokens[:, :8], context) if name == 'self_cycle' else head(context)
            if name == 'opp_cycle':
                x = x.unflatten(-1, (124, 5))
            aux[name + '_logits'] = x.float()
        out = ActorOutput(action, tiles, **aux)
        return out.reshape(b, t), dict(h=h, c=c, occupancy=last, ready=visible[:, -1].clone())
