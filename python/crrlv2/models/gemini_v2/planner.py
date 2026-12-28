"""2-layer tactical Planner and Detached-Evidence FiLM + Pairwise ComparisonHead."""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..board_input import BoardFrames
from ..primitives import even_pool_2d
from ..symmetry import mirror_tiles
from .objects import RMSNorm


def _unit(x: Tensor) -> Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-4).to(x.dtype)


def _gather(rows: Tensor, index: Tensor) -> Tensor:
    return rows.gather(1, index.unsqueeze(-1).expand(-1, -1, rows.size(-1)))


class PlannerBlock(nn.Module):
    """Self-attention over 16 semantic decision tokens + cross-attention to 78 arena/memory tokens."""
    def __init__(self, width: int = 192, heads: int = 6, ff_width: int = 320):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads

        self.n1 = RMSNorm(width)
        self.sqkv = nn.Linear(width, 3 * width, bias=False)
        self.sq_norm = RMSNorm(self.head_dim)
        self.sk_norm = RMSNorm(self.head_dim)
        self.so = nn.Linear(width, width, bias=False)

        self.n2 = RMSNorm(width)
        self.cq = nn.Linear(width, width, bias=False)
        self.cq_norm = RMSNorm(self.head_dim)
        self.co = nn.Linear(width, width, bias=False)

        self.n3 = RMSNorm(width)
        self.w12 = nn.Linear(width, 2 * ff_width, bias=False)
        self.w3 = nn.Linear(ff_width, width, bias=False)

        with torch.no_grad():
            self.so.weight.mul_(0.5)
            self.co.weight.mul_(0.5)
            self.w3.weight.mul_(0.5)

    def forward(
        self,
        dec: Tensor,
        dec_valid: Tensor,
        mem_k: Tensor,
        mem_v: Tensor,
        mem_valid: Tensor,
    ) -> Tensor:
        safe_dec = dec_valid.clone()
        safe_dec[:, 8] = safe_dec[:, 8] | ~dec_valid.any(dim=1)
        sq, sk, sv = self.sqkv(self.n1(dec)).unflatten(-1, (3, self.heads, self.head_dim)).unbind(2)
        sq = self.sq_norm(sq).to(sv.dtype).transpose(1, 2)
        sk = self.sk_norm(sk).to(sv.dtype).transpose(1, 2)
        sv = sv.transpose(1, 2)
        sy = F.scaled_dot_product_attention(sq, sk, sv, attn_mask=safe_dec[:, None, None, :])
        dec = (dec + self.so(sy.transpose(1, 2).flatten(2))).masked_fill(~dec_valid.unsqueeze(-1), 0.0)

        cq = self.cq(self.n2(dec)).unflatten(-1, (self.heads, self.head_dim))
        cq = self.cq_norm(cq).to(mem_v.dtype).transpose(1, 2)
        cy = F.scaled_dot_product_attention(cq, mem_k, mem_v, attn_mask=mem_valid[:, None, None, :])
        dec = (dec + self.co(cy.transpose(1, 2).flatten(2))).masked_fill(~dec_valid.unsqueeze(-1), 0.0)

        gate, up = self.w12(self.n3(dec)).chunk(2, dim=-1)
        dec = (dec + self.w3(F.silu(gate) * up)).masked_fill(~dec_valid.unsqueeze(-1), 0.0)
        return dec


class TacticalPlanner(nn.Module):
    """2-layer Planner querying 64 enriched objects + 12 coarse arena regions + 2 memory beliefs."""
    def __init__(self, layers: int = 2, width: int = 192, heads: int = 6, ff_width: int = 320):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.mem_norm = RMSNorm(width)
        self.mem_kv = nn.Linear(width, 2 * width, bias=False)
        self.mem_k_norm = RMSNorm(self.head_dim)
        self.blocks = nn.ModuleList([PlannerBlock(width, heads, ff_width) for _ in range(layers)])
        self.final_norm = RMSNorm(width)

    def forward(self, dec: Tensor, dec_valid: Tensor, mem: Tensor, mem_valid: Tensor) -> Tensor:
        mk, mv = self.mem_kv(self.mem_norm(mem)).unflatten(-1, (2, self.heads, self.head_dim)).unbind(2)
        mk = self.mem_k_norm(mk).to(mv.dtype).transpose(1, 2)
        mv = mv.transpose(1, 2)
        for block in self.blocks:
            dec = block(dec, dec_valid, mk, mv, mem_valid)
        return self.final_norm(dec).masked_fill(~dec_valid.unsqueeze(-1), 0.0)


def _placement_stats(tiles: Tensor, mask: Tensor, even: Tensor, spell: Tensor | None) -> Tensor:
    """Detached Z2-symmetric placement quality statistics in separate troop and spell channels."""
    def total(x: Tensor) -> Tensor:
        return 0.5 * (x + mirror_tiles(x, even)).sum(dim=-1)

    raw = tiles.detach().float()
    has = mask.any(dim=-1)
    n = mask.sum(dim=-1).float().clamp_min(1.0)
    peak = torch.where(mask, raw, torch.full_like(raw, -1e9)).amax(dim=-1).masked_fill(~has, 0.0)
    shift = torch.where(mask, raw - peak.unsqueeze(-1), torch.full_like(raw, -1e9))
    exp = shift.exp() * mask.float()
    denom = total(exp).clamp_min(1e-8)
    log_z = denom.log()
    excess = (peak + log_z - n.log()).masked_fill(~has, 0.0)
    mean = total(raw.masked_fill(~mask, 0.0)) / n
    entropy = -total((exp / denom.unsqueeze(-1)) * (shift - log_z.unsqueeze(-1)))
    entropy = (entropy / n.clamp_min(2.0).log()).masked_fill(n <= 1.0, 0.0)
    stats = torch.cat(
        ((torch.stack((peak, excess, mean), dim=-1) / 8.0).clamp(-2.0, 2.0), entropy.clamp(0.0, 1.0).unsqueeze(-1)),
        dim=-1,
    )
    if spell is None:
        return torch.cat((stats, torch.zeros_like(stats)), dim=-1)
    sp = spell.unsqueeze(-1).float()
    return torch.cat((stats * (1.0 - sp), stats * sp), dim=-1)


class ComparisonPolicyHead(nn.Module):
    """FiLM placement head + detached placement evidence + pairwise-centered 7-way ComparisonHead."""
    def __init__(self, width: int = 192, mem_dim: int = 256, c_tile: int = 32):
        super().__init__()
        self.c_tile = c_tile
        self.tile_film = nn.Linear(2 * width, 3 * c_tile)
        self.home_half = nn.Parameter(torch.zeros(32, 9))

        self.evidence_proj = nn.Linear(c_tile, width, bias=False)
        self.quality_proj = nn.Linear(8, width, bias=False)
        nn.init.zeros_(self.quality_proj.weight)

        # Wait token in FP32: [context(192), h_gru(256), mean_opt(192), max_opt(192), public_econ(14)] = 846
        self.wait_in = nn.Linear(3 * width + mem_dim + 14, width)
        self.compare = nn.Linear(2 * width, width, bias=False)
        self.norm = RMSNorm(width)
        self.out = nn.Linear(width, 1, bias=False)

    def _home_prior(self, even: Tensor) -> Tensor:
        home = torch.cat((self.home_half, self.home_half.flip(1)), dim=1)[None, ..., None]
        even_grid = even_pool_2d(home).reshape(1, 1, 576)
        odd_grid = home.reshape(1, 1, 576)
        return torch.where(even.unsqueeze(-1), even_grid, odd_grid)

    @staticmethod
    def _public_economy(obs: BoardFrames, playable: Tensor, count: Tensor) -> Tensor:
        g = obs.attributes[:, 8, :9].float()
        hand_idx = obs.hand.clamp_min(0)
        cost = obs.attributes[:, :8, 32].float().gather(1, hand_idx)
        held = (obs.hand >= 0) & obs.valid[:, :8].gather(1, hand_idx)
        deficit = cost - g[:, 5:6]
        short = held & (deficit > 0.0)

        def minimum(x: Tensor, valid: Tensor) -> Tensor:
            safe = torch.where(valid, x, torch.full_like(x, 1e9))
            return safe.amin(dim=1).masked_fill(~valid.any(dim=1), 0.0)

        derived = torch.stack(
            (
                minimum(cost, playable),
                cost.masked_fill(~held, 0.0).amax(dim=1),
                short.any(dim=1).float(),
                minimum(deficit, short),
                count.float().clamp_min(1.0).log() / math.log(6.0),
            ),
            dim=1,
        )
        return torch.cat((g, derived), dim=1)

    def forward(
        self,
        obs: BoardFrames,
        cells: Tensor,
        cards: Tensor,
        skills_tok: Tensor,
        context: Tensor,
        h_gru: Tensor,
    ) -> tuple[Tensor, Tensor]:
        hand_idx = obs.hand.clamp_min(0)
        hands = _gather(cards, hand_idx).masked_fill((obs.hand < 0).unsqueeze(-1), 0.0)
        query = torch.cat((hands, context.unsqueeze(1).expand_as(hands)), dim=-1)
        scale, bias, key = self.tile_film(query).chunk(3, dim=-1)

        feat = torch.where(obs.even[:, :, None, None], cells[:, 1:2], cells[:, 0:1])
        local = _unit(F.silu(feat * (1.0 + 0.5 * scale.tanh().unsqueeze(2)) + 0.5 * bias.unsqueeze(2)))
        key = key * torch.rsqrt(1.0 + key.square().mean(dim=-1, keepdim=True))
        tiles = (local @ key.unsqueeze(-1)).squeeze(-1).float() * (self.c_tile ** -0.5)
        tiles = tiles + self._home_prior(obs.even).float()

        mask = obs.tile_mask()
        # Detach tile logits before reading placement evidence so WAIT frames never flatten tile_logits.
        weights = tiles.detach().masked_fill(~mask, -1e9).softmax(dim=-1) * mask.float()
        evidence = (weights.unsqueeze(2).to(local.dtype) @ local).squeeze(2)
        quality = _placement_stats(tiles, mask, obs.even, obs.spell)
        card_opts = hands + self.evidence_proj(evidence) + self.quality_proj(quality.to(hands.dtype))

        # Canonicalize displayed hand order before reductions for bit-exact slot permutation equivariance.
        hand_ids = obs.card_id[:, :8].gather(1, hand_idx).masked_fill(obs.hand < 0, 256)
        order = hand_ids.argsort(dim=1)
        inv_order = order.argsort(dim=1)

        playable = mask.any(dim=-1)
        skill_avail = obs.skills & obs.valid[:, 10:12] & obs.valid[:, :8].any(dim=1, keepdim=True)
        avail = torch.cat((playable.gather(1, order), skill_avail), dim=1)
        options = torch.cat((_gather(card_opts, order), skills_tok), dim=1)
        count = avail.sum(dim=1)
        has_opt = count > 0

        with torch.autocast(device_type=context.device.type, enabled=False):
            opt_f = options.float()
            avail_f = avail.unsqueeze(-1).float()
            total = (opt_f * avail_f).sum(dim=1)
            mean_opt = total / count.float().clamp_min(1.0).unsqueeze(-1)
            max_opt = torch.where(avail.unsqueeze(-1), opt_f, torch.full_like(opt_f, -1e9)).amax(dim=1)
            max_opt = max_opt.masked_fill(~has_opt.unsqueeze(-1), 0.0)
            econ = self._public_economy(obs, playable, count)
            budget = torch.cat((context.float(), h_gru.float(), mean_opt, max_opt, econ), dim=-1)
            wait_tok = context.float() + F.silu(self.wait_in(budget))

            tok7 = torch.cat((wait_tok.unsqueeze(1), opt_f), dim=1)
            mean7 = (wait_tok + total) / (count.float() + 1.0).unsqueeze(-1)
            compared = self.compare(torch.cat((tok7, tok7 - mean7.unsqueeze(1)), dim=-1))
            scores = self.out(self.norm(tok7 + F.silu(compared))).squeeze(-1)

        action = torch.cat((scores[:, :1], scores[:, 1:5].gather(1, inv_order), scores[:, 5:]), dim=1)
        return action.float(), tiles.float()
