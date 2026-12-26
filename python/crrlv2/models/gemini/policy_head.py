"""Full-arena Joint Transformer and Zero-Bias Two-Stage Gate placement/action head."""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..board_input import BoardFrames
from ..primitives import even_pool_2d
from ..symmetry import mirror_tiles
from .spatial import RMSNorm


def _unit(x: Tensor) -> Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-4).to(x.dtype)


def _gather(rows: Tensor, index: Tensor) -> Tensor:
    return rows.gather(1, index.unsqueeze(-1).expand(-1, -1, rows.size(-1)))


class JointBlock(nn.Module):
    """Pre-RMSNorm Transformer block with QK-Norm and SwiGLU FFN."""
    def __init__(self, width: int = 192, heads: int = 6, ff_width: int = 384):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.n1 = RMSNorm(width, eps=1e-5)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=1e-5)
        self.k_norm = RMSNorm(self.head_dim, eps=1e-5)
        self.out = nn.Linear(width, width, bias=False)
        self.n2 = RMSNorm(width, eps=1e-5)
        self.w12 = nn.Linear(width, 2 * ff_width, bias=False)
        self.w3 = nn.Linear(ff_width, width, bias=False)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.w3.weight.mul_(0.5)

    def forward(self, x: Tensor, valid: Tensor) -> Tensor:
        q, k, v = self.qkv(self.n1(x)).unflatten(-1, (3, self.heads, self.head_dim)).unbind(2)
        q = self.q_norm(q).to(v.dtype).transpose(1, 2)
        k = self.k_norm(k).to(v.dtype).transpose(1, 2)
        v = v.transpose(1, 2)
        attn_mask = valid[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        y = y.transpose(1, 2).flatten(2)
        x = (x + self.out(y)).masked_fill(~valid.unsqueeze(-1), 0.0)
        gate, up = self.w12(self.n2(x)).chunk(2, dim=-1)
        x = (x + self.w3(F.silu(gate) * up)).masked_fill(~valid.unsqueeze(-1), 0.0)
        return x


class JointTransformer(nn.Module):
    """2-layer full-arena Transformer over 63 tokens: 45 board + 16 semantic + 2 belief."""
    def __init__(self, layers: int = 2, width: int = 192, heads: int = 6, ff_width: int = 384):
        super().__init__()
        self.blocks = nn.ModuleList([JointBlock(width, heads, ff_width) for _ in range(layers)])
        self.norm = RMSNorm(width, eps=1e-5)

    def forward(self, x: Tensor, valid: Tensor) -> Tensor:
        for block in self.blocks:
            x = block(x, valid)
        return self.norm(x).masked_fill(~valid.unsqueeze(-1), 0.0)


def _sym_tile_sum(x: Tensor, even: Tensor) -> Tensor:
    return 0.5 * (x + mirror_tiles(x, even)).sum(dim=-1)


class TwoStagePolicyHead(nn.Module):
    """FiLM placement head + differentiable readout + Zero-Bias Two-Stage Gate -> 7 finite raw logits."""
    def __init__(self):
        super().__init__()
        self.tile_film = nn.Linear(384, 96)
        self.home_half = nn.Parameter(torch.zeros(32, 9))

        # Per-option encoders producing shared 128-d representations and scalar preference logits.
        self.card_enc = nn.Sequential(nn.Linear(192 + 192 + 32 + 1, 128), nn.SiLU())
        self.card_score = nn.Linear(128, 1)
        self.skill_enc = nn.Sequential(nn.Linear(192 + 192, 128), nn.SiLU())
        self.skill_score = nn.Linear(128, 1)

        # Wait scorer in FP32 with tiny near-zero output init so P(WAIT) ~= 0.50 across all K at init.
        self.wait_enc = nn.Sequential(nn.Linear(192 + 384 + 128 + 128 + 14, 192), nn.SiLU())
        self.wait_score = nn.Linear(192, 1)

        with torch.no_grad():
            self.card_score.weight.mul_(0.25)
            self.card_score.bias.zero_()
            self.skill_score.weight.mul_(0.25)
            self.skill_score.bias.zero_()
            nn.init.normal_(self.wait_score.weight, std=0.01)
            self.wait_score.bias.zero_()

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
        key = key * torch.rsqrt(1.0 + key.square().mean(-1, keepdim=True))
        tiles = (local @ key.unsqueeze(-1)).squeeze(-1).float() * (32.0 ** -0.5)
        tiles = tiles + self._home_prior(obs.even).float()

        mask = obs.tile_mask()
        playable = mask.any(dim=-1)
        n_legal = mask.sum(dim=-1).float().clamp_min(1.0)

        # Differentiable legal placement readout r_c and zero-baseline quality s_bar_c.
        tile_safe = torch.where(mask, tiles, torch.full_like(tiles, -1e9))
        tile_max = tile_safe.detach().amax(dim=-1).masked_fill(~playable, 0.0)
        shifted = torch.where(mask, tiles - tile_max.unsqueeze(-1), torch.full_like(tiles, -1e9))
        exp_t = shifted.exp() * mask.float()
        denom_t = _sym_tile_sum(exp_t, obs.even).clamp_min(1e-8)
        pi_tile = (exp_t / denom_t.unsqueeze(-1)) * mask.float()

        r_c = (pi_tile.unsqueeze(2).to(local.dtype) @ local).squeeze(2)
        s_bar_c = (tile_max + denom_t.log() - n_legal.log()).masked_fill(~playable, 0.0)
        s_bar_c = (s_bar_c / 8.0).clamp(-2.0, 2.0)

        card_h = self.card_enc(torch.cat((query, r_c, s_bar_c.unsqueeze(-1).to(query.dtype)), dim=-1))
        card_b = self.card_score(card_h).squeeze(-1).float()

        skill_h = self.skill_enc(torch.cat((skills_tok, context.unsqueeze(1).expand_as(skills_tok)), dim=-1))
        skill_b = self.skill_score(skill_h).squeeze(-1).float()

        # Canonicalize displayed hand order before reductions for bit-exact slot permutation equivariance.
        hand_ids = obs.card_id[:, :8].gather(1, hand_idx).masked_fill(obs.hand < 0, 256)
        order = hand_ids.argsort(dim=1)
        inv_order = order.argsort(dim=1)

        playable_c = playable.gather(1, order)
        skill_avail = obs.skills & obs.valid[:, 10:12] & obs.valid[:, :8].any(dim=1, keepdim=True)
        avail = torch.cat((playable_c, skill_avail), dim=1)
        count = avail.sum(dim=1)
        has_opt = count > 0

        opt_h = torch.cat((_gather(card_h, order), skill_h), dim=1)
        opt_b = torch.cat((card_b.gather(1, order), skill_b), dim=1)

        with torch.autocast(device_type=context.device.type, enabled=False):
            opt_h_f = opt_h.float()
            avail_f = avail.unsqueeze(-1).float()
            mean_h = (opt_h_f * avail_f).sum(dim=1) / count.float().clamp_min(1.0).unsqueeze(-1)
            max_h = torch.where(avail.unsqueeze(-1), opt_h_f, torch.full_like(opt_h_f, -1e9)).amax(dim=1)
            max_h = max_h.masked_fill(~has_opt.unsqueeze(-1), 0.0)
            econ = self._public_economy(obs, playable, count)
            wait_in = torch.cat((context.float(), h_gru.float(), mean_h, max_h, econ), dim=-1)
            b_wait = self.wait_score(self.wait_enc(wait_in)).squeeze(-1)

            b_safe = torch.where(avail, opt_b, torch.full_like(opt_b, -1e9))
            b_max = b_safe.detach().amax(dim=-1).masked_fill(~has_opt, 0.0)
            exp_b = torch.where(avail, opt_b - b_max.unsqueeze(-1), torch.full_like(opt_b, -1e9)).exp() * avail.float()
            denom_b = exp_b.sum(dim=-1).clamp_min(1e-8)
            lse_b = (b_max + denom_b.log()).masked_fill(~has_opt, 0.0)
            log_p_opt = (opt_b - lse_b.unsqueeze(-1)).masked_fill(~avail, 0.0)
            u_act = (lse_b - count.float().clamp_min(1.0).log()).masked_fill(~has_opt, 0.0)
            gate = (u_act - b_wait).masked_fill(~has_opt, 0.0)

            act_canon = torch.where(avail, gate.unsqueeze(-1) + log_p_opt, torch.zeros_like(log_p_opt))
            act_cards = act_canon[:, :4].gather(1, inv_order)
            act_skills = act_canon[:, 4:]
            act = torch.cat((torch.zeros_like(gate.unsqueeze(-1)), act_cards, act_skills), dim=-1)

        return act.float(), tiles.float()
