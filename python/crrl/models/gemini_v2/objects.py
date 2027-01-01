"""Public object extraction, continuous coordinate recovery, and pairwise-geometry object encoder."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..board_input import BoardFrames, Marks

NUM_UNIT_TOKENS = 44
NUM_EFFECT_TOKENS = 8
NUM_AREA_TOKENS = 4
NUM_OBJ_TOKENS = NUM_UNIT_TOKENS + NUM_EFFECT_TOKENS + NUM_AREA_TOKENS


class RMSNorm(nn.Module):
    """Fused-friendly RMSNorm keeping FP32 master weights while matching BF16 autocast activations."""
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)


def recover_unit_world_xy(units: Marks) -> tuple[Tensor, Tensor, Tensor]:
    """Recover exact continuous arena coordinates x in [-9, 9], y in [0, 32], plus air flag."""
    layer = units.site % 2
    col = (units.site // 2) % 37
    row = units.site // 74
    x = (col.float() * 0.5 + units.features[..., 1].float() - 9.0).clamp(-9.0, 9.0)
    y = (row.float() * 0.5 + units.features[..., 2].float()).clamp(0.0, 32.0)
    return x, y, layer


def recover_mark_world_xy(marks: Marks, *, dx_col: int, two_layer_site: bool = False) -> tuple[Tensor, Tensor]:
    """Recover exact continuous arena coordinates x in [-9, 9], y in [0, 32] for effects/traces."""
    site = marks.site // 2 if two_layer_site else marks.site
    col = site % 37
    row = site // 37
    x = (col.float() * 0.5 + marks.features[..., dx_col].float() - 9.0).clamp(-9.0, 9.0)
    y = (row.float() * 0.5 + marks.features[..., dx_col + 1].float()).clamp(0.0, 32.0)
    return x, y


def _pair_features(xy: Tensor, valid: Tensor) -> Tensor:
    """Z2-invariant pairwise continuous geometry features [N, M, M, 7]."""
    p = xy.float().masked_fill(~valid.unsqueeze(-1), 0.0)
    m = valid[:, :, None] & valid[:, None, :]
    diff = (p[:, :, None] - p[:, None, :]) / 32.0
    d2 = diff.square().sum(dim=-1)
    lane = torch.tanh((4.0 / 81.0) * p[:, :, None, 0] * p[:, None, :, 0])
    close = (d2 < (4.0 / 32.0) ** 2) & m
    mf = m.float()
    return torch.stack(
        (
            (d2 + 1e-6).sqrt() * mf,
            diff[..., 0].abs() * mf,
            diff[..., 1] * mf,
            lane * mf,
            -(16.0 * d2).clamp_max(4.0) * mf,
            close.float(),
            mf,
        ),
        dim=-1,
    )


class ObjectBlock(nn.Module):
    """Pre-RMSNorm Transformer block with QK-Norm, pairwise relative geometry bias, and SwiGLU."""
    def __init__(self, width: int = 192, heads: int = 6, ff_width: int = 320):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.n1 = RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out = nn.Linear(width, width, bias=False)
        self.n2 = RMSNorm(width)
        self.w12 = nn.Linear(width, 2 * ff_width, bias=False)
        self.w3 = nn.Linear(ff_width, width, bias=False)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.w3.weight.mul_(0.5)

    def forward(self, x: Tensor, valid: Tensor, attn_bias: Tensor) -> Tensor:
        q, k, v = self.qkv(self.n1(x)).unflatten(-1, (3, self.heads, self.head_dim)).unbind(2)
        q = self.q_norm(q).to(v.dtype).transpose(1, 2)
        k = self.k_norm(k).to(v.dtype).transpose(1, 2)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias.to(q.dtype))
        y = y.transpose(1, 2).flatten(2)
        x = (x + self.out(y)).masked_fill(~valid.unsqueeze(-1), 0.0)
        gate, up = self.w12(self.n2(x)).chunk(2, dim=-1)
        x = (x + self.w3(F.silu(gate) * up)).masked_fill(~valid.unsqueeze(-1), 0.0)
        return x


def _accumulate_side_types(
    kind: Tensor,
    own: Tensor,
    entity_emb: nn.Embedding,
    layer_offset: Tensor,
) -> Tensor:
    """Sum entity type embeddings into 2 side buckets (own, opp) with zero midline discontinuity."""
    active = kind != 0
    emb = (entity_emb(kind).float() + layer_offset.float()).masked_fill(~active.unsqueeze(-1), 0.0)
    own_f = (own & active).float()
    opp_f = ((~own) & active).float()
    w = torch.stack((own_f, opp_f), dim=-1)
    return torch.einsum('nks,nkc->nsc', w, emb).flatten(1)


class ObjectEncoder(nn.Module):
    """Extract canonical object tokens, trace summaries, and run 2-layer pairwise-geometry attention."""
    def __init__(self, width: int = 192, layers: int = 2, heads: int = 6, ff_width: int = 320):
        super().__init__()
        self.layers = layers
        self.heads = heads
        self.unit_in = nn.Linear(32 + 40 + 3, width)
        self.effect_in = nn.Linear(32 + 16 + 2, width)
        self.area_in = nn.Linear(32 + 16 + 2, width)
        self.trace_in = nn.Sequential(nn.Linear(32 + 16 + 2, 32), nn.SiLU())
        self.kind_role = nn.Embedding(3, width)
        self.register_buffer(
            'obj_roles',
            torch.tensor([0] * NUM_UNIT_TOKENS + [1] * NUM_EFFECT_TOKENS + [2] * NUM_AREA_TOKENS),
            persistent=False,
        )
        self.layer_offset = nn.Parameter(torch.zeros(5, 32))
        self.pair_proj = nn.Linear(7, layers * heads, bias=False)
        self.blocks = nn.ModuleList([ObjectBlock(width, heads, ff_width) for _ in range(layers)])
        self.final_norm = RMSNorm(width)
        with torch.no_grad():
            nn.init.normal_(self.kind_role.weight, std=0.1)
            self.pair_proj.weight.mul_(0.5)

    def _side_type_multiset(self, obs: BoardFrames, entity_emb: nn.Embedding) -> Tensor:
        u = obs.units
        ulayer = u.site % 2
        u_own = u.features[..., 3] > 0.5
        total = _accumulate_side_types(u.kind.masked_fill(ulayer != 0, 0), u_own, entity_emb, self.layer_offset[0])
        total = total + _accumulate_side_types(u.kind.masked_fill(ulayer != 1, 0), u_own, entity_emb, self.layer_offset[1])

        e = obs.effects
        total = total + _accumulate_side_types(e.kind, e.features[..., 0] > 0.5, entity_emb, self.layer_offset[2])

        if obs.areas is not None:
            a = obs.areas
            total = total + _accumulate_side_types(a.kind, a.features[..., 0] > 0.5, entity_emb, self.layer_offset[3])

        tr = obs.traces
        total = total + _accumulate_side_types(tr.kind, tr.features[..., 0] > 0.5, entity_emb, self.layer_offset[4])
        return total

    def forward(
        self,
        obs: BoardFrames,
        entity_emb: nn.Embedding,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        n = len(obs.maps)
        dtype = entity_emb.weight.dtype

        # 1. Units: keep towers first, then canonical live non-towers, up to 48 slots.
        u = obs.units
        u_live = u.kind != 0
        u_tower = u_live & (u.features[..., 5] > 0.5)
        u_key = (~u_live).to(torch.int32) * 2 + (~u_tower).to(torch.int32)
        u_idx = u_key.argsort(dim=1, stable=True)[:, :NUM_UNIT_TOKENS]
        u_kind = u.kind.gather(1, u_idx)
        u_site = u.site.gather(1, u_idx)
        u_feat = u.features.gather(1, u_idx.unsqueeze(-1).expand(-1, -1, u.features.size(-1))).clone()
        u_sub = Marks(u_site, u_kind, u_feat)
        ux, uy, ulayer = recover_unit_world_xy(u_sub)
        u_valid = u_kind != 0
        # Zero raw borrowing offsets (dx, dy); exact continuous coordinates are passed explicitly.
        u_feat[..., 1:3] = 0.0
        u_feat = u_feat.masked_fill(~u_valid.unsqueeze(-1), 0.0)
        u_pos = torch.stack((ux / 9.0, uy / 32.0, ulayer.float()), dim=-1).masked_fill(~u_valid.unsqueeze(-1), 0.0)
        u_tok = self.unit_in(torch.cat((entity_emb(u_kind), u_feat.to(dtype), u_pos.to(dtype)), dim=-1))
        u_tok = u_tok.masked_fill(~u_valid.unsqueeze(-1), 0.0)
        u_xy = torch.stack((ux, uy), dim=-1)

        # 2. Moving effects (projectiles & digging units), canonical prefix 12 slots.
        e = obs.effects
        e_kind = e.kind[:, :NUM_EFFECT_TOKENS]
        e_site = e.site[:, :NUM_EFFECT_TOKENS]
        e_feat = e.features[:, :NUM_EFFECT_TOKENS].clone()
        e_sub = Marks(e_site, e_kind, e_feat)
        ex, ey = recover_mark_world_xy(e_sub, dx_col=3, two_layer_site=obs.areas is None)
        e_valid = e_kind != 0
        e_feat[..., 3:5] = 0.0
        e_feat = e_feat.masked_fill(~e_valid.unsqueeze(-1), 0.0)
        e_pos = torch.stack((ex / 9.0, ey / 32.0), dim=-1).masked_fill(~e_valid.unsqueeze(-1), 0.0)
        e_tok = self.effect_in(torch.cat((entity_emb(e_kind), e_feat.to(dtype), e_pos.to(dtype)), dim=-1))
        e_tok = e_tok.masked_fill(~e_valid.unsqueeze(-1), 0.0)
        e_xy = torch.stack((ex, ey), dim=-1)

        # 3. Area effects (AoE circles), canonical prefix 4 slots.
        if obs.areas is not None:
            a = obs.areas
            a_kind = a.kind[:, :NUM_AREA_TOKENS]
            a_feat = a.features[:, :NUM_AREA_TOKENS]
            a_valid = a_kind != 0
            ax = (a_feat[..., 3].float() * 9.0).clamp(-9.0, 9.0)
            ay = ((a_feat[..., 4].float() + 1.0) * 16.0).clamp(0.0, 32.0)
            a_feat_m = a_feat.masked_fill(~a_valid.unsqueeze(-1), 0.0)
            a_pos = torch.stack((ax / 9.0, ay / 32.0), dim=-1).masked_fill(~a_valid.unsqueeze(-1), 0.0)
            a_tok = self.area_in(torch.cat((entity_emb(a_kind), a_feat_m.to(dtype), a_pos.to(dtype)), dim=-1))
            a_tok = a_tok.masked_fill(~a_valid.unsqueeze(-1), 0.0)
            a_xy = torch.stack((ax, ay), dim=-1)
        else:
            a_valid = u_valid.new_zeros((n, NUM_AREA_TOKENS))
            a_tok = u_tok.new_zeros((n, NUM_AREA_TOKENS, u_tok.size(-1)))
            a_xy = u_xy.new_zeros((n, NUM_AREA_TOKENS, 2))

        obj = torch.cat((u_tok, e_tok, a_tok), dim=1)
        obj_valid = torch.cat((u_valid, e_valid, a_valid), dim=1)
        obj_xy = torch.cat((u_xy, e_xy, a_xy), dim=1)
        obj = (obj + self.kind_role(self.obj_roles).to(obj.dtype)).masked_fill(~obj_valid.unsqueeze(-1), 0.0)

        # 4. Pairwise-geometry 2-layer object self-attention.
        # Guard all-empty frames so softmax never sees an all-masked key row.
        safe_key = obj_valid.clone()
        safe_key[:, 0] = safe_key[:, 0] | ~obj_valid.any(dim=1)
        pair_f = _pair_features(obj_xy, obj_valid)
        pb = self.pair_proj(pair_f.to(obj.dtype)).view(n, NUM_OBJ_TOKENS, NUM_OBJ_TOKENS, self.layers, self.heads)
        pb = pb.permute(3, 0, 4, 1, 2)  # [L, N, H, M, M]
        mask_val = torch.where(safe_key[:, None, None, :], 0.0, -1e4)
        for i, block in enumerate(self.blocks):
            obj = block(obj, obj_valid, pb[i] + mask_val.to(pb.dtype))
        obj = self.final_norm(obj).masked_fill(~obj_valid.unsqueeze(-1), 0.0)

        # 5. Recent 5-tick vanished traces (all 140 for memory sum; prefix 32 for spatial splat).
        tr = obs.traces
        tr_valid = tr.kind != 0
        trx, try_ = recover_mark_world_xy(tr, dx_col=1, two_layer_site=False)
        tr_feat = tr.features.clone()
        tr_feat[..., 1:3] = 0.0
        tr_feat = tr_feat.masked_fill(~tr_valid.unsqueeze(-1), 0.0)
        tr_pos = torch.stack((trx / 9.0, try_ / 32.0), dim=-1).masked_fill(~tr_valid.unsqueeze(-1), 0.0)
        tr_enc = self.trace_in(torch.cat((entity_emb(tr.kind), tr_feat.to(dtype), tr_pos.to(dtype)), dim=-1))
        tr_enc = tr_enc.masked_fill(~tr_valid.unsqueeze(-1), 0.0)
        trace_sum = torch.asinh(tr_enc.float().sum(dim=1))
        tr32 = tr_enc[:, :32]
        tr32_xy = torch.stack((trx[:, :32], try_[:, :32]), dim=-1)
        tr32_valid = tr_valid[:, :32]

        # 6. Zero-midline all-object side type multiset for memory delta.
        u_multiset = self._side_type_multiset(obs, entity_emb)
        return obj, obj_xy, obj_valid, tr32, tr32_xy, tr32_valid, trace_sum, u_multiset
