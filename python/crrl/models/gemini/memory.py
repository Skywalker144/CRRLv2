"""Semantic token encoder, zero-rule lane-aware type-set delta, and Chrono-Init FP32 GRU."""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..board_input import BoardFrames
from .spatial import RMSNorm, recover_mark_xy, recover_unit_xy


class SemanticEncoder(nn.Module):
    """Encode the 16 public semantic records (8 deck cards, global, last click, 2 skills, 4 pending)."""
    def __init__(self):
        super().__init__()
        self.card = nn.Embedding(256, 32, padding_idx=0)
        self.copy = nn.Linear(32, 32, bias=False)
        self.member = nn.Sequential(
            nn.Linear(33, 32, bias=False),
            nn.SiLU(),
            nn.Linear(32, 64, bias=False),
        )
        self.component_to_token = nn.Linear(64, 192, bias=False)
        self.token = nn.Linear(32 + 64, 192)
        self.status = nn.Linear(2, 192, bias=False)
        self.position = nn.Linear(3, 192, bias=False)
        self.role = nn.Embedding(8, 192)
        self.register_buffer('roles', torch.tensor([0] * 8 + [1, 2, 3, 3, 4, 5, 6, 7]), persistent=False)
        with torch.no_grad():
            nn.init.normal_(self.role.weight, std=0.12)
            nn.init.normal_(self.status.weight, std=0.15)

    def forward(self, obs: BoardFrames) -> Tensor:
        identity = self.card(obs.card_id) + self.copy(self.card(obs.copy_id))
        components = obs.components.masked_fill(~obs.valid[:, :8, None, None], 0.0)
        members = self.member(components.to(identity.dtype)).sum(2)
        attrs = obs.attributes.masked_fill(~obs.valid.unsqueeze(-1), 0.0).to(identity.dtype)

        rows = self.token(torch.cat((identity, attrs), dim=-1))
        rows = rows + F.pad(self.component_to_token(members), (0, 0, 0, 8))
        status = torch.stack(obs.visible_cards(), dim=-1).to(rows.dtype)
        rows = rows + F.pad(self.status(status), (0, 0, 0, 8))
        rows = rows + self.role(self.roles).to(rows.dtype)

        located = (obs.valid & obs.located).unsqueeze(-1)
        xy = obs.xy.masked_fill(~located, 0.0)
        pos = torch.cat((xy[..., :1] / 9.0, xy[..., 1:] / 16.0, located.float()), dim=-1).to(rows.dtype)
        rows = F.silu(rows + self.position(pos))
        return rows.masked_fill(~obs.valid.unsqueeze(-1), 0.0)


def _accumulate_lane_types(
    kind: Tensor,
    own: Tensor,
    x_half: Tensor,
    entity_emb: nn.Embedding,
    layer_offset: Tensor,
) -> Tensor:
    """Sum entity type embeddings into 4 buckets: (own_L, own_R, opp_L, opp_R) in FP32."""
    active = kind != 0
    emb = (entity_emb(kind).float() + layer_offset.float()).masked_fill(~active.unsqueeze(-1), 0.0)
    left_w = (x_half < 18.0).float() + 0.5 * (x_half == 18.0).float()
    right_w = 1.0 - left_w
    own_f = own.float()
    opp_f = 1.0 - own_f

    w = torch.stack((own_f * left_w, own_f * right_w, opp_f * left_w, opp_f * right_w), dim=-1)
    w = w.masked_fill(~active.unsqueeze(-1), 0.0)
    # [N, 4, 32] -> [N, 128]
    return torch.einsum('nkb,nkc->nbc', w, emb).flatten(1)


class ChronoMemory(nn.Module):
    """Zero-rule lane-aware pure type-set delta + 4-Query spatial pool + Chrono-Init FP32 GRU."""
    def __init__(self, hidden: int = 384):
        super().__init__()
        self.hidden = hidden
        self.layer_offset = nn.Parameter(torch.zeros(5, 32))

        self.pool_norm = RMSNorm(192, eps=1e-5)
        self.pool_q = nn.Parameter(torch.randn(4, 192) * 0.02)
        self.pool_k = nn.Linear(192, 192, bias=False)
        self.pool_v = nn.Linear(192, 64, bias=False)

        # Summary inputs: 4Q spatial (256) + u_t (128) + du_t (128)
        # + global (192) + own_actions (192) + held_cards (192) + preview_card (192) = 1280
        self.summary = nn.Sequential(
            RMSNorm(1280, eps=1e-5),
            nn.Linear(1280, 256),
            nn.SiLU(),
        )
        self.w_x = nn.Linear(256, 3 * hidden)
        self.w_h = nn.Linear(hidden, 3 * hidden, bias=False)
        self.belief_norm = RMSNorm(hidden, eps=1e-5)
        self.belief_proj = nn.Linear(hidden, 2 * 192, bias=False)

        with torch.no_grad():
            # Chrono-Init update gate biases for log-uniform timescales tau in [2, 512] ticks.
            taus = torch.exp(torch.linspace(math.log(2.0), math.log(512.0), hidden))
            self.w_x.bias.zero_()
            self.w_x.bias[:hidden].copy_(-torch.log(taus - 1.0))
            nn.init.normal_(self.belief_proj.weight, std=0.02)

    def _type_set_summary(self, obs: BoardFrames, entity_emb: nn.Embedding) -> Tensor:
        u = obs.units
        ux, _, ulayer = recover_unit_xy(u)
        u_own = u.features[..., 3] > 0.5
        gnd_kind = u.kind.masked_fill(ulayer != 0, 0)
        air_kind = u.kind.masked_fill(ulayer != 1, 0)
        total = _accumulate_lane_types(gnd_kind, u_own, ux, entity_emb, self.layer_offset[0])
        total = total + _accumulate_lane_types(air_kind, u_own, ux, entity_emb, self.layer_offset[1])

        e = obs.effects
        ex, _ = recover_mark_xy(e, dx_col=3, two_layer_site=obs.areas is None)
        e_own = e.features[..., 0] > 0.5
        total = total + _accumulate_lane_types(e.kind, e_own, ex, entity_emb, self.layer_offset[2])

        if obs.areas is not None:
            a = obs.areas
            ax = ((a.features[..., 3].float() + 1.0) * 18.0).clamp(0.0, 36.0)
            a_own = a.features[..., 0] > 0.5
            total = total + _accumulate_lane_types(a.kind, a_own, ax, entity_emb, self.layer_offset[3])

        tr = obs.traces
        trx, _ = recover_mark_xy(tr, dx_col=1, two_layer_site=False)
        tr_own = tr.features[..., 0] > 0.5
        total = total + _accumulate_lane_types(tr.kind, tr_own, trx, entity_emb, self.layer_offset[4])
        return total

    def _type_delta_scan(
        self,
        u_cur: Tensor,
        state: dict[str, Tensor],
        reset_before: Tensor,
        visible: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        b, t = reset_before.shape
        x = u_cur.float().unflatten(0, (b, t))
        u_prev = state['u_prev']
        ready = state['ready']
        deltas = []
        with torch.autocast(device_type=x.device.type, enabled=False):
            for step in range(t):
                clear = reset_before[:, step]
                u_prev = u_prev.masked_fill(clear[:, None], 0.0)
                ready = ready & ~clear

                vis = visible[:, step]
                has_prev = (vis & ready)[:, None]
                cur = x[:, step]
                deltas.append((cur - u_prev).masked_fill(~has_prev, 0.0))
                u_prev = torch.where(vis[:, None], cur, u_prev)
                ready = ready | vis
        return torch.stack(deltas, dim=1).flatten(0, 1), u_prev.clone(), ready.clone()

    def _spatial_pool(self, board: Tensor) -> Tensor:
        normed = self.pool_norm(board)
        k = self.pool_k(normed)
        v = self.pool_v(normed)
        scores = torch.einsum('qd,nmd->nqm', self.pool_q.to(k.dtype), k) * (192.0 ** -0.5)
        attn = scores.float().softmax(dim=-1).to(v.dtype)
        return (attn @ v).flatten(1)

    def forward(
        self,
        obs: BoardFrames,
        entity_emb: nn.Embedding,
        board: Tensor,
        cards_canon: Tensor,
        held_canon: Tensor,
        preview_canon: Tensor,
        tokens_tail: Tensor,
        state: dict[str, Tensor],
        reset_before: Tensor,
        visible: Tensor,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        u_cur = self._type_set_summary(obs, entity_emb)
        u_delta, u_prev_next, ready_next = self._type_delta_scan(u_cur, state, reset_before, visible)

        spatial_q = self._spatial_pool(board)
        # Canonicalized deck card pools are exact-invariant to deck and hand slot order.
        held_count = held_canon.sum(1, keepdim=True).float().clamp_min(1.0)
        held_pool = cards_canon.masked_fill(~held_canon.unsqueeze(-1), 0.0).sum(1, dtype=torch.float32) / held_count
        prev_pool = cards_canon.masked_fill(~preview_canon.unsqueeze(-1), 0.0).sum(1, dtype=torch.float32)

        # tokens_tail layout: [0]=global, [1]=last_click, [2:4]=skills, [4:8]=pending
        glob = tokens_tail[:, 0]
        own_act = tokens_tail[:, 1] + tokens_tail[:, 2:4].mean(1) + tokens_tail[:, 4:8].mean(1)

        summary_in = torch.cat(
            (
                spatial_q.float(),
                torch.asinh(u_cur.float()),
                torch.asinh(u_delta.float()),
                glob.float(),
                own_act.float(),
                held_pool,
                prev_pool,
            ),
            dim=-1,
        )
        gru_in = self.summary(summary_in.to(board.dtype))

        b, t = reset_before.shape
        with torch.autocast(device_type=gru_in.device.type, enabled=False):
            gx = self.w_x(gru_in.float()).unflatten(0, (b, t))
            h = state['h']
            seq = []
            for step in range(t):
                clear = reset_before[:, step, None]
                h = h.masked_fill(clear, 0.0)
                xz, xr, xn = gx[:, step].chunk(3, dim=-1)
                hz, hr, hn = self.w_h(h).chunk(3, dim=-1)
                z = (xz + hz).sigmoid()
                r = (xr + hr).sigmoid()
                cand = (xn + r * hn).tanh()
                h_new = (1.0 - z) * h + z * cand
                h = torch.where(visible[:, step, None], h_new, h)
                seq.append(h)
            h_all = torch.stack(seq, dim=1).flatten(0, 1)

        belief = self.belief_proj(self.belief_norm(h_all).to(board.dtype)).unflatten(-1, (2, 192))
        return h_all, belief, dict(h=h.clone(), u_prev=u_prev_next, ready=ready_next)
