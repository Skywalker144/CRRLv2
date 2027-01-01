"""Semantic encoder, zero-rule gated object-event pooling, and lean FP32 GRU memory."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..board_input import BoardFrames
from .objects import RMSNorm


class SemanticEncoder(nn.Module):
    """Encode the 16 public semantic records (8 deck cards, global, last click, 2 skills, 4 pending)."""
    def __init__(self, width: int = 192):
        super().__init__()
        self.card = nn.Embedding(256, 32, padding_idx=0)
        self.copy = nn.Linear(32, 32, bias=False)
        self.member = nn.Sequential(
            nn.Linear(33, 32, bias=False),
            nn.SiLU(),
            nn.Linear(32, 64, bias=False),
        )
        self.component_to_token = nn.Linear(64, width, bias=False)
        self.token = nn.Linear(32 + 64, width)
        self.status = nn.Linear(2, width, bias=False)
        self.position = nn.Linear(3, width, bias=False)
        self.role = nn.Embedding(8, width)
        self.register_buffer('roles', torch.tensor([0] * 8 + [1, 2, 3, 3, 4, 5, 6, 7]), persistent=False)
        with torch.no_grad():
            nn.init.normal_(self.role.weight, std=0.12)
            nn.init.normal_(self.status.weight, std=0.15)

    def forward(self, obs: BoardFrames) -> Tensor:
        identity = self.card(obs.card_id) + self.copy(self.card(obs.copy_id))
        components = obs.components.masked_fill(~obs.valid[:, :8, None, None], 0.0)
        members = self.member(components.to(identity.dtype)).sum(dim=2)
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


def _prev_delta_vec(
    u_cur: Tensor,
    u_prev_init: Tensor,
    ready_init: Tensor,
    reset_before: Tensor,
    visible: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Zero-loop exact 1-step visible difference u_t - u_{prev_visible} across resets and blank frames."""
    b, t = reset_before.shape
    xf = u_cur.float().unflatten(0, (b, t))
    p0 = u_prev_init.float()

    if t == 1:
        clear = reset_before[:, 0]
        vis = visible[:, 0]
        ready = ready_init & ~clear
        p = p0.masked_fill(clear[:, None], 0.0)
        cur = xf[:, 0]
        du = (cur - p).masked_fill(~(vis & ready)[:, None], 0.0)
        p_next = torch.where(vis[:, None], cur, p)
        return du, p_next.clone(), (ready | vis).clone()

    device = xf.device
    seg = reset_before.to(torch.int32).cumsum(dim=1)
    v_inc = visible.to(torch.int32)
    cum_v = v_inc.cumsum(dim=1)
    base = torch.where(reset_before, cum_v - v_inc, torch.zeros_like(cum_v)).cummax(dim=1).values
    ep_v = cum_v - base
    prev_v = ep_v - v_inc

    seg_q = torch.cat((seg, seg[:, -1:]), dim=1)
    prev_v_q = torch.cat((prev_v, ep_v[:, -1:]), dim=1)
    use_init_q = ready_init[:, None] & (seg_q == 0)

    q_idx = torch.arange(t + 1, device=device)[None, :, None]
    s_idx = torch.arange(t, device=device)[None, None, :]
    valid_pair = (s_idx < q_idx) & (seg_q[:, :, None] == seg[:, None, :]) & visible[:, None, :]
    gap = prev_v_q[:, :, None] - ep_v[:, None, :]

    w_init = (use_init_q & (prev_v_q == 0)).float()
    w_mat = (valid_pair & (gap == 0)).float()
    # Preserve the same previous visible vector as the single-step path.
    with torch.autocast(device_type=xf.device.type, enabled=False):
        states = torch.bmm(w_mat, xf) + w_init[:, :, None] * p0[:, None, :]
    p_before, p_next = states[:, :t], states[:, t]

    has_prev = (visible & (use_init_q[:, :t] | (prev_v > 0)))[:, :, None]
    du = (xf - p_before).masked_fill(~has_prev, 0.0)
    ready_next = (ready_init & (seg[:, -1] == 0)) | (ep_v[:, -1] > 0)
    return du.flatten(0, 1), p_next.clone(), ready_next.clone()


class EntityEventMemory(nn.Module):
    """Learned-gate object pooling + zero-midline type delta + single FP32 GRU (D=256)."""
    def __init__(self, d_obj: int = 192, hidden: int = 256):
        super().__init__()
        self.hidden = hidden
        self.obj_gate = nn.Linear(d_obj, 2)
        self.obj_val = nn.Linear(d_obj, 128, bias=False)

        # 4 * 192 (glob, own_act, held, preview) + 256 (2 gated obj pools) + 32 (traces) + 64 (u) + 64 (du) = 1184
        self.summary = nn.Sequential(
            RMSNorm(1184),
            nn.Linear(1184, 256),
            nn.SiLU(),
        )
        self.w_x = nn.Linear(256, 3 * hidden)
        self.w_h = nn.Linear(hidden, 3 * hidden, bias=False)
        self.h_norm = RMSNorm(hidden)
        self.sem_write = nn.Linear(hidden, d_obj, bias=False)
        self.belief_proj = nn.Linear(hidden, 2 * d_obj, bias=False)

        with torch.no_grad():
            # Zero bias keeps all 256 channels responsive inside BPTT=32 (no Chrono-freeze).
            self.w_x.bias.zero_()
            nn.init.normal_(self.sem_write.weight, std=0.02)
            nn.init.normal_(self.belief_proj.weight, std=0.02)

    def forward(
        self,
        obj: Tensor,
        obj_valid: Tensor,
        trace_sum: Tensor,
        u_cur: Tensor,
        cards_canon: Tensor,
        held_canon: Tensor,
        preview_canon: Tensor,
        tokens_tail: Tensor,
        state: dict[str, Tensor],
        reset_before: Tensor,
        visible: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor]]:
        u_delta, u_prev_next, ready_next = _prev_delta_vec(
            u_cur, state['u_prev'], state['ready'], reset_before, visible
        )

        # Count-preserving learned-gate pools over enriched battlefield objects (zero hard-coded rules).
        gates = self.obj_gate(obj).float().sigmoid() * obj_valid.unsqueeze(-1).float()
        vals = self.obj_val(obj).float()
        pooled = torch.einsum('nkg,nkc->ngc', gates, vals)
        pooled = pooled * gates.sum(dim=1).clamp_min(1.0).rsqrt().unsqueeze(-1)
        obj_pool = pooled.flatten(1)  # [N, 256]

        held_count = held_canon.sum(dim=1, keepdim=True).float().clamp_min(1.0)
        held_pool = cards_canon.masked_fill(~held_canon.unsqueeze(-1), 0.0).sum(dim=1, dtype=torch.float32) / held_count
        prev_pool = cards_canon.masked_fill(~preview_canon.unsqueeze(-1), 0.0).sum(dim=1, dtype=torch.float32)

        glob = tokens_tail[:, 0].float()
        own_act = (tokens_tail[:, 1] + tokens_tail[:, 2:4].mean(dim=1) + tokens_tail[:, 4:8].mean(dim=1)).float()

        summary_in = torch.cat(
            (
                glob,
                own_act,
                held_pool,
                prev_pool,
                obj_pool,
                trace_sum.float(),
                torch.asinh(u_cur.float()),
                torch.asinh(u_delta.float()),
            ),
            dim=-1,
        )
        gru_in = self.summary(summary_in.to(obj.dtype))

        b, t = reset_before.shape
        with torch.autocast(device_type=gru_in.device.type, enabled=False):
            gx = self.w_x(gru_in.float()).unflatten(0, (b, t))
            h = state['h']
            seq = []
            for step in range(t):
                h = h.masked_fill(reset_before[:, step, None], 0.0)
                xz, xr, xn = gx[:, step].chunk(3, dim=-1)
                hz, hr, hn = self.w_h(h).chunk(3, dim=-1)
                z = (xz + hz).sigmoid()
                r = (xr + hr).sigmoid()
                cand = (xn + r * hn).tanh()
                h_new = (1.0 - z) * h + z * cand
                h = torch.where(visible[:, step, None], h_new, h)
                seq.append(h)
            h_all = torch.stack(seq, dim=1).flatten(0, 1)

        hn = self.h_norm(h_all).to(obj.dtype)
        write = self.sem_write(hn)
        belief = self.belief_proj(hn).unflatten(-1, (2, obj.size(-1)))
        return h_all, write, belief, dict(h=h.clone(), u_prev=u_prev_next, ready=ready_next)
