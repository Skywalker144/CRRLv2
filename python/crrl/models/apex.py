from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..env.schema import WEIGHTS, CONTRACT, Observation
from ._parameters import _actor_parameters
from .apex_deploy import _geo, _xy, EVEN_OK, load_static_table
from .primitives import attention, even_pool_2d, rms, smooth_tanh, sym_sum_576


@dataclass
class ActorOutput:
    """Unmodified scores with leading axes [batch, time]."""
    action_logits: torch.Tensor
    tile_logits: torch.Tensor
    value_logits: torch.Tensor | None = None
    opp_deck_logits: torch.Tensor | None = None
    opp_cycle_logits: torch.Tensor | None = None
    opp_elixir_logits: torch.Tensor | None = None
    self_cycle_logits: torch.Tensor | None = None

    def flatten_time(self):
        return ActorOutput(**{k:x.flatten(0,1) for k,x in vars(self).items() if x is not None})

    def reshape(self, *leading):
        return ActorOutput(**{k:x.reshape(*leading,*x.shape[1:]) for k,x in vars(self).items() if x is not None})


class ActorBackbone(nn.Module):
    fast_embedding = False

    def __init__(self, cfg, *, seed, mode, wait_bias_init):
        super().__init__()
        self.cfg, self.mode = cfg, mode
        self.observation = Observation()
        weights = _actor_parameters(self.cfg, np.random.default_rng(seed), wait_bias_init=wait_bias_init)
        self.p = nn.ParameterDict({k: nn.Parameter(torch.from_numpy(v)) for k, v in weights.items()})
        tab = torch.from_numpy(load_static_table(WEIGHTS/"static_tab_v4.npy", CONTRACT["static_tab_sha256"]))
        self.register_buffer('static', tab.clamp(-4, 4).bfloat16().float())
        self.register_buffer('geo', torch.from_numpy(_geo()))
        self.register_buffer('even_ok', torch.from_numpy(EVEN_OK.copy()))

    def _decode_public(self, u, weights):
        # Global, own hand and queue, abilities and orders, own deck, then visible entities.
        def tokens(x):
            return torch.cat((x[:, :15], x[:, 23:24], x[:, 40:88]), 1)

        h = tokens(u)
        ids, valid = (h & 65535).long(), (h & 65536) != 0
        dyn = tokens(u[:, 384:3200].view(torch.bfloat16).reshape(-1, 88, 64)).float()
        loc = torch.arange(h.size(1), device=h.device)
        idx = torch.where((loc >= 1) & (loc <= 4) & (ids == 124), 229 + (dyn[..., 16] > 0).long(), ids)
        table = weights["0_input/ids"]
        embedded = F.embedding(ids,table) if self.fast_embedding and torch.is_grad_enabled() else table[ids]
        x = torch.cat((dyn, self.static[idx], embedded), -1)
        now = _xy(u[:, 192:240], valid[:, 16:])
        aux = _xy(u[:, 336:342], valid[:, 9:15])
        bits = ((u[:, 176:177] >> torch.arange(16, device=h.device)) & 1).bool()
        even, spell = bits[:, 8:12], bits[:, 12:16]
        cells = ((u[:, 104:176, None] >> torch.arange(32, device=h.device)) & 1).bool().reshape(-1, 4, 576)
        mask = cells & (bits[:, :4] & valid[:, 1:5])[..., None] & (~even[..., None] | self.even_ok)
        avail = torch.cat((mask.any(-1), bits[:, 4:6]), -1)
        return x, dyn, valid, now, aux, even, spell, mask, avail

    def _planner(self, p, lin, mode, dec, ent, coarse, dv, ev):
        cfg = self.cfg
        kv = lin(torch.cat((ent, coarse), 1), "3_plan/mem_kv").chunk(2, -1)
        valid = torch.cat((ev, torch.ones_like(ev[:, :12])), 1)
        for i in range(cfg.plan_layers):
            k = f"3_plan/{i}/"
            qkv = lin(rms(dec, p[k + "n1"]), k + "sqkv").chunk(3, -1)
            dec = dec + 0.5 * lin(attention(*qkv, dv, cfg.plan_heads, mode), k + "so")
            q = lin(rms(dec, p[k + "n2"]), k + "cq")
            dec = dec + 0.5 * lin(attention(q, *kv, valid, cfg.plan_heads, mode), k + "co")
            gate, up = lin(rms(dec, p[k + "n3"]), k + "gate_up").chunk(2, -1)
            dec = (dec + 0.5 * lin(F.silu(gate) * up, k + "down")) * dv[..., None]
        dec = rms(dec, p["3_plan/final_n"])

        return dec

    def _heads(self, p, lin, mm, dec, dyn, dv, even, spell, mask, avail, fine, enabled):
        ct = self.cfg.c_tile
        f4 = torch.where(even[..., None, None, None], even_pool_2d(fine)[:, None], fine[:, None]).flatten(2, 3)
        a, b, q = lin(dec[:, 1:5], "4_heads/tile_film").chunk(3, -1)
        a = 0.5 * smooth_tanh(a)
        u = rms(F.silu(f4 * (1.0 + a[:, :, None]) + b[:, :, None]))
        local = mm(q, p["4_heads/tile_local"].T)
        local = local * torch.rsqrt(local.square().mean(-1, keepdim=True) + 1.0)
        home = p["4_heads/home_half"]
        home = torch.cat((home, home.flip(1)), 1)[None, ..., None]
        home = torch.where(even[..., None], even_pool_2d(home).reshape(1, 1, 576), home.reshape(1, 1, 576))
        tile_raw = mm(u, local[..., None]).squeeze(-1) * (ct ** -0.5) + home

        # Read detached placement evidence. The policy itself is normalized externally.
        raw = tile_raw.detach()
        capped = raw.masked_fill(~mask, -1.e9)
        weights = (capped.softmax(-1) * mask)[:, :, None]
        ue = mm(weights, u.tanh()).squeeze(2)
        has = mask.any(-1)
        n = sym_sum_576(mask.float()).clamp_min(1.0)
        t_max = torch.where(has, raw.masked_fill(~mask, -1.0e9).amax(-1), 0.0)
        shifted = (raw - t_max[..., None]).masked_fill(~mask, -1.0e9)
        lse = torch.where(has, t_max + torch.log(sym_sum_576(torch.where(mask, shifted.exp(), 0.0)).clamp_min(1.0e-8)), 0.0)
        t_lse_excess = torch.where(has, lse - n.log(), 0.0)
        t_mean = torch.where(has, sym_sum_576(torch.where(mask, raw, 0.0)) / n, 0.0)
        l_max = torch.where(has, capped.masked_fill(~mask, -1.0e9).amax(-1), 0.0)
        l_exp = torch.where(mask, (capped - l_max[..., None]).exp(), 0.0)
        l_sum = sym_sum_576(l_exp).clamp_min(1.0e-8)
        pp = l_exp / l_sum[..., None]
        lp = torch.where(mask, (capped - l_max[..., None]) - l_sum.log()[..., None], 0.0)
        ent_t = -sym_sum_576(torch.where(mask, pp * lp, 0.0))
        t_ent = torch.where(n > 1.5, ent_t / n.clamp_min(2.0).log(), 0.0)
        tval = torch.stack((
            (t_max / 8.0).clamp(-2.0, 2.0), (t_lse_excess / 8.0).clamp(-2.0, 2.0),
            (t_mean / 8.0).clamp(-2.0, 2.0), t_ent.clamp(0.0, 1.0),
        ), -1)
        tval_gated = torch.cat((tval * (~spell[..., None]), tval * spell[..., None]), -1)

        cards = (
            dec[:, 1:5]
            + lin(ue, "4_heads/opt_u_proj")
            + mm(tval_gated, p["4_heads/opt_tval_proj"].reshape(-1, self.cfg.d_plan))
        )
        c_all = torch.cat((cards, dec[:, 9:11]), 1)

        can_act = avail.any(1)
        c_mean = (c_all * avail[..., None]).sum(1) / avail.sum(1, keepdim=True).float().clamp_min(1.0)
        c_max = torch.where(can_act[:, None], c_all.masked_fill(~avail[..., None], -1.0e4).amax(1), 0.0)

        g, h, hv = dyn[:, 0], dyn[:, 1:5], dv[:, 1:5]
        c_avail = avail[:, :4]
        free_elx = g[:, 5]
        hc = h[:, :, 0]
        min_avail = torch.where(c_avail.any(-1), torch.where(c_avail, hc, 1.0).amin(-1), 0.0)
        max_hand = torch.where(hv.any(-1), torch.where(hv, hc, 0.0).amax(-1), 0.0)
        unaff = hv & (h[:, :, 4] > 0.0)
        has_unaff = unaff.any(-1).float()
        min_def = torch.where(unaff.any(-1), torch.where(unaff, h[:, :, 4], 1.0).amin(-1), 0.0)
        log_n = avail.sum(-1).float().clamp_min(1.0).log() / math.log(6.0)
        # Protocol-reserved economy fields stay zero.
        derived = (torch.zeros_like(free_elx),) * 7
        econ = torch.stack((
            g[:, 4], free_elx, g[:, 6], g[:, 1], g[:, 2], g[:, 3],
            g[:, 8], g[:, 11], *derived,
            min_avail, max_hand, has_unaff, min_def, log_n,
        ), -1)
        wait_in = torch.cat((dec[:, 0], c_mean, c_max), -1)
        wait_h = F.silu(lin(wait_in, "4_heads/wait_w1") + lin(econ, "4_heads/econ_proj"))
        wait_tok = rms(dec[:, 0] + 0.5 * lin(wait_h, "4_heads/wait_w2"))

        tok7 = torch.cat((wait_tok[:, None], c_all), 1)
        mask7 = torch.cat((torch.ones_like(avail[:, :1]), avail), 1)
        mean7 = (tok7 * mask7[..., None]).sum(1, keepdim=True) / mask7.sum(1, keepdim=True)[..., None].float()
        h7 = rms(tok7 + F.silu(lin(torch.cat((tok7, tok7 - mean7), -1), "4_heads/act_compare")))
        act_raw = lin(h7, "4_heads/act_out").squeeze(-1)
        act_raw = torch.cat((act_raw[:, :1] + p["4_heads/wait_bias"][0], act_raw[:, 1:]), 1)

        heads = {}
        for key in sorted(enabled):
            y = lin(dec[:, 0], 'aux/'+key)
            heads[key+'_logits'] = y.unflatten(-1,(124,5)) if key == 'opp_cycle' else y
        return ActorOutput(act_raw, tile_raw, **heads)
