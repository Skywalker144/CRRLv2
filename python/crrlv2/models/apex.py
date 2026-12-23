"""Trainable public policy. The deployment implementation is a separate numerical reference."""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..env.schema import ACTOR, WEIGHTS, CONTRACT, Observation
from .symmetry import canonical, restore, sanitize_public_obs
from ._parameters import AUX_KEYS, ApexConfig, WAIT_BIAS_INIT, _actor_parameters
from .apex_deploy import _geo, _pair, _xy, EVEN_OK, load_static_table
from .primitives import (BF16, COMPENSATED, attention, centered_soft_cap, conv, even_pool_2d,
                         expand, grid_block, precision, project, rms, smooth_tanh, sym_sum_576)


@dataclass
class PolicyOutput:
    act: torch.Tensor
    tile: torch.Tensor
    aux_val: torch.Tensor | None = None
    aux_belief: torch.Tensor | None = None
    aux_spatial: torch.Tensor | None = None
    zloss_act: torch.Tensor | None = None
    zloss_tile: torch.Tensor | None = None
    features: dict | None = None
    act_raw: torch.Tensor | None = None  # training only, before shared centering


class ApexActor(nn.Module):
    fast_embedding = False

    def __init__(self, cfg=ApexConfig(), *, seed=0, mode=BF16, command_delay_ticks=20,
                 use_oracle=True, use_phys_ghost=True, use_observer_ledger=True,
                 reaction_delay_ticks=0, strict_human_obs=False, wait_bias_init=WAIT_BIAS_INIT):
        super().__init__()
        self.cfg = ApexConfig(cfg) if isinstance(cfg, str) else cfg
        self.mode = mode
        self.observation = Observation(command_delay_ticks, use_oracle, use_phys_ghost, use_observer_ledger,
                                       reaction_delay_ticks, strict_human_obs)
        weights = _actor_parameters(self.cfg, np.random.default_rng(seed), wait_bias_init=wait_bias_init)
        self.p = nn.ParameterDict({k: nn.Parameter(torch.from_numpy(v)) for k, v in weights.items()})
        tab = torch.from_numpy(load_static_table(WEIGHTS/"static_tab_v4.npy", CONTRACT["static_tab_sha256"]))
        self.register_buffer('static', tab.clamp(-4, 4).bfloat16().float())
        self.register_buffer('geo', torch.from_numpy(_geo()))
        self.register_buffer('xc', torch.arange(18)-8.5)
        self.register_buffer('yc', torch.arange(16)*2.+1)
        self.register_buffer('even_ok', torch.from_numpy(EVEN_OK.copy()))

    @property
    def deploy_count(self):
        return sum(v.numel() for k, v in self.p.items() if k not in AUX_KEYS)

    @classmethod
    def from_npz(cls, path=ACTOR, **kwargs):
        from .export import import_actor
        return import_actor(path, **kwargs)

    def _decode_public(self, packed_i32: torch.Tensor, oracle_i32: torch.Tensor):
        u = packed_i32
        h = u[:, :88]
        ids, valid = (h & 65535).long(), (h & 65536) != 0
        dyn = u[:, 384:3200].view(torch.bfloat16).reshape(-1, 88, 64).float()
        loc = torch.arange(88, device=h.device)
        idx = torch.where((loc >= 1) & (loc <= 4) & (ids == 124), 229 + (dyn[..., 16] > 0).long(), ids)
        table = self.p["0_input/ids"]
        embedded = F.embedding(ids,table) if self.fast_embedding and torch.is_grad_enabled() else table[ids]
        x = torch.cat((dyn, self.static[idx], embedded), -1)
        now = _xy(u[:, 192:240], valid[:, 40:])
        future = _xy(u[:, 240:288], valid[:, 40:] & (dyn[:, 40:, 41] != 0))
        edge = ((h[:, 40:] >> 24) & 255) - 1
        aux = _xy(u[:, 336:366], torch.cat((valid[:, 9:23], valid[:, 24:40]), 1))
        bits = ((u[:, 176:177] >> torch.arange(16, device=h.device)) & 1).bool()
        even, spell = bits[:, 8:12], bits[:, 12:16]
        cells = ((u[:, 104:176, None] >> torch.arange(32, device=h.device)) & 1).bool().reshape(-1, 4, 576)
        mask = cells & (bits[:, :4] & valid[:, 1:5])[..., None] & (~even[..., None] | self.even_ok)
        avail = torch.cat((mask.any(-1), bits[:, 4:6]), -1)
        cf = None
        if self.observation.use_oracle:
            cf = oracle_i32.view(torch.int8).reshape(-1, 4, 576, 16).float() / 32.0 * mask[..., None]
        return x, dyn, valid, now, future, edge, aux, even, spell, mask, avail, cf

    def _splat(self, xy: torch.Tensor, ok: torch.Tensor):
        x, y = xy.unbind(-1)
        on = ok & (x.abs() <= 9.01) & (y >= -0.01) & (y <= 32.01)
        wx = F.relu(1.0 - (x[..., None] - self.xc).abs() / 1.5)
        wy = F.relu(1.0 - (y[..., None] - self.yc).abs() / 2.0)
        w = wy[..., None] * wx[:, :, None] * on[..., None, None]
        w = w / w.sum((2, 3), keepdim=True).clamp_min(1.0e-4)
        return w.reshape(len(x), -1, 144, 2).transpose(1, 2).unbind(-1)

    def forward(self, packed, oracle, *, mode=None, auxiliary=None, return_features=False, exact_z2=False):
        if oracle.shape == (len(packed), 9216):
            oracle = oracle.unflatten(1, (4, 576, 4))
        obs = self.observation
        empty = not obs.use_oracle and oracle.shape == (len(packed), 0)
        if packed.ndim != 2 or packed.size(1) != 3712 or not (empty or oracle.shape == (len(packed), 4, 576, 4)):
            raise ValueError('Expected [B,3712] and [B,4,576,4]')
        if any(x.dtype not in (torch.uint32, torch.int32) for x in (packed, oracle)):
            raise TypeError('Schema words must be int32 or uint32')
        mode = mode or self.mode
        with precision(mode):
            u = sanitize_public_obs(packed.view(torch.int32), use_phys_ghost=obs.use_phys_ghost,
                                    use_observer_ledger=obs.use_observer_ledger,
                                    strict_human_obs=obs.strict_human_obs)
            o = oracle.view(torch.int32) if obs.use_oracle else u.new_empty((len(u), 4, 576, 0))
            if exact_z2:
                u, o, flip, tie = canonical(u, o)
            aux = self.training if auxiliary is None else auxiliary
            out = self._policy(u, o, mode, aux, return_features)
            return restore(out, u, flip, tie) if exact_z2 else out

    def _policy(self, u_t, o_t, mode, auxiliary, return_features, echo_delta=None):
        cfg = self.cfg
        p = getattr(self, '_rollout_weights', None)
        if p is None:
            p = {key: expand(key, v) for key, v in self.p.items()}

        def mm(x, w):
            return project(x, w, mode)

        def lin(x, key):
            w = p[key]
            compensate = (mode == COMPENSATED and min(w.shape) >= 64 and
                          key.startswith(('1_entity/', '2_grid/', '3_plan/')))
            return project(x, w, mode, compensate=compensate)

        x, dyn, live, now, future, edge, aux, even, spell, mask, avail, cf = self._decode_public(u_t, o_t)
        B, C = len(x), cfg.grid_c
        dv, rv, ev = live[:, :24], live[:, 24:40], live[:, 40:]
        dec = (lin(x[:, :24], "0_input/dec_in") + p["0_input/dec_slots"]) * dv[..., None]
        if echo_delta is not None:
            dec = dec + echo_delta[0][:, None] * dv[..., None]
        rec = lin(x[:, 24:40], "0_input/rec_in") * rv[..., None]
        ent = lin(x[:, 40:], "0_input/ent_in") * ev[..., None]
        board = lin(self.geo, "2_grid/geo_in_half")
        w0, w20, wa = self._splat(*now), self._splat(*future), self._splat(*aux)
        aps = lin(rms(dec[:, 9:15]), "2_grid/aux_dec_send")
        rs = lin(rms(rec), "2_grid/aux_rec_send")
        board = board + 0.5 * torch.cat([mm(w[:, :, :6], aps) + mm(w[:, :, 14:], rs) for w in wa], -1)
        if return_features:
            features = dict(input_ent=ent, input_dec=dec, input_board=board)
        pb = lin(_pair(now, future, edge), "1_entity/pair_w")
        pb = pb.view(B, 48, 48, cfg.ent_layers, cfg.ent_heads).permute(3, 0, 4, 1, 2)

        def read(weights, normalized):
            l, r = normalized.chunk(2, -1)
            return mm(weights[0].transpose(1, 2), l) + mm(weights[1].transpose(1, 2), r)

        norm = board
        for i in range(cfg.ent_layers):
            k = f"1_entity/{i}/"
            qkv = lin(rms(ent, p[k + "n1"]), k + "qkv").chunk(3, -1)
            ent = ent + 0.5 * lin(attention(*qkv, ev, cfg.ent_heads, mode, pb[i]), k + "o")
            gate, up = lin(rms(ent, p[k + "n2"]), k + "gate_up").chunk(2, -1)
            ent = (ent + 0.5 * lin(F.silu(gate) * up, k + "down")) * ev[..., None]
            if i in ((0, 2) if cfg.ent_layers == 3 else (1, 3)):
                ex = i // 2
                key = f"2_grid/ex{ex}_"
                er = rms(ent)
                s0, s20 = lin(er, key + "send"), lin(er, key + "send20")
                board = board + 0.5 * torch.cat([mm(a, s0) + mm(b, s20) for a, b in zip(w0, w20)], -1)
                if return_features:
                    features[f"send{ex}"] = board
                board = grid_block(board.reshape(B, 16, 9, C), p, lin, mode, ex).reshape(B, 144, C)
                if return_features:
                    features[f"grid{ex}"] = board
                norm = rms(board, p["2_grid/final_n_half"])
                ent = (ent + 0.5 * lin(read(w0, norm), key + "get")) * ev[..., None]

            if return_features:
                features[f"entity{i}"] = ent

        ent = rms(ent, p["1_entity/final_n"])
        ar = read(wa, norm)
        dec = (dec + 0.5 * F.pad(lin(ar[:, :14], "2_grid/aux_dec_get"), (0, 0, 9, 1))) * dv[..., None]
        rec = (rec + 0.5 * lin(ar[:, 14:], "2_grid/aux_rec_get")) * rv[..., None]
        l, r = norm.reshape(B, 4, 4, 3, 3, 2, C // 2).mean((2, 4)).unbind(3)
        coarse = lin(torch.cat((0.5 * (l + r), (l - r).abs()), -1).reshape(B, 12, C), "2_grid/coarse_proj")
        dec = self._planner(p, lin, mode, dec, ent, rec, coarse, dv, ev, rv,
                            features if return_features else None)
        # 7-way action + conditional 32x18 tile heads
        ct = cfg.c_tile
        fine = lin(norm, "2_grid/up_half").reshape(B, 16, 9, 2, 2, ct)
        fine = fine.permute(0, 1, 4, 2, 3, 5).reshape(B, 32, 18, ct)
        dw = conv(fine.permute(0, 3, 1, 2), p["4_heads/fine_sym_dw"], mode, groups=ct)
        fine = rms(fine + 0.5 * F.silu(dw.permute(0, 2, 3, 1)))
        if echo_delta is not None:
            fine = fine + echo_delta[1]
        return self._heads(p, lin, mm, dec, ent, rec, coarse, dyn, dv, even, spell, mask, avail,
                           cf, norm, fine, auxiliary, features if return_features else None)

    def _planner(self, p, lin, mode, dec, ent, rec, coarse, dv, ev, rv, features):
        cfg = self.cfg
        return_features = features is not None
        kv = lin(torch.cat((ent, coarse, rec), 1), "3_plan/mem_kv").chunk(2, -1)
        valid = torch.cat((ev, torch.ones_like(ev[:, :12]), rv), 1)
        for i in range(cfg.plan_layers):
            k = f"3_plan/{i}/"
            qkv = lin(rms(dec, p[k + "n1"]), k + "sqkv").chunk(3, -1)
            dec = dec + 0.5 * lin(attention(*qkv, dv, cfg.plan_heads, mode), k + "so")
            q = lin(rms(dec, p[k + "n2"]), k + "cq")
            dec = dec + 0.5 * lin(attention(q, *kv, valid, cfg.plan_heads, mode), k + "co")
            gate, up = lin(rms(dec, p[k + "n3"]), k + "gate_up").chunk(2, -1)
            dec = (dec + 0.5 * lin(F.silu(gate) * up, k + "down")) * dv[..., None]
            if return_features:
                features[f"plan{i}"] = dec
        dec = rms(dec, p["3_plan/final_n"])

        return dec

    def _heads(self, p, lin, mm, dec, ent, rec, coarse, dyn, dv, even, spell, mask, avail,
               cf, norm, fine, auxiliary, features, review=None, history=None):
        cfg = self.cfg
        B, C, ct = len(dec), cfg.grid_c, cfg.c_tile
        return_features = features is not None
        f4 = torch.where(even[..., None, None, None], even_pool_2d(fine)[:, None], fine[:, None]).flatten(2, 3)
        proj = phys = opt_cf = 0.
        if cf is not None:
            family = torch.cat((cf * (~spell[..., None, None]), cf * spell[..., None, None]), -1)
            proj = mm(family, p["4_heads/cf_proj"].reshape(-1, ct))
            phys = mm(family, p["4_heads/alpha_phys"].reshape(-1, 1)).squeeze(-1)
        a, b, q = lin(dec[:, 1:5], "4_heads/tile_film").chunk(3, -1)
        a = 0.5 * smooth_tanh(a)
        u = rms(F.silu(f4 * (1.0 + a[:, :, None]) + b[:, :, None] + proj))
        local = mm(q, p["4_heads/tile_local"].T)
        local = local * torch.rsqrt(local.square().mean(-1, keepdim=True) + 1.0)
        home = p["4_heads/home_half"]
        home = torch.cat((home, home.flip(1)), 1)[None, ..., None]
        home = torch.where(even[..., None], even_pool_2d(home).reshape(1, 1, 576), home.reshape(1, 1, 576))
        tile_raw = mm(u, local[..., None]).squeeze(-1) * (ct ** -0.5) + home + phys
        if review is not None:
            tile_raw, card_residual = review(tile_raw,u)
        tile, ztile = centered_soft_cap(tile_raw, mask, cfg.cap_tile, zloss_quad=False,
                                        zloss_thresh=6.5, penalty=auxiliary)

        weights = (tile.detach().softmax(-1) * mask)[:, :, None]
        ue = mm(weights, u.tanh()).squeeze(2)
        if cf is not None:
            ce = mm(weights, cf).squeeze(2)
            cm = cf.masked_fill(~mask[..., None], -1.0e4).amax(2).masked_fill(~avail[:, :4, None], 0.0)
            stats = torch.cat((ce, cm), -1)
            stats = torch.cat((stats * (~spell[..., None]), stats * spell[..., None]), -1)
            opt_cf = mm(stats, p["4_heads/opt_cf_proj"].reshape(-1, cfg.d_plan))

        raw, capped = tile_raw.detach(), tile.detach()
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
            + opt_cf
            + mm(tval_gated, p["4_heads/opt_tval_proj"].reshape(-1, cfg.d_plan))
        )
        if review is not None:
            cards = cards+card_residual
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
        if self.observation.strict_human_obs:
            derived = (torch.zeros_like(free_elx),) * 7
        else:
            derived = (g[:, 60], g[:, 61], g[:, 62], g[:, 63], free_elx * free_elx,
                       F.relu(free_elx - 0.85) / 0.15, F.relu(free_elx - 0.95) / 0.05)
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
        if history is not None:
            act_raw = act_raw+history(tok7)
        act, zact = centered_soft_cap(act_raw, mask7, cfg.cap_act, zloss_quad=False,
                                      zloss_thresh=6., penalty=auxiliary)

        out = PolicyOutput(act, tile)
        if auxiliary:
            out.act_raw = act_raw
            left, right = norm.chunk(2, -1)
            out.aux_spatial = mm(.5*(left+right), p["2_grid/aux_spatial_half"].reshape(C//2, 8))
            out.aux_val = lin(dec[:, 0], "4_heads/aux_val")
            out.aux_belief = lin(dec[:, 0], "4_heads/aux_belief")
            out.zloss_act, out.zloss_tile = zact, ztile
        if return_features:
            features.update(board=norm, coarse=coarse, entities=ent, decision=dec, recent=rec,
                            fine=fine, tile_raw=tile_raw, economy=econ, tval=tval)
            out.features = features
        return out
