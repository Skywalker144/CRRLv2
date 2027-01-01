"""NEON-V2 (profile: gemini_v2) — Entity-Lattice Dual-Stream + Zero-Loop Motion + Tactical Planner."""
import torch
from torch import nn

from .._parameters import AUX_DIMS
from ..apex import ActorOutput
from ..board_actor import CycleHead
from ..board_input import BoardFrames
from .lattice import SpatialLattice
from .memory import EntityEventMemory, SemanticEncoder
from .objects import ObjectEncoder
from .planner import ComparisonPolicyHead, TacticalPlanner, _gather, _unit

STATE = {
    'h': ([256], torch.float32),
    'u_prev': ([64], torch.float32),
    'occ_prev': ([32, 18, 8], torch.float32),
    'occ_fast': ([32, 18, 8], torch.float32),
    'occ_slow': ([32, 18, 8], torch.float32),
    'ready': ([], torch.bool),
}


class Actor(nn.Module):
    """NEON-V2 actor conforming to BoardFrames Scheme A (STATE + Actor)."""
    def __init__(self, enabled_aux=()):
        super().__init__()
        enabled = frozenset(enabled_aux)
        if enabled - AUX_DIMS.keys():
            raise ValueError(f'Unexpected auxiliary head: {sorted(enabled - AUX_DIMS.keys())}')
        self.enabled_aux = enabled

        # Build all deployment modules first so deploy weights match bit-for-bit regardless of enabled_aux.
        self.entity_emb = nn.Embedding(1536, 32, padding_idx=0)
        self.objects = ObjectEncoder(width=192, layers=2, heads=6, ff_width=320)
        self.semantic = SemanticEncoder(width=192)
        self.lattice = SpatialLattice(d_obj=192, c_grid=48, c_tile=32)
        self.memory = EntityEventMemory(d_obj=192, hidden=256)
        self.planner = TacticalPlanner(layers=2, width=192, heads=6, ff_width=320)
        self.context_proj = nn.Sequential(nn.Linear(192 + 256, 192), nn.SiLU())
        self.policy = ComparisonPolicyHead(width=192, mem_dim=256, c_tile=32)

        # Training-only auxiliary heads constructed last strictly under self.aux.<name>.*
        heads = {}
        for name, width in AUX_DIMS.items():
            if name not in enabled:
                continue
            if name == 'self_cycle':
                heads[name] = CycleHead()
            else:
                heads[name] = nn.Linear(192 + 256, width)
        self.aux = nn.ModuleDict(heads)

    def forward(self, obs: BoardFrames, state, reset_before, enabled_aux=()):
        b, t = reset_before.shape
        if not t or b * t != len(obs.maps):
            raise ValueError('Expected [batch,time] reset mask and batch-major frames')
        if not self.enabled_aux.issuperset(enabled_aux):
            raise ValueError('Requested disabled auxiliary head')

        visible = obs.valid[:, :8].any(dim=1).view(b, t)

        # 1. Pairwise-geometry battlefield objects + trace summary + zero-midline type multiset.
        obj, obj_xy, obj_valid, tr32, tr32_xy, tr32_valid, trace_sum, u_cur = self.objects(obs, self.entity_emb)

        # 2. Semantic records with canonicalized 8-card deck ordering.
        tokens_raw = self.semantic(obs)
        card_input = tokens_raw[:, :8]
        deck_order = obs.card_id[:, :8].argsort(dim=1)
        deck_inv = deck_order.argsort(dim=1)
        cards_canon = _gather(card_input, deck_order)
        valid_cards_canon = obs.valid[:, :8].gather(1, deck_order)
        held, preview = obs.visible_cards()
        held_canon = held.gather(1, deck_order)
        preview_canon = preview.gather(1, deck_order)
        tokens_tail = tokens_raw[:, 8:]

        # 3. 32x18 spatial lattice with zero-loop occupancy EMA and bidirectional object read-back.
        obj_enriched, coarse, cells, occ_next = self.lattice(
            obs,
            obj,
            obj_xy,
            obj_valid,
            tr32,
            tr32_xy,
            tr32_valid,
            tokens_tail[:, 1:],  # rows 9..15: last click, skills, pending commands
            state,
            reset_before,
            visible,
        )

        # 4. Zero-rule gated object-event pooling + single FP32 GRU memory.
        h_gru, mem_write, belief, mem_next = self.memory(
            obj_enriched,
            obj_valid,
            trace_sum,
            u_cur,
            cards_canon,
            held_canon,
            preview_canon,
            tokens_tail,
            state,
            reset_before,
            visible,
        )

        # 5. 2-layer Tactical Planner (16 semantic queries x 78 enriched arena/belief keys).
        dec_valid = torch.cat((valid_cards_canon, obs.valid[:, 8:]), dim=1)
        dec_in = (torch.cat((cards_canon, tokens_tail), dim=1) + mem_write.unsqueeze(1)).masked_fill(
            ~dec_valid.unsqueeze(-1), 0.0
        )
        mem_tokens = torch.cat((obj_enriched, coarse, belief), dim=1)
        ones_tail = obj_valid.new_ones((len(obs.maps), 14))  # 12 coarse + 2 belief
        mem_valid = torch.cat((obj_valid, ones_tail), dim=1)
        dec_out = self.planner(dec_in, dec_valid, mem_tokens, mem_valid)

        cards_out = _gather(dec_out[:, :8], deck_inv)
        cards_out = _unit(cards_out + 0.5 * _unit(card_input))
        glob_out = dec_out[:, 8]
        skills_out = dec_out[:, 10:12]

        # 6. Detached-evidence FiLM placement + pairwise-centered ComparisonHead.
        context = self.context_proj(torch.cat((glob_out, h_gru.to(glob_out.dtype)), dim=-1))
        action, tiles = self.policy(obs, cells, cards_out, skills_out, context, h_gru)

        aux = {}
        if enabled_aux:
            aux_feat = torch.cat((glob_out.float(), h_gru.float()), dim=-1)
            for name in enabled_aux:
                head = self.aux[name]
                if name == 'self_cycle':
                    x = head(obs, cards_out.float(), context.float())
                else:
                    x = head(aux_feat)
                if name == 'opp_cycle':
                    x = x.unflatten(-1, (124, 5))
                aux[name + '_logits'] = x.float()

        next_state = dict(
            h=mem_next['h'],
            u_prev=mem_next['u_prev'],
            occ_prev=occ_next['occ_prev'],
            occ_fast=occ_next['occ_fast'],
            occ_slow=occ_next['occ_slow'],
            ready=mem_next['ready'],
        )
        return ActorOutput(action.float(), tiles.float(), **aux).reshape(b, t), next_state
