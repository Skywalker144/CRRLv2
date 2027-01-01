"""NEON (profile: gemini) — Z2-symmetric multiscale board + Chrono-Init GRU actor."""
import torch
from torch import nn
from torch.nn import functional as F

from .._parameters import AUX_DIMS
from ..apex import ActorOutput
from ..board_actor import CycleHead
from ..board_input import BoardFrames
from .memory import ChronoMemory, SemanticEncoder
from .policy_head import JointTransformer, TwoStagePolicyHead, _gather, _unit
from .spatial import SpatialDecoder, SpatialFrontend

STATE = {
    'h': ([384], torch.float32),
    'u_prev': ([128], torch.float32),
    'ema_prev': ([24, 33, 19], torch.bfloat16),
    'ema_fast': ([24, 33, 19], torch.bfloat16),
    'ema_slow': ([24, 33, 19], torch.bfloat16),
    'ready': ([], torch.bool),
}


class Actor(nn.Module):
    """NEON actor conforming to the pluggable BoardFrames variant interface."""
    def __init__(self, enabled_aux=()):
        super().__init__()
        enabled = frozenset(enabled_aux)
        if enabled - AUX_DIMS.keys():
            raise ValueError(f'Unexpected auxiliary head: {sorted(enabled - AUX_DIMS.keys())}')
        self.enabled_aux = enabled

        # Build all deployment modules first so deploy weights match bit-for-bit regardless of enabled_aux.
        self.entity_emb = nn.Embedding(1536, 32, padding_idx=0)
        self.spatial = SpatialFrontend()
        self.semantic = SemanticEncoder()
        self.memory = ChronoMemory(hidden=384)
        self.transformer = JointTransformer(layers=2, width=192, heads=6, ff_width=384)
        self.context_proj = nn.Sequential(nn.Linear(192 + 384, 192), nn.SiLU())
        self.decoder = SpatialDecoder()
        self.policy = TwoStagePolicyHead()

        # Auxiliary training heads last, strictly under self.aux.<name>.*
        heads = {}
        for name, width in AUX_DIMS.items():
            if name not in enabled:
                continue
            if name == 'self_cycle':
                heads[name] = CycleHead()
            elif name == 'value':
                heads[name] = nn.Linear(192 + 384, width)
            else:
                heads[name] = nn.Linear(384, width)
        self.aux = nn.ModuleDict(heads)

    def forward(self, obs: BoardFrames, state, reset_before, enabled_aux=()):
        b, t = reset_before.shape
        if not t or b * t != len(obs.maps):
            raise ValueError('Expected [batch,time] reset mask and batch-major frames')
        if not self.enabled_aux.issuperset(enabled_aux):
            raise ValueError('Requested disabled auxiliary head')

        visible = obs.valid[:, :8].any(dim=1).view(b, t)

        board_in, s17, s33, ema_next = self.spatial(obs, self.entity_emb, state, reset_before, visible)
        tokens_raw = self.semantic(obs)
        card_input = tokens_raw[:, :8]

        # Canonicalize the 8 unordered deck rows by base card_id for exact deck/slot equivariance.
        deck_order = obs.card_id[:, :8].argsort(dim=1)
        deck_inv = deck_order.argsort(dim=1)
        cards_canon = _gather(card_input, deck_order)
        valid_cards_canon = obs.valid[:, :8].gather(1, deck_order)
        held, preview = obs.visible_cards()
        held_canon = held.gather(1, deck_order)
        preview_canon = preview.gather(1, deck_order)
        tokens_tail = tokens_raw[:, 8:]

        h_gru, belief, mem_next = self.memory(
            obs,
            self.entity_emb,
            board_in,
            cards_canon,
            held_canon,
            preview_canon,
            tokens_tail,
            state,
            reset_before,
            visible,
        )

        # Full-arena 63-token Joint Transformer: [45 board, 8 deck, 8 tail, 2 belief].
        joint = torch.cat((board_in, cards_canon, tokens_tail, belief), dim=1)
        ones_board = obs.valid.new_ones((len(obs.maps), 45))
        ones_belief = obs.valid.new_ones((len(obs.maps), 2))
        valid_joint = torch.cat((ones_board, valid_cards_canon, obs.valid[:, 8:], ones_belief), dim=1)
        joint_out = self.transformer(joint, valid_joint)

        board_out = joint_out[:, :45]
        cards_out = _gather(joint_out[:, 45:53], deck_inv)
        # Preserve direct card-identity residual alongside contextualized representation.
        cards_out = _unit(cards_out + 0.5 * _unit(card_input))
        glob_out = joint_out[:, 53]
        skills_out = joint_out[:, 55:57]

        context = self.context_proj(torch.cat((glob_out, h_gru.to(glob_out.dtype)), dim=-1))
        cells = self.decoder(board_out, s17, s33, context)
        action, tiles = self.policy(obs, cells, cards_out, skills_out, context, h_gru)

        aux = {}
        if enabled_aux:
            val_feat = torch.cat((glob_out.float(), h_gru.float()), dim=-1)
            for name in enabled_aux:
                head = self.aux[name]
                if name == 'self_cycle':
                    x = head(obs, cards_out.float(), context.float())
                elif name == 'value':
                    x = head(val_feat)
                else:
                    x = head(h_gru.float())
                if name == 'opp_cycle':
                    x = x.unflatten(-1, (124, 5))
                aux[name + '_logits'] = x.float()

        next_state = dict(
            h=mem_next['h'],
            u_prev=mem_next['u_prev'],
            ema_prev=ema_next['ema_prev'],
            ema_fast=ema_next['ema_fast'],
            ema_slow=ema_next['ema_slow'],
            ready=mem_next['ready'],
        )
        return ActorOutput(action.float(), tiles.float(), **aux).reshape(b, t), next_state
