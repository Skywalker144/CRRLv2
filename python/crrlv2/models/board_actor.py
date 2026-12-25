"""Shared network for the two board profiles. Public packet adapter in board_player."""
from itertools import permutations

import torch
from torch import nn
from torch.nn import functional as F

from ._parameters import AUX_DIMS
from .apex import ActorOutput
from .board_input import BoardEncoder, BoardFrames, motion
from .board_trunks import BoardStage


def _gather(rows, index):
    return rows.gather(1, index[..., None].expand(-1, -1, rows.size(-1)))


class PlayerMemory(nn.Module):
    """A single FP32 LSTM per player. The input gates are batched over time."""
    def __init__(self):
        super().__init__()
        self.summary = nn.Sequential(nn.RMSNorm(992, eps=1e-5), nn.Linear(992, 256), nn.SiLU())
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


class PlacementHead(nn.Module):
    """Score ordinary cell centres and even-footprint intersections separately."""
    def __init__(self):
        super().__init__()
        self.coarse = nn.Linear(192, 32)
        self.fuse = nn.Linear(80, 32)
        self.film = nn.Linear(384, 96)
        self.card = nn.Sequential(nn.Linear(416, 128), nn.SiLU(), nn.Linear(128, 1))
        self.skill = nn.Sequential(nn.Linear(384, 64), nn.SiLU(), nn.Linear(64, 1))
        self.wait = nn.Linear(192, 1)

    def anchors(self, board, fine):
        coarse = self.coarse(board).unflatten(1, (32, 18))
        centres = torch.cat((coarse, fine[:, 1::2, 1::2]), -1)
        pairs = coarse[:, :, 1:] + coarse[:, :, :-1]
        adjacent = (pairs[:, 1:] + pairs[:, :-1]) * .25
        corners = torch.cat((adjacent, fine[:, 2:-1:2, 2:-1:2]), -1)
        corners = F.pad(corners, (0, 0, 1, 0, 1, 0))
        return self.fuse(torch.stack((centres, corners), 1).flatten(2, 3))

    def forward(self, obs, board, fine, tokens, context):
        hands = _gather(tokens[:, :8], obs.hand.clamp_min(0))
        hands = hands.masked_fill((obs.hand < 0)[..., None], 0)
        query = torch.cat((hands, context[:, None].expand_as(hands)), -1)
        scale, bias, key = self.film(query).chunk(3, -1)
        cells = self.anchors(board, fine)
        feat = torch.where(obs.even[..., None, None], cells[:, 1:2], cells[:, 0:1])
        local = F.silu(feat*(1 + scale.tanh()[:, :, None]) + bias[:, :, None])
        tiles = (local @ key.unsqueeze(-1)).squeeze(-1).float() * (32 ** -.5)
        # Placement evidence is internal. Policy normalisation stays external.
        mask = obs.tile_mask()
        weights = tiles.detach().masked_fill(~mask, -1e9).softmax(-1) * mask
        evidence = (weights[:, :, None].to(local.dtype) @ local).squeeze(2)
        cards = self.card(torch.cat((query, evidence), -1)).squeeze(-1)
        skills = tokens[:, 10:12]
        skill = self.skill(torch.cat((skills, context[:, None].expand_as(skills)), -1))
        act = torch.cat((self.wait(context), cards, skill.squeeze(-1)), -1)
        return act.float(), tiles


class CycleHead(nn.Module):
    """Shared scorer of complete hypotheses in ABC, ACB, BAC, BCA, CAB, CBA order."""
    def __init__(self):
        super().__init__()
        self.register_buffer('orders', torch.tensor(list(permutations(range(3)))))
        self.score = nn.Sequential(nn.Linear(4*192, 64), nn.SiLU(), nn.Linear(64, 1))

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
    def __init__(self, kind, enabled_aux=()):
        super().__init__()
        enabled = frozenset(enabled_aux)
        if enabled - AUX_DIMS.keys():
            raise ValueError('Unexpected auxiliary head')
        self.encoder = BoardEncoder()
        self.memory = PlayerMemory()
        self.readout = PlacementHead()
        self.board_norm = nn.RMSNorm(192, eps=1e-5)
        self.token_norm = nn.RMSNorm(192, eps=1e-5)
        self.context = nn.Sequential(nn.Linear(384, 192), nn.SiLU())
        self.before = BoardStage(kind)
        self.after = BoardStage(kind)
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
        meta = obs.valid, obs.xy, obs.located
        board, tokens = self.before(board, tokens, *meta)
        write, h, c = self.memory(board, tokens, events, state, reset_before, visible)
        tokens = torch.cat((tokens[:, :8], tokens[:, 8:9] + write[:, None], tokens[:, 9:]), 1)
        board, tokens = self.after(board, tokens, *meta)
        board = self.board_norm(board)
        tokens = self.token_norm(tokens)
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
