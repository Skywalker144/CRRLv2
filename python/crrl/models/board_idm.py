"""Training-only inverse model on pairs of delayed public unit snapshots."""
import torch
from torch import nn
from torch.nn import functional as F

from .board_input import Marks, _paint, _patches
from .board_player import _units
from .primitives import FP32


class SpatialIDM(nn.Module):
    """Condition on the played identity and elapsed time, never on player memory."""
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(192, 48), nn.LayerNorm(48))
        self.condition = nn.Linear(33, 96)
        self.compare = nn.Linear(3*48, 48)
        self.readout = nn.Sequential(nn.Conv2d(48, 48, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(48, 4, 1))

    @staticmethod
    def encode(encoder, packets):
        # Only words 1216:2368, in physical player coordinates. Native collision
        # tie-breaking can depend on pending commands or effects. Discard the
        # assigned site except for the air bit and re-splat at the actual xy.
        marks, pos = _units(packets, packets.new_zeros(len(packets), dtype=torch.bool))
        point = (pos.float() / 500).round().long()
        x, y = point.unbind(-1)
        site = 2*(y.clamp(0,64)*37 + x.clamp(0,36)) + (marks.site & 1)
        marks.features[..., 1:3] = (pos - point*500).float() * .001
        units = Marks(site, marks.kind, marks.features)
        raw = torch.cat((encoder.entity(units.kind), units.features), -1)
        # Same channel order as BoardEncoder. No process, trace, area, map,
        # previous occupancy, direction, public queue, hand or echo.
        field = _paint(units, raw)
        fine = F.silu(encoder.stem(F.pad(field, (0, 80))))
        patches = _patches(F.pad(fine, (0, 16)), fine.new_zeros(len(fine), 32, 18, 8))
        return encoder.grid(patches)

    def forward(self, actor, now, future, card, horizon):
        with torch.autocast(now.device.type, enabled=now.is_cuda and actor.mode != FP32,
                            dtype=torch.bfloat16, cache_enabled=False):
            tokens = self.encode(actor.encoder, torch.cat((now, future)))
            before, after = self.project(tokens).chunk(2)
            change = self.compare(torch.cat((before, after, after-before), -1))
            inputs = torch.cat((actor.encoder.card(card), horizon[:, None].float()/24), -1)
            scale, shift = self.condition(inputs).chunk(2, -1)
            h = F.silu(change*(1 + scale[:, None]) + shift[:, None])
            logits = self.readout(h.transpose(1, 2).reshape(len(now), 48, 16, 9))
        return logits.permute(0, 2, 3, 1).reshape(-1, 16, 9, 2, 2).transpose(2, 3).flatten(1).float()
