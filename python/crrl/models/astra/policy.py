"""Let each card inspect its conditional targets before comparing the seven actions."""
import torch
from torch import nn
from torch.nn import functional as F

from ...board_policy import average_reflections
from ...policy import centered_soft_cap, TILE_CAP
from .encode import linear, mean, norm, rows


def internal_weights(z, mask, even, symmetric):
    # The outer policy still receives RAW z. This copy is solely for reading
    # target evidence, using the same conditional probability as the sampler.
    z, _ = centered_soft_cap(z.float(), mask, TILE_CAP, even=even, penalty=False)
    z = average_reflections(z, mask, even, symmetric)
    return z.softmax(-1).masked_fill(~mask, 0)


def intersections(x):
    pair = x[:, :, 1:] + x[:, :, :-1]
    return .25 * (pair[:, 1:] + pair[:, :-1])


class PolicyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.expand_patch = linear(128, 128)
        self.key = linear(128, 64)
        self.hand = linear(384, 192)
        self.option = linear(384, 192)
        self.wait = linear(384, 192)
        self.score = nn.Sequential(linear(384, 128), nn.SiLU(), linear(128, 1))
        with torch.no_grad():
            # Avoid a random checkerboard. The four sub-cell maps then train independently.
            w = self.expand_patch.weight
            w.copy_(w[:32].repeat(4, 1))
            self.score[-1].weight.mul_(.1)

    def anchors(self, patches, fine):
        odd, even, grid = fine
        child = self.expand_patch(patches).view(-1, 16, 9, 2, 2, 32)
        child = child.transpose(2, 3).reshape(-1, 32, 18, 32)
        def join(phase, spatial, context):
            return torch.cat((norm(phase), norm(context), norm(spatial)), -1)
        ordinary = join(odd, grid, child)
        building = join(even, intersections(grid), intersections(child))
        both = torch.stack((ordinary, F.pad(building, (0, 0, 1, 0, 1, 0))), 1).flatten(2, 3)
        return norm(self.key(both)), both[..., :64]

    def forward(self, obs, patches, fine, semantic, memory):
        ix = obs.hand.clamp_min(0)
        cards = rows(semantic[:, :8], ix).masked_fill((obs.hand < 0)[..., None], 0)
        glob, remembered = semantic[:, 8], memory[:, :2].mean(1)
        context = torch.cat((glob, remembered), 1)
        inputs = torch.cat((cards, context[:, None].expand(-1, 4, -1)), -1)
        gain, offset, query = self.hand(inputs).chunk(3, -1)
        keys, values = self.anchors(patches, fine)
        def choose(x):
            return torch.where(obs.even[..., None, None], x[:, 1:2], x[:, :1])
        local = F.silu(choose(keys)*(1 + gain.tanh()[:, :, None]) + offset[:, :, None])
        scores = (local @ query.unsqueeze(-1)).squeeze(-1).float() / 8
        mask = obs.tile_mask()
        weights = internal_weights(scores, mask, obs.even, obs.direction == 0)
        baseline = mask.float() / mask.sum(-1, keepdim=True).clamp_min(1)
        # Two reads share the same local values. Card gradients can change
        # relative placement preferences, but a constant logit offset buys nothing.
        w = torch.stack((weights, weights - baseline), -2)
        read = (w.to(values.dtype) @ choose(values)).flatten(2)
        read = F.pad(read, (0, 0, 0, 2))
        options = torch.cat((cards, semantic[:, 10:12]), 1)
        valid = torch.cat((mask.any(-1), obs.skills & obs.valid[:, 10:12]), 1)
        features = torch.cat((options, glob[:, None].expand(-1, 6, -1), read), -1)
        opt = F.silu(self.option(features))
        # Base ID disambiguates a copied card and its source.
        order = obs.card_id[:, :8].gather(1, ix).masked_fill(obs.hand < 0, 256).argsort(1)
        opt = torch.cat((rows(opt[:, :4], order), opt[:, 4:]), 1)
        options = torch.cat((rows(options[:, :4], order), options[:, 4:]), 1)
        valid = torch.cat((valid[:, :4].gather(1, order), valid[:, 4:]), 1)
        wait = F.silu(self.wait(torch.cat((context, mean(options, valid)), 1)))
        all_seven = torch.cat((wait[:, None], opt), 1)
        centre = mean(all_seven, F.pad(valid, (1, 0), value=True))
        logits = self.score(torch.cat((all_seven, all_seven - centre[:, None]), -1)).squeeze(-1)
        action = torch.cat((logits[:, :1], logits[:, 1:5].gather(1, order.argsort(1)), logits[:, 5:]), 1)
        return action.float(), scores
