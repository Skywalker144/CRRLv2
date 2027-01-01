"""One-frame public history in canonical coordinates. No entity correspondence is assumed."""
import torch
from torch.nn import functional as F

from ..apex_deploy import _xy
from ..primitives import BF16, rms
from ..spatial import splat_weights


def shift(first, x):
    return torch.cat((first[:, None], x[:, :-1]), 1)


def tags(ids, dyn, valid, located):
    kind = (dyn[..., 10] > 0).int() + 2 * (dyn[..., 11] > 0).int()
    kind[:, :6] = 3
    word = (ids.int() | ((dyn[..., 0] > 0).int() << 11) | (kind << 12)
            | ((dyn[..., 16] > 0).int() << 14) | (located.int() << 15))
    return word.masked_fill(~valid, 0)


def raster(tag, weights, values):
    """Current public frame only. V3 uses no cross-frame grid differences."""
    category = (tag >> 12) & 3
    non_tower = (tag != 0) & (category != 3)
    friendly = ((tag >> 11) & 1).bool()
    deploying = ((tag >> 14) & 1).bool() & non_tower
    masks = torch.stack((non_tower & (category == 0), non_tower & (category == 1),
                         non_tower & (category == 2), deploying), -1)
    sides = torch.cat((masks & friendly[..., None], masks & ~friendly[..., None]), -1)
    density, field = (weights @ torch.cat((sides.float(), values), -1)).split((8, values.size(2)), 2)
    return density, field


def measure(tag, weights, values, embedding):
    """Return spatial mass and enemy type sums using the *current* embedding table."""
    density, field = raster(tag, weights, values)
    non_tower = (tag != 0) & (((tag >> 12) & 3) != 3)
    friendly = ((tag >> 11) & 1).bool()
    deploying = ((tag >> 14) & 1).bool() & non_tower
    groups = torch.stack((non_tower & ~friendly, deploying & ~friendly), 1).float()
    phi = F.layer_norm(embedding((tag & 2047).long())[..., :63], (63,))
    types = groups @ F.pad(phi, (1, 0), value=1.)
    return density, field, types, groups.sum(-1, keepdim=True), groups


def changes(state, current, use, embedding):
    b, t = use.shape
    tag = state['hist_tag']
    loc = (tag != 0) & ((tag & (1 << 15)) != 0)
    weights = splat_weights(*_xy(state['hist_xy'], loc))
    old = measure(tag, weights, state['hist_val'].detach(), embedding)

    def difference(i, x):
        seq = x.unflatten(0, (b, t))
        d = seq - shift(old[i], seq)
        return d.flatten(0, 1).masked_fill(~use.reshape(-1, 1, 1), 0)

    r, field, types, n, _ = current
    n0 = shift(old[3], n.unflatten(0, (b, t))).flatten(0, 1)
    scale = torch.maximum(n, n0).clamp_min(1).rsqrt()
    return difference(0, r), difference(1, field[..., :8]), (difference(2, types) * scale).flatten(1)


def _residual(x, w, mode, dilation=1):
    v = rms(x).permute(0, 3, 1, 2)
    if v.is_cuda and mode == BF16:
        v, w = v.bfloat16(), w.bfloat16()
    y = F.conv2d(v, w, padding=dilation, dilation=dilation)
    return x + .5 * F.silu(y.permute(0, 2, 3, 1).float())


def _pool(x, h, w):
    n, y, z, c = x.shape
    return x.reshape(n, y//h, h, z//w, w, c).mean((2, 4))


def spatial(x, entities, weights, locations, current, diffs, terrain, p, lin, mode):
    r, field = current[:2]
    aux = splat_weights(*locations) @ lin(rms(x[:, 14:21]), 'grid32/aux')
    local = aux + lin(terrain, 'grid32/geo')
    inp = torch.cat((field, local, r, *diffs[:2]), -1)
    fine = F.silu(lin(inp, 'grid32/input')).unflatten(1, (32, 18))
    coarse = F.silu(lin(_pool(fine, 2, 2), 'grid32/down'))
    coarse = _residual(coarse, p['grid32/d1/conv'], mode)
    coarse = _residual(coarse, p['grid32/d2/conv'], mode, 2)
    up = lin(coarse, 'grid32/up')
    fine = fine + up[:, :, None, :, None, :].expand(-1, -1, 2, -1, 2, -1).reshape_as(fine)
    fine = rms(_residual(fine, p['grid32/fine/conv'], mode))
    read = weights.transpose(1, 2) @ fine.flatten(1, 2)
    entities = rms(entities + lin(read, 'grid32/read'))
    keys = rms(lin(_pool(coarse, 4, 3).flatten(1, 2), 'grid32/coarse'))
    return fine, entities, keys
