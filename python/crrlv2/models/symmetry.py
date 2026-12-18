"""Horizontal reflection of Schema 4.2 public words, including both Ghost horizons."""
import torch


def even_hands(u):
    return ((u[:, 176, None] >> torch.arange(8, 12, device=u.device)) & 1).bool()


def mirror_tiles(x, even):
    """[N,4,576,...]. Even-footprint origin zero is an excluded boundary."""
    grid = x.unflatten(2, (32, 18))
    odd = grid.flip(3)
    mask = even.view(*even.shape, *([1]*(grid.ndim-2)))
    return torch.where(mask, odd.roll(1, 3), odd).flatten(2, 3)


def _towers(t):
    return torch.cat((t[:, 0:2].flip(1), t[:, 2:3], t[:, 3:5].flip(1), t[:, 5:6]), 1)


def _world(xy):
    x = xy & 65535
    return torch.where(x <= 18000, (xy & -65536) | (18000-x), xy)


def _position_bits(h, xy):
    return (h & ~(1 << 18)) | ((((xy & 65535) > 9000).int() & (h >> 17)) << 18)


def _public(u):
    # Copy only public slices. Even the canonical orientation cannot depend on private data.
    out = u.new_zeros(u.shape)
    for start, stop in ((0, 88), (104, 187), (192, 366), (384, 3200)):
        out[:, start:stop] = u[:, start:stop]
    return out


def mirror_public(packed, oracle):
    u, o = packed.view(torch.int32), oracle.view(torch.int32)
    v = _public(u)
    v[:, 179:185] = _towers(u[:, 179:185])
    v[:, 192:366] = _world(u[:, 192:366])
    for start in (192, 240, 288):
        v[:, start:start+6] = _towers(v[:, start:start+6])
    for start, end, offset in ((9, 23, 336), (24, 40, 350)):
        v[:, start:end] = _position_bits(u[:, start:end], v[:, offset:offset+end-start])
    v[:, 40:46] = _towers(u[:, 40:46])
    dyn = v[:, 384:3200].unflatten(1, (88, 32))
    dyn[:, 40:46] = _towers(dyn[:, 40:46])
    h = _position_bits(v[:, 40:88], v[:, 192:240])
    aim_nonzero = (dyn[:, 40:, 18] & 65535) != 0
    h ^= ((h >> 19) & aim_nonzero.int()) << 20
    h ^= ((h >> 21) & 1) << 22
    target = (h >> 24) & 255
    target += ((target == 1) | (target == 4)).int()-((target == 2) | (target == 5)).int()
    v[:, 40:88] = (h & 0xffffff) | (target << 24)
    even = even_hands(u)
    shifts = torch.arange(32, device=u.device, dtype=torch.int32)
    bits = ((u[:, 104:176, None] >> shifts) & 1).reshape(-1, 4, 576)
    rev = mirror_tiles(bits, even).reshape(-1, 72, 32)
    v[:, 104:176] = (rev << shifts).sum(-1, dtype=torch.int32)
    return v.view(packed.dtype), mirror_tiles(o, even).view(oracle.dtype)


def canonical(u, o):
    """Select one representative per orbit before any floating-point reduction."""
    a = _public(u)
    b, other = mirror_public(a, o)
    left = torch.cat((a, o.flatten(1)), 1)
    right = torch.cat((b, other.flatten(1)), 1)
    first = (left != right).int().argmax(1, keepdim=True)
    x, y = left.gather(1, first), right.gather(1, first)
    flip = x > y
    return torch.where(flip, b, a), torch.where(flip[..., None, None], other, o), flip, x == y


def restore(out, u, flip, tie):
    tile = out.tile
    rev = mirror_tiles(tile, even_hands(u))
    # A stabilizer (exact mirror tie) must also have invariant outputs.
    out.tile = torch.where(tie[..., None], .5*(tile+rev), torch.where(flip[..., None], rev, tile))
    if out.aux_spatial is not None:
        spatial = out.aux_spatial
        other = spatial.unflatten(1, (16, 9)).flip(2).flatten(1, 2)
        out.aux_spatial = torch.where(tie[..., None], .5*(spatial+other),
                                      torch.where(flip[..., None], other, spatial))
    return out
