"""Horizontal reflection of Schema 4.2 public words."""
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


VISIBLE_AGE = 0x56495301


def sanitize_public_obs(packed, *, visible_age=False):
    """Reject privileged or unmarked packets before orientation and decoding."""
    u = _public(packed.view(torch.int32))
    torch._assert_async(((u[:,178] & (1 << 20)) != 0).all(), 'Expected native Player View')
    # Reserved words must not even influence the canonical horizontal orientation.
    for a,b in ((15,23),(24,40)):
        u[:,a:b] = 0
        u[:,384+32*a:384+32*b] = 0
    u[:,240:336] = -1
    u[:,342:366] = -1
    u[:,40:88] &= (1 << 19) - 1
    if visible_age:
        raw = packed.view(torch.int32)
        valid = (raw[:, 187:188] == VISIBLE_AGE) & ((u[:, 46:88] & 65536) != 0)
        u[:, 46:88] |= (raw[:, 46:88] & (4095 << 19)).masked_fill(~valid, 0)
    return u.view(packed.dtype)


def mirror_public(packed):
    u = packed.view(torch.int32)
    v = _public(u)
    v[:, 187] = (u[:, 187] == VISIBLE_AGE).int() * VISIBLE_AGE
    v[:, 179:185] = _towers(u[:, 179:185])
    v[:, 192:240] = _world(u[:, 192:240])
    v[:, 192:198] = _towers(v[:, 192:198])
    v[:, 336:342] = _world(u[:, 336:342])
    v[:, 9:15] = _position_bits(u[:, 9:15], v[:, 336:342])
    v[:, 40:46] = _towers(u[:, 40:46])
    dyn = v[:, 384:3200].unflatten(1, (88, 32))
    dyn[:, 40:46] = _towers(dyn[:, 40:46])
    v[:, 40:88] = _position_bits(v[:, 40:88], v[:, 192:240])
    even = even_hands(u)
    shifts = torch.arange(32, device=u.device, dtype=torch.int32)
    bits = ((u[:, 104:176, None] >> shifts) & 1).reshape(-1, 4, 576)
    rev = mirror_tiles(bits, even).reshape(-1, 72, 32)
    v[:, 104:176] = (rev << shifts).sum(-1, dtype=torch.int32)
    return v.view(packed.dtype)


def restore(out, u, flip, tie):
    tile = out.tile_logits
    rev = mirror_tiles(tile, even_hands(u))
    out.tile_logits = torch.where(tie[..., None], .5*(tile+rev), torch.where(flip[..., None], rev, tile))
    return out
