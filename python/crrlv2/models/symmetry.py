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


def sanitize_public_obs(packed, *, use_phys_ghost=True, use_observer_ledger=True, strict_human_obs=False):
    """Filter only the Actor copy, before canonical orientation or any feature lookup.

    No ledger means no explicit opponent summaries, events or non-tower source
    IDs. Current entity grouping, order, own history and tower types are retained.
    """
    if strict_human_obs:
        # Only native selection can remove hidden entities before truncation.
        # Reject unmarked inputs, including raw privileged training packets.
        u = _public(packed.view(torch.int32))
        torch._assert_async(((u[:, 178] & (1 << 20)) != 0).all(), 'Expected native Strict Human-S0')
        u[:, 40:88] &= (1 << 19) - 1  # edge decodes to -1 for every _pair row
        return u.view(packed.dtype)
    if use_phys_ghost and use_observer_ledger:
        return packed
    u = _public(packed.view(torch.int32))
    dyn = u[:, 384:3200].view(torch.bfloat16).reshape(len(u), 88, 64)
    if not use_phys_ghost:
        u[:, 176] &= ~(1 << 18)
        u[:, 178] &= 0x33
        u[:, 240:288] = u[:, 192:240]
        u[:, 288:336] = u[:, 192:240]
        for start, end in ((28, 40), (43, 45), (46, 54)):
            dyn[:, 0, start:end] = 0
        dyn[:, 9:11, 12:19] = 0
        dyn[:, 23, 34:37] = 0
        dyn[:, 23, 38] = 0
        # pack_v4_entities.hpp::project without a rollout repeats the live state.
        f, h = dyn[:, 40:88], u[:, 40:88]
        valid = (h & 65536) != 0
        unit = (h & 65535) < 256 + 765
        xy = valid & (u[:, 192:240] != -1)
        f[:, :, 38:40] = torch.where(xy[..., None], f[:, :, 1:3], 0.)
        f[:, :, 40] = torch.where(xy, f[:, :, 5], 0.)
        f[:, :, 41] = xy
        f[:, :, 42] = torch.where(xy & unit, f[:, :, 24], 0.)
        f[:, :, 43:48] = f[:, :, 38:43]
        f[:, :, 48] = valid
        f[:, :, 49] = torch.where(valid, f[:, :, 5], 0.)
        f[:, :6, 50:56] = 0
        f[:, 2:6:3, 53:56] = torch.where(valid[:, 2:6:3, None], -1., 0.)
    if not use_observer_ledger:
        for start, end in ((15, 23), (24, 40)):
            u[:, start:end] = 0
            dyn[:, start:end] = 0
        u[:, 342:366] = -1
        dyn[:, 0, 7:12] = 0
        dyn[:, 0, 57] = 0
        dyn[:, 23, 19:24:2] = 0
        dyn[:, 46:88, 57] = 0
    return u.view(packed.dtype)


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
    mirrored = mirror_tiles(o, even) if o.numel() else o
    return v.view(packed.dtype), mirrored.view(oracle.dtype)


def canonical(u, o):
    """Select one representative per orbit before any floating-point reduction."""
    a = _public(u)
    b, other = mirror_public(a, o)
    left = torch.cat((a, o.flatten(1)), 1)
    right = torch.cat((b, other.flatten(1)), 1)
    first = (left != right).int().argmax(1, keepdim=True)
    x, y = left.gather(1, first), right.gather(1, first)
    flip = x > y
    oriented = torch.where(flip[..., None, None], other, o) if o.numel() else o
    return torch.where(flip, b, a), oriented, flip, x == y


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
