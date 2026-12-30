"""Bind public base identities to the four *display* slots and to the previous click."""
import torch
from torch.nn import functional as F

from ..apex_deploy import _xy
from ..spatial import echo_location


def pack_hand(u, f):
    displayed = u[:, 1:5] & 65535
    base = (256 * f[:, 1:5, 22]).round().int()
    high = (f[:, 1:5, 16] > 0).int()
    valid = ((u[:, 1:5] & 65536) != 0) & ((u[:, :1] & 65536) != 0)
    return (base | (displayed << 8) | (high << 16)).masked_fill(~valid, 0)


def clicked_base(echo, previous):
    """Resolve the click against its consumed screen, even if the slot has changed."""
    slot, _, identity, _, _, _, submitted = echo.unbind(1)
    old = previous.gather(1, (slot - 1).clamp(0, 3).long()[:, None]).squeeze(1)
    known = ((slot >= 1) & (slot <= 4) & submitted.bool()
             & (identity != 0) & (((old >> 8) & 255) == identity))
    return (old & 255).masked_fill(~known, 0), old >> 16, known


def semantic(u, f, cards, previous, echo, even, spell, buffers, lin, embedding):
    # Decision rows: global, 8 base cards, 4 hands, preview, 2 skills, 4 orders, intent.
    roles, slots, static = buffers
    ids, live = u[:, :24] & 65535, (u[:, :24] & 65536) != 0
    deck = (f[:, 23, 2:10] * 256).round().int()
    deck_ok = live[:, 23:24] & (deck > 0) & (deck < 256)
    deck = deck.masked_fill(~deck_ok, 0)
    qualification = (f[:, 23, 10:18] * 2).round().int()
    # A memory-only actor never constructs an intent token or compares the
    # current hand against the click. Preserve the shared 21-row tensor layout.
    if echo is None:
        identity = clicked = click_even = submitted = u.new_zeros(len(u))
        hand_click = clicked_skill = submitted.bool()
        same_slot = same_id = live.new_zeros(len(u), 4)
    else:
        slot, _, identity, cost, form, click_even, submitted = echo.unbind(1)
        clicked, high, known = clicked_base(echo, previous)
        hand_click = (slot >= 1) & (slot <= 4) & submitted.bool()
        clicked_skill = (slot >= 5) & submitted.bool()
        same_slot = (slot[:, None] == torch.arange(1, 5, device=u.device)) & hand_click[:, None]
        same_id = same_slot & (ids[:, 1:5] == identity[:, None]) & (identity[:, None] > 0)
    disp = torch.cat((ids[:, :1], deck, ids[:, 1:6], ids[:, 9:15], identity[:, None]), 1)
    valid = torch.cat((live[:, :1], deck_ok, live[:, 1:6], live[:, 9:15], submitted[:, None].bool()), 1)
    valid = valid & live[:, :1]
    disp = disp.masked_fill(~valid, 0).long()

    # The strict preview does not identify the base of a copied card.
    held = cards & 255
    match = (deck[:, :, None] == held[:, None]) & (held[:, None] != 0)
    base = torch.cat((F.pad(deck, (1, 0)), F.pad(held, (0, 7)), clicked[:, None]), 1)
    has_base = base > 0
    in_hand = F.pad(torch.cat((match.any(2), held > 0), 1), (1, 8))

    # MergeMaiden has two static rows only when its public hand form is known.
    stat_id = disp.clone()
    stat_id[:, 9:13] = torch.where(disp[:, 9:13] == 124, 229 + (cards >> 16), disp[:, 9:13])
    if echo is not None:
        stat_id[:, 20] = torch.where(identity == 124, torch.where(known, 229 + high, 0), disp[:, 20])
    static_known = stat_id > 0
    special = torch.cat((held, clicked[:, None]), 1).long()
    base_features = torch.cat((static[special], embedding(special)), -1)
    base_delta = lin(base_features, '0_input/base').masked_fill((special == 0)[..., None], 0)

    xy, loc = _xy(u[:, 336:342], valid[:, 14:20])
    if echo is None:
        click_xy = xy.new_zeros(len(u), 2)
        intent = f.new_zeros(len(u), 64)
    else:
        click_xy, _ = echo_location(echo)
        intent = torch.stack((cost * .1, form * .25, click_even, hand_click, clicked_skill,
                              click_xy[:, 0].abs()/9 * hand_click, click_xy[:, 1]/32 * hand_click,
                              submitted), 1)
        onehot = slot[:, None] == torch.arange(7, device=u.device)
        intent = F.pad(torch.cat((onehot, intent), 1), (0, 49))
    locations = torch.cat((xy, click_xy[:, None]), 1), torch.cat((loc, hand_click[:, None]), 1)
    global_row = f[:, :1].clone()
    global_row[:, :, 56:59] = torch.cat((f[:, 23:24, :2], f[:, 23:24, 18:19]), 2) * live[:, 23:, None]
    dyn = torch.cat((global_row, f.new_zeros(len(u), 8, 64), f[:, 1:6], f[:, 9:15], intent[:, None]), 1)
    dyn[:, :, 48:52] = slots
    fee_known = torch.cat((f[:, 1:5, 23] > 0, live[:, 5:6], live[:, 9:15],
                           (hand_click | clicked_skill)[:, None]), 1)
    even_known = torch.cat((even, f[:, 5:6, 4] > 0, even.new_zeros(len(u), 6),
                            click_even[:, None].bool()), 1)
    flags = torch.stack((
        has_base, disp > 0, static_known, F.pad(deck_ok, (1, 12)),
        F.pad(qualification == 1, (1, 12)), F.pad(qualification == 2, (1, 12)),
        in_hand, has_base & (base == clicked[:, None]), F.pad(same_slot, (9, 8)),
        F.pad(same_id, (9, 8)), has_base & (disp > 0) & (base != disp),
        F.pad(fee_known, (9, 0)), F.pad(even_known, (9, 0)), F.pad(spell, (9, 8)),
        F.pad(locations[1], (14, 0)), F.pad(submitted[:, None].bool(), (20, 0)),
    ), 2)
    raw = torch.cat((dyn, static[stat_id].masked_fill(~static_known[..., None], 0),
                     embedding(disp).masked_fill((disp == 0)[..., None], 0)), -1)
    x = lin(raw, '0_input/dec_in') + roles + lin(flags.float(), '0_input/flags')
    deltas = F.pad(base_delta[:, :4], (0, 0, 9, 7))
    x = x + torch.cat((deltas, base_delta[:, 4:]), 1)
    return x.masked_fill(~valid[..., None], 0), valid, locations
