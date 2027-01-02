"""Associate the submitting player's clicks with delayed public orders."""
from dataclasses import dataclass

import torch

from ..board_actor import _gather

TICK_SECONDS = .05
OBSERVATION_TICKS = 5
COMMAND_TICKS = 20
MIRROR = 123


@dataclass
class Orders:
    identity: torch.Tensor
    site: torch.Tensor
    features: torch.Tensor
    token_features: torch.Tensor
    played_id: torch.Tensor
    shown: torch.Tensor
    held: torch.Tensor
    state: dict


def _latest(initial, values, change, reset):
    batch, steps = reset.shape
    rows = values.unflatten(0, (batch, steps))
    change = change.unflatten(0, (batch, steps))
    rows = rows.masked_fill(reset[:, :, None, None], 0)
    if steps == 1:
        return torch.where((change[:, 0] | reset[:, :1])[..., None], rows[:, 0], initial)
    time = torch.arange(1, steps + 1, device=reset.device)[None, :, None]
    indices = ((change | reset[..., None]) * time).cummax(1).values
    history = torch.cat((initial[:, None], rows), 1)
    return history.gather(1, indices[..., None].expand_as(rows)).flatten(0, 1)


def _previous(initial, x, reset):
    seq = x.unflatten(0, reset.shape)
    return torch.cat((initial[:, None], seq[:, :-1]), 1).masked_fill(reset[..., None], 0).flatten(0, 1)


def _timer(age, valid):
    return age.clamp_min(0).float() * TICK_SECONDS * valid


def track(obs, state, reset, order):
    b, steps = reset.shape
    ids = obs.card_id
    deck, skill = ids[:, :8], ids[:, 10:12]
    now = obs.screen_tick[:, None] + 1  # Zero is the missing timestamp.
    hand = deck.gather(1, obs.hand.clamp_min(0)).masked_fill(obs.hand < 0, 0).int()
    before = _previous(state['hand_ids'], hand, reset)
    slot = obs.last_slot.long()[:, None]
    base = before.gather(1, (slot - 1).clamp(0, 3))
    self_click = obs.valid[:, 9:10] & (slot > 0) & ~reset.reshape(-1, 1)
    played = self_click & (slot <= 4)
    same = obs.attributes[:, :8, 60].bool()
    card = played & torch.where(base != 0, deck == base, same)
    ability = self_click & (slot >= 5) & (skill == ids[:, 9:10])
    clicked = torch.cat((card.gather(1, order), ability), 1)
    xy = (obs.xy[:, 9] * 2).round().int()
    echo = torch.cat((now, ids[:, 9:10].int(), xy, (obs.attributes[:, 9, 3:4] * 10).round().int(),
                      (obs.attributes[:, 9, 4:5] * 4).round().int()), 1)
    record = _latest(state['orders'], echo[:, None].expand(-1, 10, -1), clicked, reset)
    start, displayed, x, y, cost, form = record.unbind(-1)
    known = (start > 0) & torch.cat((obs.valid[:, :8].gather(1, order), skill == displayed[:, 8:]), 1)
    age = now - start
    pending_id = ids[:, 12:16]
    pending = obs.valid[:, 12:16] & obs.located[:, 12:16]
    attrs = obs.attributes[:, 12:16]
    skill_order = attrs[..., 10].bool()
    is_copy = attrs[..., 8].bool()
    mirror = deck.gather(1, order) == MIRROR
    matches = (displayed[..., None] == pending_id[:, None]) & known[..., None] & pending[:, None]
    matches = matches & torch.cat(((mirror[..., None] == is_copy[:, None]) & ~skill_order[:, None],
                                   skill_order[:, None].expand(-1, 2, -1)), 1)
    queued = matches.any(-1)
    new = clicked & ~queued
    previous = _previous(state['queued'], queued, reset)
    first_seen = queued & (~previous | clicked)
    confirmation = _latest(state['confirmed'][..., None], (now * first_seen)[..., None],
                           first_seen | clicked, reset).squeeze(-1)
    confirmed = (confirmation > 0) & known
    xy_public = (obs.xy[:, 12:16] * 2).round().int()
    index = matches.int().argmax(-1)
    px, py = _gather(xy_public, index).unbind(-1)
    tx, ty = torch.where(queued, px, x), torch.where(queued, py, y)
    elapsed = age + OBSERVATION_TICKS
    submitted_age = _timer(elapsed, known)
    pending_age = _timer(elapsed, queued)
    observed_age = _timer(now + OBSERVATION_TICKS - confirmation, confirmed)
    remaining = (1 - elapsed.float() / COMMAND_TICKS).clamp_min(0) * queued
    recent = known & (new | confirmed)
    copied = displayed != torch.cat((deck.gather(1, order), skill), 1)
    facts = torch.stack((new, confirmed, queued, first_seen, submitted_age, observed_age,
                         pending_age, remaining, recent, tx / 18 - 1., ty / 32 - 1.,
                         cost * .1, form * .25, copied), -1).masked_fill(~recent[..., None], 0)
    # There can be four public commands at one point. Paint each once, including
    # a command first seen without a matching local click.
    at = matches.transpose(1, 2)
    linked = at.any(-1)
    owner = at.int().argmax(-1)
    times = _gather(facts, owner).masked_fill(~linked[..., None], 0)
    submit = played & ~((matches & clicked[..., None]).any((1, 2))[:, None])
    paint = torch.cat((submit, pending & ~skill_order), 1)
    mark_id = torch.cat((ids[:, 9:10], pending_id), 1).masked_fill(~paint, 0)
    mark_xy = torch.cat((xy[:, None], xy_public), 1)
    site = (mark_xy[..., 1] * 37 + mark_xy[..., 0]).long().clamp(0, 65*37-1)
    one = torch.ones_like(now)
    price = torch.cat((obs.attributes[:, 9:10, 3], attrs[..., 4]), 1)
    shape = torch.cat((obs.attributes[:, 9:10, 4], attrs[..., 12]), 1)
    status = torch.cat((one.bool(), torch.zeros_like(pending)), 1)
    age_s = torch.cat((one.float() * (TICK_SECONDS * OBSERVATION_TICKS), times[..., 4]), 1)
    current = torch.cat((one.float() * (TICK_SECONDS * OBSERVATION_TICKS), times[..., 6]), 1)
    left = torch.cat((one * 0., times[..., 7]), 1)
    marks = torch.stack((status, ~status, price, shape, age_s, current, left,
                         torch.cat((one.bool(), linked), 1),
                         mark_xy[..., 0] / 18 - 1., mark_xy[..., 1] / 32 - 1.), -1)
    shown, _ = obs.visible_cards()
    held = shown & ~same
    def last(v):
        return v.unflatten(0, (b, steps))[:, -1].contiguous()
    nxt = dict(hand_ids=last(hand), orders=last(record), confirmed=last(confirmation), queued=last(queued))
    return Orders(mark_id, site, marks, facts, displayed.long().masked_fill(~recent, 0), shown, held, nxt)
