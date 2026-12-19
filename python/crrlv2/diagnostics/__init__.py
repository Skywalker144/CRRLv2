"""Track 3A. Only the observer's pre-action Schema 4.2 row enters public()."""
from functools import lru_cache
from math import prod

import numpy as np

from ..env.decks import CLASSIC6, fixed
from ..training.returns import _occupied_cells

TIMES = (10, 30, 60, 120, 180)
HORIZONS = (4, 8)
N_CARD, N_REGION = 38, 12


@lru_cache
def vocabulary():
    ids = sorted({i for name in CLASSIC6 for i in fixed(name).card_ids})
    if len(ids) != N_CARD:
        raise ValueError('Classic6 drift')
    lut = np.zeros(256, np.uint8)
    lut[ids] = np.arange(1, N_CARD+1)
    return lut


def region(x, y):
    return np.minimum(x//6000, 2) + 3*np.minimum(y//8000, 3)


def targets(w, slots, tiles, opponent=True):
    """Card zero = WAIT. Rotate the submitted centre/boundary into the viewer's frame."""
    if (slots > 4).any():
        raise ValueError('Unexpected Classic6 ability')
    card = vocabulary()[w[np.arange(len(w)), slots] & 255]
    if ((slots > 0) != (card > 0)).any():
        raise ValueError('Invalid hand slot')
    shift = 500*(1-((w[:, 176].astype(int) >> (slots+7)) & 1))
    x, y = tiles%18*1000+shift, tiles//18*1000+shift
    if opponent:
        x, y = 18000-x, 32000-y
    return np.column_stack((card, np.where(card, region(x, y), 0))).astype(np.uint8)


def stack(*blocks):
    return np.concatenate([x.reshape(len(x), prod(x.shape[1:])) for x in blocks], axis=1).astype(np.float16)


def public(w):
    """Batch of independent seats. Separate explicit ledger from the S0 board.

    Sparse non-tower tokens, full legal masks, both Ghost horizons and the PPG grid.
    No other seat, actions or future rows here.
    """
    if (w[:, 88:104].any() or w[:, 3200:].any() or (w[:, 368:384] != 0xffffffff).any()
            or (w[:, 176] & 0x30).any()):
        raise ValueError('Expected public Classic6 rows')
    n = len(w)
    d = (w[:, 384:3200].copy().view(np.uint16).astype(np.uint32) << 16).view('f4').reshape(n, 88, 64)
    g, m = d[:, 0], d[:, 23]
    ids = vocabulary()[w[:, :40] & 255]
    # Signed x is missing in the normalized dynamic columns.
    xy = w[:, 338:366]
    pos = np.where(xy == 0xffffffff, 0., ((xy & 65535).astype(float)-9000)/9000)
    ent = d[:, 46:]
    live = (w[:, 46:88] & 65536) != 0
    enemy = ent[:, :, 0] == 0
    buildings = (live & enemy & (ent[:, :, 9] == 1) & (ent[:, :, 13] == 1)).sum(1)
    state = np.column_stack((np.rint(g[:, 61]*20), buildings, np.rint(g[:, 62:64]*10000), w[:, 179:185]))
    grid = np.zeros((n, 144, 4), np.uint8)
    (rows,), cell, channel = _occupied_cells(w)
    grid[rows, cell, channel] = 1
    # Deck counters are exact for Classic6 (no skills). Increment = new public event.
    count = np.rint(m[:, 20:22]*128).astype(np.int16)
    ledger = stack(g[:, 7:12], g[:, 57], m[:, [19,21,23]], pos[:, 4:],
                   d[:, 15:23, :22], d[:, 24:40, :12])
    g[:, 7:12] = 0
    g[:, 57] = 0
    m[:, [19,21,23]] = 0
    loc = w[:, 192:336].reshape(n, 3, 48)[:, :, 6:].transpose(0, 2, 1)
    ex = np.where(loc == 0xffffffff, 0., ((loc & 65535).astype(float)-9000)/9000)
    # Preserve target references and orientation bits. Only active entities use space.
    header = w[:, 46:88][live]
    units = stack(header & 65535, ent[live], ex[live],
                  ((header[:,None] >> np.arange(17,24)) & 1), (header >> 24)/48)
    flags = ((w[:, 40:46, None] >> np.arange(17,24)) & 1)
    base = stack(g, m[:, :39], d[:, 1:5, :26], d[:, 5:9, :14], d[:, 11:15, :15],
                 pos[:, :4], d[:, 40:46], flags, (w[:, 40:46] >> 24)/48,
                 (w[:, 176, None] >> np.arange(20)) & 1, (w[:, 178, None] >> np.arange(17)) & 1,
                 state[:, :2]/10, state[:, 4:]/5000, w[:, 177]/6000, w[:, 186]/100000)
    cards = np.concatenate((ids[:, 1:9], ids[:, 11:23], ids[:, 24:40]), 1)
    return dict(base=base, ledger=ledger, cards=cards, count=count, state=state.astype(np.int32),
                masks=w[:, 104:176].copy().view(np.uint8), units=units, nunit=live.sum(1).astype(np.uint8),
                grid=np.packbits(grid.reshape(n, -1), axis=1), pending=w[:, 185].astype(np.uint8))


def events(x):
    """One chronological observer trajectory. Each event enters at first visibility."""
    own = x['count'][:, 0]
    diff = np.diff(x['count'], axis=0, prepend=[[0, 0]])
    if not np.isin(diff, [0, 1]).all():
        raise ValueError('Public event discontinuity')
    i = np.flatnonzero(diff[:, 1])
    # Own deployments are observed via own play count and the preceding own queue.
    last = np.maximum.accumulate(np.where(diff[:, 0], np.arange(len(own)), 0))[i]
    own_id = np.where(last > 0, x['cards'][np.maximum(last-1,0), 8], 0)
    eye = np.eye(39, dtype=np.float32)[:, 1:]
    card = x['cards'][i, 20]
    if not card.all():
        raise ValueError('Missing recent card')
    # Ledger starts with nine scalars, eight cycle x, sixteen recent x,
    # eight cycle tokens and sixteen 12-column recent tokens (column 2 = y).
    event = stack(eye[card], i/1200, np.diff(i, prepend=0)/120,
                  x['ledger'][i, 9+8], x['ledger'][i, -16*12+2])
    context = stack(eye[own_id], (i-last)/120, own[i]/64, x['state'][i]/[10,10,5000,5000,*([5000]*6)],
                    x['base'][i, 4:7], x['ledger'][i, :5])
    return stack(event, context)


EVENT_WIDTH = N_CARD+4


def trajectory(x):
    """Label side only. Rows are chronological and stop at the last pre-step packet."""
    n = len(x['action'])
    past = np.arange(n)[:, None] - np.arange(4, 0, -1)
    queue = x['action'][past.clip(min=0)] * (past >= 0)[..., None]
    if not np.array_equal((queue[:, :, 0] > 0).sum(1), x['opponent_pending']):
        raise ValueError('Command history disagrees with sender pending count')
    t = np.arange(n)
    play = x['action'][:, 0] > 0
    nxt = np.minimum.accumulate(np.where(play, t, n)[::-1])[::-1]
    # Risk starts at the current decision. Right-censor at trajectory end.
    risk = np.minimum(32, np.minimum(n-t, nxt-t+1))
    return dict(queue=queue, risk=risk.astype(np.uint8), hit=(nxt < n) & (nxt-t < 32),
                valid=t[:, None]+HORIZONS < n)
