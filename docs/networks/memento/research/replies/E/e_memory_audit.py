"""Frozen Actor audit. Python 3.9+, standard library, no simulator bindings.

One row = one recipient at one tick. Law(public_mask, joint_probabilities)
uses ('wait',), ('skill', id), ('play', slot, cell). Slot 0..3, cell 0..575.
Use recipient identities/orientation throughout. Include legal zero-probability
intents in public_mask. Include *all* positive mass in joint_probabilities.
Each play mass = P(play slot) * P(cell | slot), after deployed masking.
Call contrast(normal, different_order, same_order). Never compare a donor's
own mask against a recipient's mask. Run the file for synthetic checks.
"""
from math import fsum, isclose, isfinite, log
from random import Random
from types import MappingProxyType

WAIT = ('wait',)


class Law:
    def __init__(self, public_mask, joint_probabilities):
        keys = frozenset(public_mask)
        for k in keys:
            if not isinstance(k, tuple) or not (
                k == WAIT or (len(k) == 2 and k[0] == 'skill')
                or (len(k) == 3 and k[0] == 'play'
                    and k[1] in range(4) and k[2] in range(576))):
                raise ValueError('Invalid intent key: %r' % (k,))
        vals = {k: float(v) for k, v in joint_probabilities.items()}
        if any(not isfinite(v) or v < 0 for v in vals.values()):
            raise ValueError('Negative or nonfinite mass')
        if any(k not in keys and v != 0 for k, v in vals.items()):
            raise ValueError('Probability on an illegal intent')
        total = fsum(vals.values())
        if not isclose(total, 1., rel_tol=0., abs_tol=1.e-6):
            raise ValueError('Joint probabilities must sum to one')
        self.mask = keys
        self.prob = MappingProxyType({k: vals.get(k, 0.) / total for k in keys})


def _rows(p, q):
    if p.mask != q.mask:
        raise ValueError('Recipient public mask changed')
    # Use a deterministic order for reproducible sampling.
    return [(k, p.prob[k], q.prob[k]) for k in sorted(p.mask, key=repr)]


def _j(x, y):
    """One coordinate of equal-prior JS, in nats."""
    if not x or not y:
        return .5 * (x + y) * log(2)
    return .5 * (x * log(2*x/(x+y)) + y * log(2*y/(x+y)))


def _conditional_tv(rows):
    a = fsum(x for _, x, _ in rows)
    b = fsum(y for _, _, y in rows)
    if not a or not b:
        return None
    return .5 * fsum(abs(x/a - y/b) for _, x, y in rows)


def compare(p, q):
    """Differences are q minus p. JS terms include the relevant branch mass."""
    rows = _rows(p, q)
    def group(tag):
        return [(k, x, y) for k, x, y in rows if k[0] == tag]
    def mass(r):
        return fsum(x for _, x, _ in r), fsum(y for _, _, y in r)
    def js(r):
        return fsum(_j(x, y) for _, x, y in r)
    wait, skill, play = [group(s) for s in ('wait', 'skill', 'play')]
    cells = [[r for r in play if r[0][1] == i] for i in range(4)]
    slots = [(i, *mass(c)) for i, c in enumerate(cells)]
    kinds = [(i, *mass(r)) for i, r in enumerate((wait, skill, play))]
    parts = {
        'kind': js(kinds),
        'skill_given_skill': js(skill) - _j(*mass(skill)),
        'slot_given_play': js(slots) - _j(*mass(play)),
        'cell_given_slot': js(play) - js(slots),
    }
    return {
        'tv': .5 * fsum(abs(x-y) for _, x, y in rows),
        'js_nats': js(rows), 'js_parts': parts,
        'delta_wait': kinds[0][2] - kinds[0][1],
        'delta_skill': kinds[1][2] - kinds[1][1],
        'play_mass_pq': mass(play),
        'slot_tv_given_play': _conditional_tv(slots),
        'slot_mass_pq': [mass(c) for c in cells],
        'cell_tv_given_slot': [_conditional_tv(c) for c in cells],
    }


def contrast(normal, different_order, same_order):
    different = compare(normal, different_order)
    same = compare(normal, same_order)
    return {'excess_tv': different['tv'] - same['tv'],
            'different': different, 'same': same}


def residual_pair(p, q, rng):
    """Return d, a_plus, a_minus. Score d*(G_plus-G_minus) from SAME root.
    d=0 needs no rollout. Only the current intent may differ by intervention.
    Restore true recurrent memory; feed each sampled click to its own branch.
    """
    rows = _rows(p, q)
    pos = [(k, x-y) for k, x, y in rows if x > y]
    neg = [(k, y-x) for k, x, y in rows if y > x]
    dp, dn = (fsum(w for _, w in r) for r in (pos, neg))
    if max(dp, dn) <= 1.e-15:
        return 0., None, None
    if not pos or not neg or abs(dp-dn) > 1.e-12:
        raise ArithmeticError('Unbalanced probability difference')
    def draw(r):
        keys, weights = zip(*r)
        return rng.choices(keys, weights=weights, k=1)[0]
    return .5*(dp+dn), draw(pos), draw(neg)


def cluster_ci(groups, draws=3000, seed=0):
    """Percentile 95% CI for the mean of equally weighted independent groups.
    Input one scalar per independent group, after averaging both directions,
    continuation seeds and within-game duplicates. Not a training-seed CI.
    """
    a = list(map(float, groups))
    n = len(a)
    if n < 2 or not all(map(isfinite, a)) or draws < 100:
        raise ValueError('Need independent finite group means and >=100 draws')
    rng = Random(seed)
    reps = sorted(fsum(rng.choices(a, k=n))/n for _ in range(draws))
    return fsum(a)/n, reps[int(.025*draws)], reps[int(.975*draws)]


def _test():
    s, u = ('skill', 0), ('skill', 1)
    a, b, c = ('play', 0, 3), ('play', 0, 4), ('play', 1, 500)
    mask = [WAIT, s, u, a, b, c]
    p = Law(mask, {WAIT:.5, s:.1, a:.3, b:.1})
    q = Law(mask, {WAIT:.5, s:.1, a:.1, b:.3})
    r = Law(mask, {WAIT:.5, u:.1, c:.4})
    z = Law(mask, {WAIT:1.})
    assert isclose(contrast(p, q, p)['excess_tv'], .2)
    assert isclose(compare(p, q)['cell_tv_given_slot'][0], .5)
    assert compare(p, q)['slot_tv_given_play'] == 0
    assert compare(p, r)['slot_tv_given_play'] == 1
    assert compare(p, z)['slot_tv_given_play'] is None
    rng = Random(7)
    assert residual_pair(z, z, rng) == (0., None, None)
    d, plus, minus = residual_pair(p, q, rng)
    assert isclose(d, .2) and (plus, minus) == (a, b)
    for left in [p, q, r, z]:
        for right in [p, q, r, z]:
            x = compare(left, right)
            assert isclose(fsum(x['js_parts'].values()), x['js_nats'], abs_tol=1e-12)
            assert min(x['js_parts'].values()) > -1.e-12
            assert isclose(x['tv'], residual_pair(left, right, rng)[0])
    for bad in (lambda: Law([WAIT], {s:1.}),
                lambda: compare(z, Law([WAIT], {WAIT:1.})),
                lambda: Law(mask, {WAIT:.8})):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError('Should have rejected invalid probabilities or mask')
    assert cluster_ci([.5]*5) == (.5, .5, .5)
    print('Synthetic checks passed.')


if __name__ == '__main__':
    _test()
