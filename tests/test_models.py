"""Phase 2 release, numerical and information-boundary checks on real CUDA observations."""
import json

import numpy as np
import pytest
import torch

from crrlv2.env.schema import ACTOR, PINS
from crrlv2.models.apex import ApexActor, ApexConfig, AUX_KEYS
from crrlv2.models.apex_deploy import Apex18MActor, extract_legal_masks
from crrlv2.models.critic import DualLaneCritic
from crrlv2.models.distribution import (cross_entropy, expectation, hl_gauss, hl_targets,
                                       probabilities, reverse)
from crrlv2.models.export import export_actor
from crrlv2.models.primitives import (BF16, COMPENSATED, FP32, centered_soft_cap, precision,
                                     conv, project, z2_weight_conv3x3, z2_weight_linear)
from crrlv2.models.symmetry import even_hands, mirror_public, mirror_tiles
from crrlv2.training.collector import Collector, RolloutConfig


@pytest.fixture(scope='module')
def observations():
    torch.set_num_threads(1)
    a, c = ApexActor.from_npz().cuda(), DualLaneCritic().cuda()
    with Collector(a, c, RolloutConfig(4, 128)) as collector:
        batch = collector.collect()
    pairs = batch.packed[:, 50::8].reshape(4, -1, 2, 4, 3712).transpose(2, 3).reshape(-1, 2, 3712)
    u = batch.packed[:, 50::8, :6].reshape(-1, 3712)
    o = batch.oracle[:, 50::8].reshape(-1, 4, 576, 4)
    assert len(u) == 240 and (u[:, 24:40] & 65536).any() and o.any()
    return a, c, u.clone(), o.clone(), pairs.clone()


def test_archive(observations, tmp_path):
    actor, critic, u, o, _ = observations
    assert actor.deploy_count == 19590225
    assert sum(x.numel() for x in actor.parameters()) == 19766353
    assert sum(x.numel() for x in critic.parameters()) == 6956800
    path = tmp_path/'actor.npz'
    doc = export_actor(path, actor)
    assert doc['npz_sha256'] == PINS[ACTOR]
    with np.load(path) as dst, np.load(ACTOR) as src:
        assert set(dst.files) == set(src.files) and not AUX_KEYS.intersection(dst.files)
        for k in src.files:
            x, y = src[k], dst[k]
            assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
        print('archive', len(src.files), doc['npz_sha256'])
    model = Apex18MActor(path, device='cuda')
    model.forward_batch(u[:2].cpu().numpy(), o[:2].cpu().numpy())


def masks(u):
    opt, tiles = zip(*(extract_legal_masks(w) for w in u.cpu().numpy().view(np.uint32)))
    valid = torch.from_numpy(np.stack(opt)).cuda()
    tile = torch.from_numpy(np.stack(tiles)).cuda()
    return torch.cat((torch.ones_like(valid[:, :1]), valid), -1), tile


def errors(a, b):
    def ordered(t):
        bits = t.contiguous().view(torch.int32).long()
        return torch.where(bits < 0, -2147483648-bits, bits)
    return [(a-b).abs().max().item(), (ordered(a)-ordered(b)).abs().max().item()]


def stats(x):
    return [float(x.mean()), float(x.flatten().quantile(.95)), float(x.max())]


@torch.no_grad()
def test_numerics(observations):
    a, _, u, o, _ = observations
    act, tile = masks(u)
    assert act.shape == (len(u), 7) and tile.shape == (len(u), 4, 576)
    w, h = u.cpu().numpy(), o.cpu().numpy()
    for mode in (COMPENSATED, FP32):
        ref = Apex18MActor(device='cuda', compensated_bf16=mode == COMPENSATED)
        with precision(mode):
            z, q = ref.forward_batch(w, h)
        out = a(u, o, mode=mode, return_features=True)
        for name, x, y, mask in [('act', out.act, z, act), ('tile', out.tile, q, tile)]:
            expected = torch.from_numpy(y).cuda()
            err = errors(x[mask], expected[mask])
            print(mode, name, int(mask.sum()), err)
            if mode == COMPENSATED:
                assert torch.equal(x.view(torch.int32), expected.view(torch.int32))
            else:
                assert err[0] <= 1.e-4
    train = a(u, o, mode=BF16, return_features=True)
    diff = {k: stats((train.features[k]-v).abs()) for k, v in out.features.items()}
    diff.update(act=stats((out.act-train.act).abs()[act]), tile=stats((out.tile-train.tile).abs()[tile]))
    print('BF16 mean p95 max', json.dumps(diff))
    assert np.isfinite(list(diff.values())).all()


def check_grads(model):
    grads = {k: p.grad for k, p in model.named_parameters()}
    assert all(g is not None and g.dtype == torch.float32 for g in grads.values())
    ok = torch.stack([g.isfinite().all() & (g != 0).any() for g in grads.values()]).tolist()
    print('gradients', sum(ok), '/', len(ok))
    assert all(ok), [k for k, good in zip(grads, ok) if not good]
    model.zero_grad(set_to_none=True)


@pytest.mark.parametrize('profile', ['apex_6m', 'apex_10m', 'apex_18m'])
@pytest.mark.parametrize("mode", [FP32, BF16])
def test_actor_gradients(observations, profile, mode):
    a, _, u, o, _ = observations
    if profile != 'apex_18m':
        a = ApexActor(ApexConfig(profile)).cuda()
        assert a.p['4_heads/wait_bias'].item() == 2.75
    print(profile, a.deploy_count, sum(p.numel() for p in a.parameters()))
    z = a(u[:96], o[:96], mode=mode)
    assert z.features is None
    loss = sum(x.masked_fill(x < -1.e8, 0).square().mean()
               for x in (z.act, z.tile, z.aux_val, z.aux_belief, z.aux_spatial))
    (loss+z.zloss_act.mean()+z.zloss_tile.mean()).backward()
    check_grads(a)


@pytest.mark.parametrize("mode", [FP32, BF16])
def test_critic(observations, mode):
    _, c, _, _, x = observations
    z = torch.linspace(-1, 1, len(x), device='cuda')
    b = .3*z
    y = c(x, z, b, mode=mode)
    with torch.no_grad():
        other = c(x.flip(1), -z, -b, mode=mode)
        for key in ('long_51', 'short_51', 'wdl'):
            lhs, rhs = getattr(y, key), reverse(getattr(other, key))
            print('swap', key, errors(lhs, rhs))
            assert torch.equal(lhs, rhs) and torch.equal(probabilities(lhs), reverse(probabilities(rhs.flip(-1))))
        for key in ('value', 'short_value'):
            v, w = getattr(y, key), getattr(other, key)
            print('swap', key, float((v+w).abs().max()))
            assert torch.equal(v, -w)
        perturbed = x.clone()
        perturbed[..., 384+100*32+15] ^= 65535
        assert torch.equal(c(perturbed, z, b, mode=mode).long_51, y.long_51)
    loss = cross_entropy(y.long_51, hl_targets(z))+cross_entropy(y.short_51, hl_targets(b))
    (loss+cross_entropy(y.wdl, (z > 0).long())).mean().backward()
    check_grads(c)


@torch.no_grad()
def test_privacy(observations):
    a, c, u, o, pairs = observations

    def perturb(x):
        v = x.clone()
        v[..., 88:104] = ((v[..., 88:104]+1) & 2047) | 65536
        v[..., 368:372] = (12000 << 16) | 11000
        v[..., 3200:] = 0x3f803f80
        return v

    for exact in (False, True):
        outputs = [a(words, o, exact_z2=exact) for words in (u, perturb(u))]
        for name in ('act', 'tile', 'aux_val', 'aux_belief', 'aux_spatial', 'zloss_act', 'zloss_tile'):
            left, right = (getattr(x, name).view(torch.int32) for x in outputs)
            assert torch.equal(left, right), name
    delta = (c(pairs).long_51-c(perturb(pairs)).long_51).abs()
    print('privacy actor 0 bits, critic max', float(delta.max()))
    assert delta.max() > 0


@torch.no_grad()
def test_reflection(observations):
    a, _, u, o, _ = observations
    v, h = mirror_public(u, o)
    back, old = mirror_public(v, h)
    for start, stop in ((0, 88), (104, 187), (192, 366), (384, 3200)):
        assert torch.equal(u[:, start:stop], back[:, start:stop])
    assert torch.equal(o, old)
    act, tile = masks(u)
    even = even_hands(u)
    assert (tile & even[..., None]).any() and (tile & ~even[..., None]).any()
    assert torch.equal(tile, mirror_tiles(masks(v)[1], even))
    for mode in (FP32, COMPENSATED, BF16):
        for exact in (False, True):
            x = a(u, o, mode=mode, exact_z2=exact)
            y = a(v, h, mode=mode, exact_z2=exact)
            reflected = mirror_tiles(y.tile, even)
            da, dt = errors(x.act[act], y.act[act]), errors(x.tile[tile], reflected[tile])
            print('mirror', mode, exact, da, dt)
            assert max(da[0], dt[0]) < .1
            if exact:
                assert da == dt == [0, 0]
                assert torch.equal(x.aux_spatial.view(-1, 16, 9, 8), y.aux_spatial.view(-1, 16, 9, 8).flip(2))
    # Isolate the first spatial reduction and its rounding sensitivity on actual points.
    (xy, ok) = a._decode_public(u, o)[3]
    l, r = a._splat(xy, ok)
    ml, mr = a._splat(torch.stack((-xy[..., 0], xy[..., 1]), -1), ok)
    print('splat normalization', errors(l, mr.view(len(u), 16, 9, -1).flip(2).flatten(1, 2)))


def test_primitives():
    torch.manual_seed(8100)

    def gradcheck(fn, *shape):
        x = torch.randn(*shape, device='cuda', dtype=torch.double, requires_grad=True)
        assert torch.autograd.gradcheck(fn, (x,), eps=1.e-6, atol=2.e-6, rtol=1.e-4)

    gradcheck(z2_weight_linear, 4, 3)
    gradcheck(z2_weight_conv3x3, 3, 3, 2, 1)
    gradcheck(hl_gauss, 4)
    mask = torch.arange(7, device='cuda') < 5
    gradcheck(lambda x: centered_soft_cap(x, mask, 8.), 2, 7)
    z = torch.randn(9, 51, device='cuda')
    assert torch.equal(expectation(z), -expectation(reverse(z)))
    with precision(BF16):
        x = torch.randn(7, 32, device='cuda', requires_grad=True)
        w = torch.randn(32, 8, device='cuda', requires_grad=True)
        r = lambda t: t.bfloat16().float()
        out = project(x, w, BF16)
        g = torch.randn_like(out)
        out.backward(g)
        torch.testing.assert_close(out, r(x)@r(w))
        torch.testing.assert_close(x.grad, r(g)@r(w.T))
        torch.testing.assert_close(w.grad, r(x.T)@r(g))


@torch.no_grad()
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype feature:UserWarning")
def test_actor_no_sync(observations):
    a, _, u, o, _ = observations
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode('error')
        for mode in (FP32, COMPENSATED, BF16):
            a(u, o.flatten(1), mode=mode)
            a(u, o, mode=mode, exact_z2=True)
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@torch.no_grad()
def test_grid_reduction(observations):
    a, _, u, o, _ = observations
    y = a(u, o, mode=FP32, return_features=True)
    x = y.features['send0'].view(len(u), 16, 9, 256).permute(0, 3, 1, 2)
    weight = z2_weight_conv3x3(a.p['2_grid/ex0_b0/conv_half']).permute(3, 2, 0, 1)

    def reflect(t):
        return t.flip(-1).roll(128, 1)

    for mode in (FP32, COMPENSATED, BF16):
        with precision(mode):
            lhs = conv(x, weight, mode)
            rhs = reflect(conv(reflect(x), weight, mode))
            print('isolated grid convolution', mode, errors(lhs, rhs))
            assert torch.isfinite(lhs).all() and torch.isfinite(rhs).all()
