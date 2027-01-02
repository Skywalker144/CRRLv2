import numpy as np
import pytest
import torch

from crrl.env.decks import fixed
from crrl.env.engine import vector
from crrl.models import registry
from crrl.models.board_player import _directions
from crrl.models.entity_memento.decoder import placement_weights
from crrl.models.entity_memento.encoder import _actions
from crrl.models.entity_memento.frames import PROJECTILE, Frames, capacity, graph_bucket, history
from crrl.models.recurrent_state import action_echo
from crrl.models.symmetry import even_hands, mirror_tiles
from crrl.policy import distribution
from crrl.publication import policy, publish
from test_board_memento import _game

NAME = 'entity_memento'
AUX = ('value', 'opp_deck', 'opp_cycle', 'opp_elixir')


@pytest.fixture(scope='module')
def actor():
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 2))
    yield registry.build(NAME, seed=642, enabled_aux=AUX).eval()
    torch.set_num_threads(threads)


def _read(actor, u, echo, reset):
    state = actor.initial_state(len(u), 'cpu')
    flat = u.flatten(0, 1)
    direction, aligned = _directions(flat, echo, reset, state['orientation'])
    obs = Frames.decode(flat, aligned.flatten(0, 1), direction.flatten())
    dyn = flat[:, 384:1152].contiguous().view(torch.bfloat16).reshape(-1, 24, 64).float()
    return obs, dyn, state


@pytest.mark.parametrize('seed,slot,tiles', [(1, 1, [165, 177]), (3, 3, [363, 374])])
@torch.no_grad()
def test_mirrored_bptt_publication_and_cuts(actor, tmp_path, seed, slot, tiles):
    u, echo, reset = _game(seed, slot, tiles)
    state = actor.initial_state(len(u), 'cpu')
    assert actor.deploy_count == 2995952
    assert sum(x.numel()*x.element_size() for x in state.values()) == len(u)*7764
    loaded = policy(publish(tmp_path / 'policies', actor, 1), 'cpu').model
    raw, nxt = loaded(u, state, echo, reset)
    out = distribution(raw.flatten_time(), u.flatten(0, 1))
    act, tile = out.act.unflatten(0, reset.shape), out.tile.unflatten(0, reset.shape)
    torch.testing.assert_close(act[0], act[1], atol=1e-5, rtol=0)
    torch.testing.assert_close(tile[0], mirror_tiles(tile[1], even_hands(u[1])), atol=1e-5, rtol=0)
    torch.testing.assert_close(nxt['h'][0], nxt['h'][1], atol=1e-5, rtol=0)
    for cuts in ([0, 1, 2, 5, u.size(1)], range(u.size(1)+1)):
        prev = state
        for start, end in zip(cuts, cuts[1:]):
            sl = slice(start, end)
            raw, prev = actor(u[:, sl], prev, echo[:, sl], reset[:, sl])
            p = distribution(raw.flatten_time(), u[:, sl].flatten(0, 1))
            for got, expected in ((p.act, act), (p.tile, tile)):
                target = expected[:, sl].flatten(0, 1)
                assert torch.equal(got > -1e8, target > -1e8)
                torch.testing.assert_close(got.log_softmax(-1), target.log_softmax(-1), rtol=0, atol=1e-5)
        for key in prev:
            torch.testing.assert_close(nxt[key], prev[key], atol=1e-5, rtol=0)


@pytest.mark.parametrize('accepted', [False, True])
@torch.no_grad()
def test_intention_and_delayed_command(actor, accepted):
    u, echo, reset = _game(3, 3, [363, 374], submit=accepted)
    obs, dyn, state = _read(actor, u, echo, reset)
    objects, tape, _ = history(obs, dyn, state, reset)
    features, _, base, _, _, _, active = _actions(tape, actor.core.encoder.lags)
    assert active[:7].sum(1).tolist() == [0, 1, 1, 1, 1, 1, 0]
    assert features[active][:5, 14].tolist() == [0, .75, .5, .25, 0]
    assert not base.any()
    assert (tape[active][:, 7] == echo[0, 1, 2]).all()
    assert not obs.legal[1, 2].any()
    _, keys, scene, _ = actor.core.encoder(obs, state, reset)
    assert not scene.located[0, 11] and scene.located[1, 11] and not scene.located[2, 11]
    assert not scene.valid[:2, 12:16].any()
    assert scene.valid[2:6, 12:16].sum().item() == 4*accepted
    assert not scene.valid[6, 12:16].any()
    assert not objects.history[:5][objects.valid[:5]].any()
    assert keys[2:6, -4:].sum() == 4
    if accepted:
        assert (scene.role[6, scene.valid[6]] == PROJECTILE).any()
    else:
        assert obs.legal[2, 2].any()


@torch.no_grad()
def test_history_discontinuity_and_reset(actor):
    u, echo, reset = _game(1, 1, [165, 177])
    echo[:, 2] = action_echo(u[:, 1], u.new_tensor([[2, 90], [2, 107]]))
    obs, dyn, state = _read(actor, u, echo, reset)
    _, tape, _ = history(obs, dyn, state, reset)
    assert tape[2, :, 0].tolist() == [2, 0, 0, 0, 1]
    u[:, 3:, 177] += 5
    obs, dyn, state = _read(actor, u, echo, reset)
    _, tape, _ = history(obs, dyn, state, reset)
    assert not tape[3:6, :, :2].any()
    reset[:, 3] = True
    echo[:, 3:] = 0
    _, a = actor(u[:, :4], state, echo[:, :4], reset[:, :4])
    _, b = actor(u[:, 3:4], state, echo[:, 3:4], reset[:, 3:4])
    for k in b:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=1e-5)
    blank = torch.zeros_like(u[:, :1])
    blank[:, :, 178] = 1 << 20
    raw, nxt = actor(blank, a, echo[:, :1], reset[:, :1])
    assert not any(x.any() for x in nxt.values())
    p = distribution(raw.flatten_time(), blank[:, 0])
    assert (p.act.argmax(-1) == 0).all() and (p.act[:, 1:] < -1e8).all()


def test_compaction_permutation_history_and_overflow(actor):
    u, echo, reset = _game(1, 1, [165, 177])
    u, echo, reset = u[:1, :2].clone(), echo[:1, :2], reset[:1, :2]
    state = actor.initial_state(1, 'cpu')
    units = u[:, :, 1216:2368].view(1, 2, 96, 12)
    with torch.no_grad():
        with capacity((23, 43)):
            small, _ = actor(u, state, echo, reset)
        units[:, :, :6] = units[:, :, :6].flip(2)
        full, _ = actor(u, state, echo, reset)
        torch.testing.assert_close(small.tile_logits, full.tile_logits, rtol=0, atol=1e-5)
    for count, bucket in ((24, (31, 59)), (35, (47, 75)), (96, None)):
        units[:, :, 6:count] = units[:, :, :1].clone()
        units[:, :, 6:count, 3] &= ~0xff00
        u[:, :, 189] = count
        assert graph_bucket(u, state) == bucket
    obs, _, state = _read(actor, u, echo, reset)
    _, keys, scene, _ = actor.core.encoder(obs, state, reset)
    assert scene.valid[:, 16:].sum(1).tolist() == [96, 96]
    assert keys[1].sum() - scene.valid[1].sum() == 90
    raw, nxt = actor(u, state, echo, reset, AUX)
    loss = sum(y.square().mean() for y in vars(raw).values()
               if y is not None and y.is_floating_point())
    grad = torch.autograd.grad(loss, tuple(actor.parameters()))
    assert all(torch.isfinite(g).all() for g in grad)
    with torch.no_grad():
        units[:, 0, -1, 1] += 4000
        _, other = actor(u, state, echo, reset)
        assert not torch.equal(nxt['h'], other['h'])


def test_point_edge_and_area_weights(actor):
    head = actor.core.decision
    xy = torch.tensor([[[0, 0], [18000, 32000], [1000, 1000], [500, 500]]], dtype=torch.int32)
    area = torch.tensor([[False, False, False, True]])
    w = placement_weights(xy, area, area.int()*1000, head.cells, head.offsets)[0]
    assert w[0, 0] == w[1, -1] == 1
    assert w[2, [0, 1, 18, 19]].tolist() == [.25]*4
    assert w[3].nonzero().flatten().tolist() == [0, 1, 18]
    assert w.sum(1).tolist() == [1, 1, 1, 3]


@torch.no_grad()
def test_skill_position_and_mask(actor):
    deck = fixed('ArcherQueen Fireball Tesla Poison Ghost Knight Archer Skeletons'.split())
    frames = []
    with vector(2, workers=1) as env:
        for i in range(2):
            env.set_env_decks(i, deck, deck)
            env.set_env_next_seed(i, 2)
        env.reset()
        z = np.zeros(2, np.int32)
        for tick in range(80, 140, 5):
            frames.append(env.pack_v4(board=True).packed[2].copy())
            cmd = (z+4, z+6) if tick == 100 else (z, z)
            b = env.step_v4(z, z, *cmd, board=True)
            assert b.accepted.all() and not b.fault.any()
    u = torch.from_numpy(np.stack(frames).view(np.int32))[None]
    echo = u.new_zeros((1, len(frames), 7))
    reset = torch.zeros(u.shape[:2], dtype=torch.bool)
    obs, _, state = _read(actor, u, echo, reset)
    _, _, scene, _ = actor.core.encoder(obs, state, reset)
    assert scene.valid[:, 9].all() and not scene.valid[:, 10].any()
    assert not scene.located[0, 9] and scene.located[-1, 9]
    raw, _ = actor(u, state, echo, reset)
    p = distribution(raw.flatten_time(), u[0])
    assert p.act[0, 5] < -1e8 and p.act[-1, 5] > -1e8 and (p.act[:, 6] < -1e8).all()


@torch.no_grad()
def test_hand_reordering_and_hidden_columns(actor):
    u, echo, reset = _game(3, 3, [363, 374])
    u, echo, reset = u[:1, :2].clone(), echo[:1, :2].clone(), reset[:1, :2]
    state = actor.initial_state(1, 'cpu')
    expected, before = actor(u, state, echo, reset)
    order = [3, 2, 0, 1]
    for start, width in ((1, 1), (104, 18), (416, 32)):
        slots = u[..., start:start+4*width].unflatten(-1, (4, width))
        slots.copy_(slots[:, :, order])
    flags = u[..., 176].clone()
    for shift in (0, 8, 12):
        u[..., 176] &= ~(15 << shift)
        for i, k in enumerate(order):
            u[..., 176] |= ((flags >> (shift+k)) & 1) << (shift+i)
    echo[:, 1, 0] = 1 + order.index(2)
    dyn = u[..., 384:1152].view(torch.bfloat16).unflatten(-1, (24, 64))
    dyn[:, :, 1:5, [3, 4, 17, 25]] = .875
    dyn[:, :, 6:9] = .75
    dyn[:, :, 11:15, [3, 13, 14]] = .5
    actual, after = actor(u, state, echo, reset)
    torch.testing.assert_close(actual.action_logits, expected.action_logits[..., [0, 4, 3, 1, 2, 5, 6]])
    torch.testing.assert_close(actual.tile_logits, expected.tile_logits[:, :, order])
    torch.testing.assert_close(before['h'], after['h'])


@pytest.mark.cuda
def test_capture_does_not_accumulate_warmup_gradients():
    from crrl.training.graphs import ActorGraphs
    model = registry.build(NAME, seed=642).cuda()
    graphs = ActorGraphs(model)
    u, echo, reset = [t[:1, :2].contiguous().cuda() for t in _game(1, 1, [165, 177])]
    b = dict(packed=u.flatten(0, 1), reset_before=reset, prev_actions=echo,
             state=model.initial_state(1, 'cuda'), valid=reset.flatten(), g=u[:, 0, 0],
             actions=echo[..., :2], old_logp=echo[..., :2].float(), adv=reset.float())
    rows = b['packed'][:, 1216:2368].reshape(2, 96, 12)

    def grad(batch):
        raw, _ = model(batch['packed'][None], batch['state'], batch['prev_actions'], batch['reset_before'])
        loss = raw.action_logits.square().mean() + raw.tile_logits.square().mean()
        loss.backward()
        return loss.detach()

    total = torch.zeros_like(graphs.flat)
    assert graphs.begin()
    for i, size in enumerate((6, 25, 36, 60, 6)):
        rows[:, 6:] = 0
        rows[:, 6:size] = rows[:, :1].clone()
        b['packed'][:, 189] = size
        bucket = graph_bucket(b['packed'], b['state'])
        before = graphs.flat.clone()
        graphs.flat.zero_()
        with capacity(bucket):
            expected = grad(b)
        total.add_(graphs.flat)
        graphs.flat.copy_(before)
        value = graphs.backward('ppo', b, reset.float(), reset.float(), None, i == 0, grad)
        if not bucket:
            assert value is None
            value = grad(b)
        torch.testing.assert_close(value, expected)
        torch.testing.assert_close(graphs.flat, total, atol=1e-5, rtol=1e-5)
