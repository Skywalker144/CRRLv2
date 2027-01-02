import numpy as np
import pytest
import torch

from crrl.env.decks import fixed
from crrl.env.engine import vector
from crrl.models import registry
from crrl.models.board_memento import intersections
from crrl.models.board_memento.orders import track
from crrl.models.board_player import GatedBoardOutput, _directions
from crrl.models.recurrent_state import action_echo
from crrl.models.symmetry import mirror_tiles
from crrl.policy import action_scores, distribution
from crrl.publication import policy, publish


@pytest.fixture(scope='module')
def model():
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 2))
    yield registry.build('board_memento', seed=642).eval()
    torch.set_num_threads(threads)


def _game(seed, slot, tiles, *, submit=True):
    deck = fixed('GoblinBarrel Fireball Tesla Poison Ghost Knight Archer Skeletons'.split())
    with vector(2, workers=1) as env:
        for i in range(2):
            env.set_env_decks(i, deck, deck)
            env.set_env_next_seed(i, seed)
        env.reset()
        wait = np.zeros(2, np.int32)
        screens = []
        for tick in range(env.opening_ticks, 145, 5):
            if tick >= 85:
                screens.append(env.pack_v4(board=True).packed[2:].copy())
            play = submit and tick == 90
            b = env.step_v4(wait, wait, wait + slot if play else wait,
                            tiles if play else wait, board=True)
            assert b.accepted.all() and not b.fault.any()
    # At decision tick 90 the available screen is tick 85. The click first
    # accompanies screen 90, before the delayed public command is visible.
    u = torch.from_numpy(np.stack(screens, 1).view(np.int32))
    echo = u.new_zeros((2, len(screens), 7))
    echo[:, 1] = action_echo(u[:, 0], u.new_tensor([[slot, t] for t in tiles]))
    echo[:, 2:, 6] = 1
    reset = torch.zeros(u.shape[:2], dtype=torch.bool)
    reset[:, 0] = True
    return u, echo, reset


def _decode(model, u, echo, reset):
    state = model.initial_state(len(u), 'cpu')
    direct, aligned = _directions(u.flatten(0, 1), echo, reset, state['orientation'])
    obs = model.decode(u.flatten(0, 1), aligned.flatten(0, 1), direct.flatten())
    return obs, state


@pytest.mark.parametrize('seed,slot,tiles,site', [(1, 1, [165, 177], 18*37 + 6),
                                                 (3, 3, [363, 374], 41*37 + 7)])
@torch.no_grad()
def test_click_pending_and_public_handoff(model, seed, slot, tiles, site):
    u, echo, reset = _game(seed, slot, tiles)
    obs, state = _decode(model, u, echo, reset)
    orders = track(obs, state, reset, obs.card_id[:, :8].argsort(1))
    index = orders.token_features[1, :, 0].nonzero().item()
    assert orders.shown[1, obs.hand[1, slot-1]] and not orders.held[1, obs.hand[1, slot-1]]
    assert not obs.tile_mask()[1, slot-1].any()
    assert orders.identity[:7].count_nonzero(1).tolist() == [0, 1, 1, 1, 1, 1, 0]
    assert (orders.site[orders.identity != 0] == site).all()
    facts = orders.token_features[:, index]
    assert facts[1, :8].tolist() == [1, 0, 0, 0, .25, 0, 0, 0]
    assert facts[2, :8].tolist() == [0, 1, 1, 1, .5, .25, .5, .5]
    assert facts[4, 2] and not facts[4, 7]
    assert not facts[6, 2]
    _, life = model.core.encoder.lifecycle(obs, orders)
    if slot == 1:
        assert life[6, index, 0] and 0 < life[6, index, 3] < 1
        assert life[10, index, 1] and not life[10, index, 0]
    else:
        assert obs.effects.kind[6].any() and not life[:7, index].any()
    raw, nxt = model(u, state, echo, reset)
    out = distribution(raw.flatten_time(), u.flatten(0, 1))
    left, right = out.act.chunk(2)
    torch.testing.assert_close(left, right)
    left, right = out.tile.chunk(2)
    torch.testing.assert_close(left, mirror_tiles(right, obs.even[len(left):]))
    torch.testing.assert_close(nxt['h'][0], nxt['h'][1])


@torch.no_grad()
def test_unconfirmed_click_and_publication(model, tmp_path):
    u, echo, reset = _game(1, 1, [165, 177], submit=False)
    obs, state = _decode(model, u, echo, reset)
    orders = track(obs, state, reset, obs.card_id[:, :8].argsort(1))
    assert orders.identity[1, 0] and not orders.identity[2].any()
    assert not orders.token_features[2].any()
    assert obs.tile_mask()[2, 0].any()
    loaded = policy(publish(tmp_path / 'policies', model, 1), 'cpu').model
    raw, nxt = loaded(u, state, echo, reset)
    replay = distribution(raw.flatten_time(), u.flatten(0, 1))
    step = state
    for t in range(u.shape[1]):
        step = dict(step, echo=echo[:, t])
        out, step = registry.step(model, u[:, t], step, reset_before=reset[:, t])
        torch.testing.assert_close(out.act, replay.act[t::u.shape[1]], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out.tile, replay.tile[t::u.shape[1]], atol=1e-5, rtol=1e-5)
    for key in step:
        torch.testing.assert_close(nxt[key], step[key], atol=1e-5, rtol=1e-5)


def test_gate_wait_only_skill_and_options():
    scores = torch.zeros(3, 7, requires_grad=True)
    valid = torch.ones_like(scores, dtype=torch.bool)
    valid[0, 1:] = False
    valid[1, 1:6] = False
    logits, z = action_scores(GatedBoardOutput(scores, None), valid, penalty=True)
    probs = logits.softmax(1)
    torch.testing.assert_close(probs[:, 0], torch.tensor([1., .5, .5]))
    assert probs[1, 6] == .5 and not probs[~valid].any()
    torch.testing.assert_close(probs[2, 1:], torch.full((6,), 1/12))
    (z.sum() + probs[:, 0].sum() + probs[2, 3]).backward()
    assert torch.isfinite(scores.grad).all() and not scores.grad[~valid].any()
    assert scores.grad[2, 0] and scores.grad[2, 3]


def test_overlapping_orders_reach_memory_without_displacing_units(model):
    u, echo, reset = _game(3, 3, [363, 374])
    u, echo, reset = u[:1, :3], echo[:1, :3], reset[:1, :3]
    obs, state = _decode(model, u, echo, reset)
    original = obs.units.site.clone()
    obs.xy[2, 13] = obs.xy[2, 12]
    obs.card_id[2, 13] = 90
    obs.valid[2, 13] = obs.located[2, 13] = True
    order = obs.card_id[:, :8].argsort(1)
    orders = track(obs, state, reset, order)
    assert orders.identity[2, 1:3].tolist() == [98, 90]
    assert orders.site[2, 1] == orders.site[2, 2]
    assert orders.features[2, 1:3, 7].tolist() == [1., 0.]
    _, nxt = model.core(obs, state, reset)
    command, card = torch.autograd.grad(nxt['h'].square().sum(),
                                        (model.core.encoder.card.weight, model.core.encoder.identity.weight))
    assert command[90].abs().sum() > 0 and command[98].abs().sum() > 0
    assert card.abs().sum() > 0 and torch.equal(original, obs.units.site)
    obs.valid[2, 13] = False
    with torch.no_grad():
        _, single = model.core(obs, state, reset)
    assert not torch.equal(nxt['h'], single['h'])


def test_intersections_and_bidirectional_flow(model):
    x = torch.arange(576.).view(1, 576, 1)
    y = intersections(x).view(32, 18)
    assert not y[0].any() and not y[:, 0].any()
    assert y[1, 1] == 9.5 and y[31, 17] == 565.5
    grid = torch.randn(1, 576, 96, requires_grad=True)
    semantic = torch.randn(1, 11, 96, requires_grad=True)
    valid = torch.arange(11)[None] < 9
    cells, tokens = model.core.blocks[0](grid, semantic, valid)
    assert not tokens[:, 9:].any()
    dc = torch.autograd.grad(cells[0, 0, 0], semantic, retain_graph=True)[0]
    assert dc[0, 0].abs().sum() > 0 and not dc[0, 9:].any()
    ds = torch.autograd.grad(tokens[0, 8, 0], grid)[0]
    assert (ds.abs().sum(2) > 0).all()
