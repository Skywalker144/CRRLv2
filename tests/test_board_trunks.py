"""Frame-local board bottlenecks, independent of the actor and simulator."""
import pytest
import torch

from crrlv2.models.board_trunks import BoardStage, _BoardRoPE, _rotate_qk


@pytest.fixture(params=("cnn", "hybrid"))
def stage(request):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(901)
        return BoardStage(request.param)


@pytest.fixture
def inputs():
    rng = torch.Generator().manual_seed(902)
    board = torch.randn(2, 576, 192, generator=rng)
    tokens = torch.randn(2, 16, 192, generator=rng)
    valid = torch.ones(2, 16, dtype=torch.bool)
    valid[0, [3, 10, 15]] = False
    valid[1, 9:] = False
    xy = torch.rand(2, 16, 2, generator=rng) * torch.tensor([18, 32])
    located = torch.zeros_like(valid)
    located[:, 9:] = True
    return board, tokens, valid, xy, located


def test_unknown_kind():
    with pytest.raises(ValueError):
        BoardStage("other")


@torch.no_grad()
def test_card_permutation(stage, inputs):
    board, tokens, valid, xy, located = inputs
    perm = [3, 6, 0, 1, 7, 2, 4, 5, *range(8, 16)]
    orig_board, orig_tokens = stage(*inputs)
    new_board, new_tokens = stage(board, tokens[:, perm], valid[:, perm], xy[:, perm], located[:, perm])
    torch.testing.assert_close(new_board, orig_board)
    torch.testing.assert_close(new_tokens, orig_tokens[:, perm])


@torch.no_grad()
def test_invalid_and_unlocated_isolation(stage, inputs):
    board, tokens, valid, xy, located = inputs
    valid[1] = False
    valid[1, 8] = True
    expected = stage(*inputs)
    tokens[~valid] = torch.nan
    xy[~(valid & located)] = torch.nan
    located[~valid] = ~located[~valid]
    got = stage(*inputs)
    torch.testing.assert_close(got, expected, atol=0, rtol=0)
    assert torch.count_nonzero(got[1][~valid]) == 0


def test_frame_local_interactions(stage, inputs):
    board, tokens, valid, xy, located = inputs
    b, t = stage(board.requires_grad_(), tokens.requires_grad_(), valid, xy, located)
    # A single tile must see both the hand and global context in its own frame.
    dt, = torch.autograd.grad(b[0, 123].square().sum(), tokens, retain_graph=True)
    assert dt[0, :8][valid[0, :8]].abs().sum(-1).gt(0).all()
    assert dt[0, 8].abs().sum() > 0
    assert torch.count_nonzero(dt[1]) == 0
    # Each of the global and card tokens must see the board and the other token.
    for dst, src in ((0, 8), (8, 0)):
        db, dt = torch.autograd.grad(t[0, dst].square().sum(), (board, tokens), retain_graph=True)
        assert db[0].abs().sum() > 0 and dt[0, src].abs().sum() > 0
        assert torch.count_nonzero(db[1]) == torch.count_nonzero(dt[1]) == 0
    # A uniform offset would cancel out of a shared linear card readout.
    db, dt = torch.autograd.grad((t[0, 0] - t[0, 1]).sum(), (board, tokens))
    assert db[0].abs().sum() > 0 and dt[0, 8].abs().sum() > 0


@pytest.mark.parametrize(("device", "dtype"), [
    ("cpu", torch.float32), ("cuda", torch.float32), ("cuda", torch.bfloat16),
])
def test_forward_backward(stage, inputs, device, dtype):
    cuda = device == "cuda"
    if cuda and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        pytest.skip("CUDA BF16 unavailable")
    stage.to(device)
    board, tokens, valid, xy, located = (tensor.to(device) for tensor in inputs)
    board, tokens = board.to(dtype), tokens.to(dtype)
    tokens[~valid] = torch.nan
    xy[~(valid & located)] = torch.nan
    with torch.autocast(device, dtype=torch.bfloat16, enabled=cuda):
        b, t = stage(board.requires_grad_(), tokens.requires_grad_(), valid, xy, located)
        loss = b.square().mean() + t.square().mean()
    assert (b.shape, t.shape) == (board.shape, tokens.shape)
    assert loss.isfinite() and torch.count_nonzero(t[~valid]) == 0
    loss.backward()
    assert all(p.dtype == torch.float32 for p in stage.parameters())
    for p in (board, tokens, *stage.parameters()):
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
    assert torch.count_nonzero(tokens.grad[~valid]) == 0


def test_position_gradient(inputs):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(904)
        stage = BoardStage("hybrid")
    board, tokens, valid, xy, located = inputs
    b, _ = stage(board, tokens, valid, xy.requires_grad_(), located)
    dxy, = torch.autograd.grad(b.square().sum(), xy)
    assert dxy[valid & located].abs().gt(0).all()
    assert torch.count_nonzero(dxy[~(valid & located)]) == 0


def test_rope_cell_centers_and_nonspatial_subspace():
    xy = torch.zeros(1, 16, 2)
    xy[0, 9] = torch.tensor([17.5, 1.5])
    located = torch.zeros(1, 16, dtype=torch.bool)
    located[0, 9] = True
    cos, sin = _BoardRoPE()(xy, located, torch.float32)
    qk = torch.ones(1, 592, 2, 3, 32)
    qk[..., 1:16:2] = 0
    out = _rotate_qk(qk, cos, sin)
    # Cell 35 is the last column of row one. The two axes rotate independently.
    angle = torch.tensor([17.5, 1.5])[:, None] * torch.tensor([1., .353553391, .125, .044194174])
    pairs = torch.stack((angle.cos(), angle.sin()), -1).flatten()
    torch.testing.assert_close(out[0, 35, 0, 0, :16], pairs)
    torch.testing.assert_close(out[:, 576 + 9], out[:, 35])
    assert torch.count_nonzero(out[:, 576:][:, ~located[0], ..., :16]) == 0
    torch.testing.assert_close(out[..., 16:], qk[..., 16:])


@torch.no_grad()
def test_hybrid_padding_excluded_from_softmax(inputs):
    # A zero K/V still changes softmax normalization unless its key is masked.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(903)
        trunk = BoardStage("hybrid").trunk
    board, tokens, valid, xy, located = inputs
    x = torch.cat((board, tokens), dim=1)[1:, :, :96].clone()
    end = 576 + 9
    x[:, end:] = 0
    keep = torch.ones(1, 592, dtype=torch.bool)
    keep[:, end:] = False
    cos, sin = trunk.rope(xy[1:], valid[1:] & located[1:], x.dtype)
    for unit in trunk.units:
        compact = unit(x[:, :end], keep[:, :end], cos[:, :end], sin[:, :end])
        x = unit(x, keep, cos, sin)
        torch.testing.assert_close(x[:, :end], compact)
        assert torch.count_nonzero(x[:, end:]) == 0
