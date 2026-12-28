"""Astra v3: independent recurrence oracle, V2 parity, gradient and replay boundaries."""
import torch
import pytest

from crrlv2.models import registry
from crrlv2.models.astra_v3 import OrderedMemory, _basis, enemy_evidence, evidence_delta
from crrlv2.models.primitives import FP32
from test_astra_v2_actor import AUX, _frames, native, deterministic_cpu


def _actor(version='astra_v3'):
    return registry.build(version, seed=642, mode=FP32, enabled_aux=AUX)


def _explicit(old, new, p):
    modes = [old, torch.cat((new[:, :1], old[:, 1:]), 1)]
    for k in range(1, 7):
        modes.append(torch.cat((new[:, :k], old[:, :6-k]), 1))
    return (torch.stack(modes, 1) * p[:, :, None, None]).sum(1)


def test_eight_modes_and_convex_mixture():
    old, new = torch.randn(2, 8, 6, 32).tanh()
    for p in [torch.eye(8), torch.randn(8, 8).softmax(1)]:
        mat = (p @ _basis().flatten(1)).view(-1, 6, 7)
        out = mat[:, :, :6] @ old + mat[:, :, 6:] * new
        torch.testing.assert_close(out, _explicit(old, new, p))
        assert out.abs().max() <= 1.00001
    writer = OrderedMemory()
    prob = writer.proposal.bias[:8].softmax(0)
    torch.testing.assert_close(prob, torch.tensor([31/32] + [1/224]*7))
    assert writer.proposal.weight[:8].count_nonzero() == 0


def test_enemy_deployment_and_first_difference():
    obs = _frames(6)
    u = obs.units.features
    u[:, :, [3, 5]] = 0
    u[:, :, 22] = 1
    u[:, 1, 3] = 1
    u[:, 2, 5] = 1
    units = torch.randn(6, 4, 64)
    summary = torch.randn(6, 6, 64)
    e = enemy_evidence(summary, units, obs).requires_grad_()
    torch.testing.assert_close(e[:, :192], summary[:, :3].flatten(1))
    torch.testing.assert_close(e[:, 192:], units[:, 0])
    visible = torch.tensor([[True, True, True], [False, True, True]])
    reset = torch.tensor([[False, True, False], [True, False, False]])
    first = torch.full((2, 256), 1., dtype=torch.bfloat16)
    value, diff = evidence_delta(e, first, torch.tensor([False, True]), reset, visible)
    assert not diff[:, :2].count_nonzero()
    torch.testing.assert_close(diff[:, 2], value[:, 2].float() - value[:, 1].float())
    diff[0, 2].sum().backward()
    assert (e.grad[1] == -1).all() and (e.grad[2] == 1).all()
    assert not e.grad[0].count_nonzero() and not e.grad[3:].count_nonzero()


def test_ordered_trace_cuts_gradients_at_reset_and_blank():
    writer = OrderedMemory()
    reset = torch.tensor([[False, True, False], [False, False, False], [False, False, False]])
    visible = torch.tensor([[True, True, True], [True, False, True], [True, True, True]])
    h = torch.randn(3, 3, 256, requires_grad=True)
    e = torch.randn(9, 256, requires_grad=True)
    state = dict(mem=torch.randn(3, 6, 32, requires_grad=True),
                 ready=torch.ones(3, dtype=torch.bool), opp_prev=torch.zeros(3, 256, dtype=torch.bfloat16))
    _, mem, _ = writer(h, e, state, reset, visible)
    mem.square().sum().backward()
    assert not state['mem'].grad[:2].any() and state['mem'].grad[2].any()
    for grad in (h.grad, e.grad.view_as(h)):
        assert grad.abs().sum(-1).bool().tolist() == [
            [False, True, True], [False, False, True], [True, True, True]]


def test_zero_read_exact_v2_and_gradients(native):
    u, echo = (x[:, :12] for x in native)
    reset = torch.zeros(u.shape[:2], dtype=torch.bool)
    reset[:, 0] = True
    old, new = _actor('astra_v2'), _actor()
    assert new.deploy_count == 2_146_344
    assert sum(t.nbytes for t in new.initial_state(1, 'cpu').values()) == 11_553

    def run(model):
        out, state = model(u, model.initial_state(2, 'cpu'), echo, reset, AUX)
        loss = sum(v.square().mean() for k, v in vars(out).items() if k.endswith('_logits') and v is not None)
        loss.backward()
        return out, state

    a, s = run(old)
    b, t = run(new)
    for k, v in vars(a).items():
        torch.testing.assert_close(v, getattr(b, k), rtol=0, atol=0)
    for k, v in s.items():
        torch.testing.assert_close(v, t[k], rtol=0, atol=0)
    for k, p in old.named_parameters():
        q = new.get_parameter(k)
        torch.testing.assert_close(p, q, rtol=0, atol=0)
        torch.testing.assert_close(p.grad, q.grad)
    assert new.core.ordered.read.weight.grad.abs().sum() > 0
    assert not new.core.ordered.proposal.weight.grad.count_nonzero()


@pytest.mark.parametrize('head', ['action', 'tile', 'opp_cycle', 'value'])
def test_ordered_branch_is_used_after_zero_start(head):
    model = _actor()
    core = model.core
    obs = _frames(8)
    reset = torch.zeros(2, 4, dtype=torch.bool)
    with torch.no_grad():
        core.ordered.read.weight.normal_(std=.1)
    out, _ = core(obs, model.initial_state(2, 'cpu'), reset, AUX)
    getattr(out, head + '_logits').square().sum().backward()
    grad = core.ordered.proposal.weight.grad
    assert grad.isfinite().all() and grad[:8].abs().sum() > 0 and grad[8:].abs().sum() > 0
    assert core.ordered.write.weight.grad.abs().sum() > 0


@torch.no_grad()
def test_long_trace_resets_segments_and_seat_isolation(native):
    model = _actor()
    model.core.ordered.read.weight.normal_(std=.1)
    u, echo = (x.repeat(1, 3, 1) for x in native)
    reset = torch.zeros(u.shape[:2], dtype=torch.bool)
    reset[0, 13] = True
    reset[1, 35] = True
    start = model.initial_state(2, 'cpu')
    reference, final = model(u, start, echo, reset, AUX)
    assert all(not v.count_nonzero() for v in start.values())
    assert final['mem'].abs().max() <= 1.00001
    for ends in ([1, 7, 32, 35, 36, 64, 95, 96], list(range(1, 97))):
        state = start
        i = 0
        for end in ends:
            part, state = model(u[:, i:end], state, echo[:, i:end], reset[:, i:end], AUX)
            for name, v in vars(part).items():
                if v is not None:
                    torch.testing.assert_close(v, getattr(reference, name)[:, i:end], atol=1e-5, rtol=1e-4)
            if end in (1, 32+1, 65):
                assert all(not state[k].count_nonzero() for k in model.core_fields)
            i = end
        for k, x in state.items():
            torch.testing.assert_close(x, final[k], atol=1e-5, rtol=1e-4)
    u[1, :35] = u[1, :35].flip(0)
    echo[1, :35] = 0
    changed, _ = model(u, start, echo, reset)
    torch.testing.assert_close(changed.action_logits[1, 35:], reference.action_logits[1, 35:])
    torch.testing.assert_close(changed.action_logits[0], reference.action_logits[0])
