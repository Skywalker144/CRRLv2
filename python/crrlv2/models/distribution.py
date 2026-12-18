"""Symmetric 51-bin residual returns and loss/draw/win distributions."""
import torch
from torch.nn import functional as F


def hl_gauss(y):
    centers = torch.arange(-25, 26, device=y.device, dtype=y.dtype)*.06
    return probabilities(-.5 * ((centers-y[..., None])/.045).square())


def hl_targets(y):
    centers = -1.5 + .06*torch.arange(51, device=y.device, dtype=torch.float32)
    return (-.5*((centers-y.detach().float()[..., None])/.045).square()).softmax(-1)


def reverse(logits):
    return logits.flip(-1)


def probabilities(logits):
    # Add opposite bins before reducing, so both orientations have identical denominators.
    half = logits.size(-1)//2
    x = (logits-logits.amax(-1, keepdim=True)).exp()
    z = (x[..., :half]+x[..., half+1:].flip(-1)).sum(-1, keepdim=True)
    return x/(z+x[..., half:half+1])


def expectation(logits):
    p = probabilities(logits)
    weights = torch.arange(1, 26, device=p.device, dtype=p.dtype)*.06
    return ((p[..., 26:]-p[..., :25].flip(-1))*weights).sum(-1)


def wdl_probabilities(logits):
    if logits.size(-1) != 3:
        raise ValueError("Expected loss, draw, win")
    return probabilities(logits)


def wdl_prior_logits(v, draw):
    small = (.5*(1-v.detach().abs())).clamp(1.e-4, .5)
    draw = torch.as_tensor(draw, device=v.device, dtype=v.dtype) if torch.is_tensor(draw) else torch.full_like(v, draw)
    d = torch.minimum(draw.detach().clamp_min(1.e-4), 1.9*small)
    lo, hi = small-.5*d, 1-small-.5*d
    return torch.stack((torch.where(v < 0, hi, lo), d, torch.where(v < 0, lo, hi)), -1).log()


def cross_entropy(logits, target):
    logp = F.log_softmax(logits.float(), -1)
    if target.shape == logits.shape:
        return -(logp*target.detach()).sum(-1)
    return -logp.gather(-1, target.long()[..., None]).squeeze(-1)
