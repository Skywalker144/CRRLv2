"""Symmetric 51-bin returns."""
import torch
from torch.nn import functional as F


def histogram_gaussian(y, *, bins, first, step, sigma):
    """Probability mass within finite bins centred at first + i * step."""
    edges = torch.arange(bins + 1, device=y.device, dtype=torch.float32) - .5
    edges = (edges - bins//2) * step + (first + (bins//2)*step)
    cdf = torch.erf((edges - y.detach().float()[..., None]) / (2.**.5 * sigma))
    mass = cdf.diff(dim=-1)
    return mass / mass.sum(-1, keepdim=True)


def hl_targets(y):
    return histogram_gaussian(y, bins=51, first=-1.5, step=.06, sigma=.045)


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


def cross_entropy(logits, target):
    logp = F.log_softmax(logits.float(), -1)
    if target.shape == logits.shape:
        return -(logp*target.detach()).sum(-1)
    return -logp.gather(-1, target.long()[..., None]).squeeze(-1)
