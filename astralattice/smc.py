"""Weights, effective sample size and resampling helpers shared by all samplers."""
import math

import torch


def log_mean_exp(log_w, dim=0):
    """``log mean exp(log_w)`` along ``dim``."""
    return torch.logsumexp(log_w, dim) - math.log(log_w.shape[dim])


def ess(log_w, dim=0):
    """Normalized effective sample size ``(sum w)^2 / (n sum w^2)`` in ``[1/n, 1]``."""
    return torch.exp(2.0 * torch.logsumexp(log_w, dim) - torch.logsumexp(2.0 * log_w, dim)) / log_w.shape[dim]


def resample_index(log_w, n, scheme="systematic"):
    """Ancestor indices of ``n`` offspring drawn with probabilities ``softmax(log_w)``.

    ``systematic`` uses one uniform shared by all offspring (lower resampling noise), ``multinomial`` draws them
    independently.  NaN weights count as zero; if no weight is finite, all particles get equal probability.
    """
    lw = torch.nan_to_num(log_w.double(), nan=-math.inf)
    if not torch.isfinite(lw).any():
        lw = torch.zeros_like(lw)
    p = torch.softmax(lw, 0)
    if scheme == "multinomial":
        return torch.multinomial(p, n, replacement=True)
    if scheme != "systematic":
        raise ValueError(f"unknown resampling scheme {scheme!r}")
    u = (torch.rand((), device=p.device, dtype=torch.float64)
         + torch.arange(n, device=p.device, dtype=torch.float64)) / n
    cdf = torch.cumsum(p, 0)
    cdf = cdf / cdf[-1]
    return torch.searchsorted(cdf, u).clamp(max=p.numel() - 1)

