"""Five-frame bilateral filtering of offline XYZ tracks (N,C,T,V,M).

Temporal adaptation of bilateral filtering (Tomasi & Manduchi, ICCV 1998).
Range bandwidth scales with a robust second-difference noise estimate
(Czesla et al., A&A 609, A39, 2018, first-order local approximation).
"""
import math

import torch


TIME_SIGMA = 1.5  # frames
RANGE_MULTIPLIER = 3.0


def estimate_jitter(x):
    """Return one scale in metres per clip and body slot, shape (N, M)."""
    if x.size(2) < 3:
        return x.new_zeros((x.size(0), x.size(-1)))
    triples = x.ne(0).any(1, keepdim=True).unfold(2, 3, 1).all(-1)
    d2 = x.diff(n=2, dim=2).abs().masked_fill(~triples, torch.nan)
    # Only pool XYZ, time and joints. An empty slot has no valid triples.
    values = d2.movedim(-1, 1).flatten(2)
    median = values.nanmedian(dim=2).values.nan_to_num(nan=0.0)
    # For iid Gaussian errors the second difference has variance 6 * sigma^2.
    return median / (math.sqrt(6) * 0.6744897501960817)


def bilateral_tracks(x, *, fixed_sigma_m=None):
    """Use a shared XYZ weight per neighbour. Skip incomplete windows."""
    if x.size(2) < 5:
        return x.clone()
    if fixed_sigma_m is None:
        scale = RANGE_MULTIPLIER * estimate_jitter(x)[:, None, None, None, :, None]
    else:
        if not math.isfinite(fixed_sigma_m) or fixed_sigma_m <= 0:
            raise ValueError("Expected a positive fixed bandwidth in metres")
        scale = x.new_full((1, 1, 1, 1, 1, 1), fixed_sigma_m)
    complete = x.ne(0).any(1, keepdim=True).unfold(2, 5, 1).all(-1)
    center = x[:, :, 2:-2]
    delta = x.unfold(2, 5, 1) - center.unsqueeze(-1)
    dt = torch.arange(-2, 3, device=x.device, dtype=x.dtype)
    distance = delta.square().sum(1, keepdim=True) / scale.square().clamp_min(1e-12)
    weights = torch.exp(-0.5 * (distance + (dt / TIME_SIGMA).square()))
    # Center has weight 1, so the denominator is positive even at a jump.
    update = (weights * delta).sum(-1) / weights.sum(-1)
    result = x.clone()
    apply = complete & (scale.squeeze(-1) > 0)
    result[:, :, 2:-2] = torch.where(apply, center + update, center)
    return result
