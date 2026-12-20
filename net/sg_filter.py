"""Five-point quadratic Savitzky-Golay smoothing for offline NTU coordinates.

Savitzky & Golay (1964), doi:10.1021/ac60214a047.
Interior coefficients agree with scipy.signal.savgol_coeffs(5, 2).
"""
import torch


def smooth_tracks(x):
    """Filter N,C,T,V,M without crossing empty joints or zero-padded boundaries."""
    if x.size(2) < 5:
        return x.clone()
    windows = x.unfold(2, 5, 1)
    valid = x.ne(0).any(dim=1, keepdim=True).unfold(2, 5, 1).all(-1)
    a, b, center, d, e = windows.unbind(-1)
    # Express the centered fit as a correction to preserve constant tracks.
    delta = (12 * ((b - center) + (d - center)) - 3 * ((a - center) + (e - center))) / 35
    result = x.clone()
    result[:, :, 2:-2] = torch.where(valid, center + delta, center)
    return result
