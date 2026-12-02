"""Analytic half-normal component likelihoods and stable truncated moments."""

import math

import torch
from torch import Tensor

from cebmf_torch.cebnm.lcash import _validate_grid
from cebmf_torch.utils.maths import _logcdf_normal, _logpdf_normal, _normal_moments_above_zero


def positive_normal_moments(standardized_mean: Tensor, s: Tensor, *, return_variance=False):
    """Moments of N(s * standardized_mean, s**2) conditional on being positive."""
    return _normal_moments_above_zero(-standardized_mean, s, return_variance=return_variance)


def _inputs(x, s, scale):
    x = torch.as_tensor(x, dtype=torch.float64, device="cpu")
    s = torch.as_tensor(s, dtype=torch.float64, device="cpu")
    scale = torch.as_tensor(scale, dtype=torch.float64, device="cpu")
    if x.ndim != 1 or s.shape != x.shape or x.numel() == 0:
        raise ValueError("Effects and standard errors must be nonempty matching vectors.")
    if not torch.isfinite(x).all() or not torch.isfinite(s).all() or (s <= 0).any():
        raise ValueError("Effects must be finite with finite positive standard errors.")
    _validate_grid(scale)
    return x, s, scale


def get_data_loglik_halfnormal_torch(x, s, scale):
    """Return log densities in order [spike, negative_s1, positive_s1, ...].

    Positive scales are standard deviations before truncation at zero.
    Each signed component has unit mass on its half-line.
    """
    x, s, scale = _inputs(x, s, scale)
    spike = _logpdf_normal(x, torch.zeros_like(x), s)[:, None]
    marginal_sd = torch.hypot(s[:, None], scale[1:])
    z = (x / s)[:, None] * (scale[1:] / marginal_sd)
    normal = _logpdf_normal(x[:, None], x.new_zeros(()), marginal_sd)
    signed = normal[:, :, None] + math.log(2) + _logcdf_normal(torch.stack((-z, z), dim=2))
    result = torch.cat((spike, signed.flatten(1)), dim=1)
    if not torch.isfinite(result).all():
        raise FloatingPointError(
            "Half-normal log densities are non-finite. Check observation and standard error scales."
        )
    return result


def halfnormal_moments(x, s, scale, *, return_variance=False):
    """Return signed component moments without the spike column."""
    x, s, scale = _inputs(x, s, scale)
    marginal_sd = torch.hypot(s[:, None], scale[1:])
    ratio = scale[1:] / marginal_sd
    z = (x / s)[:, None] * ratio
    post_sd = (s[:, None] * ratio)[:, :, None]
    signs = x.new_tensor([-1, 1])
    mean, second, variance = positive_normal_moments(z[:, :, None] * signs, post_sd, return_variance=True)
    values = ((mean * signs).flatten(1), second.flatten(1), variance.flatten(1))
    return values if return_variance else values[:2]


def truncated_normal_log_predictive(target, target_se, mean, sd, sign):
    """Convolve a signed truncated normal with target observation error.

    ``mean`` and ``sd`` describe the normal before truncation at zero.
    Inputs broadcast. The erfcx branch combines cancelling quadratic terms
    analytically when both normalizing CDF arguments are in the negative tail.
    """
    total = torch.hypot(sd, target_se)
    a = sign * mean / sd
    u = (target_se / total) * a + sign * (sd / total) * (target / target_se)
    result = _logpdf_normal(target, mean, total) + _logcdf_normal(u) - _logcdf_normal(a)
    tail = (a < 0) & (u < 0)
    # Clamp only unused erfcx arguments; erfcx overflows for large negatives.
    log_ratio = (
        torch.special.erfcx(-u.clamp_max(0) / math.sqrt(2)).log()
        - torch.special.erfcx(-a.clamp_max(0) / math.sqrt(2)).log()
    )
    stable = _logpdf_normal(target, torch.zeros_like(target), target_se) + target_se.log() - total.log() + log_ratio
    return torch.where(tail, stable, result)
