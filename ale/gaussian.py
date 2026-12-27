"""
Gaussian log densities shared by the likelihoods (ale.active.targets, ale.hierarchy),
written once for numpy arrays and PyTorch tensors (the tensor versions carry
gradients for HMC). array_module(x) picks numpy or torch for x.

* logpdf_diag(r, var): independent components, summed over the last axis.
* logpdf_full(r, cov): full covariance (..., K, K) by Cholesky factorisation;
  -inf where the covariance is not positive definite.
"""

from __future__ import annotations

import math

import numpy as np

LOG2PI = math.log(2 * math.pi)


def array_module(x):
    """numpy, or torch if x is a PyTorch tensor: for code that must work on both."""
    if type(x).__module__.startswith("torch"):
        import torch
        return torch
    return np


def logpdf_diag(r, var):
    """ln N(r; 0, diag(var)), summed over the last axis (numpy or torch)."""
    xp = array_module(r)
    return -0.5 * (r ** 2 / var + xp.log(var) + LOG2PI).sum(-1)


def _logpdf_full_numpy(r, cov):
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        # some covariances are not positive definite: those get -inf, the others their value
        out = np.full(r.shape[:-1], -np.inf)
        flat = cov.reshape(-1, *cov.shape[-2:])
        good = np.array([np.all(np.isfinite(c)) and np.all(np.linalg.eigvalsh(c) > 0) for c in flat])
        good = good.reshape(cov.shape[:-2])
        if good.any():
            out[good] = _logpdf_full_numpy(r[good], cov[good])
        return out
    z = np.linalg.solve(L, r[..., None])[..., 0]
    return -0.5 * (z ** 2).sum(-1) - np.log(np.diagonal(L, axis1=-2, axis2=-1)).sum(-1) - 0.5 * r.shape[-1] * LOG2PI


def _logpdf_full_torch(r, cov):
    import torch
    L, info = torch.linalg.cholesky_ex(cov)
    bad = info > 0
    if bad.any():
        eye = torch.eye(cov.shape[-1], dtype=cov.dtype).expand_as(cov)
        L, _ = torch.linalg.cholesky_ex(torch.where(bad[..., None, None], eye, cov))
    z = torch.linalg.solve_triangular(L, r.unsqueeze(-1), upper=False).squeeze(-1)
    out = -0.5 * (z ** 2).sum(-1) - torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1) - 0.5 * r.shape[-1] * LOG2PI
    return torch.where(bad, torch.full_like(out, -math.inf), out)


def logpdf_full(r, cov):
    """ln N(r; 0, cov) for r (..., K) and cov (..., K, K) (numpy or torch); -inf where cov is not positive definite."""
    return _logpdf_full_numpy(r, cov) if array_module(r) is np else _logpdf_full_torch(r, cov)
