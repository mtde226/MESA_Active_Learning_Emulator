"""Tests for ale.gaussian (shared Gaussian log densities)."""

import math

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from ale.gaussian import logpdf_diag, logpdf_full


def test_full_matches_scipy_and_diag():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(5, 3, 3))
    cov = A @ np.swapaxes(A, 1, 2) + 0.1 * np.eye(3)
    r = rng.normal(size=(5, 3))
    expect = [multivariate_normal(np.zeros(3), c).logpdf(x) for x, c in zip(r, cov)]
    assert np.allclose(logpdf_full(r, cov), expect)
    var = rng.uniform(0.5, 2, size=(5, 3))
    assert np.allclose(logpdf_full(r, var[..., None] * np.eye(3)), logpdf_diag(r, var))


def test_not_positive_definite_is_minus_infinity():
    cov = np.stack([np.eye(2), np.array([[1.0, 2.0], [2.0, 1.0]])])
    out = logpdf_full(np.zeros((2, 2)), cov)
    assert np.isfinite(out[0]) and out[0] == pytest.approx(-math.log(2 * math.pi))
    assert out[1] == -np.inf


def test_torch_equals_numpy():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    A = rng.normal(size=(4, 2, 2))
    cov = A @ np.swapaxes(A, 1, 2) + 0.1 * np.eye(2)
    cov[3] = [[1.0, 2.0], [2.0, 1.0]]
    r = rng.normal(size=(4, 2))
    a = logpdf_full(r, cov)
    b = logpdf_full(torch.tensor(r), torch.tensor(cov)).numpy()
    assert np.allclose(a[:3], b[:3]) and b[3] == -np.inf


def test_observations_likelihood_unchanged():
    """The vectorised Observations.log_likelihood equals the former per-object Cholesky loop."""
    from types import SimpleNamespace
    from ale.active.targets import Observations
    rng = np.random.default_rng(2)
    obs = Observations.__new__(Observations)
    obs.values, obs.sigma = rng.normal(size=(3, 2)), rng.uniform(0.2, 0.5, size=(3, 2))
    obs.n_objects = 3
    mean = rng.normal(size=(6, 2))
    A = 0.1 * rng.normal(size=(6, 2, 2))
    cov = A @ np.swapaxes(A, 1, 2)
    mean[4] = np.nan
    out = obs.log_likelihood(mean, cov)
    for j in range(3):
        for i in range(6):
            if i == 4:
                assert out[i, j] == -np.inf
                continue
            ref = multivariate_normal(mean[i], cov[i] + np.diag(obs.sigma[j] ** 2)).logpdf(obs.values[j])
            assert out[i, j] == pytest.approx(ref)
    assert np.allclose(obs.log_likelihood(mean, cov, objects=[2, 0]), out[:, [2, 0]])
    del SimpleNamespace
