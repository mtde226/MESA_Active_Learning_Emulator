"""Tests for ale.inference: running samplers until convergence, with a worst-case stop and saved progress."""

import numpy as np
import pytest

from ale.active import convergence
from ale.inference import run_until_converged

CENTRE, SD = np.array([0.5, 0.4]), np.array([0.05, 0.08])


class Gaussian:
    """A narrow Gaussian in the unit box; fail_after makes it raise after that many calls (an interruption)."""

    def __init__(self, fail_after=None):
        self.calls, self.fail_after = 0, fail_after

    def _tick(self):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise KeyboardInterrupt("interrupted")

    def log_prob(self, u):
        self._tick()
        return -0.5 * (((u - CENTRE) / SD) ** 2).sum(1)

    def log_parts(self, u):
        return np.zeros(len(u)), self.log_prob(u)

    def log_prob_and_grad(self, u):
        return self.log_prob(u), -(u - CENTRE) / SD ** 2

    def sample_prior_unit(self, n, rng):
        return rng.random((n, 2))


SETTINGS = {"stretch": dict(burn_steps=300, steps=500, max_steps=20000),
            "pt": dict(burn_steps=300, steps=500, max_steps=20000, n_temps=2),
            "hmc": dict(n_warmup=300, steps=500, max_steps=8000, n_leapfrog=10)}


@pytest.mark.parametrize("sampler", ["stretch", "pt", "hmc"])
def test_converges_and_recovers_the_target(sampler):
    out = run_until_converged(Gaussian(), 2, sampler, rng=1, min_ess=1000, **SETTINGS[sampler])
    assert out["converged"] and out["stopped"] == "converged" and out["sampler"] == sampler
    flat = out["chain"].reshape(-1, 2)
    assert np.allclose(flat.mean(0), CENTRE, atol=5 * SD / np.sqrt(out["ess"]))
    assert np.allclose(flat.std(0), SD, rtol=0.1)
    assert out["steps"] == out["chain"].shape[0] <= SETTINGS[sampler]["max_steps"]


def test_worst_case_stop():
    out = run_until_converged(Gaussian(), 2, "stretch", rng=1, burn_steps=100, steps=200, max_steps=700,
                              min_ess=1e9)
    assert not out["converged"] and out["stopped"] == "max_steps"
    assert out["chain"].shape[0] == 700


@pytest.mark.parametrize("sampler", ["stretch", "pt", "hmc"])
def test_interrupted_run_resumes_exactly(tmp_path, sampler):
    opts = dict(SETTINGS[sampler], max_steps=1500, block_steps=100, checkpoint_seconds=0.0, min_ess=1e9)
    whole = run_until_converged(Gaussian(), 2, sampler, rng=7, **opts)
    path = str(tmp_path / "run.pkl")
    with pytest.raises(KeyboardInterrupt):
        run_until_converged(Gaussian(fail_after=900), 2, sampler, rng=7, checkpoint=path, key="k", **opts)
    assert (tmp_path / "run.pkl").exists()
    resumed = run_until_converged(Gaussian(), 2, sampler, rng=7, checkpoint=path, key="k", **opts)
    assert np.array_equal(whole["chain"], resumed["chain"])
    assert not (tmp_path / "run.pkl").exists()             # removed when the run finishes


def test_other_key_ignores_saved_progress(tmp_path):
    opts = dict(burn_steps=100, steps=200, max_steps=400, block_steps=50, checkpoint_seconds=0.0, min_ess=1e9)
    path = str(tmp_path / "run.pkl")
    with pytest.raises(KeyboardInterrupt):
        run_until_converged(Gaussian(fail_after=200), 2, "stretch", rng=3, checkpoint=path, key="a", **opts)
    other = run_until_converged(Gaussian(), 2, "stretch", rng=4, checkpoint=path, key="b", **opts)
    fresh = run_until_converged(Gaussian(), 2, "stretch", rng=4, **opts)
    assert np.array_equal(other["chain"], fresh["chain"])


def test_input_checks():
    with pytest.raises(ValueError, match="sampler"):
        run_until_converged(Gaussian(), 2, "gibbs")
    with pytest.raises(ValueError, match="shape"):
        run_until_converged(Gaussian(), 2, "stretch", start=np.full((3, 2), 0.5))


def test_convergence_verdict():
    rng = np.random.default_rng(0)
    iid = rng.normal(size=(2000, 8, 3))
    good = convergence(iid)
    assert good["converged"] and good["rhat_max"] < 1.01 and good["ess"] > 1000
    shifted = iid.copy()
    shifted[:, :4] += 1.0                                   # half the walkers elsewhere
    assert not convergence(shifted)["converged"]
    assert not convergence(iid[:30])["converged"]          # too short


class TestRealisationCheck:
    def test_scatter_and_width(self):
        from ale.inference import realisation_check
        rng = np.random.default_rng(0)
        shifts = np.array([0.0, 0.3, -0.3, 0.1])                      # posterior means move by emulator error
        runs = [np.column_stack([s + rng.normal(size=200000), rng.normal(size=200000)]) for s in shifts]
        out = realisation_check(runs, names=["a", "b"], ess=[200000] * 4)
        assert out["a"]["scatter"] == pytest.approx(shifts.std(ddof=1), rel=0.05)
        assert out["a"]["width"] == pytest.approx(1.0, rel=0.01)
        assert not out["a"]["passed"] and out["b"]["passed"] and not out["passed"]
        assert realisation_check(runs, names=["a", "b"], ess=[200000] * 4, parameters=["b"])["passed"]

    def test_monte_carlo_noise_removed(self):
        from ale.inference import realisation_check
        rng = np.random.default_rng(1)
        runs = [rng.normal(size=(100, 1)) for _ in range(30)]       # identical posteriors, short runs
        raw = realisation_check(runs)
        corrected = realisation_check(runs, ess=[100] * 30)
        assert raw["p0"]["ratio"] > 0.05                           # sampling noise alone looks like scatter
        assert corrected["p0"]["ratio"] < raw["p0"]["ratio"] and corrected["passed"]

    def test_reference_inputs(self):
        from types import SimpleNamespace
        from ale import Parameter, ParameterSet
        from ale.hierarchy import HierarchicalModel
        from ale.inference import posterior_reference
        model = HierarchicalModel(None, SimpleNamespace(values=np.zeros((3, 1)), sigma=np.ones((3, 1))),
                                  objects=ParameterSet([Parameter("x", lower=0, upper=1)]),
                                  simulator=lambda X: X, input_set=ParameterSet([Parameter("x", lower=0, upper=1)]))
        values = np.random.default_rng(2).random((5, 3))
        X = posterior_reference(model, values)
        assert X.shape == (15, 1) and np.allclose(X[:, 0], values.ravel())
        assert posterior_reference(model, values, n=4, rng=0).shape == (4, 1)


def test_check_from_moments_equals_check_from_samples():
    from ale.inference import realisation_check, realisation_check_moments
    rng = np.random.default_rng(3)
    runs = [rng.normal(loc=0.2 * k, size=(500, 2)) for k in range(5)]
    a = realisation_check(runs, names=["x", "y"], ess=[500] * 5)
    b = realisation_check_moments([r.mean(0) for r in runs], [r.std(0, ddof=1) for r in runs], ["x", "y"], [500] * 5)
    assert a == b
