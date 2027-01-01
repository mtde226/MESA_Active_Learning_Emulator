"""Tests for ale.hierarchy: shared parameters across observed objects."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from ale import Parameter, ParameterSet
from ale.active import gradient_error
from ale.hierarchy import (HierarchicalModel, METHODS, array_module, latent_parts, ll_average, ll_block, predictions,
                           ll_independent, ll_joint, ll_latent, ll_realisation)

torch = pytest.importorskip("torch")


def observations(values, sigma):
    return SimpleNamespace(values=np.asarray(values, float), sigma=np.asarray(sigma, float))


def identity_model(y, sigma, groups, group_sets, **kw):
    """Objects whose one input x equals their group's shared parameter m; output y = x."""
    inputs = ParameterSet([Parameter("x", lower=-10, upper=10)])
    return HierarchicalModel(None, observations(y, sigma), group=group_sets, groups=groups,
                             simulator=lambda X: X.copy(), simulator_torch=lambda X: X.clone(), input_set=inputs,
                             inputs={"x": lambda m: m}, **kw)


def grid_moments(model, column, fixed_unit, n=20001):
    """Mean and variance of one parameter's posterior on a fine grid, the others fixed."""
    u = np.tile(fixed_unit, (n, 1))
    u[:, column] = np.linspace(0, 1, n)
    lp = model.log_prob(u)
    x = model.from_unit(u)[:, column]
    w = np.exp(lp - lp.max())
    w /= w.sum()
    mean = np.sum(w * x)
    return mean, np.sum(w * (x - mean) ** 2)


class TestSharedMeasurement:
    def test_conjugate_posterior_counts_the_measurement_once(self):
        # two groups of 4 and 6 objects, each group's mean with its own measured Gaussian prior
        rng = np.random.default_rng(0)
        groups = np.array([0] * 4 + [1] * 6)
        sigma, prior = 0.5, [(1.0, 0.3), (-2.0, 0.4)]
        truth = np.array([1.2, -1.7])
        y = (truth[groups] + sigma * rng.standard_normal(len(groups)))[:, None]
        sets = [ParameterSet([Parameter("m", lower=-10, upper=10, prior="gaussian",
                                        prior_kwargs={"central_value": mu, "central_err": s})]) for mu, s in prior]
        model = identity_model(y, np.full_like(y, sigma), groups, sets)
        assert model.names == ("m[0]", "m[1]")
        for g, (mu, s) in enumerate(prior):
            n = np.sum(groups == g)
            precision = 1 / s ** 2 + n / sigma ** 2
            expect_mean = (mu / s ** 2 + y[groups == g, 0].sum() / sigma ** 2) / precision
            mean, var = grid_moments(model, g, np.full(2, 0.5))
            assert mean == pytest.approx(expect_mean, abs=1e-4)
            assert var == pytest.approx(1 / precision, rel=1e-3)

    def test_group_conditional_is_added(self):
        groups = np.array([0, 0, 1])
        sets = ParameterSet([Parameter("m", lower=-5, upper=5)])
        pop = ParameterSet([Parameter("mu", lower=-5, upper=5)])
        base = identity_model(np.zeros((3, 1)), np.ones((3, 1)), groups, sets, population=pop)
        cond = identity_model(np.zeros((3, 1)), np.ones((3, 1)), groups, sets, population=pop,
                              group_conditional=lambda m, mu, width=0.5: -0.5 * ((m - mu) / width) ** 2)
        values = np.array([[0.3, 1.0, -1.0], [-0.2, 0.0, 2.0]])     # mu, m[0], m[1]
        expect = -0.5 * (((values[:, 1:] - values[:, :1]) / 0.5) ** 2).sum(1)
        assert np.allclose(cond.log_prior(values) - base.log_prior(values), expect)


class TestInputs:
    def make(self, **kw):
        inputs = ParameterSet([Parameter("x", lower=-10, upper=10), Parameter("y2", lower=-100, upper=100)])
        opts = dict(objects=ParameterSet([Parameter("d", lower=-1, upper=1)]),
                    group=ParameterSet([Parameter("m", lower=-1, upper=1)]), groups=[0, 0, 1],
                    population=ParameterSet([Parameter("k", lower=0, upper=2)]),
                    constants={"side": [-1.0, 1.0, 1.0]},
                    inputs={"y2": lambda x, k, scale=10.0: scale * k * x, "x": lambda m, d, side: m + side * d})
        opts.update(kw)
        return HierarchicalModel(None, observations(np.zeros((3, 2)), np.ones((3, 2))),
                                 simulator=lambda X: X, input_set=inputs, **opts)

    def test_derived_chained_constants_and_defaults(self):
        model = self.make()
        assert model.names == ("k", "m[0]", "m[1]", "d[0]", "d[1]", "d[2]")
        v = np.array([[1.5, 0.2, -0.4, 0.1, 0.3, -0.5]])
        X = model.object_inputs(v)[0]
        x = np.array([0.2 - 0.1, 0.2 + 0.3, -0.4 - 0.5])
        assert np.allclose(X[:, 0], x)
        assert np.allclose(X[:, 1], 10.0 * 1.5 * x)
        # the same with tensors
        Xt = model.object_inputs(torch.tensor(v))[0].numpy()
        assert np.allclose(Xt, X)

    def test_inputs_outside_the_emulator_bounds_are_minus_infinity(self):
        model = self.make(inputs={"y2": lambda x, k: 1000 * k * x, "x": lambda m, d, side: m + side * d})
        v = np.array([[1.5, 0.2, -0.4, 0.1, 0.3, -0.5], [0.0, 0.2, -0.4, 0.1, 0.3, -0.5]])
        lp = model.log_prior(v)
        assert lp[0] == -np.inf and np.isfinite(lp[1])

    @pytest.mark.parametrize("change, message", [
        ({"inputs": {"z": lambda m: m}}, "not emulator inputs"),
        ({"inputs": {"x": lambda m, q: m, "y2": lambda x: x}}, "Cannot resolve"),
        ({"inputs": {"x": lambda y2: y2, "y2": lambda x: x}}, "Cannot resolve"),
        ({"constants": {"m": [0, 0, 0]}}, "unique"),
        ({"groups": [0, 0, 2]}, "every index"),
        ({"groups": None}, "Give groups"),
        ({"objects": ParameterSet([Parameter("d", discrete_steps=[0.0, 1.0])])}, "continuous"),
        ({"method": "joint"}, "no emulator error"),
        ({"group_conditional": lambda d: d}, "group_conditional takes"),
    ])
    def test_errors(self, change, message):
        with pytest.raises((ValueError, TypeError), match=message):
            self.make(**change)

    def test_per_object_priors(self):
        sets = [ParameterSet([Parameter("d", lower=-1, upper=1, prior="gaussian",
                                        prior_kwargs={"central_value": c, "central_err": 0.1})]) for c in (-0.5, 0.0, 0.5)]
        a = self.make(objects=sets)
        v = np.array([[1.0, 0.0, 0.0, -0.5, 0.0, 0.5], [1.0, 0.0, 0.0, 0.5, 0.0, -0.5]])
        lp = a.log_prior(v)
        assert lp[0] > lp[1] + 50


class FakeEmulator:
    """A linear 'emulator' with fixed realisations, in numpy and torch (float64): f_s(x) = A x + B_s x."""

    def __init__(self, D=2, K=2, S=8, seed=0):
        rng = np.random.default_rng(seed)
        self.A = rng.normal(size=(K, D))
        self.B = 0.1 * rng.normal(size=(S, K, D))
        self.cov = np.diag(np.full(K, 0.01))
        self.inputs = ParameterSet([Parameter(f"x{i}", lower=-5, upper=5) for i in range(D)])
        self.S = S

    def class_predictions(self, X, coverage=None, covariance=True, n_samples=0, rng=0, warn=True):
        m, K = X.shape[0], self.A.shape[0]
        mean = X @ self.A.T
        samples = None
        if n_samples:
            samples = (mean[None] + np.einsum("skd,md->smk", self.B[:n_samples], X))[:, :, None, :]
        from ale.emulator import ClassPrediction
        return ClassPrediction(classes=("all",), output_names=tuple(f"y{k}" for k in range(K)),
                               probabilities=np.ones((m, 1)), kept=np.ones((m, 1), bool), mean=mean[:, None, :],
                               std=np.broadcast_to(np.sqrt(np.diag(self.cov)), (m, 1, K)).copy(),
                               covariance=np.broadcast_to(self.cov, (m, 1, K, K)).copy(), samples=samples,
                               has_component=np.ones(m, bool), combination=np.array([{}] * m, dtype=object))

    def torch_predictions(self, X, coverage=None, n_samples=0, rng=0):
        A, B = torch.tensor(self.A), torch.tensor(self.B)
        mean = X @ A.T
        out = {"mean": mean, "covariance": torch.tensor(self.cov).expand(X.shape[0], -1, -1)}
        if n_samples:
            out["samples"] = mean[None] + torch.einsum("skd,md->smk", B[:n_samples], X)
        return out


class TestMethods:
    def model(self, method):
        em = FakeEmulator()
        rng = np.random.default_rng(1)
        y = rng.normal(size=(5, 2))
        return HierarchicalModel(
            em, observations(y, np.full((5, 2), 0.3)), objects=ParameterSet([Parameter("x0", lower=-2, upper=2)]),
            group=ParameterSet([Parameter("g", lower=0.1, upper=3, log_space=True, prior="log-normal",
                                          prior_kwargs={"central_value": 1.0, "central_err": 0.3})]),
            groups=[0, 0, 1, 1, 1], inputs={"x1": lambda g, x0: g * x0 ** 2},
            object_conditional=lambda x0, g: -0.5 * (x0 / g) ** 2,
            method=method, n_realisations=8, realisation=3 if method == "realisation" else None,
            latent_R=2, latent_reference=50, latent_rng=2)

    @pytest.mark.parametrize("method", METHODS)
    def test_gradient_and_torch_path(self, method):
        model = self.model(method)
        rng = np.random.default_rng(3)
        u = np.clip(model.sample_prior_unit(6, rng), 0.05, 0.95)
        lp, _ = model.log_prob_and_grad(u)
        assert np.allclose(lp, model.log_prob(u), rtol=1e-10, atol=1e-8)
        assert gradient_error(model.log_prob_and_grad, u, h=1e-6) < 1e-5

    def test_block_with_one_group_equals_joint(self):
        a, b = self.model("block"), self.model("joint")
        a.blocks = [np.arange(5)]
        u = np.random.default_rng(4).uniform(0.1, 0.9, size=(4, a.n_dim))
        assert np.allclose(a.log_prob(u), b.log_prob(u))


class TestLikelihoods:
    def setup_method(self):
        rng = np.random.default_rng(5)
        self.S, self.n, self.J, self.K = 6, 3, 4, 2
        self.pred = {"mean": rng.normal(size=(3, 4, 2)), "cov": np.zeros((3, 4, 2, 2)),
                     "dev": 0.3 * rng.normal(size=(6, 3, 4, 2))}
        self.pred["dev"] -= self.pred["dev"].mean(0, keepdims=True)
        self.y = rng.normal(size=(4, 2))
        self.sig = rng.uniform(0.2, 0.5, size=(4, 2))

    def dense(self, i):
        d = self.pred["dev"][:, i].reshape(self.S, -1)
        cov = d.T @ d / (self.S - 1) + np.diag((self.sig ** 2).ravel())
        r = (self.y - self.pred["mean"][i]).ravel()
        _, logdet = np.linalg.slogdet(2 * math.pi * cov)
        return -0.5 * (r @ np.linalg.solve(cov, r) + logdet)

    def test_joint_equals_dense_gaussian(self):
        ll = ll_joint(self.pred, self.y, self.sig)
        assert np.allclose(ll, [self.dense(i) for i in range(self.n)])

    def test_block_of_everything_equals_joint(self):
        assert np.allclose(ll_block(self.pred, self.y, self.sig, [np.arange(self.J)]),
                           ll_joint(self.pred, self.y, self.sig))

    def test_average_and_realisation(self):
        per = np.array([ll_realisation(self.pred, self.y, self.sig, s) for s in range(self.S)])
        assert np.allclose(ll_average(self.pred, self.y, self.sig), np.log(np.mean(np.exp(per), 0)))

    def test_independent_without_emulator_error(self):
        r = self.y[None] - self.pred["mean"]
        expect = (-0.5 * (r / self.sig) ** 2 - np.log(self.sig) - 0.5 * math.log(2 * math.pi)).sum((1, 2))
        assert np.allclose(ll_independent(self.pred, self.y, self.sig), expect)

    def test_latent_parts_capture_everything_with_full_rank(self):
        S = self.S
        w = np.linalg.svd(self.pred["dev"].reshape(S, -1), full_matrices=False)[0] / math.sqrt(S - 1)
        _, resid = latent_parts(self.pred["dev"], w)
        assert np.allclose(resid, 0, atol=1e-12)

    def test_torch_versions_equal_numpy(self):
        t = {k: torch.tensor(v) for k, v in self.pred.items()}
        y, s = torch.tensor(self.y), torch.tensor(self.sig)
        w = np.random.default_rng(6).normal(size=(self.S, 2)) / 3
        z = np.random.default_rng(7).normal(size=(self.n, 2))
        pairs = [(ll_independent(self.pred, self.y, self.sig), ll_independent(t, y, s)),
                 (ll_block(self.pred, self.y, self.sig, [[0, 1], [2, 3]]), ll_block(t, y, s, [[0, 1], [2, 3]])),
                 (ll_joint(self.pred, self.y, self.sig), ll_joint(t, y, s)),
                 (ll_average(self.pred, self.y, self.sig), ll_average(t, y, s)),
                 (ll_realisation(self.pred, self.y, self.sig, 2), ll_realisation(t, y, s, 2)),
                 (ll_latent(self.pred, self.y, self.sig, z, w), ll_latent(t, y, s, torch.tensor(z), w))]
        for a, b in pairs:
            assert np.allclose(a, b.numpy())


def test_array_module():
    assert array_module(np.zeros(2)) is np
    assert array_module(torch.zeros(2)) is torch


class TwoPhaseEmulator:
    """
    Two classes split at x0 = 0 (classifier probability of D: sigmoid(x0 / width)); class D's
    outputs jump by `jump` from class C's. Each class has its own fixed realisations.
    """

    def __init__(self, D=2, K=2, S=40, jump=(2.0, -1.0), width=0.2, seed=0):
        rng = np.random.default_rng(seed)
        self.A = rng.normal(size=(K, D))
        self.jump = np.asarray(jump, float)
        self.B = 0.05 * rng.normal(size=(2, S, K, D))          # (class, S, K, D)
        self.cov = np.diag(np.full(K, 0.01))
        self.width = width
        self.inputs = ParameterSet([Parameter(f"x{i}", lower=-5, upper=5) for i in range(D)])

    def class_predictions(self, X, coverage=None, covariance=True, n_samples=0, rng=0, warn=True):
        from ale.emulator import ClassPrediction
        m, K = X.shape[0], self.A.shape[0]
        p_d = 1.0 / (1.0 + np.exp(-X[:, 0] / self.width))
        base = X @ self.A.T
        mean = np.stack([base, base + self.jump], axis=1)                       # (m, 2, K)
        samples = None
        if n_samples:
            samples = mean[None] + np.einsum("cskd,md->smck", self.B[:, :n_samples], X)
        return ClassPrediction(classes=("C", "D"), output_names=tuple(f"y{k}" for k in range(K)),
                               probabilities=np.stack([1 - p_d, p_d], axis=1), kept=np.ones((m, 2), bool),
                               mean=mean, std=np.broadcast_to(np.sqrt(np.diag(self.cov)), (m, 2, K)).copy(),
                               covariance=np.broadcast_to(self.cov, (m, 2, K, K)).copy(), samples=samples,
                               has_component=np.ones(m, bool), combination=np.array([{}] * m, dtype=object))


def _normal_logpdf(y, f, var):
    return float(np.sum(-0.5 * ((y - f) ** 2 / var + np.log(var) + math.log(2 * math.pi))))


class TestSeveralClasses:
    """Each object's output is one class's function (probability w_c), not a blend of them [NR-46]."""

    def setup(self, J=3, seed=4):
        em = TwoPhaseEmulator()
        rng = np.random.default_rng(seed)
        X = rng.uniform(-0.4, 0.4, size=(2, J, 2))             # (n points, J objects, D): near the boundary
        pred = predictions(em, X, True, 40, 0)
        y = rng.normal(size=(J, 2))
        sig = np.full((J, 2), 0.1)
        return em, X, pred, y, sig

    def test_object_covariance_is_the_mixture_covariance(self):
        em, X, pred, y, sig = self.setup()
        S = pred["dev"].shape[0]
        for i in range(2):
            for j in range(3):
                w, mc, dc = pred["w"][i, j], pred["mean_c"][i, j], pred["dev_c"][:, i, j]
                mu = w @ mc
                want = sum(w[c] * (dc[:, c].T @ dc[:, c] / (S - 1) + np.outer(mc[c] - mu, mc[c] - mu)) for c in range(2))
                d = pred["dev"][:, i, j]
                got = d.T @ d / (S - 1) + pred["within_fix"][i, j]
                np.testing.assert_allclose(got, want, atol=1e-12)
                np.testing.assert_allclose(mu, pred["mean"][i, j], atol=1e-12)

    def test_average_and_realisation_are_class_mixtures(self):
        em, X, pred, y, sig = self.setup()
        S = pred["dev"].shape[0]
        for i in range(2):
            per_s = []
            for s in range(S):
                total = 0.0
                for j in range(3):
                    terms = [math.log(pred["w"][i, j, c]) + _normal_logpdf(y[j], pred["mean_c"][i, j, c] +
                                                                          pred["dev_c"][s, i, j, c], sig[j] ** 2)
                             for c in range(2)]
                    total += np.logaddexp(*terms)
                per_s.append(total)
            per_s = np.array(per_s)
            assert ll_realisation(pred, y, sig, 5)[i] == pytest.approx(per_s[5], abs=1e-9)
            want = np.logaddexp.reduce(per_s) - math.log(S)
            assert ll_average(pred, y, sig)[i] == pytest.approx(want, abs=1e-9)

    def test_latent_is_a_class_mixture(self):
        em, X, pred, y, sig = self.setup()
        S = pred["dev"].shape[0]
        W = np.random.default_rng(0).normal(size=(S, 2)) / math.sqrt(S - 1)
        z = np.array([[0.3, -0.7], [1.1, 0.2]])
        got = ll_latent(pred, y, sig, z, W)
        for i in range(2):
            total = 0.0
            for j in range(3):
                terms = []
                for c in range(2):
                    dc = pred["dev_c"][:, i, j, c]                   # (S, K)
                    phi = W.T @ dc                                    # (R, K)
                    left = np.maximum((dc ** 2).sum(0) / (S - 1) - (phi ** 2).sum(0), 0.0)
                    f = pred["mean_c"][i, j, c] + z[i] @ phi
                    terms.append(math.log(pred["w"][i, j, c]) + _normal_logpdf(y[j], f, sig[j] ** 2 + left))
                total += np.logaddexp(*terms)
            assert got[i] == pytest.approx(total, abs=1e-9)

    def test_joint_equals_one_dense_block(self):
        em, X, pred, y, sig = self.setup()
        np.testing.assert_allclose(ll_joint(pred, y, sig), ll_block(pred, y, sig, [np.arange(3)]), atol=1e-8)

    def test_no_penalty_beyond_the_class_probability_at_a_jump(self):
        """
        Data from class D at the boundary (w_D = 1/2): the likelihood is ln 2 below its value with
        w_D = 1, as for a mixture, not lower by the jump (the old blend: (jump/2)^2 / (2 sig^2) ~ 200).
        """
        em = TwoPhaseEmulator(jump=(2.0, -1.0), width=0.2)
        sig = np.full((1, 2), 0.05)
        pred = predictions(em, np.array([[[0.0, 0.3]]]), True, 40, 0)
        assert pred["w"][0, 0, 1] == pytest.approx(0.5)
        y = pred["mean_c"][0, :, 1]                              # class D's mean output, (1, K)
        only_d = dict(pred, w=np.array([[[0.0, 1.0]]]))
        for ll in (lambda p: ll_average(p, y, sig), lambda p: ll_realisation(p, y, sig, 0),
                   lambda p: ll_latent(p, y, sig, np.zeros((1, 2)), np.eye(40)[:, :2] / math.sqrt(39))):
            assert ll(only_d)[0] - ll(pred)[0] == pytest.approx(math.log(2), abs=0.01)

    def test_one_class_has_no_correction(self):
        pred = predictions(FakeEmulator(), np.random.default_rng(0).uniform(-1, 1, (2, 3, 2)), True, 8, 0)
        assert "within_fix" not in pred
        np.testing.assert_array_equal(pred["dev_c"][..., 0, :], pred["dev"])

    def test_model_runs_with_several_classes(self):
        em = TwoPhaseEmulator()
        y = np.random.default_rng(2).normal(size=(4, 2))
        for method in METHODS:
            model = HierarchicalModel(em, observations(y, np.full((4, 2), 0.2)),
                                      objects=ParameterSet([Parameter("x0", lower=-1, upper=1),
                                                            Parameter("x1", lower=-1, upper=1)]),
                                      method=method, n_realisations=40, realisation=1 if method == "realisation" else None,
                                      latent_R=2, latent_reference=50, latent_rng=1)
            ll = model.log_likelihood(model.from_unit(np.random.default_rng(3).random((5, model.n_dim))))
            assert ll.shape == (5,) and np.all(np.isfinite(ll))
