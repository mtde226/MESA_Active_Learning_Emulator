"""pytest suite for ale.cmd: populations, Voronoi cells and the CMD likelihoods (toy isochrone emulator)."""

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from ale import Emulator, ModelSpec, Output, OutputSet, Parameter, ParameterSet
from ale.cmd import CMDLikelihood, Gaussian, Population, PowerLaw, Uniform, VoronoiCells

pytestmark = pytest.mark.filterwarnings("ignore::ale.algorithms.EmulatorWarning")

INPUTS = ParameterSet([Parameter("mass", 0.5, 3.0, log_space=True), Parameter("age", 0.1, 1.0)])
OUTPUTS = OutputSet([Output("colour"), Output("mag")])
RF = ModelSpec("random_forest", n_members=1, options={"n_estimators": 20})


def truth(mass, age):
    return 0.5 * (1 - np.log10(mass)) + 0.1 * age, 5 - 4 * np.log10(mass) + 0.3 * age


@pytest.fixture(scope="module")
def emulator():
    rng = np.random.default_rng(0)
    m = np.exp(rng.uniform(np.log(0.5), np.log(3.0), 1500))
    a = rng.uniform(0.1, 1.0, 1500)
    c, g = truth(m, a)
    em = Emulator(INPUTS, OUTPUTS, run_id="run", regressor=RF, classifier=None, component_options={"min_runs": 5},
                  random_state=0)
    em.add_data(pd.DataFrame({"mass": m, "age": a, "colour": c, "mag": g, "run": [f"r{i}" for i in range(1500)]}))
    em.train()
    return em


def population():
    return Population(INPUTS, {"mass": PowerLaw("alpha", 0.5, 3.0), "age": Gaussian("mu_age", 0.15, 0.1, 1.0)})


def observed(alpha=2.35, n=3000, seed=1):
    theta = population().sample({"alpha": alpha, "mu_age": 0.5}, n, rng=seed)
    c, g = truth(theta[:, 0], theta[:, 1])
    return np.column_stack([c, g])


def mags(outputs):
    return np.column_stack([outputs["colour"], outputs["mag"]])


def cells_for(obs):
    rng = np.random.default_rng(2)
    return VoronoiCells(obs[rng.choice(len(obs), 60, replace=False)], (obs[:, 0].min() - 0.1, obs[:, 0].max() + 0.1,
                                                                          obs[:, 1].min() - 0.3, obs[:, 1].max() + 0.3),
                        n_area=200_000)


def test_power_law_and_gaussian_draws():
    pop = population()
    x = pop.sample({"alpha": 2.35, "mu_age": 0.5}, 200_000, rng=0)
    a = 2.35
    expected = ((1 - a) / (2 - a)) * (3.0 ** (2 - a) - 0.5 ** (2 - a)) / (3.0 ** (1 - a) - 0.5 ** (1 - a))
    assert x[:, 0].mean() == pytest.approx(expected, rel=0.01)
    lp = PowerLaw(2.35, 0.5, 3.0).log_density(np.linspace(0.5, 3.0, 20001), {})
    assert np.trapezoid(np.exp(lp), np.linspace(0.5, 3.0, 20001)) == pytest.approx(1.0, rel=1e-4)
    assert Uniform(0, 2).log_density(np.array([1.0, 3.0]), {})[1] == -np.inf


def test_cells_areas_and_counts():
    cells = VoronoiCells(np.array([[0.25, 0.5], [0.75, 0.5]]), (0, 1, 0, 1), n_area=200_000)
    assert cells.areas == pytest.approx([0.5, 0.5], abs=0.01)
    assert list(cells.counts(np.array([[0.1, 0.1], [0.9, 0.9], [2.0, 0.0]]))) == [1, 1]


def test_emulator_error_is_required(emulator):
    obs = observed()
    with pytest.raises(ValueError):
        CMDLikelihood(cells_for(obs), obs, emulator, population(), mags, emulator_error="maybe")


@pytest.mark.parametrize("kind", ["multinomial", "poisson"])
def test_likelihood_peaks_near_truth(emulator, kind):
    obs = observed()
    lik = CMDLikelihood(cells_for(obs), obs, emulator, population(), mags, emulator_error="none", kind=kind,
                        n_stars=40_000, contamination=0.001, total=len(obs))
    alphas = [1.5, 2.35, 3.2]
    ll = [lik.log_likelihood({"alpha": a, "mu_age": 0.5}) for a in alphas]
    assert ll[1] > ll[0] and ll[1] > ll[2]
    assert lik.last_n_eff > 1000


def test_fresh_matches_reweight(emulator):
    obs = observed()
    cells = cells_for(obs)
    kw = dict(emulator_error="none", n_stars=40_000, contamination=None)
    a = CMDLikelihood(cells, obs, emulator, population(), mags, path="reweight", **kw)
    b = CMDLikelihood(cells, obs, emulator, population(), mags, path="fresh", **kw)
    phi = {"alpha": 2.35, "mu_age": 0.5}
    assert np.allclose(a.cell_probabilities(phi)[0], b.cell_probabilities(phi)[0], atol=0.01)


def test_narrow_population_warns(emulator):
    obs = observed()
    narrow = Population(INPUTS, {"mass": PowerLaw("alpha", 0.5, 3.0), "age": Gaussian("mu_age", 0.001, 0.1, 1.0)})
    lik = CMDLikelihood(cells_for(obs), obs, emulator, narrow, mags, emulator_error="none", n_stars=5000)
    with pytest.warns(RuntimeWarning):
        lik.cell_probabilities({"alpha": 2.35, "mu_age": 0.5, "contamination": 0.0})


@pytest.mark.parametrize("treatment", ["marginalise", "plugin"])
@pytest.mark.parametrize("kind", ["multinomial", "poisson"])
def test_emulator_error_treatments(emulator, treatment, kind):
    obs = observed(n=1000)
    lik = CMDLikelihood(cells_for(obs), obs, emulator, population(), mags, emulator_error=treatment, kind=kind,
                        n_stars=10_000, n_realisations=10, total=len(obs),
                        photometric_error=lambda p: np.full(p.shape, 0.02), n_error_draws=3,
                        completeness=lambda p: np.clip(1.5 - 0.1 * p[:, 1], 0, 1))
    phi = {"alpha": 2.35, "mu_age": 0.5, "contamination": 0.01}
    assert np.isfinite(lik.log_likelihood(phi))
    assert np.all(lik.cell_spread(phi) >= 0)
    assert lik.goodness_of_fit(phi) > 0


def test_contamination_fit_bounds(emulator):
    obs = observed(n=500)
    lik = CMDLikelihood(cells_for(obs), obs, emulator, population(), mags, emulator_error="none", n_stars=5000)
    assert lik.log_likelihood({"alpha": 2.35, "mu_age": 0.5, "contamination": 1.5}) == -np.inf


@pytest.fixture(scope="module")
def dropout_emulator():
    # a small MC-dropout network: its realisations depend on the seed (random-forest trees do not)
    rng = np.random.default_rng(4)
    m = np.exp(rng.uniform(np.log(0.5), np.log(3.0), 300))
    a = rng.uniform(0.1, 1.0, 300)
    c, g = truth(m, a)
    nn = ModelSpec("neural_network", n_members=2, options={"hidden": [16], "dropout": 0.2, "max_epochs": 30,
                                                           "device": "cpu"})
    em = Emulator(INPUTS, OUTPUTS, run_id="run", regressor=nn, classifier=None, component_options={"min_runs": 5},
                  random_state=0)
    em.add_data(pd.DataFrame({"mass": m, "age": a, "colour": c, "mag": g, "run": [f"r{i}" for i in range(300)]}))
    em.train()
    return em


@pytest.mark.parametrize("treatment", ["marginalise", "plugin"])
def test_fresh_path_realisations_fixed_across_calls(dropout_emulator, treatment):
    # the same phi gives the same value on every call: the realisations are fixed functions of theta
    obs = observed(n=500)
    lik = CMDLikelihood(cells_for(obs), obs, dropout_emulator, population(), mags, emulator_error=treatment,
                        path="fresh", n_stars=2000, n_realisations=5, contamination=0.01)
    phi = {"alpha": 2.35, "mu_age": 0.5}
    first = lik.log_likelihood(phi)
    lik.log_likelihood({"alpha": 2.0, "mu_age": 0.4})
    assert lik.log_likelihood(phi) == first


@pytest.mark.parametrize("path", ["reweight", "fresh"])
def test_latent_at_zero_equals_none_and_moves_with_z(dropout_emulator, path):
    obs = observed(n=500)
    common = dict(path=path, n_stars=2000, n_realisations=6, contamination=0.01, rng=3)
    base = CMDLikelihood(cells_for(obs), obs, dropout_emulator, population(), mags, emulator_error="none", **common)
    probe = CMDLikelihood(cells_for(obs), obs, dropout_emulator, population(), mags, emulator_error="none", **common)
    ref = population().sample({"alpha": 2.0, "mu_age": 0.5}, 500, rng=5)
    lik0 = CMDLikelihood(cells_for(obs), obs, dropout_emulator, population(), mags, emulator_error="marginalise",
                         **common)
    w, captured = lik0.latent_basis_from(ref, R=2)
    assert w.shape == (6, 2) and 0 < captured <= 1
    lat = CMDLikelihood(cells_for(obs), obs, dropout_emulator, population(), mags, emulator_error="latent",
                        latent_weights=w, **common)
    phi = {"alpha": 2.35, "mu_age": 0.5}
    assert lat.log_likelihood(dict(phi, latent_0=0.0, latent_1=0.0)) == pytest.approx(base.log_likelihood(phi))
    assert lat.log_likelihood(dict(phi, latent_0=2.0, latent_1=-2.0)) != pytest.approx(base.log_likelihood(phi))
    del probe


def test_realisation_method(dropout_emulator):
    obs = observed(n=500)
    common = dict(path="fresh", n_stars=2000, n_realisations=6, contamination=0.01, rng=3)
    phi = {"alpha": 2.35, "mu_age": 0.5}
    values = []
    for s in (0, 1):
        lik = CMDLikelihood(cells_for(obs), obs, dropout_emulator, population(), mags, emulator_error="realisation",
                            realisation=s, **common)
        first = lik.log_likelihood(phi)
        lik.log_likelihood({"alpha": 2.0, "mu_age": 0.4})
        assert np.isfinite(first) and lik.log_likelihood(phi) == first     # a fixed function of theta
        values.append(first)
    assert values[0] != values[1]                                          # different realisations


@pytest.mark.parametrize("options, message", [
    ({"emulator_error": "realisation"}, "realisation in"),
    ({"emulator_error": "realisation", "realisation": 9}, "realisation in"),
    ({"emulator_error": "latent"}, "latent_weights"),
    ({"emulator_error": "latent", "latent_weights": np.zeros((3, 2))}, "shape"),
    ({"emulator_error": "realisation", "realisation": 0, "classes": "marginalised"}, "classes='hard'"),
])
def test_new_method_checks(emulator, options, message):
    obs = observed(n=200)
    with pytest.raises(ValueError, match=message):
        CMDLikelihood(cells_for(obs), obs, emulator, population(), mags, n_stars=500, n_realisations=6, **options)


def _two_populations(em, method, seeds=(11, 11), **kw):
    from ale.cmd import MultiCMDLikelihood
    liks = []
    for k, alpha in enumerate((2.0, 2.6)):
        obs = observed(alpha=alpha, n=400, seed=10 + k)
        liks.append(CMDLikelihood(cells_for(obs), obs, em, population(), mags, emulator_error=method, path="fresh",
                                  n_stars=1500, n_realisations=6, contamination=0.01, rng=k,
                                  realisation_seed=seeds[k], **kw))
    return liks, MultiCMDLikelihood


def test_multi_population_marginalise_is_joint(dropout_emulator):
    liks, Multi = _two_populations(dropout_emulator, "marginalise")
    multi = Multi(liks)
    phis = [{"alpha": 2.0, "mu_age": 0.5}, {"alpha": 2.6, "mu_age": 0.5}]
    per = [lik.log_likelihood_realisations(phi) for lik, phi in zip(liks, phis)]
    from scipy.special import logsumexp
    joint = logsumexp(per[0] + per[1]) - np.log(len(per[0]))       # log mean exp, computed stably
    assert multi.log_likelihood(phis) == pytest.approx(joint)
    separate = sum(lik.log_likelihood(phi) for lik, phi in zip(liks, phis))     # independent errors: different
    assert multi.log_likelihood(phis) != pytest.approx(separate)


def test_multi_population_single_value_methods_add(dropout_emulator):
    liks, Multi = _two_populations(dropout_emulator, "realisation", realisation=2)
    phis = [{"alpha": 2.0, "mu_age": 0.5}, {"alpha": 2.6, "mu_age": 0.5}]
    assert Multi(liks).log_likelihood(phis) == pytest.approx(sum(l.log_likelihood(p) for l, p in zip(liks, phis)))
    single = Multi(liks[:1])
    assert single.log_likelihood(phis[:1]) == pytest.approx(liks[0].log_likelihood(phis[0]))


def test_multi_population_shared_entries_and_checks(dropout_emulator):
    liks, Multi = _two_populations(dropout_emulator, "none")
    phis = [{"alpha": 2.0}, {"alpha": 2.6}]
    out = Multi(liks).log_likelihood(phis, shared={"mu_age": 0.5})
    assert out == pytest.approx(sum(l.log_likelihood(dict(p, mu_age=0.5)) for l, p in zip(liks, phis)))
    with pytest.raises(ValueError, match="one phi per population"):
        Multi(liks).log_likelihood(phis[:1])
    other, _ = _two_populations(dropout_emulator, "none", seeds=(11, 12))
    with pytest.raises(ValueError, match="realisation_seed"):
        Multi(other)


def test_one_unusable_realisation_does_not_cancel_the_average(dropout_emulator):
    # a realisation whose synthetic stars all miss the window has L = 0, not log L = -inf for the average
    obs = observed(n=400)
    lik = CMDLikelihood(cells_for(obs), obs, dropout_emulator, population(), mags, emulator_error="marginalise",
                        path="fresh", n_stars=1500, n_realisations=6, contamination=0.01, rng=3)
    phi = {"alpha": 2.35, "mu_age": 0.5}
    good = lik.log_likelihood_realisations(phi)
    real = lik.cell_probabilities
    def one_bad(p):
        P = real(p).copy()
        P[0] = np.nan
        return P
    lik.cell_probabilities = one_bad
    per = lik.log_likelihood_realisations(phi)
    assert per[0] == -np.inf and np.allclose(per[1:], good[1:])
    from scipy.special import logsumexp
    assert lik.log_likelihood(phi) == pytest.approx(logsumexp(good[1:]) - np.log(6))
