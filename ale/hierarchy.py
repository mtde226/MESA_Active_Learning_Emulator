"""
Shared parameters across objects: inference for many observed objects whose
emulator inputs depend on parameters at three levels.

* population: shared by every object (e.g. the coefficients of a global rule,
  a helium-enrichment law),
* group: shared by the objects of one group (e.g. a cluster's or a binary's
  age, [Fe/H], Y, distance, extinction),
* object: each object's own parameters (e.g. a star's mass, or its offset
  from its group's value).

Each level is an ordinary ParameterSet, so every registered prior is
available. A group or object can have its own priors (pass one ParameterSet
per group or per object, with the same names): for example each cluster's
measured [Fe/H] as the Gaussian prior of its group's [Fe/H]. A measurement of a
shared quantity enters once, through its group's prior, however many objects
share it.

Each emulator input is either a parameter of the same name (passed through) or
derived by a function whose argument names are parameters at any level,
per-object constants, or other emulator inputs:

    def Z(feh_cluster, dfeh, Z_sun=0.0134):
        return Z_sun * 10 ** (feh_cluster + dfeh)

    def Y(Z, Y_p, dYdZ):                     # uses the derived input Z
        return Y_p + dYdZ * Z

    model = HierarchicalModel(
        emulator, observations,
        objects=ParameterSet([mass, dfeh]),                  # per star
        group=[ParameterSet([age_k, feh_k]) for k in ...],   # per cluster, each with its own priors
        groups=cluster_of_each_star,                         # group index of each observed object
        population=ParameterSet([Y_p, dYdZ]),
        inputs={"Z": Z, "Y": Y}, method="joint")

Functions receive one array per argument, shaped (n_points, n_objects), and
must return an array of that shape. For HMC they also receive PyTorch tensors,
so write them with operations that work on both; array_module(x) gives numpy
or torch for x.

Optional hierarchical priors: group_conditional (arguments: population and
group parameters; evaluated for every group) and object_conditional (arguments:
any parameters and constants; evaluated for every object) return log densities
added to the parameters' own priors, e.g. a cluster's age drawn from a
population distribution whose mean and width are population parameters.

Emulator error (one method per model, as in the toy suite [NR-46]):

* independent: each object N(y; mu, Sigma_obs + Sigma_em), objects independent;
* block: objects correlated within a group, from the coherent realisations;
* joint: all objects correlated (low-rank covariance from the realisations,
  Woodbury identity);
* average: the likelihood averaged over the realisations, each realisation one
  whole function shared by all objects;
* realisation: one realisation s as the emulator (run once per realisation and
  pool the posteriors);
* latent: R latent coefficients (standard normal, added to the parameters)
  scale the leading error shapes of the realisations; the leftover variance is
  added per object.

The realisations are coherent and shared by every object: realisation s is one
fixed function of the inputs, set by `seed` (NR-40).

Sampling is in the unit box of all parameters (from_unit / to_unit), as for the
samplers in ale.active.samplers: log_prob for StretchSampler, log_parts for
ParallelTempering and SMC, log_prob_and_grad for HMCSampler. Every parameter
must be continuous.
"""

from __future__ import annotations

import inspect
import math
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from .gaussian import LOG2PI, array_module, logpdf_diag, logpdf_full
from .parameter import Parameter
from .parameter_set import ParameterSet
METHODS = ("independent", "block", "joint", "average", "realisation", "latent")
NEEDS_REALISATIONS = ("block", "joint", "average", "realisation", "latent")
#: Bounds of the latent coefficients (standard normal prior inside them).
LATENT_BOUND = 6.0
#: Finite-difference step (unit-box coordinates) for the gradient of the parameters' own priors.
PRIOR_STEP = 1e-6
#: Priors flat in the unit box (each parameter's own spacing), whose gradient is zero.
FLAT_PRIORS = ("uniform", "log-uniform")


def _arguments(func: Callable, label: str):
    """(names of the arguments without defaults, {name: default} of those with defaults)."""
    if not callable(func):
        raise TypeError(f"{label} is not callable.")
    required, defaults = [], {}
    for arg in inspect.signature(func).parameters.values():
        if arg.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise TypeError(f"{label} takes *args or **kwargs; name each argument it needs.")
        if arg.default is inspect.Parameter.empty:
            required.append(arg.name)
        else:
            defaults[arg.name] = arg.default
    return required, defaults


def _as_sets(spec, count: int, label: str):
    """A ParameterSet (or None) used for every member, or one per member; checked to share names."""
    if spec is None:
        return None, ()
    sets = [spec] * count if isinstance(spec, ParameterSet) else list(spec)
    if len(sets) != count:
        raise ValueError(f"{label}: give one ParameterSet, or one per member ({count}).")
    names = sets[0].names
    for s in sets:
        if not isinstance(s, ParameterSet):
            raise TypeError(f"{label}: expected ParameterSet objects.")
        if s.names != names:
            raise ValueError(f"{label}: every ParameterSet needs the same parameters in the same order.")
        for p in s:
            if p.kind != "continuous":
                raise ValueError(f"{label}: parameter '{p.name}' is {p.kind}; every parameter must be continuous.")
    return sets, names


def _from_unit_torch(u, lower, upper, log_space):
    """Parameter.from_unit for continuous parameters, as tensors (u (m, d); lower, upper, log_space (d,))."""
    import torch
    lo = torch.as_tensor(lower, dtype=u.dtype)
    hi = torch.as_tensor(upper, dtype=u.dtype)
    lin = lo + u * (hi - lo)
    if not np.any(log_space):
        return lin
    safe_lo = torch.where(torch.as_tensor(log_space), lo, torch.ones_like(lo))
    safe_hi = torch.where(torch.as_tensor(log_space), hi, torch.ones_like(hi))
    geo = safe_lo * (safe_hi / safe_lo) ** u
    return torch.where(torch.as_tensor(log_space)[None], geo, lin)


# ----------------------------------------------------------------------
# Likelihoods (numpy and torch versions line for line). pred: mean (n, J, K),
# cov (n, J, K, K), dev (S, n, J, K) deviations of the realisations from their mean.
# ----------------------------------------------------------------------

def _eye(xp, k, like):
    return np.eye(k) if xp is np else xp.eye(k, dtype=like.dtype)


def ll_independent(pred, y, sig):
    xp = array_module(pred["mean"])
    var = sig ** 2
    cov = pred["cov"] + _eye(xp, y.shape[1], pred["mean"])[None, None] * var[None, :, None, :]
    return logpdf_full(y[None] - pred["mean"], cov).sum(1)


def ll_block(pred, y, sig, blocks):
    xp = array_module(pred["mean"])
    total = 0.0
    S, n = pred["dev"].shape[:2]
    for objects in blocks:
        objects = list(objects)
        d = pred["dev"][:, :, objects, :].reshape(S, n, -1)
        cov = xp.einsum("snp,snq->npq", d, d) / (S - 1)
        var = (sig[objects] ** 2).reshape(-1)
        cov = cov + (np.diag(var) if xp is np else xp.diag(var))[None]
        r = (y[objects][None] - pred["mean"][:, objects]).reshape(n, -1)
        total = total + logpdf_full(r, cov)
    return total


def ll_joint(pred, y, sig):
    xp = array_module(pred["mean"])
    S, n = pred["dev"].shape[:2]
    flat = pred["dev"].reshape(S, n, -1)
    U = (np.moveaxis(flat, 0, -1) if xp is np else xp.movedim(flat, 0, -1)) / math.sqrt(S - 1)   # (n, P, S)
    d = (sig ** 2).reshape(-1)
    r = (y[None] - pred["mean"]).reshape(n, -1)
    Ud = U / d[None, :, None]
    A = _eye(xp, S, U)[None] + xp.einsum("nps,npt->nst", U, Ud)
    b = xp.einsum("nps,np->ns", Ud, r)
    L = xp.linalg.cholesky(A)
    if xp is np:
        c = np.linalg.solve(L, b[..., None])[..., 0]
        diag = np.diagonal(L, axis1=1, axis2=2)
    else:
        c = xp.linalg.solve_triangular(L, b.unsqueeze(-1), upper=False).squeeze(-1)
        diag = xp.diagonal(L, dim1=1, dim2=2)
    quad = (r ** 2 / d).sum(1) - (c ** 2).sum(1)
    logdet = xp.log(d).sum() + 2 * xp.log(diag).sum(1)
    return -0.5 * (quad + logdet + r.shape[1] * LOG2PI)


def ll_average(pred, y, sig):
    xp = array_module(pred["mean"])
    f = pred["mean"][None] + pred["dev"]
    ll = logpdf_diag(y[None, None] - f, (sig ** 2)[None, None]).sum(2)     # (S, n)
    if xp is np:
        m = ll.max(0)
        return m + np.log(np.mean(np.exp(ll - m), 0))
    return xp.logsumexp(ll, dim=0) - math.log(ll.shape[0])


def ll_realisation(pred, y, sig, s):
    f = pred["mean"] + pred["dev"][s]
    return logpdf_diag(y[None] - f, (sig ** 2)[None]).sum(1)


def latent_parts(dev, w):
    """Error shapes phi (R, n, J, K) and the leftover variance (n, J, K) they do not capture."""
    xp = array_module(dev)
    S = dev.shape[0]
    w = w if xp is np else xp.as_tensor(w, dtype=dev.dtype)
    phi = xp.einsum("sr,snik->rnik", w, dev)
    total = (dev ** 2).sum(0) / (S - 1)
    left = total - (phi ** 2).sum(0)
    return phi, (np.maximum(left, 0.0) if xp is np else xp.clamp(left, min=0.0))


def ll_latent(pred, y, sig, z, w):
    xp = array_module(pred["mean"])
    phi, resid = latent_parts(pred["dev"], w)
    f = pred["mean"] + xp.einsum("nr,rnik->nik", z, phi)
    return logpdf_diag(y[None] - f, sig[None] ** 2 + resid).sum(1)


def latent_basis(dev_ref, scale, R):
    """
    Weights w (S, R): phi_r = sum_s w[s, r] dev_s are the R leading error shapes of the
    realisations (principal components of the deviations at reference points, each output
    scaled by `scale`). Returns (w, fraction of the scaled variance captured).
    """
    S = dev_ref.shape[0]
    M = (dev_ref / scale).reshape(S, -1)
    M = M[:, np.all(np.isfinite(M), axis=0)]
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    w = U[:, :R] / math.sqrt(S - 1)
    captured = float(np.sum(s[:R] ** 2) / np.sum(s ** 2)) if np.sum(s ** 2) > 0 else 1.0
    return w, captured


# ----------------------------------------------------------------------
# Emulator predictions for many objects
# ----------------------------------------------------------------------

def predictions(emulator, X, realisations: bool = False, n_realisations: int = 100, seed: int = 0,
                coverage: Optional[float] = None) -> dict:
    """
    Class-mixture predictions (Emulator.class_predictions, class_mixture) for inputs X (n, J, D):
    mean (n, J, K), cov (n, J, K, K), and with realisations dev (S, n, J, K), the coherent
    realisations' deviations from their average, each realisation mixed over the classes with
    the same weights. NaN mean where there is no prediction.
    """
    from .emulator import class_mixture
    X = np.asarray(X, float)
    n, J, D = X.shape
    flat = X.reshape(n * J, D)
    cp = emulator.class_predictions(flat, coverage=coverage, covariance=True,
                                    n_samples=n_realisations if realisations else 0, rng=seed, warn=False)
    mix = class_mixture(cp)                          # mean and covariance of the class mixture (NR-41)
    K = mix.mean.shape[1]
    cov = np.where(mix.has_prediction[:, None, None], mix.covariance, 0.0)   # NaN rows: the mean is NaN anyway
    dev = None
    if realisations:
        samples = np.einsum("mc,smck->smk", mix.weights, np.nan_to_num(cp.samples))
        dev = (samples - samples.mean(0, keepdims=True)).reshape(-1, n, J, K)
    return {"mean": mix.mean.reshape(n, J, K), "cov": cov.reshape(n, J, K, K), "dev": dev}


def predictions_torch(emulator, X, realisations: bool = False, n_realisations: int = 100, seed: int = 0,
                      coverage: Optional[float] = None) -> dict:
    """predictions() as tensors with gradients (Emulator.torch_predictions: networks without a classifier)."""
    n, J, D = X.shape
    tp = emulator.torch_predictions(X.reshape(n * J, D), coverage=coverage,
                                    n_samples=n_realisations if realisations else 0, rng=seed)
    K = tp["mean"].shape[1]
    dev = None
    if realisations:
        s = tp["samples"]
        dev = (s - s.mean(dim=0, keepdim=True)).reshape(-1, n, J, K)
    return {"mean": tp["mean"].reshape(n, J, K), "cov": tp["covariance"].reshape(n, J, K, K), "dev": dev}


def latent_weights_at(emulator, X, R: int, scale, n_realisations: int = 100, seed: int = 0,
                      coverage: Optional[float] = None):
    """
    The latent method's basis weights (n_realisations, R) and captured variance fraction, from
    the realisations at reference inputs X (m, D) (draws from the prior, never the
    observations), each output scaled by `scale` (e.g. the median observational error).
    """
    pred = predictions(emulator, np.asarray(X, float)[:, None, :], True, n_realisations, seed, coverage)
    ok = np.all(np.isfinite(pred["mean"][:, 0, :]), axis=1)
    return latent_basis(pred["dev"][:, ok, 0, :], scale, R)


# ----------------------------------------------------------------------
# The model
# ----------------------------------------------------------------------

class HierarchicalModel:
    """
    The posterior of all parameters of many observed objects that share parameters.

    Parameters
    ----------
    emulator : Emulator or None
        Its predictions (class-marginalised) and coherent realisations are used.
        Give None with `simulator` for the exact function (tests, small problems).
    observations : Observations
        One row per object (ale.active.targets.Observations), in object order.
    objects : ParameterSet, sequence of ParameterSet, or None
        Each object's own parameters (one set used for all, or one per object).
    group : ParameterSet, sequence of ParameterSet, or None
        Parameters shared by the objects of a group (one set, or one per group).
    groups : sequence of int, optional
        The group (0 .. n_groups - 1) of each object. Needed with `group`; also sets
        the blocks of the block method (default: all objects one block).
    population : ParameterSet or None
        Parameters shared by every object.
    inputs : dict, optional
        Emulator input name -> function deriving it (see the module docstring).
        Inputs not listed are parameters of the same name.
    constants : dict, optional
        Name -> one value per object, available to the functions (e.g. which member
        of a pair an object is).
    group_conditional, object_conditional : callable, optional
        Extra log densities (hierarchical priors), see the module docstring.
    method : str
        One of METHODS.
    n_realisations : int
        Coherent realisations of the emulator (methods that need them).
    coverage : float or None
        Calibration coverage of the emulator's uncertainty (as in class_predictions).
    seed : int
        Seed of the realisations (fixed: realisation s is one function).
    realisation : int, optional
        The realisation used by the realisation method.
    latent_R, latent_reference, latent_rng, latent_weights, latent_bound :
        Latent method: number of coefficients; the number of prior draws of the objects'
        inputs used to find the error shapes and their random generator, or the basis
        weights (n_realisations, latent_R) themselves (e.g. from latent_weights_at); and the
        box of the coefficients (standard normal prior inside +- latent_bound).
    simulator, simulator_torch, input_set :
        Exact mode (emulator None): functions from inputs (m, D) to transformed outputs
        (m, K), numpy and optionally torch, and the ParameterSet of the inputs (bounds
        and order). Only the independent method (no emulator error).
    """

    def __init__(self, emulator, observations, objects=None, group=None, groups: Optional[Sequence[int]] = None,
                 population: Optional[ParameterSet] = None, inputs: Optional[Dict[str, Callable]] = None,
                 constants: Optional[Dict[str, Sequence[float]]] = None,
                 group_conditional: Optional[Callable] = None, object_conditional: Optional[Callable] = None,
                 method: str = "independent", n_realisations: int = 100, coverage: Optional[float] = None,
                 seed: int = 0, realisation: Optional[int] = None, latent_R: int = 3,
                 latent_reference: int = 200, latent_rng=None, latent_weights=None,
                 latent_bound: float = LATENT_BOUND, simulator: Optional[Callable] = None,
                 simulator_torch: Optional[Callable] = None, input_set: Optional[ParameterSet] = None):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}.")
        self.emulator, self.method = emulator, method
        if emulator is None:
            if simulator is None or input_set is None:
                raise ValueError("Without an emulator, give simulator and input_set.")
            if method != "independent":
                raise ValueError("The exact function has no emulator error: use method='independent'.")
            self.input_set = input_set
        else:
            self.input_set = emulator.inputs
        self.simulator, self.simulator_torch = simulator, simulator_torch
        for p in self.input_set:
            if p.kind != "continuous":
                raise ValueError(f"Emulator input '{p.name}' is {p.kind}; only continuous inputs are supported.")
        self.y = np.asarray(observations.values, float)
        self.sig = np.asarray(observations.sigma, float)
        J = self.y.shape[0]
        self.n_objects = J

        # groups
        if groups is None:
            if group is not None:
                raise ValueError("Give groups (the group of each object) with group parameters.")
            self.groups = np.zeros(J, dtype=int)
        else:
            self.groups = np.asarray(groups, dtype=int)
            if self.groups.shape != (J,):
                raise ValueError(f"groups needs one entry per object ({J}).")
        G = int(self.groups.max()) + 1
        if set(self.groups.tolist()) != set(range(G)):
            raise ValueError("groups must use every index 0 .. n_groups - 1.")
        self.n_groups = G
        self.blocks = [np.flatnonzero(self.groups == g) for g in range(G)]

        # levels
        self.population = population
        if population is not None:
            _as_sets(population, 1, "population")
        self.group_sets, self.group_names = _as_sets(group, G, "group")
        self.object_sets, self.object_names = _as_sets(objects, J, "objects")
        self.population_names = tuple(population.names) if population is not None else ()
        latent = None
        if method == "latent":
            latent = ParameterSet([Parameter(f"latent_{r}", lower=-latent_bound, upper=latent_bound,
                                             prior="gaussian", prior_kwargs={"central_value": 0.0, "central_err": 1.0})
                                   for r in range(latent_R)])
        self.latent = latent
        self.constants = {k: np.asarray(v, float) for k, v in (constants or {}).items()}
        for k, v in self.constants.items():
            if v.shape != (J,):
                raise ValueError(f"Constant '{k}' needs one value per object ({J}).")
        all_names = list(self.population_names) + list(self.group_names) + list(self.object_names) + list(self.constants)
        if len(set(all_names)) != len(all_names):
            raise ValueError("Parameter and constant names must be unique across the levels.")

        # the flat parameter vector: population, group 0..G-1, object 0..J-1, latent
        blocks, names, offset = [], [], 0

        def add(pset, label_suffix, kind, index):
            nonlocal offset
            n = len(pset)
            blocks.append((pset, slice(offset, offset + n), kind, index))
            names.extend(p.name + label_suffix for p in pset)
            offset += n

        if population is not None:
            add(population, "", "population", None)
        for g in range(G if self.group_sets else 0):
            add(self.group_sets[g], f"[{g}]", "group", g)
        for j in range(J if self.object_sets else 0):
            add(self.object_sets[j], f"[{j}]", "object", j)
        if latent is not None:
            add(latent, "", "latent", None)
        self._blocks, self.names, self.n_dim = blocks, tuple(names), offset
        params = [p for pset, *_ in blocks for p in pset]
        self._lower = np.array([p.lower for p in params], float)
        self._upper = np.array([p.upper for p in params], float)
        self._log_space = np.array([bool(p.log_space) for p in params])
        self._params = params

        # inputs: pass-through or derived, resolved in dependency order
        inputs = dict(inputs or {})
        unknown = [k for k in inputs if k not in self.input_set.names]
        if unknown:
            raise ValueError(f"inputs names {unknown}, which are not emulator inputs {list(self.input_set.names)}.")
        known = set(all_names)
        self._input_plan = []
        pending = {}
        for name in self.input_set.names:
            if name in inputs:
                req, defaults = _arguments(inputs[name], f"The function for input '{name}'")
                pending[name] = (inputs[name], req, defaults)
            elif name in known:
                self._input_plan.append((name, None, (name,), {}))
            else:
                raise ValueError(f"Emulator input '{name}' is neither a parameter nor given in inputs.")
        available = known | {n for n, *_ in self._input_plan}
        while pending:
            ready = [n for n, (f, req, d) in pending.items() if all(a in available for a in req)]
            if not ready:
                missing = {n: [a for a in req if a not in available] for n, (f, req, d) in pending.items()}
                raise ValueError(f"Cannot resolve the arguments of the input functions: {missing} "
                                 "(not parameters, constants or other inputs, or a cycle).")
            for n in ready:
                f, req, defaults = pending.pop(n)
                use = {k: v for k, v in defaults.items() if k not in available}
                self._input_plan.append((n, f, tuple(req) + tuple(k for k in defaults if k in available), use))
                available.add(n)

        self.group_conditional, self.object_conditional = group_conditional, object_conditional
        self._group_cond = self._conditional_plan(group_conditional, set(self.population_names) | set(self.group_names),
                                                  "group_conditional")
        self._object_cond = self._conditional_plan(object_conditional, set(all_names), "object_conditional")

        # emulator settings
        self.n_realisations, self.coverage, self.seed = int(n_realisations), coverage, int(seed)
        if method in NEEDS_REALISATIONS and self.n_realisations < 2:
            raise ValueError("This method needs at least 2 realisations.")
        if method == "realisation":
            if realisation is None or not 0 <= realisation < self.n_realisations:
                raise ValueError("The realisation method needs realisation in 0 .. n_realisations - 1.")
        self.realisation = realisation
        self.latent_weights, self.latent_captured = None, None
        if method == "latent":
            if latent_weights is not None:
                w = np.asarray(latent_weights, float)
                if w.shape != (self.n_realisations, latent_R):
                    raise ValueError(f"latent_weights must have shape {(self.n_realisations, latent_R)}.")
                self.latent_weights = w
            else:
                self.latent_weights, self.latent_captured = self._find_latent_weights(latent_reference, latent_rng)

    # ------------------------------------------------------------------
    @staticmethod
    def _conditional_plan(func, allowed, label):
        if func is None:
            return None
        req, defaults = _arguments(func, label)
        bad = [a for a in req if a not in allowed]
        if bad:
            raise ValueError(f"{label} takes {bad}, which are not among {sorted(allowed)}.")
        return func, tuple(req) + tuple(k for k in defaults if k in allowed)

    @property
    def differentiable(self) -> bool:
        """True if log_prob_and_grad (HMC) works: simulator_torch in exact mode, or differentiable predictions."""
        if self.emulator is None:
            return self.simulator_torch is not None
        try:
            import torch
            mid = torch.tensor([[0.5 * (p.lower + p.upper) for p in self.input_set]], dtype=torch.float64)
            self.emulator.torch_predictions(mid)
            return True
        except (TypeError, NotImplementedError, ImportError, AttributeError):
            return False

    # ------------------------------------------------------------------
    # Coordinates
    # ------------------------------------------------------------------
    def from_unit(self, unit) -> np.ndarray:
        """Unit-box coordinates (n, n_dim) -> parameter values (n, n_dim) (each parameter in its own spacing)."""
        u = np.atleast_2d(np.asarray(unit, float))
        out = np.empty_like(u)
        for pset, sl, *_ in self._blocks:
            out[:, sl] = pset.from_unit(u[:, sl])
        return out

    def to_unit(self, values) -> np.ndarray:
        v = np.atleast_2d(np.asarray(values, float))
        out = np.empty_like(v)
        for pset, sl, *_ in self._blocks:
            out[:, sl] = pset.to_unit(v[:, sl])
        return out

    def sample_prior_unit(self, n: int, rng=None) -> np.ndarray:
        """n points in the unit box drawn from the parameters' own priors (conditionals and validity not applied)."""
        rng = np.random.default_rng(rng)
        out = np.empty((n, self.n_dim))
        for pset, sl, *_ in self._blocks:
            out[:, sl] = pset.to_unit(pset.sample(n, rng=rng))
        return out

    def split(self, values) -> dict:
        """The levels of values (n, n_dim): population (n, P), group (n, G, Pg), object (n, J, Po), latent (n, R)."""
        n = values.shape[0]
        P, Pg, Po = len(self.population_names), len(self.group_names), len(self.object_names)
        G, J = self.n_groups, self.n_objects
        start_g = P
        start_o = P + (G * Pg if self.group_sets else 0)
        start_l = start_o + (J * Po if self.object_sets else 0)
        out = {"population": values[:, :P],
               "group": values[:, start_g:start_g + G * Pg].reshape(n, G, Pg) if Pg else None,
               "object": values[:, start_o:start_o + J * Po].reshape(n, J, Po) if Po else None,
               "latent": values[:, start_l:] if self.latent is not None else None}
        return out

    def _columns(self, values) -> dict:
        """Name -> (n, J) array of every parameter and constant, as seen by each object."""
        xp = array_module(values)
        parts = self.split(values)
        n, J = values.shape[0], self.n_objects
        cols = {}
        for i, name in enumerate(self.population_names):
            cols[name] = parts["population"][:, i:i + 1].expand(n, J) if xp is not np else \
                np.broadcast_to(parts["population"][:, i:i + 1], (n, J))
        idx = self.groups if xp is np else xp.as_tensor(self.groups)
        for i, name in enumerate(self.group_names):
            cols[name] = parts["group"][:, idx, i]
        for i, name in enumerate(self.object_names):
            cols[name] = parts["object"][:, :, i]
        for name, v in self.constants.items():
            c = v if xp is np else xp.as_tensor(v, dtype=values.dtype)
            cols[name] = (np.broadcast_to(c[None], (n, J)) if xp is np else c[None].expand(n, J))
        return cols

    def object_inputs(self, values):
        """Each object's emulator inputs (n, J, D) in the emulator's input order (numpy or torch, as values)."""
        xp = array_module(values)
        cols = self._columns(values)
        for name, func, args, defaults in self._input_plan:
            if func is None:
                cols[name] = cols[args[0]]
            else:
                cols[name] = func(**{a: cols[a] for a in args}, **defaults)
        order = [cols[name] for name in self.input_set.names]
        return np.stack(order, axis=-1) if xp is np else xp.stack(order, dim=-1)

    # ------------------------------------------------------------------
    # Priors
    # ------------------------------------------------------------------
    def _own_log_prior(self, values) -> np.ndarray:
        """Sum of every parameter's own prior (n,)."""
        total = np.zeros(values.shape[0])
        same_groups = self.group_sets and all(s is self.group_sets[0] for s in self.group_sets)
        same_objects = self.object_sets and all(s is self.object_sets[0] for s in self.object_sets)
        done = set()
        for pset, sl, kind, index in self._blocks:
            if (kind == "group" and same_groups) or (kind == "object" and same_objects):
                if kind in done:
                    continue
                done.add(kind)
                part = self.split(values)[kind]                        # (n, M, p)
                lp = np.asarray(pset.log_prior(part.reshape(-1, part.shape[2])), float)
                total += lp.reshape(part.shape[0], part.shape[1]).sum(1)
            else:
                total += np.asarray(pset.log_prior(values[:, sl]), float)
        return total

    def _conditionals(self, values):
        """Group and object conditional log densities (n,) (numpy or torch)."""
        xp = array_module(values)
        total = 0.0
        if self._group_cond is not None:
            func, args = self._group_cond
            parts = self.split(values)
            n, G = values.shape[0], self.n_groups
            cols = {}
            for i, name in enumerate(self.population_names):
                c = parts["population"][:, i:i + 1]
                cols[name] = np.broadcast_to(c, (n, G)) if xp is np else c.expand(n, G)
            for i, name in enumerate(self.group_names):
                cols[name] = parts["group"][:, :, i]
            total = total + func(**{a: cols[a] for a in args}).sum(1)
        if self._object_cond is not None:
            func, args = self._object_cond
            cols = self._columns(values)
            total = total + func(**{a: cols[a] for a in args}).sum(1)
        return total

    def log_prior(self, values) -> np.ndarray:
        """
        ln prior (n,) of parameter values: the parameters' own priors, the conditionals, and
        -inf where any object's inputs fall outside the emulator's input bounds.
        """
        values = np.atleast_2d(np.asarray(values, float))
        lp = self._own_log_prior(values)
        ok = np.isfinite(lp)
        if ok.any():
            X = self.object_inputs(values[ok])
            inside = np.asarray(self.input_set.contains(X.reshape(-1, X.shape[-1])), bool)
            inside &= np.all(np.isfinite(X.reshape(-1, X.shape[-1])), axis=1)
            good = inside.reshape(X.shape[0], -1).all(1)
            sub = np.where(good, lp[ok], -np.inf)
            if good.any() and (self._group_cond or self._object_cond):
                cond = np.asarray(self._conditionals(values[ok][good]), float)
                sub[good] = sub[good] + cond
            lp[ok] = sub
        return lp

    # ------------------------------------------------------------------
    # Predictions and likelihood
    # ------------------------------------------------------------------
    def _predict(self, X, realisations: bool) -> dict:
        """mean (n, J, K), cov (n, J, K, K), dev (S, n, J, K) or None; numpy."""
        if self.emulator is None:
            n, J, D = X.shape
            mean = np.asarray(self.simulator(X.reshape(n * J, D)), float)
            K = mean.shape[1]
            return {"mean": mean.reshape(n, J, K), "cov": np.zeros((n, J, K, K)), "dev": None}
        return predictions(self.emulator, X, realisations, self.n_realisations, self.seed, self.coverage)

    def _predict_torch(self, X, realisations: bool) -> dict:
        if self.emulator is None:
            if self.simulator_torch is None:
                raise TypeError("Gradients in exact mode need simulator_torch.")
            import torch
            n, J, D = X.shape
            mean = self.simulator_torch(X.reshape(n * J, D))
            K = mean.shape[1]
            return {"mean": mean.reshape(n, J, K), "cov": torch.zeros((n, J, K, K), dtype=mean.dtype), "dev": None}
        return predictions_torch(self.emulator, X, realisations, self.n_realisations, self.seed, self.coverage)

    def _likelihood(self, pred, values):
        xp = array_module(pred["mean"])
        y = self.y if xp is np else xp.as_tensor(self.y, dtype=pred["mean"].dtype)
        sig = self.sig if xp is np else xp.as_tensor(self.sig, dtype=pred["mean"].dtype)
        m = self.method
        if m == "independent":
            return ll_independent(pred, y, sig)
        if m == "block":
            return ll_block(pred, y, sig, self.blocks)
        if m == "joint":
            return ll_joint(pred, y, sig)
        if m == "average":
            return ll_average(pred, y, sig)
        if m == "realisation":
            return ll_realisation(pred, y, sig, self.realisation)
        return ll_latent(pred, y, sig, self.split(values)["latent"], self.latent_weights)

    def log_likelihood(self, values) -> np.ndarray:
        """ln likelihood (n,) of parameter values (-inf where the emulator has no prediction)."""
        values = np.atleast_2d(np.asarray(values, float))
        pred = self._predict(self.object_inputs(values), self.method in NEEDS_REALISATIONS)
        ll = np.asarray(self._likelihood(pred, values), float)
        ok = np.all(np.isfinite(pred["mean"].reshape(values.shape[0], -1)), axis=1)
        return np.where(ok & ~np.isnan(ll), ll, -np.inf)

    # ------------------------------------------------------------------
    # Targets for the samplers (unit-box coordinates)
    # ------------------------------------------------------------------
    def log_parts(self, unit):
        """(ln prior, ln likelihood), each (n,), at unit-box points: for ParallelTempering and SMC."""
        values = self.from_unit(unit)
        lp = self.log_prior(values)
        ll = np.full(values.shape[0], -np.inf)
        ok = np.isfinite(lp)
        if ok.any():
            ll[ok] = self.log_likelihood(values[ok])
        return lp, ll

    def log_prob(self, unit) -> np.ndarray:
        """ln posterior (n,) (up to a constant) at unit-box points: for StretchSampler."""
        lp, ll = self.log_parts(unit)
        return lp + ll

    def _own_prior_gradient(self, unit) -> np.ndarray:
        """Gradient (n, n_dim) of the parameters' own priors in unit-box coordinates (central differences)."""
        grad = np.zeros_like(unit)
        h = PRIOR_STEP
        for j, p in enumerate(self._params):
            if p.prior is None or p.prior in FLAT_PRIORS:
                continue                       # flat in the parameter's own spacing: zero gradient
            u = unit[:, j]
            up, dn = np.minimum(u + h, 1.0), np.maximum(u - h, 0.0)
            f_up = np.asarray(p.log_prior(p.from_unit(up)), float)
            f_dn = np.asarray(p.log_prior(p.from_unit(dn)), float)
            with np.errstate(invalid="ignore"):
                g = (f_up - f_dn) / (up - dn)
            grad[:, j] = np.where(np.isfinite(g), g, 0.0)
        return grad

    def log_prob_and_grad(self, unit):
        """
        (ln posterior (n,), gradient (n, n_dim)) at unit-box points: for HMCSampler. Points
        outside the support are -inf with a zero gradient. Needs differentiable predictions
        (a neural-network emulator without a classifier, or simulator_torch) and input
        functions and conditionals that work on tensors.
        """
        import torch
        unit = np.atleast_2d(np.asarray(unit, float))
        values = self.from_unit(unit)
        lp = self.log_prior(values)                 # includes the conditionals and the input bounds
        grad = np.zeros_like(unit)
        ok = np.isfinite(lp)
        if not ok.any():
            return lp, grad
        own = self._own_log_prior(values[ok])
        ut = torch.tensor(unit[ok], dtype=torch.float64, requires_grad=True)
        th = _from_unit_torch(ut, self._lower, self._upper, self._log_space)
        pred = self._predict_torch(self.object_inputs(th), self.method in NEEDS_REALISATIONS)
        total = self._likelihood(pred, th)
        if self._group_cond is not None or self._object_cond is not None:
            total = total + self._conditionals(th)
        good = torch.isfinite(total)
        if good.any():
            total[good].sum().backward()
        g = ut.grad.numpy() if ut.grad is not None else np.zeros_like(unit[ok])
        good = good.numpy()
        out = np.full(unit.shape[0], -np.inf)
        out[np.flatnonzero(ok)[good]] = own[good] + total.detach().numpy()[good]
        rows = np.flatnonzero(ok)[good]
        grad[rows] = g[good] + self._own_prior_gradient(unit[rows])
        return out, grad

    # ------------------------------------------------------------------
    def _find_latent_weights(self, n_reference, rng):
        """Latent basis from prior draws of the objects' inputs (never from the observations)."""
        rng = np.random.default_rng(rng)
        X = []
        for _ in range(100):
            values = self.from_unit(self.sample_prior_unit(max(n_reference, 10), rng))
            good = np.isfinite(self.log_prior(values))
            if good.any():
                Xi = self.object_inputs(values[good])
                X.append(Xi.reshape(-1, Xi.shape[-1]))
            if sum(len(x) for x in X) >= n_reference:
                break
        if not X:
            raise RuntimeError("Could not draw reference points with valid inputs from the prior.")
        X = np.concatenate(X)[:n_reference]
        return latent_weights_at(self.emulator, X, len(self.latent), np.median(self.sig, axis=0),
                                 self.n_realisations, self.seed, self.coverage)
