"""
Running a sampler until its chain converges, with a worst-case stop and saved progress.

run_until_converged runs burn-in, then extends the chain (doubling its length each time)
until it passes the convergence test (samplers.convergence: at least tau_multiple
autocorrelation times long, effective sample size at least min_ess, split-R-hat below
max_rhat) or reaches max_steps, whichever comes first; the result says which.

Samplers (ale.active.samplers), all in unit-box coordinates:

* "stretch": StretchSampler on target.log_prob,
* "pt": ParallelTempering on target.log_parts (prior, likelihood),
* "hmc": HMCSampler on target.log_prob_and_grad (needs gradients).

The target is any object with the method the sampler needs, e.g. a
hierarchy.HierarchicalModel. Starting points are given, or drawn by start_points (prior
draws from target.sample_prior_unit, the best by log posterior).

Saved progress: with checkpoint=<file>, every random step of the run (starting points,
blocks of block_steps sampler steps, the straggler moves of burn-in) is kept and saved
every checkpoint_seconds; a run started again with the same file and key replays the
saved steps and carries on, so an interrupted run gives exactly the chain an
uninterrupted one would. The file is removed when the run finishes. The key (any
string, e.g. a hash of the settings) must match, so that progress from different
settings is never reused.
"""

from __future__ import annotations

import os
import pickle
import time
from typing import Callable, Optional, Union

import numpy as np

from .active.samplers import HMCSampler, ParallelTempering, StretchSampler, convergence

SAMPLERS = ("stretch", "pt", "hmc")


class Checkpoint:
    """
    Saved steps of one run. step(fn) runs fn() and keeps its result, or, when the run is
    resuming, returns the result the interrupted attempt saved. Every use of the run's random
    generator must go through step(), so that replaying and then carrying on (the generator
    restored to its state after the last saved step) repeats an uninterrupted run exactly.
    With path None nothing is saved and step(fn) is fn().
    """

    def __init__(self, path: Optional[str], rng: np.random.Generator, key: str = "", every: float = 600.0):
        self.path, self.rng, self.key, self.every = path, rng, str(key), float(every)
        self.saved_seconds = 0.0
        self._done, self._results, self._count = [], [], 0
        self._start = self._last = time.time()
        if path is not None:
            saved = self._load()
            if saved is not None:
                self._done = saved["steps"]
                self._results = list(self._done)
                self._rng_state = saved["rng"]
                self.saved_seconds = float(saved["seconds"])

    def _load(self):
        if not os.path.exists(self.path):
            return None
        try:
            with open(self.path, "rb") as f:
                obj = pickle.load(f)
        except Exception:
            return None
        return obj if isinstance(obj, dict) and obj.get("key") == self.key else None

    def save(self):
        """Write the steps so far (under a temporary name, then renamed, so a killed write leaves the old file)."""
        if self.path is None:
            return
        tmp = f"{self.path}.tmp{os.getpid()}"
        with open(tmp, "wb") as f:
            pickle.dump({"key": self.key, "steps": self._results, "rng": self.rng.bit_generator.state,
                         "seconds": self.seconds}, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, self.path)
        self._last = time.time()

    @property
    def seconds(self) -> float:
        """Time spent on the run, including earlier interrupted attempts."""
        return self.saved_seconds + time.time() - self._start

    def step(self, fn: Callable):
        i = self._count
        self._count += 1
        if i < len(self._done):
            if i == len(self._done) - 1:
                self.rng.bit_generator.state = self._rng_state
            return self._done[i]
        out = fn()
        if self.path is not None:
            self._results.append(out)
            if time.time() - self._last >= self.every:
                self.save()
        return out

    def finish(self):
        if self.path is not None and os.path.exists(self.path):
            os.remove(self.path)


def start_points(target, n: int, rng=None, oversample: int = 1, tries: int = 200) -> np.ndarray:
    """
    n starting points (unit box): n * oversample prior draws (target.sample_prior_unit) with a
    finite log posterior (target.log_prob), of which the n with the highest are kept.
    """
    rng = np.random.default_rng(rng)
    rows, values = [], []
    for _ in range(tries):
        u = target.sample_prior_unit(n * oversample, rng)
        lp = target.log_prob(u)
        ok = np.isfinite(lp)
        rows.extend(u[ok])
        values.extend(lp[ok])
        if len(rows) >= n * oversample:
            break
    if len(rows) < n:
        raise RuntimeError("Could not find starting points with a finite posterior.")
    best = np.argsort(values)[::-1][:n]
    return np.array(rows)[best]


def rescue_stragglers(x, lp, gap: float, rng):
    """
    Walkers more than `gap` below the best log posterior are moved next to randomly chosen good
    walkers. Only between burn-in phases, so the final chain is a valid MCMC run.
    """
    good = np.flatnonzero(lp >= np.max(lp) - gap)
    bad = np.flatnonzero(lp < np.max(lp) - gap)
    if bad.size:
        x = x.copy()
        x[bad] = np.clip(x[rng.choice(good, bad.size)] + 1e-4 * rng.standard_normal((bad.size, x.shape[1])), 0, 1)
    return x, int(bad.size)


def run_until_converged(target, n_dim: int, sampler: str = "stretch", start: Union[np.ndarray, Callable, None] = None,
                        rng=None, *, walkers: Optional[int] = None, walkers_per_dim: int = 4, chains: int = 4,
                        init_oversample: int = 1, burn_steps: int = 2000, burn_phases: int = 1,
                        straggler_gap: float = 20.0, steps: int = 2000, max_steps: int = 100_000,
                        block_steps: int = 500, tau_multiple: float = 50, min_ess: float = 1000,
                        max_rhat: float = 1.01, n_temps: int = 4, n_leapfrog: int = 20, n_warmup: int = 1000,
                        mass: str = "diag", target_accept: float = 0.8, checkpoint: Optional[str] = None,
                        key: str = "", checkpoint_seconds: float = 600.0) -> dict:
    """
    Run a sampler until convergence or max_steps (the worst-case stop).

    Parameters
    ----------
    target : object
        With log_prob (stretch), log_parts (pt) or log_prob_and_grad (hmc), in unit-box
        coordinates; sample_prior_unit as well if start is None.
    n_dim : int
        Number of parameters.
    sampler : {"stretch", "pt", "hmc"}
    start : array (n_walkers or chains, n_dim), callable (n, rng) -> array, or None
        Starting points in the unit box; None draws them with start_points.
    walkers, walkers_per_dim : ensemble size for stretch and pt (default max(walkers_per_dim *
        n_dim, 2 n_dim + 2), made even).
    chains : int
        HMC chains.
    burn_steps, burn_phases, straggler_gap :
        Stretch and pt burn-in: burn_phases runs of burn_steps, with stranded walkers moved
        between phases (rescue_stragglers). HMC burns in during its n_warmup adaptation.
    steps, max_steps :
        Length of the first sampling run, and the longest the kept chain may become (steps
        after burn-in / warmup). The chain is extended until it converges or reaches max_steps.
    block_steps : int
        With a checkpoint, stretch and HMC runs are split into saved blocks of this many steps
        (parallel tempering adapts its ladder within a run, so its runs are not split).
    tau_multiple, min_ess, max_rhat : the convergence test (samplers.convergence).
    n_temps : parallel-tempering temperatures.
    n_leapfrog, n_warmup, mass, target_accept : HMCSampler settings.
    checkpoint, key, checkpoint_seconds : saved progress (see the module docstring).

    Returns
    -------
    dict with
        chain (n_steps, n_walkers, n_dim): the kept chain (unit box; beta = 1 for pt),
        converged (bool), stopped ("converged" or "max_steps"), the convergence diagnostics
        (tau_max, ess, rhat_max, steps, long_enough), sampler, seconds (including interrupted
        attempts), rescued_walkers, and for HMC divergences, step_size and accept_prob.
    """
    if sampler not in SAMPLERS:
        raise ValueError(f"sampler must be one of {SAMPLERS}.")
    if max_steps < 1 or steps < 1:
        raise ValueError("steps and max_steps must be positive.")
    rng = np.random.default_rng(rng)
    cp = Checkpoint(checkpoint, rng, key, checkpoint_seconds)
    test = dict(tau_multiple=tau_multiple, min_ess=min_ess, max_rhat=max_rhat)

    if sampler == "hmc":
        n_start = int(chains)
    else:
        n_start = walkers or max(walkers_per_dim * n_dim, 2 * n_dim + 2)
        n_start += n_start % 2

    def starting():
        if start is None:
            return start_points(target, n_start, rng, init_oversample)
        return np.asarray(start(n_start, rng) if callable(start) else start, float)

    x0 = cp.step(starting)
    if x0.shape != (n_start, n_dim):
        raise ValueError(f"Starting points must have shape {(n_start, n_dim)}; got {x0.shape}.")

    if sampler == "hmc":
        out = _run_hmc(target, n_dim, x0, rng, cp, steps, max_steps, block_steps, test, n_leapfrog, n_warmup,
                       mass, target_accept)
    else:
        out = _run_ensemble(target, n_dim, sampler, x0, rng, cp, burn_steps, burn_phases, straggler_gap, steps,
                            max_steps, block_steps, test, n_temps)
    out.update(sampler=sampler, seconds=cp.seconds)
    cp.finish()
    return out


def _extend(run, last, steps, max_steps, test):
    """Sample from last, doubling the chain until it converges or reaches max_steps."""
    parts, todo = [], min(steps, max_steps)
    while True:
        r, last = run(last, todo)
        parts.append(r)
        chain = np.concatenate([p["chain"] for p in parts])
        diag = convergence(chain, **test)
        if diag["converged"] or chain.shape[0] >= max_steps:
            break
        todo = min(chain.shape[0], max_steps - chain.shape[0])
    diag["stopped"] = "converged" if diag["converged"] else "max_steps"
    return chain, parts, diag


def _run_ensemble(target, d, sampler, x0, rng, cp, burn_steps, burn_phases, gap, steps, max_steps, block, test,
                  n_temps):
    if sampler == "pt":
        s = ParallelTempering(target.log_parts, d, n_temps=n_temps, rng=rng)
    else:
        s = StretchSampler(target.log_prob, d, rng=rng)
    split = cp.path is not None and sampler != "pt"

    def run(x, n):
        """s.run(x, n) as saved steps (blocks for stretch); returns (result, next starting state)."""
        if not split or n <= block:
            out = cp.step(lambda: s.run(x, n))
            if "betas" in out:
                s.betas = out["betas"].copy()       # the ladder as adapted in that run
        else:
            parts, todo = [], n
            while todo > 0:
                m = min(block, todo)
                parts.append(cp.step(lambda x=x, m=m: s.run(x, m)))
                x, todo = parts[-1]["last"], todo - m
            out = {"chain": np.concatenate([p["chain"] for p in parts]),
                   "log_prob": np.concatenate([p["log_prob"] for p in parts]),
                   "last": parts[-1]["last"], "last_log_prob": parts[-1]["last_log_prob"]}
        return out, (out["last_all"] if sampler == "pt" else out["last"])

    last, rescued = x0, 0
    for phase in range(burn_phases):
        burn, _ = run(last, burn_steps)
        x_cold, lp_cold = burn["last"], burn["last_log_prob"]
        if phase < burn_phases - 1:
            x_cold, n_bad = cp.step(lambda: rescue_stragglers(x_cold, lp_cold, gap, rng))
            rescued += n_bad
        last = x_cold if sampler != "pt" else np.concatenate([x_cold[None], burn["last_all"][1:]])
    chain, _, diag = _extend(run, last, steps, max_steps, test)
    diag.update(chain=chain, rescued_walkers=rescued)
    return diag


def _run_hmc(target, d, x0, rng, cp, steps, max_steps, block, test, n_leapfrog, n_warmup, mass, target_accept):
    x0 = np.clip(x0, 1e-9, 1 - 1e-9)                 # HMC starts strictly inside the box
    s = HMCSampler(target.log_prob_and_grad, d, n_leapfrog=n_leapfrog, n_warmup=n_warmup, mass=mass,
                   target_accept=target_accept, rng=rng)
    size = block if cp.path is not None else None

    def run(x, n):
        """s.run(x, n) in saved blocks; the sampler's state is restored after a replayed block."""
        parts, todo = [], n
        while todo > 0:
            m = min(size or todo, todo)
            out, state = cp.step(lambda x=x, m=m: (lambda r: (r, s.state()))(s.run(x, m)))
            s.set_state(state)
            parts.append(out)
            x, todo = out["last"], todo - m
        r = {"chain": np.concatenate([p["chain"] for p in parts]),
             "divergences": sum(float(np.sum(p["divergences"])) for p in parts),
             "accept_prob": float(np.mean([np.mean(p["accept_prob"]) for p in parts]))}
        return r, parts[-1]["last"]

    _, last = run(x0, n_warmup)
    chain, parts, diag = _extend(run, last, steps, max_steps, test)
    diag.update(chain=chain, divergences=int(sum(p["divergences"] for p in parts)), step_size=float(s.step_size),
                accept_prob=float(np.mean([p["accept_prob"] for p in parts])))
    return diag


# ----------------------------------------------------------------------
# Post-inference check of the emulator error (NR-47)
# ----------------------------------------------------------------------

def realisation_check(samples, names=None, ess=None, threshold: float = 0.1, parameters=None) -> dict:
    """
    Whether the emulator's error still moves the posterior: from one posterior per emulator
    realisation (the realisation method, each realisation one plausible true function), the
    scatter of the posterior means across realisations against the posterior width.

    Parameters
    ----------
    samples : sequence of arrays (M_s, d)
        Posterior samples of each realisation's run (physical values).
    names : sequence of str, optional
        Parameter names (default p0, p1, ...).
    ess : sequence of float, optional
        Effective sample size of each run: the Monte Carlo error of each posterior mean
        (sd / sqrt(ESS)) is subtracted from the scatter. Without it, the scatter includes
        that noise (so the check is conservative).
    threshold : float
        Allowed ratio of the emulator scatter to the posterior standard deviation (default 0.1,
        as the f = 0.1 rule for single objects; a choice, not a derived value).
    parameters : sequence of str, optional
        The parameters to check (e.g. only the shared ones); default all.

    Returns
    -------
    See realisation_check_moments (this computes each run's means and standard deviations).
    """
    runs = [np.asarray(s, float) for s in samples]
    if len(runs) < 2:
        raise ValueError("The check needs the posteriors of at least 2 realisations.")
    d = runs[0].shape[1]
    if any(r.ndim != 2 or r.shape[1] != d for r in runs):
        raise ValueError("Every realisation's samples need the same parameters (columns).")
    means = np.array([r.mean(0) for r in runs])
    sds = np.array([r.std(0, ddof=1) for r in runs])
    return realisation_check_moments(means, sds, names, ess, threshold, parameters)


def realisation_check_moments(means, sds, names=None, ess=None, threshold: float = 0.1, parameters=None) -> dict:
    """
    realisation_check from each realisation run's posterior means (S, d) and standard deviations
    (S, d) (e.g. saved summaries, without the samples).

    Returns
    -------
    dict: per parameter {"scatter", "width", "ratio", "passed"}, and "passed" (all of them),
    "n_realisations", "threshold". scatter is the standard deviation of the realisations'
    posterior means (Monte Carlo noise removed if ess is given, floored at 0), width the mean
    of their posterior standard deviations. With S realisations the scatter itself is uncertain
    by about 1 / sqrt(2 (S - 1)) relative.
    """
    means, sds = np.atleast_2d(np.asarray(means, float)), np.atleast_2d(np.asarray(sds, float))
    S, d = means.shape
    if S < 2:
        raise ValueError("The check needs the posteriors of at least 2 realisations.")
    if sds.shape != means.shape:
        raise ValueError("means and sds need the same shape (n_realisations, n_parameters).")
    names = list(names) if names is not None else [f"p{j}" for j in range(d)]
    if len(names) != d:
        raise ValueError(f"names needs {d} entries.")
    var = means.var(0, ddof=1)
    if ess is not None:
        ess = np.asarray(ess, float)
        if ess.shape != (S,):
            raise ValueError("ess needs one entry per realisation.")
        var = np.maximum(var - np.mean(sds ** 2 / ess[:, None], axis=0), 0.0)
    scatter, width = np.sqrt(var), sds.mean(0)
    chosen = names if parameters is None else list(parameters)
    unknown = [p for p in chosen if p not in names]
    if unknown:
        raise ValueError(f"Unknown parameters {unknown}.")
    out = {"n_realisations": S, "threshold": float(threshold)}
    for p in chosen:
        j = names.index(p)
        ratio = float(scatter[j] / width[j]) if width[j] > 0 else float("inf")
        out[p] = {"scatter": float(scatter[j]), "width": float(width[j]), "ratio": ratio,
                  "passed": bool(ratio <= threshold)}
    out["passed"] = all(out[p]["passed"] for p in chosen)
    return out


def posterior_reference(model, values, n: Optional[int] = None, rng=None) -> np.ndarray:
    """
    Emulator inputs (m, n_inputs) of every object at posterior draws `values` (n_draws,
    n_dim) of a HierarchicalModel: where the joint inference evaluates the emulator. Give it
    to Thresholds(reference=...) for further active-learning rounds when realisation_check
    fails. n draws (rows) are kept at random if given.
    """
    X = model.object_inputs(np.atleast_2d(np.asarray(values, float)))
    X = X.reshape(-1, X.shape[-1])
    if n is not None and n < len(X):
        X = X[np.random.default_rng(rng).choice(len(X), int(n), replace=False)]
    return X
