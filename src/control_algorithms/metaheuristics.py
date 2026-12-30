"""Population searches for costs without a usable gradient.

Notebook ``mpc/mpc_pso.ipynb`` derives :func:`particle_swarm`,
``mpc/mpc_cuckoo_search.ipynb`` derives :func:`cuckoo_search` and
``mpc/mpc_differential_evolution.ipynb`` derives :func:`differential_evolution`.
:func:`random_search` is the baseline that any of them has to beat.

The four functions share one signature. ``cost`` receives a whole population,
shape (n_pop, d), and returns one value per row, so it can be vectorized.
``bounds`` has shape (d, 2). ``budget`` is the largest number of cost
evaluations, the fair currency to compare methods. Integer variables are
handled inside ``cost``, which rounds them. A cost that is not finite counts as
infinitely bad.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import gamma, pi, sin

import numpy as np

__all__ = [
    "SearchResult",
    "cuckoo_search",
    "differential_evolution",
    "levy_steps",
    "particle_swarm",
    "random_search",
]

Cost = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class SearchResult:
    """Outcome of a search.

    Attributes
    ----------
    x : np.ndarray, shape (d,)
        Best point evaluated.
    cost : float
    evaluations : int
        Cost evaluations used, at most the budget.
    history : np.ndarray, shape (evaluations,)
        Best cost found after 1, 2, ... evaluations.
    """

    x: np.ndarray
    cost: float
    evaluations: int
    history: np.ndarray


class _Recorder:
    """Evaluates populations and remembers the best point and the history."""

    def __init__(self, cost: Cost, bounds: np.ndarray, budget: int, population: int, smallest: int) -> None:
        bounds = np.asarray(bounds, dtype=float)
        if bounds.ndim != 2 or bounds.shape[1] != 2 or not np.all(np.isfinite(bounds)):
            raise ValueError("bounds must be finite, with shape (d, 2).")
        if np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("each lower bound must be below the upper bound.")
        if population < smallest:
            raise ValueError(f"the population must have at least {smallest} members.")
        if budget < population:
            raise ValueError("the budget does not cover the first population.")
        self.low, self.high, self.budget = bounds[:, 0], bounds[:, 1], budget
        self._cost, self._values = cost, []
        self.used, self.best_cost, self.best = 0, np.inf, self.low.copy()

    def left(self) -> int:
        return self.budget - self.used

    def uniform(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.low + (self.high - self.low) * rng.random((n, self.low.size))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        values = np.asarray(self._cost(x.copy()), dtype=float)
        if values.shape != (x.shape[0],):
            raise ValueError("cost must return one value per row of its argument.")
        values = np.where(np.isfinite(values), values, np.inf)
        i = int(np.argmin(values))
        if values[i] < self.best_cost:
            self.best_cost, self.best = float(values[i]), x[i].copy()
        self._values.append(values.copy())
        self.used += x.shape[0]
        return values

    def result(self) -> SearchResult:
        return SearchResult(self.best, self.best_cost, self.used, np.minimum.accumulate(np.concatenate(self._values)))


def random_search(cost: Cost, bounds: np.ndarray, budget: int, rng: np.random.Generator, population: int = 20) -> SearchResult:
    """Uniform random points: the baseline."""
    run = _Recorder(cost, bounds, budget, population, 1)
    while run.left() > 0:
        run(run.uniform(min(population, run.left()), rng))
    return run.result()


def particle_swarm(
    cost: Cost,
    bounds: np.ndarray,
    budget: int,
    rng: np.random.Generator,
    population: int = 20,
    inertia: float = 0.7298,
    c_personal: float = 1.4962,
    c_global: float = 1.4962,
) -> SearchResult:
    """Particle swarm optimization with a global best.

    ``v = w v + c1 r1 (p - x) + c2 r2 (g - x)`` and ``x = x + v``, with new random
    numbers ``r1``, ``r2`` for each particle and variable. The default constants
    are the constriction values of Clerc and Kennedy (2002). A particle that
    leaves the box is put on its border with zero velocity in that variable.
    """
    run = _Recorder(cost, bounds, budget, population, 1)
    x = run.uniform(population, rng)
    v = np.zeros_like(x)
    personal, personal_cost = x.copy(), run(x)
    while run.left() >= population:
        r1, r2 = rng.random(x.shape), rng.random(x.shape)
        v = inertia * v + c_personal * r1 * (personal - x) + c_global * r2 * (run.best - x)
        moved = x + v
        x = np.clip(moved, run.low, run.high)
        v[moved != x] = 0.0
        values = run(x)
        better = values < personal_cost
        personal[better], personal_cost[better] = x[better], values[better]
    return run.result()


def levy_steps(shape: tuple[int, ...], rng: np.random.Generator, beta: float = 1.5) -> np.ndarray:
    """Heavy-tailed symmetric steps by Mantegna's method, ``P(|s| > t) ~ t^-beta``, ``0 < beta < 2``."""
    if not 0.0 < beta < 2.0:
        raise ValueError("beta must be between 0 and 2.")
    sigma = (gamma(1 + beta) * sin(pi * beta / 2) / (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    return sigma * rng.standard_normal(shape) / np.abs(rng.standard_normal(shape)) ** (1 / beta)


def cuckoo_search(
    cost: Cost,
    bounds: np.ndarray,
    budget: int,
    rng: np.random.Generator,
    population: int = 20,
    discovery: float = 0.25,
    step: float = 0.01,
    beta: float = 1.5,
) -> SearchResult:
    """Cuckoo search (Yang and Deb, 2009).

    Each generation proposes two candidates per nest, and each replaces its nest
    only if it is better:

    * a Levy flight, ``x + step * levy * (x - best)``;
    * a mixing step, ``x + r (x_a - x_b)``, applied to each variable with
      probability ``discovery``, with two other nests drawn at random.
    """
    if not 0.0 <= discovery <= 1.0:
        raise ValueError("discovery must be a probability.")
    run = _Recorder(cost, bounds, budget, population, 2)
    x = run.uniform(population, rng)
    values = run(x)

    def compete(candidate: np.ndarray) -> None:
        candidate = np.clip(candidate, run.low, run.high)
        trial = run(candidate)
        better = trial < values
        x[better], values[better] = candidate[better], trial[better]

    while run.left() >= 2 * population:
        compete(x + step * levy_steps(x.shape, rng, beta) * (x - run.best))
        changed = rng.random(x.shape) < discovery
        difference = x[rng.permutation(population)] - x[rng.permutation(population)]
        compete(x + changed * rng.random((population, 1)) * difference)
    return run.result()


def differential_evolution(
    cost: Cost,
    bounds: np.ndarray,
    budget: int,
    rng: np.random.Generator,
    population: int = 20,
    scale: float = 0.7,
    crossover: float = 0.9,
) -> SearchResult:
    """Differential evolution, scheme rand/1/bin (Storn and Price, 1997).

    The mutant ``x_a + F (x_b - x_c)`` uses three members different from each
    other and from the target. The trial takes each variable from the mutant with
    probability ``crossover``, and at least one always. It replaces the target if
    it is not worse.
    """
    run = _Recorder(cost, bounds, budget, population, 4)
    x = run.uniform(population, rng)
    values = run(x)
    d, target = x.shape[1], np.arange(population)
    while run.left() >= population:
        order = np.argsort(rng.random((population, population - 1)), axis=1)[:, :3]
        a, b, c = (order + (order >= target[:, None])).T                          # skip the target itself
        mutant = x[a] + scale * (x[b] - x[c])
        cross = rng.random(x.shape) < crossover
        cross[target, rng.integers(d, size=population)] = True
        trial = np.clip(np.where(cross, mutant, x), run.low, run.high)
        trial_cost = run(trial)
        better = trial_cost <= values
        x[better], values[better] = trial[better], trial_cost[better]
    return run.result()
