"""Unified optimizer base classes, convergence recorder, and benchmark functions."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

ObjectiveFn = Callable[[NDArray[np.float64]], float]
BoundsType = Sequence[tuple[float, float]]


@dataclass
class ConvergenceHistory:
    """Structured convergence trace recorded at each optimization iteration."""

    iterations: list[int] = field(default_factory=list)
    best_fitness: list[float] = field(default_factory=list)
    mean_fitness: list[float] = field(default_factory=list)
    best_positions: list[NDArray[np.float64]] = field(default_factory=list)
    population_snapshots: list[NDArray[np.float64]] = field(default_factory=list)

    def record(
        self,
        iteration: int,
        best_fit: float,
        mean_fit: float,
        best_pos: NDArray[np.float64],
        population: NDArray[np.float64] | None = None,
    ) -> None:
        """Append one iteration snapshot."""
        self.iterations.append(int(iteration))
        self.best_fitness.append(float(best_fit))
        self.mean_fitness.append(float(mean_fit))
        self.best_positions.append(best_pos.copy())
        if population is not None:
            self.population_snapshots.append(population.copy())

    def to_dataframe(self) -> pd.DataFrame:
        """Export scalar convergence trajectory as a pandas DataFrame."""
        return pd.DataFrame(
            {
                "iteration": self.iterations,
                "best_fitness": self.best_fitness,
                "mean_fitness": self.mean_fitness,
            }
        )


@dataclass
class OptimizationResult:
    """Unified return structure for all heuristic continuous optimizers."""

    algorithm: str
    best_position: NDArray[np.float64]
    best_fitness: float
    history: ConvergenceHistory
    n_evaluations: int
    elapsed_seconds: float
    maximize: bool = False
    metadata: dict[str, object] = field(default_factory=dict)


class BaseHeuristicOptimizer(ABC):
    """Abstract base class defining a consistent API across metaheuristic optimizers."""

    algorithm_name: str = "BaseOptimizer"

    def __init__(self, max_iter: int = 100, seed: int | None = 42) -> None:
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1.")
        self.max_iter = int(max_iter)
        self.seed = seed

    @staticmethod
    def _parse_bounds(bounds: BoundsType) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if len(bounds) == 0:
            raise ValueError("bounds must contain at least one (low, high) pair.")
        lower = np.array([b[0] for b in bounds], dtype=float)
        upper = np.array([b[1] for b in bounds], dtype=float)
        if np.any(lower >= upper):
            raise ValueError("Each bound must satisfy low < high.")
        return lower, upper

    def optimize(
        self,
        objective_fn: ObjectiveFn,
        bounds: BoundsType,
        *,
        maximize: bool = False,
        record_snapshots: bool = False,
    ) -> OptimizationResult:
        """Minimize (or maximize) ``objective_fn`` within box ``bounds``."""
        lower, upper = self._parse_bounds(bounds)
        sign = -1.0 if maximize else 1.0
        eval_counter = [0]

        def wrapped_obj(x: NDArray[np.float64]) -> float:
            eval_counter[0] += 1
            return sign * float(objective_fn(x))

        rng = np.random.default_rng(self.seed)
        t0 = time.perf_counter()
        best_pos, best_internal, history, meta = self._run_optimization(
            wrapped_obj,
            lower,
            upper,
            rng=rng,
            record_snapshots=record_snapshots,
        )
        elapsed = time.perf_counter() - t0

        if maximize:
            best_fit = -best_internal
            history.best_fitness = [-v for v in history.best_fitness]
            history.mean_fitness = [-v for v in history.mean_fitness]
        else:
            best_fit = best_internal

        return OptimizationResult(
            algorithm=self.algorithm_name,
            best_position=best_pos,
            best_fitness=float(best_fit),
            history=history,
            n_evaluations=eval_counter[0],
            elapsed_seconds=elapsed,
            maximize=maximize,
            metadata=meta,
        )

    @abstractmethod
    def _run_optimization(
        self,
        objective_fn: ObjectiveFn,
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        *,
        rng: np.random.Generator,
        record_snapshots: bool,
    ) -> tuple[NDArray[np.float64], float, ConvergenceHistory, dict[str, object]]:
        """Subclasses implement minimization over ``[lower, upper]``."""


# ---------------------------------------------------------------------------
# Classic Continuous Optimization Benchmark Functions
# ---------------------------------------------------------------------------


def sphere(x: NDArray[np.float64]) -> float:
    """Sphere function: global minimum 0.0 at x = (0, ..., 0)."""
    arr = np.asarray(x, dtype=float)
    return float(np.sum(arr**2))


def rastrigin(x: NDArray[np.float64]) -> float:
    """Rastrigin multimodal benchmark: global minimum 0.0 at x = (0, ..., 0)."""
    arr = np.asarray(x, dtype=float)
    n = arr.size
    return float(10.0 * n + np.sum(arr**2 - 10.0 * np.cos(2.0 * np.pi * arr)))


def rosenbrock(x: NDArray[np.float64]) -> float:
    """Rosenbrock banana valley benchmark: global minimum 0.0 at x = (1, ..., 1)."""
    arr = np.asarray(x, dtype=float)
    if arr.size < 2:
        return float((1.0 - arr[0]) ** 2)
    return float(np.sum(100.0 * (arr[1:] - arr[:-1] ** 2) ** 2 + (1.0 - arr[:-1]) ** 2))


def ackley(x: NDArray[np.float64]) -> float:
    """Ackley function: global minimum 0.0 at x = (0, ..., 0)."""
    arr = np.asarray(x, dtype=float)
    n = arr.size
    term1 = -20.0 * np.exp(-0.2 * np.sqrt(np.sum(arr**2) / n))
    term2 = -np.exp(np.sum(np.cos(2.0 * np.pi * arr)) / n)
    return float(term1 + term2 + 20.0 + np.e)


def himmelblau(x: NDArray[np.float64]) -> float:
    """Himmelblau 2D multimodal function with four global minima = 0.0."""
    arr = np.asarray(x, dtype=float)
    x0, x1 = float(arr[0]), float(arr[1])
    return float((x0**2 + x1 - 11.0) ** 2 + (x0 + x1**2 - 7.0) ** 2)


class benchmarks:
    """Namespace of standard mathematical optimization test landscapes."""

    sphere = staticmethod(sphere)
    rastrigin = staticmethod(rastrigin)
    rosenbrock = staticmethod(rosenbrock)
    ackley = staticmethod(ackley)
    himmelblau = staticmethod(himmelblau)
