"""Real-coded Genetic Algorithm (GA) with tournament selection, BLX-alpha crossover, and elitism."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from optivis.optimizers.base import BaseHeuristicOptimizer, ConvergenceHistory, ObjectiveFn


class GeneticAlgorithm(BaseHeuristicOptimizer):
    """Real-coded Genetic Algorithm for box-constrained continuous optimization.

    Parameters
    ----------
    pop_size:
        Number of individuals in the population.
    max_iter:
        Number of evolutionary generations.
    crossover_rate:
        Probability of applying BLX-alpha blend crossover to a parent pair.
    mutation_rate:
        Per-gene mutation probability.
    mutation_scale:
        Initial Gaussian mutation standard deviation as a fraction of domain span.
    elite_size:
        Number of top individuals carried directly into the next generation.
    tournament_size:
        Number of random competitors per tournament selection round.
    blx_alpha:
        Expansion factor for BLX-alpha crossover (typically ``0.3``–``0.5``).
    seed:
        Random seed for reproducibility.
    """

    algorithm_name = "Genetic Algorithm (GA)"

    def __init__(
        self,
        pop_size: int = 40,
        max_iter: int = 120,
        crossover_rate: float = 0.85,
        mutation_rate: float = 0.18,
        mutation_scale: float = 0.15,
        elite_size: int = 2,
        tournament_size: int = 3,
        blx_alpha: float = 0.4,
        seed: int | None = 42,
    ) -> None:
        super().__init__(max_iter=max_iter, seed=seed)
        if pop_size < 4:
            raise ValueError("pop_size must be >= 4.")
        self.pop_size = int(pop_size)
        self.crossover_rate = float(crossover_rate)
        self.mutation_rate = float(mutation_rate)
        self.mutation_scale = float(mutation_scale)
        self.elite_size = max(1, min(int(elite_size), self.pop_size - 1))
        self.tournament_size = max(2, min(int(tournament_size), self.pop_size))
        self.blx_alpha = float(blx_alpha)

    def _tournament_select(
        self,
        population: NDArray[np.float64],
        fitness: NDArray[np.float64],
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        contestants = rng.choice(self.pop_size, size=self.tournament_size, replace=False)
        winner = contestants[int(np.argmin(fitness[contestants]))]
        return population[winner].copy()

    def _blx_crossover(
        self,
        p1: NDArray[np.float64],
        p2: NDArray[np.float64],
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        rng: np.random.Generator,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if rng.random() > self.crossover_rate:
            return p1.copy(), p2.copy()
        c_min = np.minimum(p1, p2)
        c_max = np.maximum(p1, p2)
        diff = c_max - c_min
        low = np.maximum(lower, c_min - self.blx_alpha * diff)
        high = np.minimum(upper, c_max + self.blx_alpha * diff)
        child1 = rng.uniform(low, high)
        child2 = rng.uniform(low, high)
        return child1, child2

    def _run_optimization(
        self,
        objective_fn: ObjectiveFn,
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        *,
        rng: np.random.Generator,
        record_snapshots: bool,
    ) -> tuple[NDArray[np.float64], float, ConvergenceHistory, dict[str, object]]:
        dim = lower.size
        span = upper - lower

        pop = rng.uniform(lower, upper, size=(self.pop_size, dim))
        fit = np.array([objective_fn(ind) for ind in pop], dtype=float)

        best_idx = int(np.argmin(fit))
        best_pos = pop[best_idx].copy()
        best_fit = float(fit[best_idx])

        history = ConvergenceHistory()
        history.record(
            iteration=0,
            best_fit=best_fit,
            mean_fit=float(np.mean(fit)),
            best_pos=best_pos,
            population=pop if record_snapshots else None,
        )

        for gen in range(1, self.max_iter + 1):
            order = np.argsort(fit)
            next_pop: list[NDArray[np.float64]] = [pop[idx].copy() for idx in order[: self.elite_size]]

            # Gradually anneal mutation radius for fine-grained late-stage convergence
            decay = max(0.08, 1.0 - 0.85 * (gen / self.max_iter))
            sigma = self.mutation_scale * span * decay

            while len(next_pop) < self.pop_size:
                p1 = self._tournament_select(pop, fit, rng)
                p2 = self._tournament_select(pop, fit, rng)
                c1, c2 = self._blx_crossover(p1, p2, lower, upper, rng)

                for child in (c1, c2):
                    if len(next_pop) >= self.pop_size:
                        break
                    mut_mask = rng.random(dim) < self.mutation_rate
                    if np.any(mut_mask):
                        child = child + mut_mask * rng.normal(0.0, sigma)
                        child = np.clip(child, lower, upper)
                    next_pop.append(child)

            pop = np.vstack(next_pop)
            fit = np.array([objective_fn(ind) for ind in pop], dtype=float)

            gen_best_idx = int(np.argmin(fit))
            if fit[gen_best_idx] < best_fit:
                best_fit = float(fit[gen_best_idx])
                best_pos = pop[gen_best_idx].copy()

            history.record(
                iteration=gen,
                best_fit=best_fit,
                mean_fit=float(np.mean(fit)),
                best_pos=best_pos,
                population=pop if record_snapshots else None,
            )

        meta: dict[str, object] = {
            "pop_size": self.pop_size,
            "elite_size": self.elite_size,
            "final_pop_std": float(np.mean(np.std(pop, axis=0))),
        }
        return best_pos, best_fit, history, meta


GA = GeneticAlgorithm
