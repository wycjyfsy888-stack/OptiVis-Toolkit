"""Particle Swarm Optimization (PSO) with linearly decaying inertia and velocity clamping."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from optivis.optimizers.base import BaseHeuristicOptimizer, ConvergenceHistory, ObjectiveFn


class ParticleSwarmOptimizer(BaseHeuristicOptimizer):
    """Canonical Particle Swarm Optimizer with linearly decaying inertia weight.

    Parameters
    ----------
    n_particles:
        Swarm population size.
    max_iter:
        Number of swarm update iterations.
    w_start, w_end:
        Linearly annealed inertia weights (exploration -> exploitation).
    c1:
        Cognitive (personal best) acceleration coefficient.
    c2:
        Social (global best) acceleration coefficient.
    v_max_ratio:
        Maximum velocity magnitude as a fraction of search domain span.
    seed:
        Random seed for reproducibility.
    """

    algorithm_name = "Particle Swarm Optimization (PSO)"

    def __init__(
        self,
        n_particles: int = 40,
        max_iter: int = 120,
        w_start: float = 0.90,
        w_end: float = 0.40,
        c1: float = 1.80,
        c2: float = 1.80,
        v_max_ratio: float = 0.20,
        seed: int | None = 42,
    ) -> None:
        super().__init__(max_iter=max_iter, seed=seed)
        if n_particles < 2:
            raise ValueError("n_particles must be >= 2.")
        self.n_particles = int(n_particles)
        self.w_start = float(w_start)
        self.w_end = float(w_end)
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.v_max_ratio = float(v_max_ratio)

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
        v_max = self.v_max_ratio * span

        positions = rng.uniform(lower, upper, size=(self.n_particles, dim))
        velocities = rng.uniform(-v_max, v_max, size=(self.n_particles, dim))

        fitness = np.array([objective_fn(p) for p in positions], dtype=float)
        pbest_pos = positions.copy()
        pbest_fit = fitness.copy()

        gbest_idx = int(np.argmin(pbest_fit))
        gbest_pos = pbest_pos[gbest_idx].copy()
        gbest_fit = float(pbest_fit[gbest_idx])

        history = ConvergenceHistory()
        history.record(
            iteration=0,
            best_fit=gbest_fit,
            mean_fit=float(np.mean(fitness)),
            best_pos=gbest_pos,
            population=positions if record_snapshots else None,
        )

        for it in range(1, self.max_iter + 1):
            w = self.w_start - (self.w_start - self.w_end) * (it / self.max_iter)
            r1 = rng.random((self.n_particles, dim))
            r2 = rng.random((self.n_particles, dim))

            velocities = (
                w * velocities
                + self.c1 * r1 * (pbest_pos - positions)
                + self.c2 * r2 * (gbest_pos - positions)
            )
            velocities = np.clip(velocities, -v_max, v_max)
            positions = positions + velocities

            # Reflecting / damping boundary handling to keep swarm inside feasible box
            below = positions < lower
            above = positions > upper
            velocities[below | above] *= -0.5
            positions = np.clip(positions, lower, upper)

            fitness = np.array([objective_fn(p) for p in positions], dtype=float)
            improved = fitness < pbest_fit
            pbest_pos[improved] = positions[improved]
            pbest_fit[improved] = fitness[improved]

            cur_best_idx = int(np.argmin(pbest_fit))
            if pbest_fit[cur_best_idx] < gbest_fit:
                gbest_fit = float(pbest_fit[cur_best_idx])
                gbest_pos = pbest_pos[cur_best_idx].copy()

            history.record(
                iteration=it,
                best_fit=gbest_fit,
                mean_fit=float(np.mean(fitness)),
                best_pos=gbest_pos,
                population=positions if record_snapshots else None,
            )

        meta: dict[str, object] = {
            "n_particles": self.n_particles,
            "final_swarm_spread": float(np.mean(np.std(positions, axis=0))),
        }
        return gbest_pos, gbest_fit, history, meta


PSO = ParticleSwarmOptimizer
