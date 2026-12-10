"""Simulated Annealing (SA) continuous metaheuristic optimizer."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from optivis.optimizers.base import BaseHeuristicOptimizer, ConvergenceHistory, ObjectiveFn

CoolingSchedule = Literal["exponential", "logarithmic", "linear"]


class SimulatedAnnealing(BaseHeuristicOptimizer):
    """Simulated Annealing with adaptive proposal step size and Markov chain sampling.

    Parameters
    ----------
    max_iter:
        Number of temperature epochs (outer iterations).
    t_initial:
        Starting annealing temperature.
    t_min:
        Lower bound on temperature to avoid division-by-zero underflow.
    cooling_rate:
        Geometric decay factor per epoch when ``schedule="exponential"``.
    schedule:
        Temperature schedule: ``"exponential"``, ``"logarithmic"``, or ``"linear"``.
    steps_per_iter:
        Number of Metropolis proposal steps per temperature epoch.
    step_scale:
        Initial Gaussian proposal standard deviation as a fraction of domain span.
    seed:
        Random seed for reproducibility.
    """

    algorithm_name = "Simulated Annealing (SA)"

    def __init__(
        self,
        max_iter: int = 120,
        t_initial: float = 50.0,
        t_min: float = 1e-4,
        cooling_rate: float = 0.94,
        schedule: CoolingSchedule = "exponential",
        steps_per_iter: int = 20,
        step_scale: float = 0.25,
        seed: int | None = 42,
    ) -> None:
        super().__init__(max_iter=max_iter, seed=seed)
        if t_initial <= 0 or t_min <= 0:
            raise ValueError("t_initial and t_min must be strictly positive.")
        if schedule not in ("exponential", "logarithmic", "linear"):
            raise ValueError("schedule must be 'exponential', 'logarithmic', or 'linear'.")
        self.t_initial = float(t_initial)
        self.t_min = float(t_min)
        self.cooling_rate = float(cooling_rate)
        self.schedule: CoolingSchedule = schedule
        self.steps_per_iter = max(1, int(steps_per_iter))
        self.step_scale = float(step_scale)

    def _temperature(self, step: int) -> float:
        if self.schedule == "exponential":
            t = self.t_initial * (self.cooling_rate**step)
        elif self.schedule == "logarithmic":
            t = self.t_initial / np.log(step + 2.0)
        else:  # linear
            frac = 1.0 - step / max(self.max_iter, 1)
            t = self.t_min + (self.t_initial - self.t_min) * max(0.0, frac)
        return float(max(self.t_min, t))

    def _run_optimization(
        self,
        objective_fn: ObjectiveFn,
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        *,
        rng: np.random.Generator,
        record_snapshots: bool,
    ) -> tuple[NDArray[np.float64], float, ConvergenceHistory, dict[str, object]]:
        span = upper - lower
        current = rng.uniform(lower, upper)
        current_fit = objective_fn(current)

        best_pos = current.copy()
        best_fit = current_fit

        history = ConvergenceHistory()
        accepted_total = 0
        proposed_total = 0

        history.record(
            iteration=0,
            best_fit=best_fit,
            mean_fit=current_fit,
            best_pos=best_pos,
            population=current.reshape(1, -1) if record_snapshots else None,
        )

        for it in range(1, self.max_iter + 1):
            temp = self._temperature(it - 1)
            # Shrink step size smoothly as temperature cools while maintaining local fine search
            temp_ratio = np.clip((temp / self.t_initial) ** 0.35, 0.02, 1.0)
            sigma = self.step_scale * span * temp_ratio

            chain_fits: list[float] = []
            chain_positions: list[NDArray[np.float64]] = []

            for _ in range(self.steps_per_iter):
                candidate = np.clip(current + rng.normal(0.0, sigma), lower, upper)
                cand_fit = objective_fn(candidate)
                delta = cand_fit - current_fit
                proposed_total += 1

                if delta <= 0.0 or rng.random() < np.exp(-delta / temp):
                    current = candidate
                    current_fit = cand_fit
                    accepted_total += 1
                    if current_fit < best_fit:
                        best_fit = current_fit
                        best_pos = current.copy()

                chain_fits.append(current_fit)
                if record_snapshots:
                    chain_positions.append(current.copy())

            history.record(
                iteration=it,
                best_fit=best_fit,
                mean_fit=float(np.mean(chain_fits)),
                best_pos=best_pos,
                population=np.vstack(chain_positions) if record_snapshots else None,
            )

        meta: dict[str, object] = {
            "final_temperature": self._temperature(self.max_iter - 1),
            "acceptance_rate": accepted_total / max(proposed_total, 1),
            "schedule": self.schedule,
        }
        return best_pos, best_fit, history, meta


SA = SimulatedAnnealing
