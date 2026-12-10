"""Sensitivity perturbation analyzer: OAT Tornado, 2D response surfaces, and rank stability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import spearmanr


@dataclass
class TornadoResult:
    """Result from One-At-a-Time (OAT) parameter sensitivity analysis."""

    base_output: float
    perturbation: float
    table: pd.DataFrame


@dataclass
class SurfaceResult:
    """Evaluated 2D response surface over two model parameters."""

    param_x: str
    param_y: str
    grid_x: NDArray[np.float64]
    grid_y: NDArray[np.float64]
    grid_z: NDArray[np.float64]
    output_name: str
    base_x: float
    base_y: float
    base_z: float


@dataclass
class RankStabilityResult:
    """Monte Carlo decision-rank robustness under weight perturbations."""

    base_ranks: pd.Series
    rank_probabilities: pd.DataFrame
    mean_spearman: float
    min_spearman: float
    top1_stability: float
    perturbation_scale: float
    n_trials: int


class SensitivityAnalyzer:
    """Perturbation-based sensitivity analysis for mathematical models and decision matrices.

    Provides three complementary analyses commonly required in MCM/ICM papers:
    - One-at-a-time (OAT) perturbation tables for Tornado charts;
    - 2D parameter sweep grids for contour / 3D surface plots;
    - Monte Carlo weight-perturbation rank stability testing.
    """

    @staticmethod
    def one_at_a_time(
        model_fn: Callable[[dict[str, float]], float],
        base_params: Mapping[str, float],
        perturbation: float = 0.20,
        custom_ranges: Mapping[str, tuple[float, float]] | None = None,
    ) -> TornadoResult:
        """Perturb each parameter one at a time by ``±perturbation`` (or custom ranges)."""
        if perturbation <= 0:
            raise ValueError("perturbation must be strictly positive.")

        base = {k: float(v) for k, v in base_params.items()}
        base_out = float(model_fn(dict(base)))
        custom_ranges = custom_ranges or {}
        rows: list[dict[str, float | str]] = []

        for name, val in base.items():
            if name in custom_ranges:
                lo_in, hi_in = float(custom_ranges[name][0]), float(custom_ranges[name][1])
            else:
                delta = abs(val) * perturbation if val != 0.0 else perturbation
                lo_in, hi_in = val - delta, val + delta

            p_lo = dict(base)
            p_lo[name] = lo_in
            out_lo = float(model_fn(p_lo))

            p_hi = dict(base)
            p_hi[name] = hi_in
            out_hi = float(model_fn(p_hi))

            low_delta = out_lo - base_out
            high_delta = out_hi - base_out
            swing = abs(out_hi - out_lo)

            # Dimensionless local elasticity: (% change in output) / (% change in input)
            rel_in = (hi_in - lo_in) / abs(val) if abs(val) > 1e-12 else (hi_in - lo_in)
            rel_out = (out_hi - out_lo) / abs(base_out) if abs(base_out) > 1e-12 else (out_hi - out_lo)
            elasticity = rel_out / rel_in if abs(rel_in) > 1e-12 else 0.0

            rows.append(
                {
                    "parameter": name,
                    "base_value": val,
                    "low_input": lo_in,
                    "high_input": hi_in,
                    "low_output": out_lo,
                    "high_output": out_hi,
                    "low_delta": low_delta,
                    "high_delta": high_delta,
                    "swing": swing,
                    "elasticity": elasticity,
                }
            )

        table = pd.DataFrame(rows).sort_values("swing", ascending=False).reset_index(drop=True)
        return TornadoResult(
            base_output=base_out,
            perturbation=perturbation,
            table=table,
        )

    @staticmethod
    def response_surface(
        model_fn: Callable[[dict[str, float]], float],
        base_params: Mapping[str, float],
        param_x: str,
        param_y: str,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        grid_size: int = 35,
        output_name: str = "Objective Value",
    ) -> SurfaceResult:
        """Evaluate ``model_fn`` over a 2D meshgrid of ``(param_x, param_y)``."""
        if param_x not in base_params or param_y not in base_params:
            raise KeyError("Both param_x and param_y must exist in base_params.")
        if grid_size < 3:
            raise ValueError("grid_size must be at least 3.")

        base = {k: float(v) for k, v in base_params.items()}
        xs = np.linspace(x_range[0], x_range[1], grid_size)
        ys = np.linspace(y_range[0], y_range[1], grid_size)
        gx, gy = np.meshgrid(xs, ys)
        gz = np.empty_like(gx, dtype=float)

        for i in range(grid_size):
            for j in range(grid_size):
                p = dict(base)
                p[param_x] = float(gx[i, j])
                p[param_y] = float(gy[i, j])
                gz[i, j] = float(model_fn(p))

        return SurfaceResult(
            param_x=param_x,
            param_y=param_y,
            grid_x=gx,
            grid_y=gy,
            grid_z=gz,
            output_name=output_name,
            base_x=base[param_x],
            base_y=base[param_y],
            base_z=float(model_fn(base)),
        )

    @staticmethod
    def weight_rank_stability(
        scoring_fn: Callable[[pd.Series], pd.Series],
        base_weights: pd.Series,
        perturbation_scale: float = 0.20,
        n_trials: int = 300,
        seed: int = 42,
    ) -> RankStabilityResult:
        """Assess decision-ranking stability under Monte Carlo weight perturbations."""
        if n_trials < 10:
            raise ValueError("n_trials should be at least 10.")
        rng = np.random.default_rng(seed)

        base_w = base_weights.astype(float)
        base_w = base_w / float(base_w.sum())
        base_scores = scoring_fn(base_w)
        base_ranks = base_scores.rank(ascending=False, method="min").astype(int)
        alternatives = base_scores.index.tolist()
        n_alt = len(alternatives)
        base_top1 = base_ranks.idxmin()

        rank_counts = np.zeros((n_alt, n_alt), dtype=int)
        spearman_vals: list[float] = []
        top1_matches = 0

        for _ in range(n_trials):
            factors = 1.0 + rng.uniform(-perturbation_scale, perturbation_scale, size=len(base_w))
            w_pert = np.maximum(base_w.to_numpy() * factors, 1e-6)
            w_pert = w_pert / float(w_pert.sum())
            w_series = pd.Series(w_pert, index=base_w.index)

            scores = scoring_fn(w_series).reindex(alternatives)
            ranks = scores.rank(ascending=False, method="min").astype(int)

            for alt_idx, alt in enumerate(alternatives):
                r_idx = min(n_alt - 1, max(0, int(ranks[alt]) - 1))
                rank_counts[alt_idx, r_idx] += 1

            if ranks.idxmin() == base_top1:
                top1_matches += 1

            rho_val = float(spearmanr(base_ranks.reindex(alternatives), ranks).statistic)
            spearman_vals.append(1.0 if np.isnan(rho_val) else rho_val)

        rank_probs = pd.DataFrame(
            rank_counts / float(n_trials),
            index=alternatives,
            columns=[f"Rank {i + 1}" for i in range(n_alt)],
        )

        return RankStabilityResult(
            base_ranks=base_ranks,
            rank_probabilities=rank_probs,
            mean_spearman=float(np.mean(spearman_vals)),
            min_spearman=float(np.min(spearman_vals)),
            top1_stability=top1_matches / float(n_trials),
            perturbation_scale=perturbation_scale,
            n_trials=n_trials,
        )
