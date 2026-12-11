"""NSGA-II multi-objective evolutionary optimizer with Pareto analysis and Hypervolume tracking."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from optivis.optimizers.base import BoundsType

MultiObjectiveFn = Callable[[NDArray[np.float64]], Sequence[float] | NDArray[np.float64]]


@dataclass
class MultiObjectiveResult:
    """Structured result of multi-objective Pareto optimization."""

    algorithm: str
    pareto_positions: NDArray[np.float64]
    pareto_objectives: NDArray[np.float64]
    population_positions: NDArray[np.float64]
    population_objectives: NDArray[np.float64]
    ranks: NDArray[np.int64]
    crowding_distances: NDArray[np.float64]
    knee_index: int
    knee_position: NDArray[np.float64]
    knee_objective: NDArray[np.float64]
    utopia_point: NDArray[np.float64]
    hypervolume_history: list[float]
    n_evaluations: int
    elapsed_seconds: float
    objective_names: list[str]
    maximize: list[bool]
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        """Export Pareto-optimal solutions (decision variables + objectives) as a DataFrame."""
        n_pareto, n_vars = self.pareto_positions.shape
        data: dict[str, object] = {}
        for j in range(n_vars):
            data[f"x{j + 1}"] = self.pareto_positions[:, j]
        for k, name in enumerate(self.objective_names):
            data[name] = self.pareto_objectives[:, k]
        is_knee = np.zeros(n_pareto, dtype=bool)
        if 0 <= self.knee_index < n_pareto:
            is_knee[self.knee_index] = True
        data["is_knee"] = is_knee
        return pd.DataFrame(data)


def fast_non_dominated_sort(objectives: NDArray[np.float64]) -> tuple[list[list[int]], NDArray[np.int64]]:
    """Deb et al. (2002) fast non-dominated sorting for minimization objectives (N, M)."""
    n = objectives.shape[0]
    domination_sets: list[list[int]] = [[] for _ in range(n)]
    domination_counts = np.zeros(n, dtype=np.int64)
    ranks = np.full(n, -1, dtype=np.int64)

    # Vectorized pairwise dominance checks: p dominates q iff all(p <= q) and any(p < q)
    le = objectives[:, None, :] <= objectives[None, :, :]
    lt = objectives[:, None, :] < objectives[None, :, :]
    dominates = np.all(le, axis=2) & np.any(lt, axis=2)

    fronts: list[list[int]] = [[]]
    for p in range(n):
        dom_q = np.flatnonzero(dominates[p]).tolist()
        domination_sets[p] = dom_q
        count_p = int(np.sum(dominates[:, p]))
        domination_counts[p] = count_p
        if count_p == 0:
            ranks[p] = 0
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: list[int] = []
        for p in fronts[i]:
            for q in domination_sets[p]:
                domination_counts[q] -= 1
                if domination_counts[q] == 0:
                    ranks[q] = i + 1
                    next_front.append(q)
        i += 1
        if next_front:
            fronts.append(next_front)

    return fronts, ranks


def compute_crowding_distance(objectives: NDArray[np.float64], front: Sequence[int]) -> NDArray[np.float64]:
    """Compute crowding distance for each member of a single Pareto front."""
    k = len(front)
    distances = np.zeros(k, dtype=float)
    if k == 0:
        return distances
    if k <= 2:
        distances[:] = np.inf
        return distances

    front_arr = np.asarray(front, dtype=np.int64)
    front_obj = objectives[front_arr]
    n_obj = front_obj.shape[1]

    for m in range(n_obj):
        order = np.argsort(front_obj[:, m], kind="mergesort")
        distances[order[0]] = np.inf
        distances[order[-1]] = np.inf
        f_min = float(front_obj[order[0], m])
        f_max = float(front_obj[order[-1], m])
        span = f_max - f_min
        if span <= 1e-12:
            continue
        for idx in range(1, k - 1):
            if np.isfinite(distances[order[idx]]):
                distances[order[idx]] += (
                    float(front_obj[order[idx + 1], m]) - float(front_obj[order[idx - 1], m])
                ) / span

    return distances


def compute_hypervolume(
    front_objectives: NDArray[np.float64],
    ref_point: NDArray[np.float64],
    *,
    mc_samples: int = 4000,
    seed: int = 0,
) -> float:
    """Compute dominated hypervolume (exact for 2D minimization, Monte Carlo for >=3D)."""
    pts = np.asarray(front_objectives, dtype=float)
    ref = np.asarray(ref_point, dtype=float)
    if pts.size == 0:
        return 0.0

    # Keep only points strictly dominating or equal to ref_point in every coordinate
    valid_mask = np.all(pts <= ref[None, :], axis=1)
    pts = pts[valid_mask]
    if pts.shape[0] == 0:
        return 0.0

    m = pts.shape[1]
    if m == 2:
        order = np.argsort(pts[:, 0], kind="mergesort")
        pts_sorted = pts[order]
        hv = 0.0
        best_y = float(ref[1])
        for x_val, y_val in pts_sorted:
            if y_val < best_y:
                hv += float(ref[0] - x_val) * (best_y - float(y_val))
                best_y = float(y_val)
        return float(max(0.0, hv))

    # >= 3D: reproducible Monte Carlo hypervolume approximation inside [ideal, ref]
    ideal = np.min(pts, axis=0)
    box_vol = float(np.prod(np.maximum(0.0, ref - ideal)))
    if box_vol <= 0.0:
        return 0.0
    rng = np.random.default_rng(seed)
    samples = rng.uniform(ideal, ref, size=(mc_samples, m))
    dominated = np.zeros(mc_samples, dtype=bool)
    for p in pts:
        dominated |= np.all(p[None, :] <= samples, axis=1)
    return float(box_vol * np.mean(dominated))


def _find_knee_index(min_objectives: NDArray[np.float64]) -> int:
    """Locate the compromise knee point with minimal normalized distance to utopia."""
    if min_objectives.shape[0] <= 1:
        return 0
    f_min = np.min(min_objectives, axis=0)
    f_max = np.max(min_objectives, axis=0)
    span = np.where((f_max - f_min) > 1e-12, f_max - f_min, 1.0)
    normed = (min_objectives - f_min) / span
    dists = np.linalg.norm(normed, axis=1)
    return int(np.argmin(dists))


class NSGA2:
    """Non-dominated Sorting Genetic Algorithm II (NSGA-II) for multi-objective optimization.

    Supports arbitrary box-constrained continuous problems with mixed minimize/maximize
    objective directions, exact 2D hypervolume convergence tracking, and automatic
    knee-point (compromise optimum) identification.
    """

    algorithm_name: str = "NSGA-II"

    def __init__(
        self,
        pop_size: int = 60,
        max_iter: int = 100,
        crossover_prob: float = 0.9,
        mutation_prob: float | None = None,
        eta_c: float = 15.0,
        eta_m: float = 20.0,
        seed: int | None = 42,
    ) -> None:
        if pop_size < 4:
            raise ValueError("pop_size must be >= 4.")
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1.")
        self.pop_size = int(pop_size)
        self.max_iter = int(max_iter)
        self.crossover_prob = float(crossover_prob)
        self.mutation_prob = mutation_prob
        self.eta_c = float(eta_c)
        self.eta_m = float(eta_m)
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

    def _sbx_crossover(
        self,
        p1: NDArray[np.float64],
        p2: NDArray[np.float64],
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        rng: np.random.Generator,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        c1 = p1.copy()
        c2 = p2.copy()
        if rng.random() > self.crossover_prob:
            return c1, c2
        dim = p1.size
        for j in range(dim):
            if rng.random() <= 0.5 and abs(p1[j] - p2[j]) > 1e-14:
                y1, y2 = (p1[j], p2[j]) if p1[j] < p2[j] else (p2[j], p1[j])
                yl, yu = lower[j], upper[j]
                u = rng.random()
                beta = 1.0 + (2.0 * (y1 - yl) / (y2 - y1))
                alpha = 2.0 - beta ** -(self.eta_c + 1.0)
                if u <= 1.0 / alpha:
                    betaq = (u * alpha) ** (1.0 / (self.eta_c + 1.0))
                else:
                    betaq = (1.0 / (2.0 - u * alpha)) ** (1.0 / (self.eta_c + 1.0))
                child1 = 0.5 * ((y1 + y2) - betaq * (y2 - y1))

                beta = 1.0 + (2.0 * (yu - y2) / (y2 - y1))
                alpha = 2.0 - beta ** -(self.eta_c + 1.0)
                if u <= 1.0 / alpha:
                    betaq = (u * alpha) ** (1.0 / (self.eta_c + 1.0))
                else:
                    betaq = (1.0 / (2.0 - u * alpha)) ** (1.0 / (self.eta_c + 1.0))
                child2 = 0.5 * ((y1 + y2) + betaq * (y2 - y1))

                child1 = float(np.clip(child1, yl, yu))
                child2 = float(np.clip(child2, yl, yu))
                if rng.random() <= 0.5:
                    c1[j], c2[j] = child2, child1
                else:
                    c1[j], c2[j] = child1, child2
        return c1, c2

    def _polynomial_mutation(
        self,
        x: NDArray[np.float64],
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        mut_prob: float,
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        out = x.copy()
        for j in range(out.size):
            if rng.random() <= mut_prob:
                yl, yu = lower[j], upper[j]
                span = yu - yl
                delta1 = (out[j] - yl) / span
                delta2 = (yu - out[j]) / span
                u = rng.random()
                mut_pow = 1.0 / (self.eta_m + 1.0)
                if u < 0.5:
                    xy = 1.0 - delta1
                    val = 2.0 * u + (1.0 - 2.0 * u) * (xy ** (self.eta_m + 1.0))
                    deltaq = val**mut_pow - 1.0
                else:
                    xy = 1.0 - delta2
                    val = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (xy ** (self.eta_m + 1.0))
                    deltaq = 1.0 - val**mut_pow
                out[j] = float(np.clip(out[j] + deltaq * span, yl, yu))
        return out

    @staticmethod
    def _tournament_select(
        ranks: NDArray[np.int64],
        crowding: NDArray[np.float64],
        rng: np.random.Generator,
    ) -> int:
        n = ranks.size
        i, j = int(rng.integers(0, n)), int(rng.integers(0, n))
        if ranks[i] < ranks[j]:
            return i
        if ranks[j] < ranks[i]:
            return j
        if crowding[i] > crowding[j]:
            return i
        if crowding[j] > crowding[i]:
            return j
        return i if rng.random() < 0.5 else j

    def optimize(
        self,
        objective_fn: MultiObjectiveFn,
        bounds: BoundsType,
        *,
        maximize: bool | Sequence[bool] = False,
        objective_names: Sequence[str] | None = None,
        ref_point: Sequence[float] | None = None,
    ) -> MultiObjectiveResult:
        """Run NSGA-II and return Pareto front, knee point, and hypervolume history."""
        lower, upper = self._parse_bounds(bounds)
        dim = lower.size
        mut_prob = (1.0 / dim) if self.mutation_prob is None else float(self.mutation_prob)
        rng = np.random.default_rng(self.seed)

        t0 = time.perf_counter()
        pop = rng.uniform(lower, upper, size=(self.pop_size, dim))

        eval_count = 0

        def eval_raw(x: NDArray[np.float64]) -> NDArray[np.float64]:
            nonlocal eval_count
            eval_count += 1
            vec = np.asarray(objective_fn(x), dtype=float).ravel()
            if vec.size < 2:
                raise ValueError("Multi-objective function must return at least 2 objectives.")
            return vec

        raw_objs = np.vstack([eval_raw(ind) for ind in pop])
        n_obj = raw_objs.shape[1]

        if isinstance(maximize, bool):
            max_flags = [maximize] * n_obj
        else:
            max_flags = [bool(v) for v in maximize]
            if len(max_flags) != n_obj:
                raise ValueError(
                    f"Length of maximize ({len(max_flags)}) must match number of objectives ({n_obj})."
                )
        signs = np.where(max_flags, -1.0, 1.0)
        objs = raw_objs * signs[None, :]

        if objective_names is None:
            names = [f"Objective {k + 1}" for k in range(n_obj)]
        else:
            names = list(objective_names)
            if len(names) != n_obj:
                raise ValueError(
                    f"Length of objective_names ({len(names)}) must match number of objectives ({n_obj})."
                )

        # Establish fixed reference point in minimization space for consistent HV tracking
        if ref_point is not None:
            ref_min = np.asarray(ref_point, dtype=float) * signs
        else:
            obs_min = np.min(objs, axis=0)
            obs_max = np.max(objs, axis=0)
            margin = np.maximum(0.15 * (obs_max - obs_min), 1e-3)
            ref_min = obs_max + margin

        fronts, ranks = fast_non_dominated_sort(objs)
        crowding = np.zeros(self.pop_size, dtype=float)
        for f in fronts:
            crowding[f] = compute_crowding_distance(objs, f)

        hv_history: list[float] = [compute_hypervolume(objs[fronts[0]], ref_min)]

        for _gen in range(self.max_iter):
            offspring_list: list[NDArray[np.float64]] = []
            while len(offspring_list) < self.pop_size:
                i1 = self._tournament_select(ranks, crowding, rng)
                i2 = self._tournament_select(ranks, crowding, rng)
                c1, c2 = self._sbx_crossover(pop[i1], pop[i2], lower, upper, rng)
                offspring_list.append(self._polynomial_mutation(c1, lower, upper, mut_prob, rng))
                if len(offspring_list) < self.pop_size:
                    offspring_list.append(self._polynomial_mutation(c2, lower, upper, mut_prob, rng))

            offspring = np.vstack(offspring_list)
            off_raw = np.vstack([eval_raw(ind) for ind in offspring])
            off_objs = off_raw * signs[None, :]

            combined_pop = np.vstack([pop, offspring])
            combined_objs = np.vstack([objs, off_objs])
            c_fronts, _ = fast_non_dominated_sort(combined_objs)

            next_indices: list[int] = []
            next_ranks: list[int] = []
            next_crowding: list[float] = []

            for f_rank, front in enumerate(c_fronts):
                cd = compute_crowding_distance(combined_objs, front)
                if len(next_indices) + len(front) <= self.pop_size:
                    next_indices.extend(front)
                    next_ranks.extend([f_rank] * len(front))
                    next_crowding.extend(cd.tolist())
                else:
                    remaining = self.pop_size - len(next_indices)
                    order = np.argsort(-cd, kind="mergesort")[:remaining]
                    for pos in order:
                        next_indices.append(front[int(pos)])
                        next_ranks.append(f_rank)
                        next_crowding.append(float(cd[int(pos)]))
                    break

            idx_arr = np.asarray(next_indices, dtype=np.int64)
            pop = combined_pop[idx_arr]
            objs = combined_objs[idx_arr]
            ranks = np.asarray(next_ranks, dtype=np.int64)
            crowding = np.asarray(next_crowding, dtype=float)

            front0_mask = ranks == 0
            hv_history.append(compute_hypervolume(objs[front0_mask], ref_min))

        elapsed = time.perf_counter() - t0

        # Extract deduplicated Pareto front sorted by objective 0 (original user space)
        f0_idx = np.flatnonzero(ranks == 0)
        p_pos = pop[f0_idx]
        p_min_obj = objs[f0_idx]
        p_user_obj = p_min_obj * signs[None, :]

        # Sort by first objective in user space for clean curve rendering
        sort_order = np.argsort(p_user_obj[:, 0], kind="mergesort")
        p_pos = p_pos[sort_order]
        p_min_obj = p_min_obj[sort_order]
        p_user_obj = p_user_obj[sort_order]

        knee_idx = _find_knee_index(p_min_obj)
        utopia_min = np.min(p_min_obj, axis=0)
        utopia_user = utopia_min * signs

        return MultiObjectiveResult(
            algorithm=self.algorithm_name,
            pareto_positions=p_pos,
            pareto_objectives=p_user_obj,
            population_positions=pop,
            population_objectives=objs * signs[None, :],
            ranks=ranks,
            crowding_distances=crowding,
            knee_index=knee_idx,
            knee_position=p_pos[knee_idx].copy(),
            knee_objective=p_user_obj[knee_idx].copy(),
            utopia_point=utopia_user,
            hypervolume_history=hv_history,
            n_evaluations=eval_count,
            elapsed_seconds=elapsed,
            objective_names=names,
            maximize=max_flags,
            metadata={
                "pop_size": self.pop_size,
                "max_iter": self.max_iter,
                "pareto_count": int(p_pos.shape[0]),
                "final_hypervolume": float(hv_history[-1]),
                "ref_point_min": ref_min.tolist(),
            },
        )


# ---------------------------------------------------------------------------
# Classic Multi-Objective Optimization Benchmarks
# ---------------------------------------------------------------------------


def zdt1(x: NDArray[np.float64]) -> tuple[float, float]:
    """ZDT1 convex bi-objective benchmark on [0, 1]^n (Pareto front: f2 = 1 - sqrt(f1))."""
    arr = np.asarray(x, dtype=float)
    f1 = float(arr[0])
    g = 1.0 + 9.0 * float(np.mean(arr[1:])) if arr.size > 1 else 1.0
    f2 = g * (1.0 - float(np.sqrt(max(0.0, f1 / g))))
    return f1, f2


def zdt2(x: NDArray[np.float64]) -> tuple[float, float]:
    """ZDT2 non-convex bi-objective benchmark on [0, 1]^n (Pareto front: f2 = 1 - f1^2)."""
    arr = np.asarray(x, dtype=float)
    f1 = float(arr[0])
    g = 1.0 + 9.0 * float(np.mean(arr[1:])) if arr.size > 1 else 1.0
    f2 = g * (1.0 - (f1 / g) ** 2)
    return f1, f2


def kursawe(x: NDArray[np.float64]) -> tuple[float, float]:
    """Kursawe non-convex disconnected bi-objective benchmark on [-5, 5]^3."""
    arr = np.asarray(x, dtype=float)
    f1 = float(np.sum(-10.0 * np.exp(-0.2 * np.sqrt(arr[:-1] ** 2 + arr[1:] ** 2))))
    f2 = float(np.sum(np.abs(arr) ** 0.8 + 5.0 * np.sin(arr**3)))
    return f1, f2
