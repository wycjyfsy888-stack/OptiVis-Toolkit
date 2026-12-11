"""Tests for NSGA-II multi-objective optimization and Pareto visualization."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from optivis.optimizers import (
    NSGA2,
    compute_crowding_distance,
    compute_hypervolume,
    fast_non_dominated_sort,
    kursawe,
    zdt1,
    zdt2,
)
from optivis.sciplot import plot_pareto_front


def test_fast_non_dominated_sort_exact() -> None:
    pts = np.array(
        [
            [1.0, 5.0],  # front 0
            [2.0, 3.0],  # front 0
            [4.0, 1.0],  # front 0
            [3.0, 4.0],  # dominated by [2, 3] -> front 1
            [5.0, 5.0],  # dominated by all -> front 2
        ]
    )
    fronts, ranks = fast_non_dominated_sort(pts)
    assert set(fronts[0]) == {0, 1, 2}
    assert set(fronts[1]) == {3}
    assert set(fronts[2]) == {4}
    assert ranks.tolist() == [0, 0, 0, 1, 2]


def test_crowding_distance_boundary_inf() -> None:
    pts = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    cd = compute_crowding_distance(pts, [0, 1, 2])
    assert np.isinf(cd[0])
    assert np.isinf(cd[2])
    assert np.isfinite(cd[1]) and cd[1] > 0.0


def test_compute_hypervolume_2d_exact() -> None:
    # Two points (1, 3) and (3, 1) with reference (4, 4) -> area = (4-1)*(4-3) + (4-3)*(3-1) = 3 + 2 = 5
    front = np.array([[1.0, 3.0], [3.0, 1.0]])
    hv = compute_hypervolume(front, np.array([4.0, 4.0]))
    assert hv == pytest.approx(5.0, abs=1e-9)


def test_nsga2_zdt1_convergence_and_hv() -> None:
    opt = NSGA2(pop_size=40, max_iter=55, seed=42)
    res = opt.optimize(zdt1, [(0.0, 1.0)] * 5, objective_names=["f1", "f2"])
    assert res.pareto_objectives.shape[0] >= 12
    assert res.hypervolume_history[-1] > res.hypervolume_history[0]
    # All Pareto solutions should sit close to true ZDT1 front f2 = 1 - sqrt(f1)
    f1 = res.pareto_objectives[:, 0]
    f2 = res.pareto_objectives[:, 1]
    mean_err = float(np.mean(np.abs(f2 - (1.0 - np.sqrt(np.clip(f1, 0.0, 1.0))))))
    assert mean_err < 0.08
    df = res.to_dataframe()
    assert int(df["is_knee"].sum()) == 1


def test_nsga2_mixed_directions_and_plot(tmp_path) -> None:
    # Maximize efficiency (obj0), minimize cost (obj1)
    def trade_off(x: np.ndarray) -> tuple[float, float]:
        eff = 60.0 + 35.0 * (1.0 - np.exp(-2.2 * x[0])) - 5.0 * (x[1] - 0.5) ** 2
        cost = 8.0 + 12.0 * (x[0] ** 1.6) + 2.0 * x[1]
        return float(eff), float(cost)

    res = NSGA2(pop_size=36, max_iter=35, seed=7).optimize(
        trade_off,
        [(0.0, 1.0), (0.0, 1.0)],
        maximize=[True, False],
        objective_names=["Efficiency (%)", "Cost (M$)"],
    )
    assert res.maximize == [True, False]
    assert res.utopia_point[0] >= float(np.max(res.pareto_objectives[:, 0])) - 1e-9
    assert res.utopia_point[1] <= float(np.min(res.pareto_objectives[:, 1])) + 1e-9

    out_png = tmp_path / "pareto.png"
    fig, _ = plot_pareto_front(res, save_path=out_png, dpi=150, vector_formats=["pdf"])
    plt.close(fig)
    assert out_png.is_file()
    assert out_png.with_suffix(".pdf").is_file()


def test_zdt2_and_kursawe_callable() -> None:
    assert len(zdt2(np.array([0.2, 0.0, 0.0]))) == 2
    assert len(kursawe(np.array([0.0, 0.0, 0.0]))) == 2
