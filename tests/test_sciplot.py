"""Smoke and artifact-generation tests for optivis.sciplot."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from optivis.evaluation import (
    AHPAnalyzer,
    EntropyTOPSIS,
    GreyRelationalAnalysis,
    SensitivityAnalyzer,
)
from optivis.optimizers import PSO, SA, AStarPlanner, DijkstraPlanner, GridMap, benchmarks
from optivis.sciplot import (
    animate_pathfinding_comparison,
    animate_swarm_convergence,
    apply_theme,
    get_palette,
    plot_convergence_comparison,
    plot_correlation_heatmap,
    plot_mcda_dashboard,
    plot_response_surface,
    plot_sobol_indices,
    plot_tornado,
    save_figure,
)


def test_themes_and_vector_export(tmp_path: Path) -> None:
    colors = apply_theme("science")
    assert len(colors) >= 6
    assert len(get_palette("okabe_ito", n_colors=10)) == 10

    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 1, 4])
    saved = save_figure(fig, tmp_path / "sample.png", dpi=120, vector_formats=["svg", "pdf"])
    plt.close(fig)
    assert len(saved) == 3
    for p in saved:
        assert p.exists() and p.stat().st_size > 100


def test_plot_convergence_and_correlation(tmp_path: Path) -> None:
    bounds = [(-3.0, 3.0)] * 2
    runs = {
        "PSO": [PSO(n_particles=12, max_iter=25, seed=i).optimize(benchmarks.sphere, bounds) for i in range(4)],
        "SA": [SA(max_iter=25, steps_per_iter=6, seed=10 + i).optimize(benchmarks.sphere, bounds) for i in range(4)],
    }
    conv_path = tmp_path / "conv.png"
    fig, axes = plot_convergence_comparison(runs, save_path=conv_path, dpi=120)
    plt.close(fig)
    assert len(axes) == 2
    assert conv_path.exists() and conv_path.stat().st_size > 1000

    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(size=(40, 4)), columns=["F1", "F2", "F3", "F4"])
    for style in ("split", "lower", "full"):
        out = tmp_path / f"corr_{style}.png"
        fig2, _ = plot_correlation_heatmap(df, style=style, save_path=out, dpi=100)  # type: ignore[arg-type]
        plt.close(fig2)
        assert out.exists() and out.stat().st_size > 1000


def test_plot_sensitivity_and_mcda(tmp_path: Path) -> None:
    def fn(p: dict[str, float]) -> float:
        return p["x"] ** 2 + 2.0 * p["y"] - 0.5 * p["z"]

    base = {"x": 2.0, "y": 3.0, "z": 1.0}
    torn = SensitivityAnalyzer.one_at_a_time(fn, base, perturbation=0.2)
    t_path = tmp_path / "tornado.png"
    fig_t, _ = plot_tornado(torn, save_path=t_path, dpi=100)
    plt.close(fig_t)
    assert t_path.exists() and t_path.stat().st_size > 1000

    surf = SensitivityAnalyzer.response_surface(fn, base, "x", "y", (0.5, 3.5), (1.0, 5.0), grid_size=10)
    s_path = tmp_path / "surface.png"
    fig_s, axes_s = plot_response_surface(surf, mode="dual", save_path=s_path, dpi=100)
    plt.close(fig_s)
    assert len(axes_s) == 2
    assert s_path.exists() and s_path.stat().st_size > 1000

    sobol = SensitivityAnalyzer.sobol_sensitivity(
        fn,
        {"x": (1.0, 3.0), "y": (2.0, 4.0), "z": (0.5, 1.5)},
        n_base=128,
        n_bootstrap=40,
        seed=17,
    )
    sb_path = tmp_path / "sobol.png"
    fig_sb, _ = plot_sobol_indices(sobol, save_path=sb_path, dpi=100, vector_formats=["pdf"])
    plt.close(fig_sb)
    assert sb_path.exists() and sb_path.stat().st_size > 1000
    assert (tmp_path / "sobol.pdf").exists()

    df = pd.DataFrame(
        {"C1": [10, 20, 30], "C2": [80, 60, 40], "C3": [5, 7, 9]},
        index=["A1", "A2", "A3"],
    )
    dirs = {"C1": "positive", "C2": "negative", "C3": "positive"}
    topsis = EntropyTOPSIS().evaluate(df, directions=dirs)
    gra = GreyRelationalAnalysis().evaluate(df, directions=dirs)
    ahp = AHPAnalyzer().analyze(np.ones((3, 3)), criteria=["C1", "C2", "C3"])
    stab = SensitivityAnalyzer.weight_rank_stability(
        lambda w: EntropyTOPSIS().evaluate(df, directions=dirs, weights=w).scores,
        topsis.weights,
        n_trials=20,
    )
    m_path = tmp_path / "mcda.png"
    fig_m, axes_m = plot_mcda_dashboard(
        topsis,
        gra_result=gra,
        ahp_result=ahp,
        rank_stability=stab,
        save_path=m_path,
        dpi=100,
    )
    plt.close(fig_m)
    assert len(axes_m) == 3
    assert m_path.exists() and m_path.stat().st_size > 1000


def test_gif_animations_export(tmp_path: Path) -> None:
    obs = np.zeros((10, 12), dtype=bool)
    obs[2:8, 5] = True
    grid = GridMap(obstacles=obs, allow_diagonal=True)
    d_res = DijkstraPlanner().plan_grid(grid, (8, 1), (1, 10))
    a_res = AStarPlanner().plan_grid(grid, (8, 1), (1, 10))

    gif1 = animate_pathfinding_comparison(
        grid,
        (8, 1),
        (1, 10),
        [d_res, a_res],
        save_path=tmp_path / "path.gif",
        max_search_frames=8,
        path_frames=4,
        hold_frames=2,
        dpi=72,
    )
    assert gif1.exists() and gif1.stat().st_size > 2000

    pso_res = PSO(n_particles=10, max_iter=10, seed=3).optimize(
        benchmarks.sphere,
        [(-3.0, 3.0), (-3.0, 3.0)],
        record_snapshots=True,
    )
    gif2 = animate_swarm_convergence(
        benchmarks.sphere,
        [(-3.0, 3.0), (-3.0, 3.0)],
        pso_res,
        save_path=tmp_path / "swarm.gif",
        grid_resolution=25,
        dpi=72,
    )
    assert gif2.exists() and gif2.stat().st_size > 2000
