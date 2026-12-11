"""End-to-end showcase runner for OptiVis-Toolkit.

Constructs realistic scientific & mathematical modeling datasets, executes all four core
modules (preprocessing, optimizers, evaluation, sciplot), and exports publication-grade
PNG figures and dynamic GIF animations to ``assets/gallery/``.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # Headless rendering for deterministic high-DPI exports
import matplotlib.pyplot as plt

from optivis.evaluation import (
    AHPAnalyzer,
    EntropyTOPSIS,
    EntropyWeightMethod,
    GreyRelationalAnalysis,
    SensitivityAnalyzer,
    combine_weights,
)
from optivis.optimizers import (
    GA,
    PSO,
    SA,
    AStarPlanner,
    DijkstraPlanner,
    GridMap,
    benchmarks,
)
from optivis.preprocessing import DataPreprocessor
from optivis.sciplot import (
    animate_pathfinding_comparison,
    animate_swarm_convergence,
    plot_convergence_comparison,
    plot_correlation_heatmap,
    plot_mcda_dashboard,
    plot_response_surface,
    plot_tornado,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GALLERY_DIR = REPO_ROOT / "assets" / "gallery"


def run_preprocessing_demo() -> None:
    """Demo 1: Urban sustainability dataset preprocessing + split correlation heatmap."""
    print("\n[1/5] Running Preprocessing & Multivariate Correlation Demo...")
    rng = np.random.default_rng(2026)
    n = 200

    # Construct correlated latent physical factors
    dev_index = rng.normal(0.0, 1.0, n)
    green_policy = rng.normal(0.0, 1.0, n)
    urban_density = rng.normal(0.0, 1.0, n)

    df_raw = pd.DataFrame(
        {
            "GDP_PerCapita": 42.0 + 11.5 * dev_index + rng.normal(0, 3.2, n),
            "Renewable_Share": np.clip(38.0 + 14.0 * green_policy + 4.5 * dev_index + rng.normal(0, 5.0, n), 5, 95),
            "Grid_Efficiency": np.clip(84.0 + 4.2 * dev_index + 2.8 * green_policy + rng.normal(0, 2.0, n), 65, 99),
            "Transit_Density": np.clip(55.0 + 13.0 * urban_density + 5.0 * dev_index + rng.normal(0, 4.5, n), 10, 100),
            "Carbon_Intensity": np.clip(
                420.0 - 78.0 * green_policy - 24.0 * urban_density + 18.0 * dev_index + rng.normal(0, 28.0, n),
                90,
                750,
            ),
            "Energy_Cost": np.clip(0.14 - 0.018 * green_policy - 0.012 * dev_index + rng.normal(0, 0.015, n), 0.06, 0.30),
            "PM25_Index": np.clip(36.0 - 9.5 * green_policy - 6.0 * urban_density + rng.normal(0, 4.8, n), 6, 85),
            "Green_Cover": np.clip(32.0 + 7.5 * green_policy - 6.2 * urban_density + rng.normal(0, 3.8, n), 8, 70),
        }
    )

    # Inject realistic missing entries (~5%) and sensor spike outliers (~4%)
    for col in df_raw.columns:
        miss_idx = rng.choice(n, size=int(0.05 * n), replace=False)
        df_raw.loc[miss_idx, col] = np.nan

    spike_rows = rng.choice(n, size=8, replace=False)
    df_raw.loc[spike_rows[:4], "Carbon_Intensity"] *= 2.8
    df_raw.loc[spike_rows[4:], "PM25_Index"] *= 3.4

    pipeline = DataPreprocessor(
        impute_strategy="knn",
        outlier_method="isolation_forest",
        outlier_action="clip",
        contamination=0.05,
        scaling_method="minmax",
        correlation_method="pearson",
        random_state=42,
    )
    report = pipeline.run(df_raw)
    print(report.summary())

    assert report.correlation is not None
    fig, _ = plot_correlation_heatmap(
        report.correlation,
        style="split",
        title="Urban Sustainability Indicators: Correlation & Significance Matrix",
        palette="nature",
        save_path=GALLERY_DIR / "01_correlation_heatmap.png",
        dpi=300,
    )
    plt.close(fig)
    print("  -> Saved assets/gallery/01_correlation_heatmap.png")


def run_optimizer_convergence_demo() -> None:
    """Demo 2: Multi-seed heuristic convergence comparison (PSO vs GA vs SA on 5D Rastrigin)."""
    print("\n[2/5] Running Heuristic Optimizer Convergence Comparison (PSO vs GA vs SA)...")
    dim = 5
    bounds = [(-5.12, 5.12)] * dim
    n_runs = 12
    max_iter = 120

    pso_runs = [
        PSO(n_particles=40, max_iter=max_iter, seed=100 + i).optimize(benchmarks.rastrigin, bounds)
        for i in range(n_runs)
    ]
    ga_runs = [
        GA(pop_size=40, max_iter=max_iter, seed=200 + i).optimize(benchmarks.rastrigin, bounds)
        for i in range(n_runs)
    ]
    sa_runs = [
        SA(
            max_iter=max_iter,
            t_initial=45.0,
            cooling_rate=0.955,
            steps_per_iter=25,
            step_scale=0.22,
            seed=300 + i,
        ).optimize(benchmarks.rastrigin, bounds)
        for i in range(n_runs)
    ]

    results = {
        "PSO": pso_runs,
        "GA": ga_runs,
        "SA": sa_runs,
    }

    for algo, runs in results.items():
        finals = [r.best_fitness for r in runs]
        print(f"  {algo:4s}: mean={np.mean(finals):.3f}, std={np.std(finals):.3f}, best={np.min(finals):.3f}")

    fig, _ = plot_convergence_comparison(
        results,
        title="Metaheuristic Convergence Benchmark on 5D Rastrigin Landscape",
        subtitle=f"{n_runs} independent random seeds per algorithm (domain [-5.12, 5.12]^5, global min = 0)",
        xlabel="Iteration",
        ylabel="Best Objective Value f(x)",
        band_mode="ci95",
        show_inset=True,
        show_distribution=True,
        palette="nature",
        save_path=GALLERY_DIR / "02_convergence_comparison.png",
        dpi=300,
    )
    plt.close(fig)
    print("  -> Saved assets/gallery/02_convergence_comparison.png")


def run_mcda_evaluation_demo() -> None:
    """Demo 3: AHP + Entropy-TOPSIS + Grey Relational Analysis + Monte Carlo Rank Stability."""
    print("\n[3/5] Running Multi-Criteria Evaluation Demo (AHP + Entropy-TOPSIS + GRA)...")
    criteria = [
        "LCOE_Cost",
        "Capacity_Factor",
        "Grid_Stability",
        "Carbon_Saved",
        "Land_Footprint",
        "Scalability",
    ]
    directions = {
        "LCOE_Cost": "negative",
        "Capacity_Factor": "positive",
        "Grid_Stability": "positive",
        "Carbon_Saved": "positive",
        "Land_Footprint": "negative",
        "Scalability": "positive",
    }

    sites = pd.DataFrame(
        [
            [44.0, 56.0, 92.5, 480.0, 12.0, 88.0],  # Nordic-Hydro
            [49.5, 48.0, 89.0, 445.0, 14.5, 82.0],  # Alpine-Pumped
            [38.0, 34.0, 79.5, 410.0, 21.0, 91.0],  # Iberian-Solar
            [42.0, 51.0, 84.0, 465.0, 15.0, 86.0],  # Coastal-Wind
            [36.5, 42.0, 86.5, 495.0, 18.0, 94.0],  # Desert-Hybrid
            [54.0, 74.0, 95.0, 420.0, 9.5, 68.0],   # Valley-Geo
            [51.0, 44.0, 91.0, 390.0, 13.0, 77.0],  # Basin-Storage
            [58.5, 39.0, 88.0, 360.0, 8.5, 74.0],   # Metro-Microgrid
        ],
        index=[
            "Nordic-Hydro",
            "Alpine-Pumped",
            "Iberian-Solar",
            "Coastal-Wind",
            "Desert-Hybrid",
            "Valley-Geo",
            "Basin-Storage",
            "Metro-Microgrid",
        ],
        columns=criteria,
    )

    # Pairwise Saaty judgment matrix (consistent: CR < 0.05)
    ahp_matrix = np.array(
        [
            [1.0, 1.5, 1.0, 1.0, 3.0, 2.0],
            [1 / 1.5, 1.0, 0.75, 0.75, 2.5, 1.5],
            [1.0, 1 / 0.75, 1.0, 1.0, 3.0, 2.0],
            [1.0, 1 / 0.75, 1.0, 1.0, 3.0, 2.0],
            [1 / 3.0, 1 / 2.5, 1 / 3.0, 1 / 3.0, 1.0, 0.67],
            [0.5, 1 / 1.5, 0.5, 0.5, 1.5, 1.0],
        ],
        dtype=float,
    )
    # Enforce exact reciprocals on lower triangle
    for i in range(len(criteria)):
        for j in range(i + 1, len(criteria)):
            ahp_matrix[j, i] = 1.0 / ahp_matrix[i, j]

    ahp_res = AHPAnalyzer(method="eigen").analyze(ahp_matrix, criteria=criteria)
    print(ahp_res.summary())

    entropy_res = EntropyWeightMethod().fit(sites, directions=directions)
    combined_w = combine_weights(ahp_res.weights, entropy_res.weights, alpha=0.45, mode="linear")

    topsis_engine = EntropyTOPSIS(normalization="vector")
    topsis_res = topsis_engine.evaluate(sites, directions=directions, weights=combined_w)
    topsis_res.entropy_result = entropy_res

    gra_res = GreyRelationalAnalysis(rho=0.5).evaluate(sites, directions=directions, weights=combined_w)

    stability_res = SensitivityAnalyzer.weight_rank_stability(
        scoring_fn=lambda w: topsis_engine.evaluate(sites, directions=directions, weights=w).scores,
        base_weights=combined_w,
        perturbation_scale=0.20,
        n_trials=400,
        seed=42,
    )
    print(
        f"  Top-ranked site: {topsis_res.ranking_table.index[0]} | "
        f"Mean Spearman rho={stability_res.mean_spearman:.3f}, Top-1 stability={stability_res.top1_stability:.1%}"
    )

    fig, _ = plot_mcda_dashboard(
        topsis_res,
        gra_result=gra_res,
        ahp_result=ahp_res,
        rank_stability=stability_res,
        title="Renewable Site Selection: AHP–Entropy–TOPSIS, GRA & Rank Stability",
        palette="nature",
        save_path=GALLERY_DIR / "03_mcda_evaluation_dashboard.png",
        dpi=300,
    )
    plt.close(fig)
    print("  -> Saved assets/gallery/03_mcda_evaluation_dashboard.png")


def run_sensitivity_demo() -> None:
    """Demo 4: OAT Tornado chart + 2D/3D multi-parameter response surface."""
    print("\n[4/5] Running Sensitivity Analysis Demo (Tornado + Response Surface)...")

    def microgrid_npv(params: dict[str, float]) -> float:
        """Nonlinear techno-economic Net Present Value (M$) model for a hybrid microgrid."""
        irrad = params["Solar_Irradiance"]
        eta = params["Battery_Efficiency"]
        hours = params["Storage_Hours"]
        tariff = params["Electricity_Tariff"]
        carbon = params["Carbon_Price"]
        capex = params["Capital_Cost"]
        disc = params["Discount_Rate"]

        # Energy yield with diminishing storage capture returns + realistic ultra-high efficiency CAPEX tradeoff
        capture = 1.0 - math.exp(-0.45 * hours * eta)
        annual_mwh = 42.0 * irrad * (0.50 + 0.65 * capture)
        annual_rev = annual_mwh * (tariff + 0.00045 * carbon)

        # Nonlinear battery CAPEX penalty for over-sizing storage hours & pushing round-trip efficiency near 1.0
        eff_premium = 4.2 * (max(0.0, eta - 0.80) ** 2.2)
        total_capex = capex * (1.0 + 0.068 * (hours**1.32) + eff_premium)
        annuity = (1.0 - (1.0 + disc) ** (-15.0)) / max(disc, 1e-4)
        annual_om = 0.024 * total_capex
        return float((annual_rev - annual_om) * annuity - total_capex)

    base_params = {
        "Solar_Irradiance": 5.2,      # kWh/m2/day
        "Battery_Efficiency": 0.82,   # round-trip efficiency
        "Storage_Hours": 4.8,         # hours of rated dispatch
        "Electricity_Tariff": 0.145,  # $/kWh
        "Carbon_Price": 75.0,         # $/tCO2
        "Capital_Cost": 185.0,        # M$
        "Discount_Rate": 0.065,       # annual rate
    }

    tornado_res = SensitivityAnalyzer.one_at_a_time(
        microgrid_npv,
        base_params,
        perturbation=0.20,
        custom_ranges={"Battery_Efficiency": (0.70, 0.88)},
    )
    print(f"  Baseline NPV = {tornado_res.base_output:.2f} M$ | Top driver: {tornado_res.table.iloc[0]['parameter']}")

    fig_t, _ = plot_tornado(
        tornado_res,
        title="Microgrid NPV Sensitivity Analysis (±20% OAT Parameter Perturbation)",
        xlabel="Net Present Value (Million USD)",
        palette="nature",
        save_path=GALLERY_DIR / "04_sensitivity_tornado.png",
        dpi=300,
    )
    plt.close(fig_t)
    print("  -> Saved assets/gallery/04_sensitivity_tornado.png")

    surface_res = SensitivityAnalyzer.response_surface(
        microgrid_npv,
        base_params,
        param_x="Storage_Hours",
        param_y="Battery_Efficiency",
        x_range=(1.5, 9.5),
        y_range=(0.72, 0.97),
        grid_size=40,
        output_name="Net Present Value (M$)",
    )
    fig_s, _ = plot_response_surface(
        surface_res,
        mode="dual",
        title="Joint Parameter Sensitivity Surface: Storage Sizing vs. Efficiency",
        cmap="viridis",
        optimize_direction="max",
        palette="nature",
        save_path=GALLERY_DIR / "05_sensitivity_surface.png",
        dpi=300,
    )
    plt.close(fig_s)
    print("  -> Saved assets/gallery/05_sensitivity_surface.png")


def run_dynamic_animations_demo() -> None:
    """Demo 5: Dynamic GIFs for A* vs Dijkstra grid pathfinding and 2D PSO convergence."""
    print("\n[5/5] Generating Dynamic Animations (Pathfinding & Swarm Convergence GIFs)...")

    grid, start, goal = GridMap.create_demo_map(rows=36, cols=48, allow_diagonal=True)
    dijkstra_res = DijkstraPlanner().plan_grid(grid, start, goal)
    astar_res = AStarPlanner(heuristic="octile", weight=1.0).plan_grid(grid, start, goal)

    speedup = dijkstra_res.nodes_expanded / max(1, astar_res.nodes_expanded)
    print(
        f"  Dijkstra expanded {dijkstra_res.nodes_expanded} nodes (cost={dijkstra_res.total_cost:.2f}) | "
        f"A* expanded {astar_res.nodes_expanded} nodes (cost={astar_res.total_cost:.2f}, {speedup:.2f}x fewer nodes)"
    )

    animate_pathfinding_comparison(
        grid,
        start,
        goal,
        results=[dijkstra_res, astar_res],
        save_path=GALLERY_DIR / "06_pathfinding_astar_vs_dijkstra.gif",
        title="Grid Path Planning: Dijkstra Exhaustive Wavefront vs. A* Heuristic Search",
        fps=15,
        max_search_frames=54,
        path_frames=16,
        hold_frames=20,
        dpi=130,
    )
    print("  -> Saved assets/gallery/06_pathfinding_astar_vs_dijkstra.gif")

    # Bonus GIF: 2D PSO swarm converging on the multimodal Ackley landscape
    pso_2d = PSO(n_particles=30, max_iter=55, w_start=0.88, w_end=0.35, seed=7).optimize(
        benchmarks.ackley,
        bounds=[(-4.5, 4.5), (-4.5, 4.5)],
        record_snapshots=True,
    )
    animate_swarm_convergence(
        benchmarks.ackley,
        bounds=[(-4.5, 4.5), (-4.5, 4.5)],
        result=pso_2d,
        save_path=GALLERY_DIR / "07_pso_landscape_convergence.gif",
        title="Particle Swarm Optimization: 2D Ackley Multimodal Convergence",
        fps=12,
        dpi=125,
    )
    print("  -> Saved assets/gallery/07_pso_landscape_convergence.gif")


def main() -> None:
    """Execute all OptiVis-Toolkit showcase demos end-to-end."""
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== OptiVis-Toolkit Showcase Runner ===")
    print(f"Output gallery directory: {GALLERY_DIR}")

    run_preprocessing_demo()
    run_optimizer_convergence_demo()
    run_mcda_evaluation_demo()
    run_sensitivity_demo()
    run_dynamic_animations_demo()

    # v2.0 MCM/ICM A/C-track showcase figures (08..11)
    from examples.run_v2_demos import (
        run_forecast_demo,
        run_nsga2_pareto_demo,
        run_ode_dynamics_demo,
        run_shap_explainability_demo,
    )

    run_nsga2_pareto_demo()
    run_ode_dynamics_demo()
    run_forecast_demo()
    run_shap_explainability_demo()

    print("\nAll showcase figures and GIF animations generated successfully!")


if __name__ == "__main__":
    main()
