"""OptiVis-Toolkit v2.0 MCM/ICM A-Track & C-Track Showcase Generator.

Generates 4 new 300-DPI publication figures (+ vector PDFs) in ``assets/gallery/``:
  - 08_pareto_nsga2.png        : NSGA-II Pareto Front + Knee Optimum + Hypervolume Convergence
  - 09_ode_phase_ensemble.png  : Coupled ODE Monte Carlo Uncertainty Bands + Phase Portrait
  - 10_forecast_comparison.png : Leakage-Free TimeSeriesSplit Forecast + CV Bars + Residual Check
  - 11_shap_explainability.png : Model-Agnostic Shapley Global Bar + Beeswarm Attribution
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from optivis.modeling import ModelExplainer, ODESystem, TimeSeriesBenchmarker, lotka_volterra
from optivis.optimizers import NSGA2
from optivis.sciplot import (
    plot_forecast_comparison,
    plot_ode_ensemble,
    plot_pareto_front,
    plot_shap_summary,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GALLERY_DIR = REPO_ROOT / "assets" / "gallery"


def run_nsga2_pareto_demo() -> None:
    """Demo 6 (v2.0): Multi-objective microgrid efficiency vs lifecycle cost Pareto optimization."""
    print("\n[v2.0 1/4] Running NSGA-II Multi-Objective Pareto Demo...")

    def microgrid_biobj(x: np.ndarray) -> tuple[float, float]:
        # x[0]: storage hours [1, 10], x[1]: renewable oversizing [0.8, 2.2], x[2]: dispatch aggressiveness [0, 1]
        h, r, a = float(x[0]), float(x[1]), float(x[2])
        capture = 1.0 - np.exp(-0.38 * h * (0.65 + 0.35 * a))
        resilience = 62.0 + 34.0 * (1.0 - np.exp(-1.15 * r)) * (0.45 + 0.55 * capture) - 3.2 * (a - 0.65) ** 2
        cost = 8.5 + 1.15 * (h**1.28) + 4.4 * (r**1.55) + 1.8 * (a**2)
        return float(resilience), float(cost)

    res = NSGA2(pop_size=64, max_iter=80, seed=2027).optimize(
        microgrid_biobj,
        bounds=[(1.0, 10.0), (0.8, 2.2), (0.0, 1.0)],
        maximize=[True, False],
        objective_names=["System Resilience (%)", "Lifecycle Cost (M$)"],
    )
    print(
        f"  Pareto front size = {len(res.pareto_objectives)} | "
        f"Knee = ({res.knee_objective[0]:.2f}%, ${res.knee_objective[1]:.2f}M) | "
        f"Final HV = {res.hypervolume_history[-1]:.2f}"
    )

    fig, _ = plot_pareto_front(
        res,
        title="NSGA-II Multi-Objective Optimization: Grid Resilience vs. Lifecycle Cost",
        palette="nature",
        save_path=GALLERY_DIR / "08_pareto_nsga2.png",
        dpi=300,
    )
    plt.close(fig)
    print("  -> Saved assets/gallery/08_pareto_nsga2.png")


def run_ode_dynamics_demo() -> None:
    """Demo 7 (v2.0): Coupled nonlinear ODE Monte Carlo ensemble + 2D phase portrait."""
    print("\n[v2.0 2/4] Running Coupled ODE Uncertainty Ensemble & Phase Portrait Demo...")
    base_params = {"alpha": 1.15, "beta": 0.42, "delta": 0.16, "gamma": 0.45, "K": 12.5}

    ens = ODESystem.monte_carlo_ensemble(
        lotka_volterra,
        y0=[4.5, 1.8],
        t_span=(0.0, 32.0),
        base_params=base_params,
        param_std_frac=0.07,
        n_trials=80,
        state_names=["Resource / Prey Stock (x)", "Consumer / Predator Load (y)"],
        n_points=260,
        seed=2027,
    )
    phase = ODESystem.phase_portrait(
        lotka_volterra,
        x_range=(0.0, 11.5),
        y_range=(0.0, 5.5),
        params=base_params,
        state_names=("Resource Stock (x)", "Consumer Load (y)"),
        grid_size=22,
        initial_conditions=[(1.4, 0.7), (4.5, 1.8), (9.8, 1.1), (8.5, 4.4), (2.2, 4.2)],
        t_max=28.0,
    )
    eq_summary = ", ".join(f"({e.coords[0]:.2f}, {e.coords[1]:.2f}): {e.stability}" for e in phase.equilibria)
    print(f"  Equilibria found: {eq_summary}")

    fig, _ = plot_ode_ensemble(
        ens,
        phase_result=phase,
        title="Nonlinear Coupled Resource–Consumer ODE: Uncertainty Bands & Phase Stability",
        xlabel="Normalized Time (t)",
        ylabel="Population / Stock Density",
        palette="nature",
        save_path=GALLERY_DIR / "09_ode_phase_ensemble.png",
        dpi=300,
    )
    plt.close(fig)
    print("  -> Saved assets/gallery/09_ode_phase_ensemble.png")


def run_forecast_demo() -> None:
    """Demo 8 (v2.0): Leakage-free rolling-origin CV time-series forecast benchmark."""
    print("\n[v2.0 3/4] Running TimeSeriesSplit Rolling-CV Forecast Benchmark Demo...")
    rng = np.random.default_rng(2027)
    n_months = 108
    t = np.arange(n_months, dtype=float)
    trend = 210.0 + 0.95 * t + 0.004 * (t**2)
    season = 26.0 * np.sin(2.0 * np.pi * t / 12.0 - 0.4) + 9.0 * np.cos(4.0 * np.pi * t / 12.0)
    ar_noise = np.zeros(n_months)
    eps = rng.normal(0.0, 4.5, size=n_months)
    for i in range(1, n_months):
        ar_noise[i] = 0.25 * ar_noise[i - 1] + eps[i]
    demand = trend + season + ar_noise

    dates = pd.date_range("2018-01-01", periods=n_months, freq="MS")
    s = pd.Series(demand, index=dates, name="Regional Grid Load (GWh)")

    bench = TimeSeriesBenchmarker(
        lags=(1, 2, 3, 6, 12),
        rolling_windows=(3, 6, 12),
        seasonal_period=12,
        n_splits=5,
        horizon=12,
        n_bootstrap=250,
        seed=2027,
    )
    res = bench.benchmark(s)
    print(res.metrics_table.to_string(index=False))
    print(
        f"  Best model: {res.best_model_name} | "
        f"Ljung-Box p={res.diagnostics.ljung_box_p:.3f} | Shapiro p={res.diagnostics.shapiro_p:.3f}"
    )

    fig, _ = plot_forecast_comparison(
        res,
        title="Regional Energy Load Forecast: Rolling-Origin CV & Residual Diagnostics",
        xlabel="Month",
        ylabel="Monthly Energy Demand (GWh)",
        palette="nature",
        save_path=GALLERY_DIR / "10_forecast_comparison.png",
        dpi=300,
    )
    plt.close(fig)
    print("  -> Saved assets/gallery/10_forecast_comparison.png")


def run_shap_explainability_demo() -> None:
    """Demo 9 (v2.0): Gradient Boosting + exact-efficiency Shapley feature attribution."""
    print("\n[v2.0 4/4] Running Model-Agnostic Shapley Explainability Demo...")
    rng = np.random.default_rng(2027)
    n = 260
    X = pd.DataFrame(
        {
            "Renewable_Share": rng.uniform(15.0, 85.0, n),
            "Storage_Hours": rng.uniform(1.0, 9.0, n),
            "Peak_Demand_Ratio": rng.uniform(1.1, 2.3, n),
            "Grid_Interconnect": rng.uniform(0.2, 1.0, n),
            "Carbon_Price": rng.uniform(25.0, 140.0, n),
            "Ambient_Temp_Dev": rng.normal(0.0, 3.5, n),
            "Maintenance_Lag": rng.uniform(0.0, 12.0, n),
        }
    )
    y = (
        48.0
        + 0.34 * X["Renewable_Share"]
        + 3.1 * np.sqrt(X["Storage_Hours"]) * (0.6 + 0.008 * X["Renewable_Share"])
        - 14.5 * (X["Peak_Demand_Ratio"] - 1.1) ** 1.35
        + 11.0 * X["Grid_Interconnect"]
        + 0.06 * X["Carbon_Price"]
        - 0.75 * np.abs(X["Ambient_Temp_Dev"])
        - 0.45 * X["Maintenance_Lag"]
        + rng.normal(0.0, 1.5, n)
    )

    model = GradientBoostingRegressor(n_estimators=140, max_depth=3, learning_rate=0.06, random_state=2027)
    model.fit(X, y)

    shap_res = ModelExplainer.explain_shapley(
        model,
        X.iloc[:90],
        X_background=X.iloc[90:150],
        n_permutations=40,
        max_background=48,
        seed=2027,
    )
    print(f"  Max Shapley efficiency error: {shap_res.max_efficiency_error:.2e}")
    print(shap_res.importance_table[["feature", "mean_abs_shap", "normalized_importance", "direction_corr"]].to_string(index=False))

    fig, _ = plot_shap_summary(
        shap_res,
        title="Policy Lever Attribution (Shapley Values): Drivers of Grid Resilience Score",
        palette="nature",
        save_path=GALLERY_DIR / "11_shap_explainability.png",
        dpi=300,
    )
    plt.close(fig)
    print("  -> Saved assets/gallery/11_shap_explainability.png")


def main() -> None:
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    run_nsga2_pareto_demo()
    run_ode_dynamics_demo()
    run_forecast_demo()
    run_shap_explainability_demo()
    print("\nAll OptiVis-Toolkit v2.0 gallery figures generated successfully!")


if __name__ == "__main__":
    main()
