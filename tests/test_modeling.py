"""Tests for v2.0 modeling modules: ODE dynamics, rolling-CV forecasting, and Shapley explainability."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from optivis.modeling import (
    ModelExplainer,
    ODESystem,
    TimeSeriesBenchmarker,
    compute_residual_diagnostics,
    create_lag_features,
    lotka_volterra,
    seir_epidemic,
    van_der_pol,
)
from optivis.sciplot import (
    plot_bifurcation,
    plot_forecast_comparison,
    plot_ode_ensemble,
    plot_phase_portrait,
    plot_shap_summary,
    plot_shap_waterfall,
)


def test_ode_solve_and_seir_conservation() -> None:
    res = ODESystem.solve(
        seir_epidemic,
        y0=[0.99, 0.01, 0.0, 0.0],
        t_span=(0.0, 120.0),
        params={"beta": 0.45, "sigma": 0.2, "gamma": 0.1},
        state_names=["S", "E", "I", "R"],
        method="RK45",
    )
    assert res.success
    totals = np.sum(res.y, axis=0)
    assert np.allclose(totals, 1.0, atol=1e-5)
    df = res.to_dataframe()
    assert list(df.columns) == ["t", "S", "E", "I", "R"]


def test_ode_ensemble_phase_and_bifurcation(tmp_path) -> None:
    base_p = {"alpha": 1.1, "beta": 0.4, "delta": 0.15, "gamma": 0.45, "K": 12.0}
    ens = ODESystem.monte_carlo_ensemble(
        lotka_volterra,
        y0=[4.0, 2.0],
        t_span=(0.0, 25.0),
        base_params=base_p,
        param_std_frac=0.08,
        n_trials=24,
        state_names=["Prey", "Predator"],
        n_points=120,
        seed=42,
    )
    assert ens.n_succeeded == 24
    assert np.all(ens.upper_95 >= ens.lower_95 - 1e-12)
    assert np.all(ens.upper_50 >= ens.lower_50 - 1e-12)

    phase = ODESystem.phase_portrait(
        lotka_volterra,
        x_range=(0.0, 11.0),
        y_range=(0.0, 5.5),
        params=base_p,
        state_names=("Prey (x)", "Predator (y)"),
        grid_size=14,
        initial_conditions=[(2.0, 1.0), (8.0, 3.5), (5.0, 0.6)],
        t_max=20.0,
    )
    assert len(phase.trajectories) == 3
    # Coexistence equilibrium: x* = gamma/delta = 3.0, y* = alpha*(1 - x*/K)/beta = 2.0625
    coexist = [eq for eq in phase.equilibria if eq.coords[0] > 0.5 and eq.coords[1] > 0.5]
    assert len(coexist) == 1
    assert coexist[0].coords[0] == pytest.approx(3.0, abs=1e-3)
    assert coexist[0].stability in ("stable_focus", "stable_node")

    out_ens = tmp_path / "ode_ensemble.png"
    fig1, _ = plot_ode_ensemble(ens, phase_result=phase, save_path=out_ens, dpi=150, vector_formats=["pdf"])
    plt.close(fig1)
    assert out_ens.is_file() and out_ens.with_suffix(".pdf").is_file()

    out_ph = tmp_path / "phase.png"
    fig2, _ = plot_phase_portrait(phase, save_path=out_ph, dpi=150)
    plt.close(fig2)
    assert out_ph.is_file()

    bif = ODESystem.bifurcation_scan(
        van_der_pol,
        y0=[1.0, 0.0],
        t_span=(0.0, 30.0),
        param_name="mu",
        param_values=np.linspace(-0.4, 1.2, 10),
        base_params={"mu": 0.5},
        state_index=0,
        state_name="x",
        n_points=200,
    )
    assert bif.scatter_params.size >= 10
    out_bif = tmp_path / "bifurcation.png"
    fig3, _ = plot_bifurcation(bif, save_path=out_bif, dpi=150)
    plt.close(fig3)
    assert out_bif.is_file()


def test_timeseries_benchmarker_and_plot(tmp_path) -> None:
    rng = np.random.default_rng(42)
    t = np.arange(96)
    y = 100.0 + 0.45 * t + 12.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.8, size=t.size)
    idx = pd.date_range("2019-01-01", periods=t.size, freq="MS")
    s = pd.Series(y, index=idx, name="Monthly Demand")

    X_lag, y_lag = create_lag_features(s, lags=(1, 2, 3), rolling_windows=(3, 6), seasonal_period=12)
    assert len(X_lag) == len(y_lag)
    assert not X_lag.isna().any().any()

    bench = TimeSeriesBenchmarker(
        lags=(1, 2, 3, 6),
        rolling_windows=(3, 6),
        seasonal_period=12,
        n_splits=4,
        horizon=10,
        n_bootstrap=80,
        seed=42,
    )
    res = bench.benchmark(s)
    assert len(res.metrics_table) == 4
    assert res.best_model_name == str(res.metrics_table.iloc[0]["Model"])
    assert res.future_mean.size == 10
    assert np.all(res.future_upper_95 >= res.future_lower_95)
    assert np.all(res.future_upper_80 >= res.future_lower_80)
    assert 0.0 <= res.diagnostics.ljung_box_p <= 1.0

    # Pure white noise residual diagnostic sanity check
    diag_wn = compute_residual_diagnostics(rng.normal(0.0, 1.0, size=120))
    assert diag_wn.ljung_box_p > 0.01

    out_png = tmp_path / "forecast.png"
    fig, axes_dict = plot_forecast_comparison(res, save_path=out_png, dpi=150, vector_formats=["pdf"])
    plt.close(fig)
    assert set(axes_dict.keys()) == {"forecast", "cv", "residuals"}
    assert out_png.is_file() and out_png.with_suffix(".pdf").is_file()


def test_shapley_exact_efficiency_and_linear_recovery(tmp_path) -> None:
    rng = np.random.default_rng(123)
    X = pd.DataFrame(
        {
            "Solar": rng.normal(5.0, 1.5, 80),
            "Storage": rng.normal(2.0, 0.8, 80),
            "Demand": rng.normal(10.0, 2.0, 80),
            "Noise": rng.normal(0.0, 1.0, 80),
        }
    )
    # Exact linear ground truth: y = 3*Solar + 2*Storage - 1.5*Demand + 0*Noise
    y = 3.0 * X["Solar"] + 2.0 * X["Storage"] - 1.5 * X["Demand"] + 10.0

    lin = LinearRegression().fit(X, y)
    res_lin = ModelExplainer.explain_shapley(lin, X.iloc[:20], X_background=X, n_permutations=20, max_background=80, seed=42)
    # Efficiency axiom holds to floating-point precision
    assert res_lin.max_efficiency_error < 1e-10
    # For a linear model, exact Shapley phi_j(x) = w_j * (x_j - E[X_j])!
    expected_solar = 3.0 * (X.iloc[:20]["Solar"].to_numpy() - float(X["Solar"].mean()))
    assert np.allclose(res_lin.shap_values[:, 0], expected_solar, atol=1e-10)
    # Noise feature must have ~0 importance
    noise_row = res_lin.importance_table.loc[res_lin.importance_table["feature"] == "Noise"]
    assert float(noise_row["mean_abs_shap"].iloc[0]) < 1e-10

    # Nonlinear GradientBoosting + plots + permutation importance
    y_nl = y + 0.5 * X["Solar"] * X["Storage"] + rng.normal(0.0, 0.4, 80)
    gbr = GradientBoostingRegressor(n_estimators=60, max_depth=3, random_state=42).fit(X, y_nl)
    res_nl = ModelExplainer.explain_shapley(gbr, X.iloc[:30], X_background=X, n_permutations=24, max_background=40, seed=7)
    assert res_nl.max_efficiency_error < 1e-10

    perm_df = ModelExplainer.permutation_importance(gbr, X, y_nl, scoring="neg_rmse", n_repeats=10, seed=7)
    assert perm_df.iloc[0]["feature"] in ("Solar", "Demand", "Storage")

    out_sum = tmp_path / "shap_summary.png"
    fig1, _ = plot_shap_summary(res_nl, save_path=out_sum, dpi=150, vector_formats=["pdf"])
    plt.close(fig1)
    assert out_sum.is_file() and out_sum.with_suffix(".pdf").is_file()

    out_wf = tmp_path / "shap_waterfall.png"
    fig2, _ = plot_shap_waterfall(res_nl, sample_idx=0, save_path=out_wf, dpi=150)
    plt.close(fig2)
    assert out_wf.is_file()
