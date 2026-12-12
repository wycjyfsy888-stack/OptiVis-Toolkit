"""Unit tests for optivis.evaluation (Entropy-TOPSIS, AHP, GRA, Sensitivity)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optivis.evaluation import (
    AHPAnalyzer,
    EntropyTOPSIS,
    EntropyWeightMethod,
    GreyRelationalAnalysis,
    SensitivityAnalyzer,
    combine_weights,
)


def _decision_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Cost": [100.0, 140.0, 180.0, 220.0],
            "Efficiency": [95.0, 88.0, 76.0, 62.0],
            "Reliability": [92.0, 85.0, 80.0, 70.0],
            "ConstantMetric": [10.0, 10.0, 10.0, 10.0],
        },
        index=["Alt_Best", "Alt_Good", "Alt_Mid", "Alt_Low"],
    )


def test_entropy_topsis_ranks_dominant_alternative_first() -> None:
    df = _decision_df()
    dirs = {
        "Cost": "negative",
        "Efficiency": "positive",
        "Reliability": "positive",
        "ConstantMetric": "positive",
    }
    ent = EntropyWeightMethod().fit(df, directions=dirs)
    assert ent.weights.sum() == pytest.approx(1.0)
    assert ent.weights["ConstantMetric"] < 1e-6

    res = EntropyTOPSIS().evaluate(df, directions=dirs)
    assert res.ranking_table.index[0] == "Alt_Best"
    assert res.ranking_table.index[-1] == "Alt_Low"
    assert (res.scores >= 0.0).all() and (res.scores <= 1.0).all()

    blended = combine_weights([0.4, 0.3, 0.2, 0.1], ent.weights, alpha=0.5, mode="linear")
    assert blended.sum() == pytest.approx(1.0)
    blended_mult = combine_weights([0.4, 0.3, 0.2, 0.1], ent.weights, mode="multiplicative")
    assert blended_mult.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("method", ["eigen", "geometric", "arithmetic"])
def test_ahp_consistent_and_inconsistent_matrices(method: str) -> None:
    consistent = np.array(
        [
            [1.0, 2.0, 4.0],
            [0.5, 1.0, 2.0],
            [0.25, 0.5, 1.0],
        ]
    )
    res = AHPAnalyzer(method=method).analyze(consistent, criteria=["A", "B", "C"])  # type: ignore[arg-type]
    assert res.is_consistent is True
    assert res.cr < 1e-6
    assert res.weights["A"] == pytest.approx(4.0 / 7.0, rel=1e-4)

    # Deliberately circular inconsistent preference: A > B > C > A
    inconsistent = np.array(
        [
            [1.0, 5.0, 1 / 5.0],
            [1 / 5.0, 1.0, 5.0],
            [5.0, 1 / 5.0, 1.0],
        ]
    )
    bad = AHPAnalyzer(method=method).analyze(inconsistent, criteria=["A", "B", "C"])  # type: ignore[arg-type]
    assert bad.is_consistent is False
    assert bad.cr > 0.10
    assert len(bad.inconsistency_diagnostics) == 3

    # Non-reciprocal matrix should raise ValueError
    with pytest.raises(ValueError, match="reciprocal"):
        AHPAnalyzer().analyze(np.array([[1.0, 3.0], [3.0, 1.0]]))


def test_grey_relational_analysis_ranking_and_association() -> None:
    df = _decision_df().drop(columns=["ConstantMetric"])
    gra = GreyRelationalAnalysis(rho=0.5)
    res = gra.evaluate(df, directions={"Cost": "negative", "Efficiency": "positive", "Reliability": "positive"})
    assert res.ranking_table.index[0] == "Alt_Best"
    assert res.ranking_table.index[-1] == "Alt_Low"

    t = np.linspace(1, 10, 20)
    assoc_df = pd.DataFrame(
        {
            "Target": 2.0 * t + 1.0,
            "StrongFactor": 2.0 * t + 1.1,
            "WeakFactor": np.sin(t) * 5.0 + 10.0,
        }
    )
    assoc = gra.factor_association(assoc_df, target_col="Target")
    assert assoc.index[0] == "StrongFactor"
    assert assoc["StrongFactor"] > assoc["WeakFactor"]


def test_sensitivity_oat_surface_and_rank_stability() -> None:
    def linear_model(p: dict[str, float]) -> float:
        return 3.0 * p["a"] - 2.0 * p["b"] + 0.5 * p["c"]

    base = {"a": 10.0, "b": 10.0, "c": 10.0}
    tornado = SensitivityAnalyzer.one_at_a_time(linear_model, base, perturbation=0.20)
    assert tornado.base_output == pytest.approx(15.0)
    assert tornado.table.iloc[0]["parameter"] == "a"
    assert tornado.table.iloc[1]["parameter"] == "b"
    assert tornado.table.iloc[2]["parameter"] == "c"
    assert tornado.table.iloc[0]["swing"] == pytest.approx(12.0)

    surf = SensitivityAnalyzer.response_surface(
        linear_model,
        base,
        param_x="a",
        param_y="b",
        x_range=(5.0, 15.0),
        y_range=(5.0, 15.0),
        grid_size=11,
    )
    assert surf.grid_z.shape == (11, 11)
    assert surf.grid_z[0, -1] == pytest.approx(linear_model({"a": 15.0, "b": 5.0, "c": 10.0}))

    df = _decision_df().drop(columns=["ConstantMetric"])
    dirs = {"Cost": "negative", "Efficiency": "positive", "Reliability": "positive"}
    topsis = EntropyTOPSIS()
    base_w = pd.Series([0.34, 0.33, 0.33], index=df.columns)
    stab = SensitivityAnalyzer.weight_rank_stability(
        scoring_fn=lambda w: topsis.evaluate(df, directions=dirs, weights=w).scores,
        base_weights=base_w,
        perturbation_scale=0.15,
        n_trials=60,
        seed=11,
    )
    assert stab.top1_stability == pytest.approx(1.0)
    assert np.allclose(stab.rank_probabilities.sum(axis=1), 1.0)


def test_saltelli_sobol_matches_analytical_ishigami() -> None:
    """Verify Saltelli-Sobol S1/ST against the exact analytical Ishigami benchmark (a=7, b=0.1)."""
    a, b = 7.0, 0.1

    def ishigami_vec(X: np.ndarray) -> np.ndarray:
        return np.sin(X[:, 0]) + a * (np.sin(X[:, 1]) ** 2) + b * (X[:, 2] ** 4) * np.sin(X[:, 0])

    def ishigami_scalar(p: dict[str, float]) -> float:
        return float(np.sin(p["x1"]) + a * (np.sin(p["x2"]) ** 2) + b * (p["x3"] ** 4) * np.sin(p["x1"]))

    bounds = {"x1": (-np.pi, np.pi), "x2": (-np.pi, np.pi), "x3": (-np.pi, np.pi)}
    res_vec = SensitivityAnalyzer.sobol_sensitivity(
        ishigami_vec,
        bounds,
        n_base=2048,
        n_bootstrap=100,
        vectorized=True,
        seed=2027,
    )
    assert res_vec.n_evaluations == 2048 * 5
    by_name = res_vec.table.set_index("parameter")

    # Exact analytical values for Ishigami(a=7, b=0.1):
    # S1 = [0.3139, 0.4424, 0.0000], ST = [0.5576, 0.4424, 0.2437]
    assert by_name.loc["x1", "S1"] == pytest.approx(0.3139, abs=0.025)
    assert by_name.loc["x2", "S1"] == pytest.approx(0.4424, abs=0.025)
    assert by_name.loc["x3", "S1"] == pytest.approx(0.0, abs=0.025)
    assert by_name.loc["x1", "ST"] == pytest.approx(0.5576, abs=0.025)
    assert by_name.loc["x2", "ST"] == pytest.approx(0.4424, abs=0.025)
    assert by_name.loc["x3", "ST"] == pytest.approx(0.2437, abs=0.025)
    assert by_name.loc["x3", "interaction"] > 0.20

    # Scalar & vectorized paths must match identically for the same seed and n_base
    res_sc = SensitivityAnalyzer.sobol_sensitivity(
        ishigami_scalar,
        bounds,
        n_base=128,
        n_bootstrap=40,
        vectorized=False,
        seed=7,
    )
    res_v2 = SensitivityAnalyzer.sobol_sensitivity(
        ishigami_vec,
        bounds,
        n_base=128,
        n_bootstrap=40,
        vectorized=True,
        seed=7,
    )
    assert np.allclose(res_sc.table["ST"].to_numpy(), res_v2.table["ST"].to_numpy())

    # Centered estimator must maintain tight S1 CIs even under a large constant offset (+1000)
    res_shifted = SensitivityAnalyzer.sobol_sensitivity(
        lambda X: ishigami_vec(X) + 1000.0,
        bounds,
        n_base=512,
        n_bootstrap=60,
        vectorized=True,
        seed=2027,
    )
    assert float(res_shifted.table["S1_conf"].max()) < 0.12

    with pytest.raises(ValueError, match="power of 2"):
        SensitivityAnalyzer.sobol_sensitivity(ishigami_vec, bounds, n_base=100, vectorized=True)
