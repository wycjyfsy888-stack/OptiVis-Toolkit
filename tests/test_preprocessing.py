"""Unit tests for optivis.preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optivis.preprocessing import (
    DataPreprocessor,
    MissingValueImputer,
    MultiDimScaler,
    OutlierDetector,
    analyze_correlation,
    compute_vif,
    positivize_series,
)


def _sample_dirty_df() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    n = 80
    x1 = rng.normal(50.0, 5.0, n)
    x2 = 2.0 * x1 + rng.normal(0.0, 2.0, n)
    x3 = rng.uniform(10.0, 30.0, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})
    df.loc[[3, 15, 42], "x1"] = np.nan
    df.loc[[7, 29], "x2"] = np.nan
    # Inject clear outliers
    df.loc[0, "x1"] = 250.0
    df.loc[1, "x3"] = -120.0
    return df


@pytest.mark.parametrize("strategy", ["mean", "median", "mode", "knn", "iterative", "interpolate"])
def test_imputer_eliminates_nans(strategy: str) -> None:
    df = _sample_dirty_df()
    imputer = MissingValueImputer(strategy=strategy)  # type: ignore[arg-type]
    cleaned = imputer.fit_transform(df)
    assert cleaned.isna().sum().sum() == 0
    assert cleaned.shape == df.shape
    assert imputer.report_ is not None
    assert imputer.report_.total_missing_before == 5
    assert imputer.report_.total_missing_after == 0


@pytest.mark.parametrize("method", ["iqr", "zscore", "modified_zscore", "isolation_forest"])
def test_outlier_detectors_flag_injected_anomalies(method: str) -> None:
    df = MissingValueImputer(strategy="median").fit_transform(_sample_dirty_df())
    detector = OutlierDetector(method=method, contamination=0.05)  # type: ignore[arg-type]
    res = detector.detect(df)
    assert res.outlier_count >= 2
    assert 0 in res.outlier_indices
    assert 1 in res.outlier_indices

    clipped = detector.handle(df, res, action="clip")
    assert clipped.shape == df.shape
    assert clipped.loc[0, "x1"] < df.loc[0, "x1"]

    dropped = detector.handle(df, res, action="drop")
    assert len(dropped) == len(df) - res.outlier_count


@pytest.mark.parametrize("method", ["minmax", "zscore", "robust", "vector", "maxabs"])
def test_multidim_scaler_methods(method: str) -> None:
    df = pd.DataFrame({"a": [10.0, 20.0, 30.0, 40.0], "b": [4.0, 3.0, 2.0, 1.0], "const": [5.0, 5.0, 5.0, 5.0]})
    scaler = MultiDimScaler(method=method, directions={"a": "positive", "b": "negative"})  # type: ignore[arg-type]
    out = scaler.fit_transform(df)
    assert not out.isna().any().any()
    if method == "minmax":
        assert np.isclose(out["a"].min(), 0.0)
        assert np.isclose(out["a"].max(), 1.0)
        # b was negative-oriented, so smallest raw value (1.0 at index 3) becomes 1.0
        assert np.isclose(out["b"].iloc[3], 1.0)
    elif method == "vector":
        assert np.isclose(np.linalg.norm(out["a"]), 1.0)


def test_positivize_series_target_and_interval() -> None:
    s = pd.Series([0.0, 5.0, 10.0, 15.0])
    target_out = positivize_series(s, direction="target", target=10.0)
    assert target_out.iloc[2] == pytest.approx(1.0)
    assert target_out.iloc[0] == pytest.approx(0.0)

    interval_out = positivize_series(s, direction="interval", interval=(5.0, 10.0))
    assert interval_out.iloc[1] == pytest.approx(1.0)
    assert interval_out.iloc[2] == pytest.approx(1.0)
    assert interval_out.iloc[0] < 1.0


def test_correlation_and_vif() -> None:
    rng = np.random.default_rng(9)
    a = rng.normal(0, 1, 100)
    b = 3.0 * a + rng.normal(0, 0.15, 100)
    c = rng.normal(0, 1, 100)
    df = pd.DataFrame({"a": a, "b": b, "c": c})

    summary = analyze_correlation(df, method="pearson", top_k=3)
    assert summary.corr_matrix.loc["a", "b"] > 0.95
    assert summary.pvalue_matrix.loc["a", "b"] < 0.001
    assert summary.top_pairs.iloc[0]["significance"] == "***"
    assert summary.vif["a"] > 10.0
    assert "Correlation Analysis Summary" in summary.to_markdown()

    vif = compute_vif(df)
    assert vif["c"] < 2.0


def test_data_preprocessor_end_to_end() -> None:
    df = _sample_dirty_df()
    pipe = DataPreprocessor(
        impute_strategy="knn",
        outlier_method="iqr",
        outlier_action="clip",
        scaling_method="minmax",
        correlation_method="spearman",
    )
    report = pipe.run(df)
    assert report.cleaned_data.isna().sum().sum() == 0
    assert report.scaled_data.min().min() >= -1e-9
    assert report.scaled_data.max().max() <= 1.0 + 1e-9
    assert report.correlation is not None
    assert "Cleaned shape" in report.summary()
