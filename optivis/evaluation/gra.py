"""Grey Relational Analysis (Deng's GRA) for small-sample multi-factor evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from optivis.preprocessing.scaling import IndicatorDirection, positivize_series

GRANormalization = Literal["minmax", "mean", "initial", "none"]


@dataclass
class GRAResult:
    """Output bundle from Grey Relational Analysis."""

    relational_coefficients: pd.DataFrame
    relational_grades: pd.Series
    ranks: pd.Series
    reference_series: pd.Series
    weights: pd.Series
    rho: float
    ranking_table: pd.DataFrame


class GreyRelationalAnalysis:
    """Deng's Grey Relational Analysis (GRA) for multi-criteria ranking and factor association.

    Supports two common MCM/ICM modes:
    1. ``evaluate()``: rank alternatives (rows) against an optimal reference sequence
       (automatically derived as the best value of each oriented criterion, or custom-supplied).
    2. ``factor_association()``: quantify how strongly each explanatory factor (column)
       moves with a designated target/reference column.

    Parameters
    ----------
    rho:
        Distinguishing (resolution) coefficient in ``(0, 1]`` (standard value ``0.5``).
    normalization:
        Dimensionless scaling scheme: ``"minmax"``, ``"mean"``, ``"initial"``, or ``"none"``.
    """

    def __init__(
        self,
        rho: float = 0.5,
        normalization: GRANormalization = "minmax",
    ) -> None:
        if not 0.0 < rho <= 1.0:
            raise ValueError("Distinguishing coefficient rho must be in (0, 1].")
        if normalization not in ("minmax", "mean", "initial", "none"):
            raise ValueError("normalization must be 'minmax', 'mean', 'initial', or 'none'.")
        self.rho = float(rho)
        self.normalization: GRANormalization = normalization

    def _normalize_df(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
        if self.normalization == "none":
            return df.astype(float).copy()
        for col in df.columns:
            s = df[col].astype(float)
            if self.normalization == "minmax":
                span = float(s.max() - s.min())
                out[col] = (s - float(s.min())) / span if span > 0 else 1.0
            elif self.normalization == "mean":
                m = float(s.mean())
                out[col] = s / m if abs(m) > 1e-12 else s
            elif self.normalization == "initial":
                first = float(s.iloc[0])
                out[col] = s / first if abs(first) > 1e-12 else s
        return out

    def evaluate(
        self,
        data: pd.DataFrame,
        directions: Mapping[str, IndicatorDirection] | Sequence[IndicatorDirection] | None = None,
        weights: Mapping[str, float] | Sequence[float] | pd.Series | None = None,
        reference: Mapping[str, float] | Sequence[float] | pd.Series | None = None,
    ) -> GRAResult:
        """Compute Grey Relational Grades across alternatives (rows)."""
        if not isinstance(data, pd.DataFrame) or data.shape[0] < 2:
            raise ValueError("GRA evaluation expects a DataFrame with at least 2 rows.")

        cols = data.columns.tolist()
        if directions is None:
            dir_map: dict[str, IndicatorDirection] = {c: "positive" for c in cols}
        elif isinstance(directions, Mapping):
            dir_map = {c: directions.get(c, "positive") for c in cols}
        else:
            if len(directions) != len(cols):
                raise ValueError("Length of directions must match number of columns.")
            dir_map = dict(zip(cols, directions))

        oriented = pd.DataFrame(
            {c: positivize_series(data[c], direction=dir_map[c]) for c in cols},
            index=data.index,
        )
        norm_df = self._normalize_df(oriented)

        if reference is None:
            ref_series = norm_df.max(axis=0).rename("reference")
        elif isinstance(reference, pd.Series):
            ref_series = reference.reindex(cols).astype(float).rename("reference")
        elif isinstance(reference, Mapping):
            ref_series = pd.Series([float(reference[c]) for c in cols], index=cols, name="reference")
        else:
            if len(reference) != len(cols):
                raise ValueError("Length of reference must match number of columns.")
            ref_series = pd.Series(list(reference), index=cols, dtype=float, name="reference")

        if weights is None:
            w = pd.Series(1.0 / len(cols), index=cols, name="weight")
        elif isinstance(weights, pd.Series):
            w = weights.reindex(cols).astype(float)
            w = (w / float(w.sum())).rename("weight")
        elif isinstance(weights, Mapping):
            w = pd.Series([float(weights[c]) for c in cols], index=cols, dtype=float)
            w = (w / float(w.sum())).rename("weight")
        else:
            w = pd.Series(list(weights), index=cols, dtype=float)
            w = (w / float(w.sum())).rename("weight")

        diff = (norm_df - ref_series).abs()
        delta_min = float(diff.to_numpy().min())
        delta_max = float(diff.to_numpy().max())

        if delta_max == 0.0:
            coeff_df = pd.DataFrame(1.0, index=data.index, columns=cols)
        else:
            coeff_df = (delta_min + self.rho * delta_max) / (diff + self.rho * delta_max)

        grades = coeff_df.mul(w, axis=1).sum(axis=1).rename("grey_relational_grade")
        ranks = grades.rank(ascending=False, method="min").astype(int).rename("rank")
        ranking_table = pd.DataFrame(
            {
                "grey_relational_grade": grades,
                "rank": ranks,
            }
        ).sort_values("grey_relational_grade", ascending=False)

        return GRAResult(
            relational_coefficients=coeff_df,
            relational_grades=grades,
            ranks=ranks,
            reference_series=ref_series,
            weights=w,
            rho=self.rho,
            ranking_table=ranking_table,
        )

    def factor_association(
        self,
        data: pd.DataFrame,
        target_col: str,
    ) -> pd.Series:
        """Measure Grey Relational Grade of each feature column against ``target_col``."""
        if target_col not in data.columns:
            raise KeyError(f"target_col '{target_col}' not found in DataFrame.")
        norm_df = self._normalize_df(data.select_dtypes(include=[np.number]))
        ref = norm_df[target_col]
        feature_cols = [c for c in norm_df.columns if c != target_col]
        if not feature_cols:
            raise ValueError("No numeric feature columns left besides target_col.")

        diffs = norm_df[feature_cols].sub(ref, axis=0).abs()
        delta_min = float(diffs.to_numpy().min())
        delta_max = float(diffs.to_numpy().max())
        if delta_max == 0.0:
            return pd.Series(1.0, index=feature_cols, name="grey_association")

        coeffs = (delta_min + self.rho * delta_max) / (diffs + self.rho * delta_max)
        return coeffs.mean(axis=0).sort_values(ascending=False).rename("grey_association")
