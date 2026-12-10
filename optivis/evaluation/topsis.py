"""Entropy Weight Method and TOPSIS multi-criteria decision analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from optivis.preprocessing.scaling import IndicatorDirection, positivize_series

WeightCombineMode = Literal["linear", "multiplicative"]


@dataclass
class EntropyWeightResult:
    """Output of Shannon information entropy weighting."""

    weights: pd.Series
    entropy: pd.Series
    divergence: pd.Series


@dataclass
class TOPSISResult:
    """Comprehensive output of Entropy-TOPSIS multi-criteria evaluation."""

    weights: pd.Series
    normalized_matrix: pd.DataFrame
    weighted_matrix: pd.DataFrame
    ideal_best: pd.Series
    ideal_worst: pd.Series
    dist_best: pd.Series
    dist_worst: pd.Series
    scores: pd.Series
    ranks: pd.Series
    ranking_table: pd.DataFrame
    entropy_result: EntropyWeightResult | None = None


def combine_weights(
    subjective: pd.Series | Sequence[float],
    objective: pd.Series | Sequence[float],
    alpha: float = 0.5,
    mode: WeightCombineMode = "linear",
) -> pd.Series:
    """Blend subjective (e.g., AHP) and objective (e.g., Entropy) weights.

    Parameters
    ----------
    subjective, objective:
        Non-negative weight vectors of equal length.
    alpha:
        Weight assigned to ``subjective`` when ``mode="linear"`` (0 <= alpha <= 1).
    mode:
        ``"linear"`` computes ``alpha * w_s + (1 - alpha) * w_o``;
        ``"multiplicative"`` computes normalized ``w_s * w_o``.
    """
    w_s = pd.Series(subjective, dtype=float)
    w_o = pd.Series(objective, dtype=float)
    if len(w_s) != len(w_o):
        raise ValueError("Subjective and objective weight vectors must have equal length.")
    if not w_s.index.equals(w_o.index):
        w_o = pd.Series(w_o.to_numpy(), index=w_s.index, dtype=float)

    w_s = w_s / float(w_s.sum())
    w_o = w_o / float(w_o.sum())

    if mode == "linear":
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must lie in [0, 1].")
        combined = alpha * w_s + (1.0 - alpha) * w_o
    elif mode == "multiplicative":
        prod = w_s * w_o
        denom = float(prod.sum())
        combined = prod / denom if denom > 0 else pd.Series(1.0 / len(w_s), index=w_s.index)
    else:
        raise ValueError(f"Unsupported weight combine mode '{mode}'.")

    combined.name = "weight"
    return combined / float(combined.sum())


def _orient_dataframe(
    data: pd.DataFrame,
    directions: Mapping[str, IndicatorDirection] | Sequence[IndicatorDirection] | None,
    targets: Mapping[str, float] | None = None,
    intervals: Mapping[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Convert all criteria to benefit-type (higher is better) indicators."""
    cols = data.columns.tolist()
    if directions is None:
        dir_map: dict[str, IndicatorDirection] = {c: "positive" for c in cols}
    elif isinstance(directions, Mapping):
        dir_map = {c: directions.get(c, "positive") for c in cols}
    else:
        if len(directions) != len(cols):
            raise ValueError("Length of directions sequence must match number of columns.")
        dir_map = dict(zip(cols, directions))

    targets = targets or {}
    intervals = intervals or {}
    oriented = pd.DataFrame(index=data.index)
    for col in cols:
        oriented[col] = positivize_series(
            data[col],
            direction=dir_map[col],
            target=targets.get(col),
            interval=intervals.get(col),
        )
    return oriented


class EntropyWeightMethod:
    """Compute objective criterion weights via Shannon information entropy.

    Criteria with higher dispersion across alternatives receive higher weights.
    """

    def __init__(self, epsilon: float = 1e-12) -> None:
        self.epsilon = epsilon

    def fit(
        self,
        data: pd.DataFrame,
        directions: Mapping[str, IndicatorDirection] | Sequence[IndicatorDirection] | None = None,
        targets: Mapping[str, float] | None = None,
        intervals: Mapping[str, tuple[float, float]] | None = None,
    ) -> EntropyWeightResult:
        """Compute entropy, divergence, and normalized objective weights."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("EntropyWeightMethod expects a pandas DataFrame.")
        n_samples, n_features = data.shape
        if n_samples < 2 or n_features < 1:
            raise ValueError("DataFrame must have at least 2 alternatives and 1 criterion.")

        oriented = _orient_dataframe(data, directions=directions, targets=targets, intervals=intervals)
        # Min-max normalize to [0, 1] with slight epsilon shift to keep proportions strictly positive
        mins = oriented.min(axis=0)
        maxs = oriented.max(axis=0)
        spans = maxs - mins

        norm = pd.DataFrame(index=oriented.index, columns=oriented.columns, dtype=float)
        for col in oriented.columns:
            if spans[col] > 0:
                norm[col] = (oriented[col] - mins[col]) / spans[col]
            else:
                norm[col] = 1.0

        shifted = norm + self.epsilon
        p = shifted.div(shifted.sum(axis=0), axis=1)

        k = 1.0 / np.log(n_samples)
        entropy_vals = -k * (p * np.log(p)).sum(axis=0)
        entropy_vals = entropy_vals.clip(0.0, 1.0)
        divergence = 1.0 - entropy_vals

        div_sum = float(divergence.sum())
        if div_sum <= 1e-15:
            weights = pd.Series(1.0 / n_features, index=data.columns, name="weight")
        else:
            weights = (divergence / div_sum).rename("weight")

        return EntropyWeightResult(
            weights=weights,
            entropy=entropy_vals.rename("entropy"),
            divergence=divergence.rename("divergence"),
        )


class EntropyTOPSIS:
    """Integrated Entropy-Weight + TOPSIS multi-criteria evaluation engine.

    Parameters
    ----------
    normalization:
        ``"vector"`` (standard Euclidean L2 TOPSIS normalization) or ``"minmax"``.
    epsilon:
        Numerical stabilizer for entropy calculations.
    """

    def __init__(
        self,
        normalization: Literal["vector", "minmax"] = "vector",
        epsilon: float = 1e-12,
    ) -> None:
        if normalization not in ("vector", "minmax"):
            raise ValueError("normalization must be 'vector' or 'minmax'.")
        self.normalization: Literal["vector", "minmax"] = normalization
        self.entropy_model = EntropyWeightMethod(epsilon=epsilon)

    def evaluate(
        self,
        data: pd.DataFrame,
        directions: Mapping[str, IndicatorDirection] | Sequence[IndicatorDirection] | None = None,
        weights: Mapping[str, float] | Sequence[float] | pd.Series | None = None,
        targets: Mapping[str, float] | None = None,
        intervals: Mapping[str, tuple[float, float]] | None = None,
    ) -> TOPSISResult:
        """Evaluate alternatives and rank them by closeness to the positive ideal solution."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("EntropyTOPSIS expects a pandas DataFrame.")
        if data.shape[0] < 2:
            raise ValueError("TOPSIS requires at least 2 alternatives.")

        oriented = _orient_dataframe(data, directions=directions, targets=targets, intervals=intervals)
        cols = oriented.columns.tolist()

        entropy_res: EntropyWeightResult | None = None
        if weights is None:
            entropy_res = self.entropy_model.fit(
                data,
                directions=directions,
                targets=targets,
                intervals=intervals,
            )
            w_series = entropy_res.weights.copy()
        else:
            if isinstance(weights, pd.Series):
                w_series = weights.reindex(cols).astype(float)
            elif isinstance(weights, Mapping):
                w_series = pd.Series([float(weights[c]) for c in cols], index=cols, dtype=float)
            else:
                if len(weights) != len(cols):
                    raise ValueError("Length of weights must match number of criteria.")
                w_series = pd.Series(list(weights), index=cols, dtype=float)
            if (w_series < 0).any() or float(w_series.sum()) <= 0:
                raise ValueError("Weights must be non-negative with positive sum.")
            w_series = (w_series / float(w_series.sum())).rename("weight")

        if self.normalization == "vector":
            # Shift if any column has negative values after orientation
            shifted = oriented.copy()
            for col in cols:
                cmin = float(shifted[col].min())
                if cmin < 0:
                    shifted[col] = shifted[col] - cmin
            norms = np.sqrt((shifted**2).sum(axis=0))
            norm_df = pd.DataFrame(index=oriented.index, columns=cols, dtype=float)
            for col in cols:
                norm_df[col] = shifted[col] / norms[col] if norms[col] > 0 else 0.0
        else:
            mins = oriented.min(axis=0)
            spans = oriented.max(axis=0) - mins
            norm_df = pd.DataFrame(index=oriented.index, columns=cols, dtype=float)
            for col in cols:
                norm_df[col] = (oriented[col] - mins[col]) / spans[col] if spans[col] > 0 else 1.0

        weighted_df = norm_df.mul(w_series, axis=1)
        ideal_best = weighted_df.max(axis=0).rename("ideal_best")
        ideal_worst = weighted_df.min(axis=0).rename("ideal_worst")

        dist_best = pd.Series(
            np.sqrt(((weighted_df - ideal_best) ** 2).sum(axis=1)),
            index=data.index,
            name="D_plus",
        )
        dist_worst = pd.Series(
            np.sqrt(((weighted_df - ideal_worst) ** 2).sum(axis=1)),
            index=data.index,
            name="D_minus",
        )

        denom = dist_best + dist_worst
        scores = pd.Series(
            np.where(denom > 0, dist_worst / denom, 0.5),
            index=data.index,
            name="closeness_score",
        )
        ranks = scores.rank(ascending=False, method="min").astype(int).rename("rank")

        ranking_table = pd.DataFrame(
            {
                "D_plus": dist_best,
                "D_minus": dist_worst,
                "closeness_score": scores,
                "rank": ranks,
            }
        ).sort_values("closeness_score", ascending=False)

        return TOPSISResult(
            weights=w_series,
            normalized_matrix=norm_df,
            weighted_matrix=weighted_df,
            ideal_best=ideal_best,
            ideal_worst=ideal_worst,
            dist_best=dist_best,
            dist_worst=dist_worst,
            scores=scores,
            ranks=ranks,
            ranking_table=ranking_table,
            entropy_result=entropy_res,
        )
