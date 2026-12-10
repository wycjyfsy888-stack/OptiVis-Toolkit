"""Correlation matrix, hypothesis test p-values, and VIF multicollinearity summary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

CorrelationMethod = Literal["pearson", "spearman", "kendall"]


def _significance_stars(p_value: float) -> str:
    if np.isnan(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


@dataclass
class CorrelationSummary:
    """Comprehensive statistical summary of pairwise feature correlations and multicollinearity."""

    method: CorrelationMethod
    corr_matrix: pd.DataFrame
    pvalue_matrix: pd.DataFrame
    top_pairs: pd.DataFrame
    vif: pd.Series

    def to_markdown(self) -> str:
        """Render a concise Markdown table of top correlated feature pairs and VIF diagnostics."""
        lines = [f"### Correlation Analysis Summary ({self.method.title()})", ""]
        if not self.top_pairs.empty:
            lines.append("| Feature A | Feature B | Correlation | p-value | Sig |")
            lines.append("| --- | --- | ---: | ---: | :---: |")
            for _, row in self.top_pairs.iterrows():
                lines.append(
                    f"| {row['feature_a']} | {row['feature_b']} | "
                    f"{row['correlation']:+.3f} | {row['p_value']:.4g} | {row['significance']} |"
                )
            lines.append("")
        if not self.vif.empty:
            lines.append("**Variance Inflation Factor (VIF)**")
            for feat, val in self.vif.items():
                val_str = "inf" if np.isinf(val) else f"{val:.2f}"
                lines.append(f"- `{feat}`: {val_str}")
        return "\n".join(lines)


def compute_vif(df: pd.DataFrame) -> pd.Series:
    """Compute Variance Inflation Factor (VIF) for numeric columns using OLS R-squared."""
    num_df = df.select_dtypes(include=[np.number]).dropna()
    cols = num_df.columns.tolist()
    if len(cols) < 2 or len(num_df) <= len(cols):
        return pd.Series(dtype=float, name="VIF")

    X = num_df.to_numpy(dtype=float)
    vif_vals: dict[str, float] = {}
    for idx, col in enumerate(cols):
        y = X[:, idx]
        other = np.delete(X, idx, axis=1)
        design = np.column_stack([np.ones(len(y)), other])
        y_var = float(np.sum((y - y.mean()) ** 2))
        if y_var == 0.0:
            vif_vals[col] = np.inf
            continue
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        preds = design @ coef
        ss_res = float(np.sum((y - preds) ** 2))
        r2 = max(0.0, min(1.0, 1.0 - ss_res / y_var))
        vif_vals[col] = np.inf if (1.0 - r2) <= 1e-12 else 1.0 / (1.0 - r2)

    return pd.Series(vif_vals, name="VIF")


def analyze_correlation(
    data: pd.DataFrame,
    method: CorrelationMethod = "pearson",
    columns: list[str] | None = None,
    top_k: int = 10,
    include_vif: bool = True,
) -> CorrelationSummary:
    """Compute correlation matrix, two-tailed p-values, strongest pairs, and optional VIF.

    Parameters
    ----------
    data:
        Input DataFrame containing numeric features.
    method:
        ``"pearson"``, ``"spearman"``, or ``"kendall"``.
    columns:
        Subset of columns to evaluate; defaults to all numeric columns.
    top_k:
        Number of top absolute correlation pairs to list in ``top_pairs``.
    include_vif:
        Whether to compute Variance Inflation Factors.
    """
    valid: tuple[str, ...] = ("pearson", "spearman", "kendall")
    if method not in valid:
        raise ValueError(f"Unsupported correlation method '{method}'. Choose from {valid}.")

    num_df = (
        data[columns].select_dtypes(include=[np.number])
        if columns is not None
        else data.select_dtypes(include=[np.number])
    )
    cols = num_df.columns.tolist()
    n = len(cols)
    if n < 2:
        raise ValueError("Correlation analysis requires at least 2 numeric columns.")

    corr_mat = np.eye(n, dtype=float)
    pval_mat = np.zeros((n, n), dtype=float)
    pair_rows: list[dict[str, object]] = []

    stat_fn = {
        "pearson": stats.pearsonr,
        "spearman": stats.spearmanr,
        "kendall": stats.kendalltau,
    }[method]

    for i in range(n):
        for j in range(i + 1, n):
            valid_pair = num_df[[cols[i], cols[j]]].dropna()
            if len(valid_pair) < 3 or valid_pair.iloc[:, 0].nunique() < 2 or valid_pair.iloc[:, 1].nunique() < 2:
                r, p = 0.0, 1.0
            else:
                res = stat_fn(valid_pair.iloc[:, 0].to_numpy(), valid_pair.iloc[:, 1].to_numpy())
                r = float(res.statistic)
                p = float(res.pvalue)
                if np.isnan(r):
                    r, p = 0.0, 1.0

            corr_mat[i, j] = corr_mat[j, i] = r
            pval_mat[i, j] = pval_mat[j, i] = p
            pair_rows.append(
                {
                    "feature_a": cols[i],
                    "feature_b": cols[j],
                    "correlation": r,
                    "abs_correlation": abs(r),
                    "p_value": p,
                    "significance": _significance_stars(p),
                }
            )

    corr_df = pd.DataFrame(corr_mat, index=cols, columns=cols)
    pval_df = pd.DataFrame(pval_mat, index=cols, columns=cols)
    pairs_df = (
        pd.DataFrame(pair_rows)
        .sort_values("abs_correlation", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )
    vif_series = compute_vif(num_df) if include_vif else pd.Series(dtype=float, name="VIF")

    return CorrelationSummary(
        method=method,
        corr_matrix=corr_df,
        pvalue_matrix=pval_df,
        top_pairs=pairs_df,
        vif=vif_series,
    )
