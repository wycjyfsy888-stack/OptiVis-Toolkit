"""Analytic Hierarchy Process (AHP) with Saaty consistency testing and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

AHPMethod = Literal["eigen", "geometric", "arithmetic"]

# Saaty Random Consistency Index (RI) for matrix orders n = 1 .. 15
SAATY_RI: dict[int, float] = {
    1: 0.00,
    2: 0.00,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49,
    11: 1.51,
    12: 1.54,
    13: 1.56,
    14: 1.57,
    15: 1.59,
}


@dataclass
class AHPResult:
    """Result bundle from Analytic Hierarchy Process evaluation."""

    weights: pd.Series
    method: AHPMethod
    lambda_max: float
    ci: float
    ri: float
    cr: float
    is_consistent: bool
    cr_threshold: float
    inconsistency_diagnostics: pd.DataFrame

    def summary(self) -> str:
        """Return a concise text summary including consistency status."""
        status = "PASS (Consistent)" if self.is_consistent else "FAIL (Inconsistent - revise pairwise judgments)"
        lines = [
            f"AHP Method : {self.method}",
            f"lambda_max : {self.lambda_max:.4f}",
            f"CI / RI    : {self.ci:.4f} / {self.ri:.4f}",
            f"CR         : {self.cr:.4f} (< {self.cr_threshold:.2f} -> {status})",
            "Weights    : " + ", ".join(f"{k}={v:.4f}" for k, v in self.weights.items()),
        ]
        return "\n".join(lines)


class AHPAnalyzer:
    """Analytic Hierarchy Process (AHP) weight derivation and Saaty CR consistency tester.

    Parameters
    ----------
    method:
        Priority vector estimation method: ``"eigen"`` (principal eigenvector),
        ``"geometric"`` (row geometric mean), or ``"arithmetic"`` (normalized column average).
    cr_threshold:
        Maximum acceptable Consistency Ratio (standard Saaty threshold is ``0.10``).
    reciprocal_tol:
        Relative tolerance when validating ``A[i, j] * A[j, i] == 1``.
    """

    def __init__(
        self,
        method: AHPMethod = "eigen",
        cr_threshold: float = 0.10,
        reciprocal_tol: float = 1e-2,
    ) -> None:
        if method not in ("eigen", "geometric", "arithmetic"):
            raise ValueError("method must be 'eigen', 'geometric', or 'arithmetic'.")
        self.method: AHPMethod = method
        self.cr_threshold = float(cr_threshold)
        self.reciprocal_tol = float(reciprocal_tol)

    def analyze(
        self,
        matrix: ArrayLike | pd.DataFrame,
        criteria: Sequence[str] | None = None,
    ) -> AHPResult:
        """Compute priority weights, Saaty CI/CR metrics, and pairwise inconsistency diagnostics."""
        if isinstance(matrix, pd.DataFrame):
            names = list(matrix.columns) if criteria is None else list(criteria)
            A: NDArray[np.float64] = matrix.to_numpy(dtype=float)
        else:
            A = np.asarray(matrix, dtype=float)
            names = list(criteria) if criteria is not None else [f"C{i + 1}" for i in range(A.shape[0])]

        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("Pairwise comparison matrix must be square (n x n).")
        n = A.shape[0]
        if n < 1:
            raise ValueError("Pairwise comparison matrix cannot be empty.")
        if len(names) != n:
            raise ValueError("Number of criteria names must match matrix dimension.")
        if np.any(A <= 0) or not np.all(np.isfinite(A)):
            raise ValueError("All entries of an AHP comparison matrix must be finite and strictly positive.")
        if not np.allclose(np.diag(A), 1.0, atol=1e-6):
            raise ValueError("Diagonal entries of an AHP comparison matrix must equal 1.")

        reciprocal_product = A * A.T
        if not np.allclose(reciprocal_product, 1.0, atol=self.reciprocal_tol, rtol=self.reciprocal_tol):
            raise ValueError(
                "Pairwise comparison matrix is not reciprocal (A[i, j] * A[j, i] != 1)."
            )

        if self.method == "eigen":
            eigvals, eigvecs = np.linalg.eig(A)
            max_idx = int(np.argmax(eigvals.real))
            lambda_max = float(eigvals[max_idx].real)
            principal = np.abs(eigvecs[:, max_idx].real)
            w = principal / float(principal.sum())
        elif self.method == "geometric":
            gmean = np.prod(A, axis=1) ** (1.0 / n)
            w = gmean / float(gmean.sum())
            lambda_max = float(np.mean((A @ w) / w))
        else:  # arithmetic
            norm_cols = A / A.sum(axis=0, keepdims=True)
            w = norm_cols.mean(axis=1)
            w = w / float(w.sum())
            lambda_max = float(np.mean((A @ w) / w))

        ci = 0.0 if n <= 1 else max(0.0, (lambda_max - n) / (n - 1))
        ri = SAATY_RI.get(n, 1.59)
        cr = 0.0 if ri == 0.0 else ci / ri
        is_consistent = cr < self.cr_threshold

        # Pairwise inconsistency diagnostics: compare A[i,j] vs consistent ratio w[i]/w[j]
        diag_rows: list[dict[str, object]] = []
        for i in range(n):
            for j in range(i + 1, n):
                ideal_ratio = w[i] / w[j] if w[j] > 0 else np.inf
                log_err = abs(np.log(A[i, j] / ideal_ratio)) if ideal_ratio > 0 else np.inf
                diag_rows.append(
                    {
                        "criterion_i": names[i],
                        "criterion_j": names[j],
                        "observed_ratio": float(A[i, j]),
                        "consistent_ratio": float(ideal_ratio),
                        "log_deviation": float(log_err),
                    }
                )
        diag_df = (
            pd.DataFrame(diag_rows).sort_values("log_deviation", ascending=False).reset_index(drop=True)
            if diag_rows
            else pd.DataFrame(
                columns=["criterion_i", "criterion_j", "observed_ratio", "consistent_ratio", "log_deviation"]
            )
        )

        return AHPResult(
            weights=pd.Series(w, index=names, name="weight"),
            method=self.method,
            lambda_max=lambda_max,
            ci=ci,
            ri=ri,
            cr=cr,
            is_consistent=is_consistent,
            cr_threshold=self.cr_threshold,
            inconsistency_diagnostics=diag_df,
        )

    @staticmethod
    def synthesize_hierarchy(
        criteria_weights: pd.Series,
        alternative_weight_matrix: pd.DataFrame,
    ) -> pd.Series:
        """Aggregate local alternative weights across criteria into global AHP priorities."""
        aligned = alternative_weight_matrix[criteria_weights.index]
        global_scores = aligned.dot(criteria_weights)
        global_scores.name = "global_priority"
        return global_scores.sort_values(ascending=False)
