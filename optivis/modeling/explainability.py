"""Model-agnostic Shapley value explainability (exact efficiency) and permutation importance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import mean_squared_error, r2_score


@dataclass
class ShapleyResult:
    """Structured Shapley attribution matrix with guaranteed efficiency and summary table."""

    shap_values: NDArray[np.float64]  # (n_samples, n_features)
    base_value: float
    predictions: NDArray[np.float64]  # (n_samples,)
    feature_values: pd.DataFrame
    feature_names: list[str]
    importance_table: pd.DataFrame
    max_efficiency_error: float

    def explain_sample(self, sample_idx: int = 0) -> pd.DataFrame:
        """Return a sorted single-sample attribution table for waterfall interpretation."""
        if not (0 <= sample_idx < self.shap_values.shape[0]):
            raise IndexError(f"sample_idx {sample_idx} out of bounds for {self.shap_values.shape[0]} samples.")
        sv = self.shap_values[sample_idx]
        fv = self.feature_values.iloc[sample_idx]
        df = pd.DataFrame(
            {
                "feature": self.feature_names,
                "feature_value": [float(fv[col]) for col in self.feature_names],
                "shap_value": sv,
                "abs_shap": np.abs(sv),
            }
        ).sort_values("abs_shap", ascending=False).reset_index(drop=True)
        return df


def _resolve_predictor(model_or_fn: Any) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """Wrap an estimator (`.predict`) or callable into a 1D float array predictor."""
    if hasattr(model_or_fn, "predict") and callable(model_or_fn.predict):
        if hasattr(model_or_fn, "feature_names_in_"):
            cols = list(model_or_fn.feature_names_in_)
            return lambda X: np.asarray(model_or_fn.predict(pd.DataFrame(X, columns=cols)), dtype=float).ravel()
        return lambda X: np.asarray(model_or_fn.predict(X), dtype=float).ravel()
    if callable(model_or_fn):
        return lambda X: np.asarray(model_or_fn(X), dtype=float).ravel()
    raise TypeError("model_or_fn must be a callable or expose a .predict(X) method.")


def _to_dataframe(
    X: pd.DataFrame | NDArray[np.float64],
    feature_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        df = X.copy().reset_index(drop=True)
        if feature_names is not None:
            if len(feature_names) != df.shape[1]:
                raise ValueError("feature_names length must match number of columns in X.")
            df.columns = list(feature_names)
        return df
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2:
        raise ValueError("X must be a 2D array or DataFrame.")
    names = list(feature_names) if feature_names is not None else [f"f{j + 1}" for j in range(arr.shape[1])]
    if len(names) != arr.shape[1]:
        raise ValueError("feature_names length must match number of columns in X.")
    return pd.DataFrame(arr, columns=names)


class ModelExplainer:
    """Model-agnostic Shapley attribution (antithetic permutation sampling) and permutation importance.

    Satisfies the Shapley efficiency axiom:
        sum_j phi_j(x) = f(x) - E[f(X_background)]
    to floating-point precision for every explained sample, with zero C-extension dependencies.
    """

    @staticmethod
    def explain_shapley(
        model_or_fn: Any,
        X_explain: pd.DataFrame | NDArray[np.float64],
        *,
        X_background: pd.DataFrame | NDArray[np.float64] | None = None,
        feature_names: Sequence[str] | None = None,
        n_permutations: int = 48,
        max_background: int = 48,
        seed: int = 42,
    ) -> ShapleyResult:
        """Compute Shapley values via variance-reduced antithetic permutation sampling."""
        if n_permutations < 2:
            raise ValueError("n_permutations must be >= 2.")
        predict = _resolve_predictor(model_or_fn)
        df_exp = _to_dataframe(X_explain, feature_names=feature_names)
        names = list(df_exp.columns)
        X_exp_arr = df_exp.to_numpy(dtype=float)

        if X_background is None:
            X_bg_arr = X_exp_arr
        else:
            X_bg_arr = _to_dataframe(X_background, feature_names=names).to_numpy(dtype=float)

        rng = np.random.default_rng(seed)
        if X_bg_arr.shape[0] > max_background:
            bg_idx = rng.choice(X_bg_arr.shape[0], size=int(max_background), replace=False)
            X_bg_sub = X_bg_arr[bg_idx]
        else:
            X_bg_sub = X_bg_arr

        n_exp, n_feat = X_exp_arr.shape
        n_bg = X_bg_sub.shape[0]

        bg_preds = predict(X_bg_sub)
        base_value = float(np.mean(bg_preds))
        exp_preds = predict(X_exp_arr)

        # Build antithetic permutation pairs (perm and reversed perm) to slash MC variance
        n_pairs = max(1, n_permutations // 2)
        perms: list[NDArray[np.int64]] = []
        for _ in range(n_pairs):
            p = rng.permutation(n_feat)
            perms.append(p)
            perms.append(p[::-1])
        total_perms = len(perms)

        shap_vals = np.zeros((n_exp, n_feat), dtype=float)

        # Vectorized coalition evaluation per sample & permutation across the background cohort
        for s_idx in range(n_exp):
            x_row = X_exp_arr[s_idx]
            f_x = float(exp_preds[s_idx])
            # Build batch of all intermediate masked states for this sample across permutations
            # For each perm, step 0 = background (known mean=base_value), step p = x_row (known=f_x)
            # Only interior steps 1..(n_feat - 1) require model evaluation!
            if n_feat == 1:
                shap_vals[s_idx, 0] = f_x - base_value
                continue

            interior_steps = n_feat - 1
            batch = np.empty((total_perms * interior_steps * n_bg, n_feat), dtype=float)
            cursor = 0
            for p in perms:
                masked = X_bg_sub.copy()
                for step in range(interior_steps):
                    feat_j = int(p[step])
                    masked[:, feat_j] = x_row[feat_j]
                    batch[cursor : cursor + n_bg] = masked
                    cursor += n_bg

            batch_preds = predict(batch).reshape(total_perms, interior_steps, n_bg)
            step_means = np.mean(batch_preds, axis=2)  # (total_perms, interior_steps)

            contrib = np.zeros(n_feat, dtype=float)
            for p_idx, p in enumerate(perms):
                prev_val = base_value
                for step in range(interior_steps):
                    curr_val = float(step_means[p_idx, step])
                    contrib[int(p[step])] += curr_val - prev_val
                    prev_val = curr_val
                # Final feature closes the telescoping sum cleanly to f_x
                contrib[int(p[n_feat - 1])] += f_x - prev_val

            shap_vals[s_idx] = contrib / float(total_perms)

        eff_err = float(np.max(np.abs(np.sum(shap_vals, axis=1) + base_value - exp_preds)))

        # Build feature importance summary DataFrame
        rows: list[dict[str, object]] = []
        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        total_imp = float(np.sum(mean_abs)) or 1.0
        for j, fname in enumerate(names):
            fv_col = X_exp_arr[:, j]
            sv_col = shap_vals[:, j]
            if float(np.std(fv_col)) > 1e-12 and float(np.std(sv_col)) > 1e-12:
                corr = float(np.corrcoef(fv_col, sv_col)[0, 1])
            else:
                corr = 0.0
            rows.append(
                {
                    "feature": fname,
                    "mean_abs_shap": float(mean_abs[j]),
                    "mean_shap": float(np.mean(sv_col)),
                    "std_shap": float(np.std(sv_col)),
                    "normalized_importance": float(mean_abs[j] / total_imp),
                    "direction_corr": corr,
                }
            )

        imp_df = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        return ShapleyResult(
            shap_values=shap_vals,
            base_value=base_value,
            predictions=exp_preds,
            feature_values=df_exp,
            feature_names=names,
            importance_table=imp_df,
            max_efficiency_error=eff_err,
        )

    @staticmethod
    def permutation_importance(
        model_or_fn: Any,
        X: pd.DataFrame | NDArray[np.float64],
        y: Sequence[float],
        *,
        feature_names: Sequence[str] | None = None,
        scoring: Literal["r2", "neg_rmse"] = "neg_rmse",
        n_repeats: int = 20,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Compute model-agnostic permutation importance with 95% confidence intervals."""
        predict = _resolve_predictor(model_or_fn)
        df = _to_dataframe(X, feature_names=feature_names)
        X_arr = df.to_numpy(dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()

        def score_fn(preds: NDArray[np.float64]) -> float:
            if scoring == "r2":
                return float(r2_score(y_arr, preds))
            if scoring == "neg_rmse":
                return -float(np.sqrt(mean_squared_error(y_arr, preds)))
            raise ValueError(f"Unsupported scoring '{scoring}'. Use 'r2' or 'neg_rmse'.")

        base_score = score_fn(predict(X_arr))
        rng = np.random.default_rng(seed)
        rows: list[dict[str, object]] = []

        for j, col in enumerate(df.columns):
            drops: list[float] = []
            X_perm = X_arr.copy()
            for _ in range(int(n_repeats)):
                X_perm[:, j] = rng.permutation(X_arr[:, j])
                drops.append(base_score - score_fn(predict(X_perm)))
            arr = np.asarray(drops, dtype=float)
            mean_d = float(np.mean(arr))
            std_d = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
            ci95 = 1.96 * std_d / np.sqrt(max(1, arr.size))
            rows.append(
                {
                    "feature": col,
                    "importance_mean": mean_d,
                    "importance_std": std_d,
                    "ci95_halfwidth": float(ci95),
                }
            )

        return pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)
