"""Publication-grade Shapley explainability charts: Dual Bar + Beeswarm summary and sample Waterfall."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from optivis.modeling.explainability import ShapleyResult
from optivis.sciplot.theme import PaletteName, save_figure, sci_style


def plot_shap_summary(
    result: ShapleyResult,
    *,
    title: str = "Shapley Global Feature Attribution & Value-Impact Distribution",
    max_features: int = 10,
    palette: PaletteName = "nature",
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
    vector_formats: Sequence[str] | None = None,
) -> tuple[Figure, np.ndarray]:
    """Plot a Nature-grade dual panel: (a) Mean |SHAP| bar chart + (b) colored SHAP beeswarm."""
    imp = result.importance_table.head(int(max_features)).iloc[::-1].reset_index(drop=True)
    n_feat = len(imp)
    if figsize is None:
        figsize = (11.6, max(4.6, 0.54 * n_feat + 1.8))

    cmap = LinearSegmentedColormap.from_list("npg_shap", ["#3C5488", "#4DBBD5", "#F39B7F", "#E64B35"])

    with sci_style(palette=palette) as colors:
        fig, axes = plt.subplots(
            1,
            2,
            figsize=figsize,
            gridspec_kw={"width_ratios": [1.0, 1.38], "wspace": 0.16},
            sharey=True,
        )
        ax_bar, ax_bee = axes[0], axes[1]
        y_pos = np.arange(n_feat)

        # ---- Panel (a): Mean |SHAP| Horizontal Bar Chart ----
        bar_cols = [colors[0] if float(r["direction_corr"]) >= 0 else colors[1] for _, r in imp.iterrows()]
        ax_bar.barh(
            y_pos,
            imp["mean_abs_shap"],
            height=0.58,
            color=bar_cols,
            alpha=0.88,
            edgecolor="#FFFFFF",
            linewidth=0.8,
            zorder=3,
        )
        max_bar = float(imp["mean_abs_shap"].max()) or 1.0
        ax_bar.set_xlim(0.0, max_bar * 1.38)
        for i, row in imp.iterrows():
            val = float(row["mean_abs_shap"])
            pct = float(row["normalized_importance"]) * 100.0
            sign_ch = "+" if float(row["direction_corr"]) >= 0 else "-"
            ax_bar.text(
                val + 0.025 * max_bar,
                i,
                f"{val:.3f} ({pct:.1f}%, {sign_ch})",
                va="center",
                ha="left",
                fontsize=8.2,
                color="#1F2933",
                fontweight="bold" if i == n_feat - 1 else "normal",
            )
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(imp["feature"], fontsize=9.4, fontweight="bold")
        ax_bar.set_xlabel("Mean |SHAP Value| (Global Impact)")
        ax_bar.set_title("(a) Global Importance & Direction", pad=10)
        ax_bar.grid(axis="y", visible=False)

        # ---- Panel (b): Beeswarm Distribution Colored by Normalized Feature Value ----
        rng = np.random.default_rng(0)
        ax_bee.axvline(0.0, color="#1F2933", linestyle="--", linewidth=1.15, zorder=2)

        last_sc = None
        for i, row in imp.iterrows():
            fname = str(row["feature"])
            f_idx = result.feature_names.index(fname)
            sv = result.shap_values[:, f_idx]
            fv = result.feature_values[fname].to_numpy(dtype=float)

            # Robust percentile scaling [5%, 95%] -> [0, 1] for crisp color contrast
            lo = float(np.percentile(fv, 5))
            hi = float(np.percentile(fv, 95))
            if hi - lo > 1e-12:
                fv_norm = np.clip((fv - lo) / (hi - lo), 0.0, 1.0)
            else:
                fv_norm = np.full_like(fv, 0.5)

            # Density-aware vertical jitter (beeswarm spread)
            n_pts = sv.size
            if n_pts > 1:
                order = np.argsort(sv)
                jitter = np.zeros(n_pts, dtype=float)
                bins = np.linspace(float(sv.min()), float(sv.max()) + 1e-12, min(20, max(6, n_pts // 4)))
                bin_ids = np.digitize(sv, bins)
                for b in np.unique(bin_ids):
                    members = np.flatnonzero(bin_ids == b)
                    k = members.size
                    if k > 1:
                        spread = min(0.30, 0.035 * k)
                        offsets = np.linspace(-spread, spread, k)
                        rng.shuffle(offsets)
                        jitter[members] = offsets
                jitter[order] = jitter[order]
            else:
                jitter = np.zeros(n_pts)

            last_sc = ax_bee.scatter(
                sv,
                np.full(n_pts, float(i)) + jitter,
                c=fv_norm,
                cmap=cmap,
                vmin=0.0,
                vmax=1.0,
                s=26,
                alpha=0.82,
                edgecolors="#FFFFFF",
                linewidths=0.35,
                zorder=4,
            )

        ax_bee.set_xlabel("SHAP Value (Impact on Model Output)")
        ax_bee.set_title("(b) Sample-Level Beeswarm Distribution", pad=10)
        ax_bee.grid(axis="y", visible=False)
        ax_bee.tick_params(axis="y", left=False)

        if last_sc is not None:
            cbar = fig.colorbar(last_sc, ax=ax_bee, fraction=0.042, pad=0.03)
            cbar.set_ticks([0.0, 0.5, 1.0])
            cbar.set_ticklabels(["Low", "Mid", "High"])
            cbar.set_label("Feature Value", fontsize=9.0, fontweight="bold")
            cbar.ax.tick_params(labelsize=8.2)

        fig.suptitle(title, fontsize=13.0, fontweight="bold", y=0.98)
        fig.subplots_adjust(top=0.86, bottom=0.13, left=0.16, right=0.93, wspace=0.12)
        if save_path is not None:
            save_figure(fig, save_path, dpi=dpi, vector_formats=vector_formats)

        return fig, axes


def plot_shap_waterfall(
    result: ShapleyResult,
    *,
    sample_idx: int = 0,
    max_features: int = 8,
    title: str | None = None,
    palette: PaletteName = "nature",
    figsize: tuple[float, float] = (8.8, 5.0),
    save_path: str | Path | None = None,
    dpi: int = 300,
    vector_formats: Sequence[str] | None = None,
) -> tuple[Figure, Axes]:
    """Plot a single-sample Shapley decision waterfall from E[f(X)] to f(x)."""
    df_s = result.explain_sample(sample_idx)
    if len(df_s) > max_features:
        top = df_s.head(max_features - 1).copy()
        rest_sum = float(df_s.iloc[max_features - 1 :]["shap_value"].sum())
        other_row = pd.DataFrame(
            [{"feature": f"{len(df_s) - (max_features - 1)} other features", "feature_value": np.nan, "shap_value": rest_sum, "abs_shap": abs(rest_sum)}]
        )
        df_plot = pd.concat([top, other_row], ignore_index=True)
    else:
        df_plot = df_s.copy()

    # Plot bottom-up: smallest contribution at bottom, largest at top
    df_plot = df_plot.iloc[::-1].reset_index(drop=True)
    n_rows = len(df_plot)
    base = result.base_value
    pred = float(result.predictions[sample_idx])

    starts = np.zeros(n_rows, dtype=float)
    running = base
    for i in range(n_rows):
        starts[i] = running
        running += float(df_plot.loc[i, "shap_value"])

    with sci_style(palette=palette) as colors:
        fig, ax = plt.subplots(figsize=figsize)
        y_pos = np.arange(n_rows)
        vals = df_plot["shap_value"].to_numpy(dtype=float)
        bar_cols = [colors[0] if v >= 0 else colors[1] for v in vals]

        ax.barh(
            y_pos,
            vals,
            left=starts,
            height=0.56,
            color=bar_cols,
            alpha=0.88,
            edgecolor="#FFFFFF",
            linewidth=0.8,
            zorder=3,
        )

        # Vertical connectors between waterfall steps
        for i in range(n_rows - 1):
            end_x = starts[i] + vals[i]
            ax.plot([end_x, end_x], [i + 0.28, i + 0.72], color="#829AB1", linestyle=":", linewidth=1.0, zorder=2)

        ax.axvline(base, color="#52606D", linestyle="--", linewidth=1.15, zorder=2)
        ax.axvline(pred, color="#1F2933", linestyle="-", linewidth=1.25, zorder=2)

        all_x = np.concatenate([starts, starts + vals, [base, pred]])
        x_span = max(1e-6, float(all_x.max() - all_x.min()))
        ax.set_xlim(float(all_x.min()) - 0.18 * x_span, float(all_x.max()) + 0.20 * x_span)

        for i in range(n_rows):
            v = vals[i]
            tip = starts[i] + v
            ha = "left" if v >= 0 else "right"
            offset = 0.018 * x_span if v >= 0 else -0.018 * x_span
            ax.text(
                tip + offset,
                i,
                f"{v:+.3f}",
                va="center",
                ha=ha,
                fontsize=8.3,
                fontweight="bold",
                color=colors[0] if v >= 0 else colors[1],
            )

        labels = []
        for _, r in df_plot.iterrows():
            fv = r["feature_value"]
            if np.isfinite(fv):
                labels.append(f"{r['feature']} = {fv:.3g}")
            else:
                labels.append(str(r["feature"]))

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9.0, fontweight="bold")
        ax.set_ylim(-0.75, n_rows + 0.45)

        ax.text(
            base,
            -0.68,
            f"E[f(X)] = {base:.3f}",
            ha="center",
            va="top",
            fontsize=8.4,
            color="#334E68",
            fontweight="bold",
        )
        ax.text(
            pred,
            n_rows - 0.25,
            f"f(x) = {pred:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color="#1F2933",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFBEA", "edgecolor": "#D69E2E", "lw": 0.8},
        )

        ax.set_xlabel("Model Output Contribution")
        ax.set_title(title or f"Shapley Decision Waterfall (Sample #{sample_idx})", pad=14)
        ax.grid(axis="y", visible=False)

        fig.tight_layout()
        if save_path is not None:
            save_figure(fig, save_path, dpi=dpi, vector_formats=vector_formats)
        return fig, ax
