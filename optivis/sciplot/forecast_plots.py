"""Publication-grade 3-panel time-series forecast comparison and residual diagnostic dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from scipy import stats

from optivis.modeling.forecasting import ForecastBenchmarkResult
from optivis.sciplot.theme import PaletteName, save_figure, sci_style


def plot_forecast_comparison(
    result: ForecastBenchmarkResult,
    *,
    title: str = "Rolling-Origin Time-Series Forecast Benchmark & Diagnostics",
    xlabel: str = "Time Index",
    ylabel: str | None = None,
    max_oof_models: int = 2,
    palette: PaletteName = "nature",
    figsize: tuple[float, float] = (12.2, 7.6),
    save_path: str | Path | None = None,
    dpi: int = 300,
    vector_formats: Sequence[str] | None = None,
) -> tuple[Figure, dict[str, plt.Axes]]:
    """Plot a 3-panel Nature dashboard: (a) Forecast + 80/95% PI, (b) CV RMSE bars, (c) Residual check."""
    with sci_style(palette=palette) as colors:
        fig = plt.figure(figsize=figsize)
        gs = GridSpec(2, 2, figure=fig, height_ratios=[1.25, 1.0], hspace=0.36, wspace=0.28)
        ax_fc = fig.add_subplot(gs[0, :])
        ax_cv = fig.add_subplot(gs[1, 0])
        ax_res = fig.add_subplot(gs[1, 1])

        # ---- Panel (a): Observed, Rolling-CV OOF Predictions & Multi-Step Forecast ----
        hist_x = np.arange(result.actual.size)
        fut_x = np.arange(result.actual.size, result.actual.size + result.future_mean.size)

        ax_fc.plot(
            hist_x,
            result.actual,
            color="#1F2933",
            linewidth=1.9,
            label="Observed Data",
            zorder=4,
        )

        ranked_models = result.metrics_table["Model"].tolist()
        for idx, m_name in enumerate(ranked_models[: max(1, int(max_oof_models))]):
            cv = result.models_cv[m_name]
            c = colors[0] if idx == 0 else colors[2]
            ls = "--" if idx == 0 else ":"
            ax_fc.plot(
                cv.oof_indices,
                cv.oof_predictions,
                color=c,
                linestyle=ls,
                linewidth=1.65 if idx == 0 else 1.35,
                alpha=0.92 if idx == 0 else 0.78,
                label=f"{m_name} (Rolling-CV OOF, RMSE={cv.rmse_mean:.2f})",
                zorder=5 - idx,
            )

        # Bridge line from last observed point into forecast horizon
        bridge_x = np.concatenate([[hist_x[-1]], fut_x])
        bridge_mean = np.concatenate([[result.actual[-1]], result.future_mean])
        bridge_lo95 = np.concatenate([[result.actual[-1]], result.future_lower_95])
        bridge_hi95 = np.concatenate([[result.actual[-1]], result.future_upper_95])
        bridge_lo80 = np.concatenate([[result.actual[-1]], result.future_lower_80])
        bridge_hi80 = np.concatenate([[result.actual[-1]], result.future_upper_80])

        ax_fc.axvline(
            hist_x[-1],
            color="#52606D",
            linestyle="-.",
            linewidth=1.15,
            alpha=0.85,
            zorder=3,
        )
        ax_fc.fill_between(
            bridge_x,
            bridge_lo95,
            bridge_hi95,
            color=colors[1],
            alpha=0.16,
            label="95% Bootstrap Prediction Interval",
            zorder=2,
        )
        ax_fc.fill_between(
            bridge_x,
            bridge_lo80,
            bridge_hi80,
            color=colors[1],
            alpha=0.30,
            label="80% Bootstrap Prediction Interval",
            zorder=3,
        )
        ax_fc.plot(
            bridge_x,
            bridge_mean,
            color=colors[1],
            linewidth=2.3,
            marker="o",
            markersize=3.6,
            label=f"Forecast ({result.best_model_name})",
            zorder=6,
        )

        # Clean x-tick labels mapped back to original/future index
        combined_labels = [str(v) for v in result.index] + [str(v) for v in result.future_index]
        total_len = len(combined_labels)
        step = max(1, total_len // 10)
        tick_pos = list(range(0, total_len, step))
        if tick_pos[-1] != total_len - 1:
            tick_pos.append(total_len - 1)
        ax_fc.set_xticks(tick_pos)
        ax_fc.set_xticklabels([combined_labels[i][:10] for i in tick_pos], fontsize=8.5)

        ax_fc.set_xlabel(xlabel)
        ax_fc.set_ylabel(ylabel or result.series_name)
        ax_fc.set_title("(a) Leakage-Free Rolling-Origin Validation & Multi-Step Forecast", pad=10)
        ax_fc.legend(loc="upper left", ncol=2, frameon=True, fontsize=8.2)

        # ---- Panel (b): Rolling-CV RMSE Comparison Bars ----
        df_m = result.metrics_table.iloc[::-1].reset_index(drop=True)  # Best model on top
        y_pos = np.arange(len(df_m))
        bar_colors = [
            colors[0] if row["Model"] == result.best_model_name else colors[3]
            for _, row in df_m.iterrows()
        ]
        ax_cv.barh(
            y_pos,
            df_m["RMSE"],
            xerr=df_m["RMSE_Std"],
            height=0.56,
            color=bar_colors,
            alpha=0.90,
            edgecolor="#FFFFFF",
            linewidth=0.8,
            error_kw={"ecolor": "#334E68", "elinewidth": 1.1, "capsize": 3.5},
            zorder=3,
        )
        max_x = float((df_m["RMSE"] + df_m["RMSE_Std"]).max()) or 1.0
        ax_cv.set_xlim(0.0, max_x * 1.48)
        for i, row in df_m.iterrows():
            tip = float(row["RMSE"]) + float(row["RMSE_Std"]) + 0.03 * max_x
            ax_cv.text(
                tip,
                i,
                f"RMSE={float(row['RMSE']):.2f} | $R^2$={float(row['R2']):.3f}",
                va="center",
                ha="left",
                fontsize=8.2,
                fontweight="bold" if row["Model"] == result.best_model_name else "normal",
                color="#1F2933",
            )
        ax_cv.set_yticks(y_pos)
        ax_cv.set_yticklabels(df_m["Model"], fontsize=9.0, fontweight="bold")
        ax_cv.set_xlabel("Rolling-CV RMSE (Mean ± SD)")
        ax_cv.set_title("(b) TimeSeriesSplit Model Comparison", pad=10)
        ax_cv.grid(axis="y", visible=False)

        # ---- Panel (c): Out-of-Sample Residual Diagnostics ----
        diag = result.diagnostics
        r = diag.residuals
        n_bins = min(22, max(8, int(np.sqrt(r.size) * 1.6)))
        ax_res.hist(
            r,
            bins=n_bins,
            density=True,
            color=colors[1],
            alpha=0.45,
            edgecolor="#FFFFFF",
            linewidth=0.7,
            label="OOF Residuals",
            zorder=2,
        )
        if diag.std > 1e-10:
            x_grid = np.linspace(float(r.min()) - 0.5 * diag.std, float(r.max()) + 0.5 * diag.std, 200)
            ax_res.plot(
                x_grid,
                stats.norm.pdf(x_grid, loc=diag.mean, scale=diag.std),
                color=colors[0],
                linewidth=2.0,
                label="Gaussian Reference",
                zorder=4,
            )
        ax_res.axvline(0.0, color="#1F2933", linestyle="--", linewidth=1.1, zorder=3)
        ax_res.text(
            0.97,
            0.95,
            f"Mean = {diag.mean:+.3f}\n"
            f"Std = {diag.std:.3f}\n"
            f"Lag-1 ACF = {diag.lag1_autocorr:+.2f}\n"
            f"Ljung-Box p = {diag.ljung_box_p:.3f}\n"
            f"Shapiro p = {diag.shapiro_p:.3f}",
            transform=ax_res.transAxes,
            ha="right",
            va="top",
            fontsize=8.1,
            color="#1F2933",
            bbox={"boxstyle": "round,pad=0.30", "facecolor": "#F0F4F8", "edgecolor": "#BCCCDC", "lw": 0.8},
        )
        ax_res.set_xlabel(f"Out-of-Sample Residual ({result.best_model_name})")
        ax_res.set_ylabel("Density")
        ax_res.set_title("(c) Residual Normality & White-Noise Diagnostics", pad=10)
        ax_res.legend(loc="upper left", frameon=True, fontsize=8.1)

        fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.985)
        if save_path is not None:
            save_figure(fig, save_path, dpi=dpi, vector_formats=vector_formats)

        return fig, {"forecast": ax_fc, "cv": ax_cv, "residuals": ax_res}
