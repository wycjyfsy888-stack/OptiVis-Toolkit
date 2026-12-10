"""Publication-grade correlation heatmap with significance annotations and split bubble view."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

from optivis.preprocessing.correlation import CorrelationSummary, analyze_correlation
from optivis.sciplot.theme import PaletteName, save_figure, sci_style

HeatmapStyle = Literal["split", "lower", "full"]


def _sig_stars(p: float) -> str:
    if np.isnan(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _build_diverging_cmap() -> LinearSegmentedColormap:
    """Smooth Nature-inspired diverging colormap (Prussian Blue -> Ivory -> Crimson)."""
    return LinearSegmentedColormap.from_list(
        "optivis_rdbu",
        ["#1B4F72", "#2E86C1", "#AED6F1", "#F8F9FA", "#F5B7B1", "#E74C3C", "#922B21"],
        N=256,
    )


def plot_correlation_heatmap(
    data_or_summary: pd.DataFrame | CorrelationSummary,
    *,
    method: Literal["pearson", "spearman", "kendall"] = "pearson",
    style: HeatmapStyle = "split",
    title: str = "Multivariate Feature Correlation Matrix",
    show_significance: bool = True,
    palette: PaletteName = "nature",
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
    vector_formats: Sequence[str] | None = None,
) -> tuple[Figure, Axes]:
    """Render a top-journal correlation heatmap with optional bubble upper triangle and p-value stars.

    Parameters
    ----------
    data_or_summary:
        Either a raw numeric :class:`pandas.DataFrame` or a precomputed :class:`CorrelationSummary`.
    style:
        - ``"split"``: lower triangle shaded heatmap with exact ``r`` & significance stars;
          upper triangle proportionally scaled correlation bubbles; diagonal feature tags.
        - ``"lower"``: lower triangular annotated heatmap.
        - ``"full"``: symmetric full annotated matrix.
    """
    if isinstance(data_or_summary, CorrelationSummary):
        summary = data_or_summary
    else:
        summary = analyze_correlation(data_or_summary, method=method, include_vif=False)

    corr = summary.corr_matrix
    pvals = summary.pvalue_matrix
    labels = corr.columns.tolist()
    n = len(labels)
    cmap = _build_diverging_cmap()
    norm = Normalize(vmin=-1.0, vmax=1.0)

    if figsize is None:
        side = max(6.6, min(11.5, 0.85 * n + 2.2))
        figsize = (side + 0.9, side)

    with sci_style(palette=palette, grid=False):
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_aspect("equal")

        for spine in ax.spines.values():
            spine.set_visible(False)

        for i in range(n):
            for j in range(n):
                r = float(corr.iloc[i, j])
                p = float(pvals.iloc[i, j])
                stars = _sig_stars(p) if (show_significance and i != j) else ""
                rgba = cmap(norm(r))

                if style == "split":
                    # Crisp light border cell
                    ax.add_patch(
                        Rectangle(
                            (j - 0.5, i - 0.5),
                            1.0,
                            1.0,
                            facecolor="#FAFBFC" if i <= j else rgba,
                            edgecolor="#E4E7EB",
                            linewidth=0.9,
                        )
                    )
                    if i > j:
                        txt_color = "#FFFFFF" if abs(r) >= 0.55 else "#1F2933"
                        lbl = f"{r:+.2f}\n{stars}" if stars else f"{r:+.2f}"
                        ax.text(
                            j,
                            i,
                            lbl,
                            ha="center",
                            va="center",
                            fontsize=8.6 if n <= 10 else 7.4,
                            fontweight="bold" if abs(r) >= 0.45 else "normal",
                            color=txt_color,
                            linespacing=0.95,
                        )
                    elif i < j:
                        radius = 0.08 + 0.36 * np.sqrt(abs(r))
                        ax.add_patch(
                            Circle(
                                (j, i),
                                radius=radius,
                                facecolor=rgba,
                                edgecolor="#2F3E46" if abs(r) > 0.35 else "#9AA5B1",
                                linewidth=0.75,
                                zorder=3,
                            )
                        )
                        if stars:
                            star_col = "#FFFFFF" if abs(r) >= 0.58 else "#1F2933"
                            ax.text(
                                j,
                                i,
                                stars,
                                ha="center",
                                va="center",
                                fontsize=8.0,
                                fontweight="bold",
                                color=star_col,
                                zorder=4,
                            )
                    else:
                        ax.add_patch(
                            Rectangle(
                                (j - 0.5, i - 0.5),
                                1.0,
                                1.0,
                                facecolor="#EDF2F7",
                                edgecolor="#CBD2D9",
                                linewidth=0.9,
                            )
                        )
                        ax.text(
                            j,
                            i,
                            "1.00",
                            ha="center",
                            va="center",
                            fontsize=8.2,
                            fontweight="bold",
                            color="#52606D",
                        )

                elif style == "lower":
                    if i >= j:
                        ax.add_patch(
                            Rectangle(
                                (j - 0.5, i - 0.5),
                                1.0,
                                1.0,
                                facecolor=rgba if i > j else "#EDF2F7",
                                edgecolor="#FFFFFF",
                                linewidth=1.4,
                            )
                        )
                        txt_color = "#FFFFFF" if (i > j and abs(r) >= 0.55) else "#1F2933"
                        lbl = "1.00" if i == j else (f"{r:+.2f}\n{stars}" if stars else f"{r:+.2f}")
                        ax.text(
                            j,
                            i,
                            lbl,
                            ha="center",
                            va="center",
                            fontsize=8.6 if n <= 10 else 7.4,
                            fontweight="bold" if (i == j or abs(r) >= 0.45) else "normal",
                            color=txt_color,
                            linespacing=0.95,
                        )
                else:  # full
                    ax.add_patch(
                        Rectangle(
                            (j - 0.5, i - 0.5),
                            1.0,
                            1.0,
                            facecolor=rgba,
                            edgecolor="#FFFFFF",
                            linewidth=1.2,
                        )
                    )
                    txt_color = "#FFFFFF" if abs(r) >= 0.55 else "#1F2933"
                    lbl = f"{r:+.2f}" if i == j else (f"{r:+.2f}\n{stars}" if stars else f"{r:+.2f}")
                    ax.text(
                        j,
                        i,
                        lbl,
                        ha="center",
                        va="center",
                        fontsize=8.5 if n <= 10 else 7.2,
                        color=txt_color,
                        linespacing=0.95,
                    )

        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=9.5, fontweight="normal")
        ax.set_yticklabels(labels, fontsize=9.5, fontweight="normal")
        ax.tick_params(length=0)

        # Clean colorbar
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.042, pad=0.035, shrink=0.84)
        cbar.set_label(f"{summary.method.title()} Correlation (r)", fontsize=10.0, fontweight="bold")
        cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        cbar.outline.set_edgecolor("#CBD2D9")
        cbar.outline.set_linewidth(0.8)

        ax.set_title(title, fontsize=13.0, fontweight="bold", pad=14)
        if show_significance:
            note = "Significance:  * p < 0.05   ** p < 0.01   *** p < 0.001"
            if style == "split":
                note = "Upper: bubble size ∝ |r|   |   Lower: exact r   |   " + note
            fig.text(0.46, 0.01, note, ha="center", fontsize=8.4, color="#52606D", style="italic")

        fig.tight_layout(rect=(0.0, 0.035, 1.0, 1.0))
        if save_path is not None:
            save_figure(fig, save_path, dpi=dpi, vector_formats=vector_formats)

        return fig, ax
