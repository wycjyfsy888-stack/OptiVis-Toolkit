"""Publication-grade Pareto front and Hypervolume convergence visualization for NSGA-II."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from optivis.optimizers.nsga2 import MultiObjectiveResult
from optivis.sciplot.theme import PaletteName, save_figure, sci_style


def plot_pareto_front(
    result: MultiObjectiveResult,
    *,
    title: str = "Multi-Objective Pareto Front & Hypervolume Convergence",
    show_dominated: bool = True,
    show_utopia: bool = True,
    show_knee: bool = True,
    show_hypervolume: bool = True,
    reference_curve: tuple[Sequence[float], Sequence[float], str] | None = None,
    palette: PaletteName = "nature",
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
    vector_formats: Sequence[str] | None = None,
) -> tuple[Figure, Axes | np.ndarray]:
    """Plot a publication-grade 2D Pareto front with Utopia/Knee callouts and HV convergence."""
    if result.pareto_objectives.shape[1] < 2:
        raise ValueError("plot_pareto_front requires at least 2 objectives.")

    px = result.pareto_objectives[:, 0]
    py = result.pareto_objectives[:, 1]
    obj1_dir = "↑" if result.maximize[0] else "↓"
    obj2_dir = "↑" if result.maximize[1] else "↓"
    xlabel = f"{result.objective_names[0]} ({obj1_dir})"
    ylabel = f"{result.objective_names[1]} ({obj2_dir})"

    has_hv = show_hypervolume and len(result.hypervolume_history) > 1
    if figsize is None:
        figsize = (11.4, 4.9) if has_hv else (7.0, 5.2)

    with sci_style(palette=palette) as colors:
        if has_hv:
            fig, axes = plt.subplots(
                1,
                2,
                figsize=figsize,
                gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.28},
            )
            ax_pf, ax_hv = axes[0], axes[1]
        else:
            fig, ax_pf = plt.subplots(figsize=figsize)
            axes = ax_pf
            ax_hv = None

        # Dominated population points (context cloud)
        if show_dominated:
            dom_mask = result.ranks > 0
            if np.any(dom_mask):
                ax_pf.scatter(
                    result.population_objectives[dom_mask, 0],
                    result.population_objectives[dom_mask, 1],
                    s=26,
                    color="#9FB3C8",
                    alpha=0.45,
                    edgecolors="none",
                    label="Dominated Solutions",
                    zorder=2,
                )

        # Optional analytical / theoretical reference front
        if reference_curve is not None:
            rx, ry, rlabel = reference_curve
            ax_pf.plot(
                rx,
                ry,
                linestyle="--",
                linewidth=1.5,
                color="#52606D",
                alpha=0.85,
                label=rlabel,
                zorder=3,
            )

        # Pareto front line + scatter
        ax_pf.plot(
            px,
            py,
            color=colors[1],
            linewidth=2.0,
            alpha=0.85,
            zorder=4,
        )
        ax_pf.scatter(
            px,
            py,
            s=42,
            color=colors[1],
            edgecolors="#FFFFFF",
            linewidths=0.7,
            label=f"Pareto Front ($|F_1|={len(px)}$)",
            zorder=5,
        )

        # Utopia point + subtle guide projections
        ux, uy = float(result.utopia_point[0]), float(result.utopia_point[1])
        kx, ky = float(result.knee_objective[0]), float(result.knee_objective[1])

        if show_utopia:
            ax_pf.scatter(
                [ux],
                [uy],
                s=130,
                marker="*",
                color=colors[2],
                edgecolors="#1F2933",
                linewidths=0.7,
                label="Utopia Point",
                zorder=7,
            )
            if show_knee:
                ax_pf.plot(
                    [ux, kx],
                    [uy, ky],
                    linestyle=":",
                    linewidth=1.2,
                    color="#52606D",
                    alpha=0.8,
                    zorder=4,
                )

        # Highlight compromise knee point
        if show_knee:
            ax_pf.scatter(
                [kx],
                [ky],
                s=115,
                marker="D",
                color=colors[0],
                edgecolors="#FFFFFF",
                linewidths=1.1,
                label="Knee Point (Best Trade-off)",
                zorder=8,
            )
            x_span = max(1e-9, float(np.ptp(px)))
            y_span = max(1e-9, float(np.ptp(py)))
            # Push callout away from Utopia point into open space across the frontier
            vec_x = kx - ux
            vec_y = ky - uy
            dx_sign = 1.0 if vec_x >= 0 else -1.0
            dy_sign = 1.0 if vec_y >= 0 else -1.0
            tx = kx + dx_sign * 0.25 * x_span
            ty = ky + dy_sign * 0.24 * y_span
            # Keep annotation cleanly inside data bounds
            tx = float(np.clip(tx, float(px.min()) + 0.16 * x_span, float(px.max()) - 0.16 * x_span))
            ty = float(np.clip(ty, float(py.min()) + 0.14 * y_span, float(py.max()) - 0.14 * y_span))
            ax_pf.annotate(
                f"Knee Optimum\n({kx:.3g}, {ky:.3g})",
                xy=(kx, ky),
                xytext=(tx, ty),
                fontsize=8.5,
                fontweight="bold",
                color="#1F2933",
                ha="center",
                va="center",
                bbox={
                    "boxstyle": "round,pad=0.30",
                    "facecolor": "#FFFBEA",
                    "edgecolor": colors[0],
                    "linewidth": 0.9,
                },
                arrowprops={
                    "arrowstyle": "->",
                    "color": colors[0],
                    "linewidth": 1.15,
                    "connectionstyle": "arc3,rad=0.14",
                },
                zorder=9,
            )

        ax_pf.set_xlabel(xlabel)
        ax_pf.set_ylabel(ylabel)
        if has_hv:
            ax_pf.set_title("(a) Non-Dominated Pareto Frontier", pad=10)
        else:
            ax_pf.set_title(title, pad=12)
        ax_pf.legend(loc="best", frameon=True)

        # Panel (b): Hypervolume convergence
        if ax_hv is not None:
            gens = np.arange(len(result.hypervolume_history))
            hv_vals = np.asarray(result.hypervolume_history, dtype=float)
            ax_hv.plot(
                gens,
                hv_vals,
                color=colors[2],
                linewidth=2.2,
                label="Hypervolume (HV)",
                zorder=4,
            )
            ax_hv.fill_between(
                gens,
                float(np.min(hv_vals)),
                hv_vals,
                color=colors[2],
                alpha=0.14,
                zorder=2,
            )
            ax_hv.scatter(
                [gens[-1]],
                [hv_vals[-1]],
                s=52,
                color=colors[0],
                edgecolors="#FFFFFF",
                linewidths=0.8,
                zorder=5,
            )
            ax_hv.text(
                0.96,
                0.14,
                f"Final HV = {hv_vals[-1]:.4g}\n"
                f"Pareto Size = {len(px)}\n"
                f"Evaluations = {result.n_evaluations:,}",
                transform=ax_hv.transAxes,
                ha="right",
                va="bottom",
                fontsize=8.5,
                color="#1F2933",
                bbox={
                    "boxstyle": "round,pad=0.32",
                    "facecolor": "#F0F4F8",
                    "edgecolor": "#BCCCDC",
                    "linewidth": 0.8,
                },
            )
            ax_hv.set_xlabel("Generation")
            ax_hv.set_ylabel("Dominated Hypervolume")
            ax_hv.set_title("(b) Hypervolume Convergence", pad=10)
            ax_hv.legend(loc="lower right", bbox_to_anchor=(0.98, 0.44), frameon=True)

            fig.suptitle(title, fontsize=13.0, fontweight="bold", y=0.98)
            fig.subplots_adjust(top=0.86, bottom=0.13, left=0.07, right=0.97, wspace=0.28)
        else:
            fig.tight_layout()
        if save_path is not None:
            save_figure(fig, save_path, dpi=dpi, vector_formats=vector_formats)

        return fig, axes
