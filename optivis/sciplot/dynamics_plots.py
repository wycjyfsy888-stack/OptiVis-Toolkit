"""Publication-grade dynamical systems charts: ODE uncertainty ensembles, phase portraits, and bifurcations."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from optivis.modeling.dynamics import BifurcationResult, ODEEnsembleResult, PhasePortraitResult
from optivis.sciplot.theme import PaletteName, save_figure, sci_style

_STABILITY_STYLE: dict[str, tuple[str, str, str, str]] = {
    # stability: (marker, facecolor, edgecolor, legend label)
    "stable_node": ("o", "#00A087", "#1F2933", "Stable Node"),
    "stable_focus": ("o", "#00A087", "#1F2933", "Stable Focus"),
    "unstable_node": ("o", "#FFFFFF", "#E64B35", "Unstable Node"),
    "unstable_focus": ("o", "#FFFFFF", "#E64B35", "Unstable Focus"),
    "saddle": ("D", "#F39B7F", "#1F2933", "Saddle Point"),
    "center": ("*", "#3C5488", "#1F2933", "Center"),
    "degenerate": ("s", "#9FB3C8", "#1F2933", "Degenerate Eq."),
}


def _draw_phase_on_axis(
    ax: Axes,
    phase: PhasePortraitResult,
    colors: list[str],
    *,
    show_colorbar: bool = True,
) -> None:
    """Render a 2D vector field, trajectories, and classified equilibria onto ``ax``."""
    cmap = LinearSegmentedColormap.from_list("npg_flow", ["#DCE6F2", "#4DBBD5", "#3C5488", "#E64B35"])
    speed_max = float(np.max(phase.speed)) or 1.0
    strm = ax.streamplot(
        phase.X,
        phase.Y,
        phase.U,
        phase.V,
        color=phase.speed,
        cmap=cmap,
        density=1.25,
        linewidth=1.05,
        arrowsize=1.0,
        zorder=2,
    )
    if show_colorbar:
        cbar = ax.figure.colorbar(strm.lines, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label("Flow Speed $\\|\\dot{\\mathbf{x}}\\|_2$", fontsize=8.8, fontweight="bold")
        cbar.ax.tick_params(labelsize=8.0)

    for idx, traj in enumerate(phase.trajectories):
        c = colors[idx % len(colors)]
        ax.plot(traj[0], traj[1], color=c, linewidth=1.7, alpha=0.90, zorder=4)
        # Mark initial condition cleanly
        ax.scatter(
            [traj[0, 0]],
            [traj[1, 0]],
            s=28,
            color=c,
            edgecolors="#FFFFFF",
            linewidths=0.6,
            zorder=5,
        )
        # Mid-trajectory directional arrow
        mid = max(1, traj.shape[1] // 3)
        if mid + 1 < traj.shape[1]:
            ax.annotate(
                "",
                xy=(traj[0, mid + 1], traj[1, mid + 1]),
                xytext=(traj[0, mid], traj[1, mid]),
                arrowprops={"arrowstyle": "->", "color": c, "lw": 1.3},
                zorder=5,
            )

    seen_labels: set[str] = set()
    for eq in phase.equilibria:
        marker, fc, ec, lbl = _STABILITY_STYLE.get(eq.stability, _STABILITY_STYLE["degenerate"])
        use_lbl = lbl if lbl not in seen_labels else None
        seen_labels.add(lbl)
        ms = 120 if marker == "*" else 78
        ax.scatter(
            [eq.coords[0]],
            [eq.coords[1]],
            s=ms,
            marker=marker,
            facecolor=fc,
            edgecolor=ec,
            linewidths=1.35,
            label=use_lbl,
            clip_on=False,
            zorder=7,
        )

    x_min, x_max = float(phase.X.min()), float(phase.X.max())
    y_min, y_max = float(phase.Y.min()), float(phase.Y.max())
    x_span = max(x_max - x_min, 1e-9)
    y_span = max(y_max - y_min, 1e-9)
    # Add subtle padding when an equilibrium sits directly on an axis boundary (e.g. origin saddle)
    pad_left = 0.035 * x_span if any(eq.coords[0] <= x_min + 0.025 * x_span for eq in phase.equilibria) else 0.0
    pad_right = 0.035 * x_span if any(eq.coords[0] >= x_max - 0.025 * x_span for eq in phase.equilibria) else 0.0
    pad_bottom = 0.045 * y_span if any(eq.coords[1] <= y_min + 0.025 * y_span for eq in phase.equilibria) else 0.0
    pad_top = 0.045 * y_span if any(eq.coords[1] >= y_max - 0.025 * y_span for eq in phase.equilibria) else 0.0
    ax.set_xlim(x_min - pad_left, x_max + pad_right)
    ax.set_ylim(y_min - pad_bottom, y_max + pad_top)
    ax.set_xlabel(phase.state_names[0])
    ax.set_ylabel(phase.state_names[1])
    if seen_labels:
        ax.legend(loc="upper right", frameon=True, fontsize=8.2)
    ax.grid(True, linestyle="--", alpha=0.35)


def plot_phase_portrait(
    phase_result: PhasePortraitResult,
    *,
    title: str = "2D Dynamical System Phase Portrait & Equilibria",
    show_colorbar: bool = True,
    palette: PaletteName = "nature",
    figsize: tuple[float, float] = (7.6, 5.6),
    save_path: str | Path | None = None,
    dpi: int = 300,
    vector_formats: Sequence[str] | None = None,
) -> tuple[Figure, Axes]:
    """Plot a publication-grade 2D phase portrait with flow speed and Jacobian-classified equilibria."""
    with sci_style(palette=palette) as colors:
        fig, ax = plt.subplots(figsize=figsize)
        _draw_phase_on_axis(ax, phase_result, colors, show_colorbar=show_colorbar)
        ax.set_title(title, pad=12)
        fig.tight_layout()
        if save_path is not None:
            save_figure(fig, save_path, dpi=dpi, vector_formats=vector_formats)
        return fig, ax


def plot_ode_ensemble(
    ensemble: ODEEnsembleResult,
    *,
    phase_result: PhasePortraitResult | None = None,
    state_indices: Sequence[int] | None = None,
    title: str = "Coupled ODE Uncertainty Ensemble & Phase Dynamics",
    xlabel: str = "Time (t)",
    ylabel: str = "State Magnitude",
    palette: PaletteName = "nature",
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
    vector_formats: Sequence[str] | None = None,
) -> tuple[Figure, Axes | np.ndarray]:
    """Plot ODE trajectories with 95%/50% Monte Carlo bands and an optional companion phase portrait."""
    indices = list(state_indices) if state_indices is not None else list(range(len(ensemble.state_names)))
    has_phase = phase_result is not None
    if figsize is None:
        figsize = (12.4, 5.0) if has_phase else (8.6, 4.9)

    with sci_style(palette=palette) as colors:
        if has_phase:
            fig, axes = plt.subplots(
                1,
                2,
                figsize=figsize,
                gridspec_kw={"width_ratios": [1.15, 1.05], "wspace": 0.28},
            )
            ax_ts, ax_ph = axes[0], axes[1]
        else:
            fig, ax_ts = plt.subplots(figsize=figsize)
            axes = ax_ts
            ax_ph = None

        for k, s_idx in enumerate(indices):
            c = colors[k % len(colors)]
            name = ensemble.state_names[s_idx]
            ax_ts.fill_between(
                ensemble.t,
                ensemble.lower_95[s_idx],
                ensemble.upper_95[s_idx],
                color=c,
                alpha=0.14,
                zorder=2,
            )
            ax_ts.fill_between(
                ensemble.t,
                ensemble.lower_50[s_idx],
                ensemble.upper_50[s_idx],
                color=c,
                alpha=0.28,
                zorder=3,
            )
            ax_ts.plot(
                ensemble.t,
                ensemble.mean[s_idx],
                color=c,
                linewidth=2.1,
                label=f"{name} (Mean & 50%/95% CI)",
                zorder=4,
            )

        ax_ts.set_xlabel(xlabel)
        ax_ts.set_ylabel(ylabel)
        ax_ts.legend(loc="best", frameon=True, fontsize=8.4)
        ax_ts.text(
            0.98,
            0.04,
            f"Monte Carlo N = {ensemble.n_succeeded}",
            transform=ax_ts.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.2,
            color="#334E68",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F0F4F8", "edgecolor": "#BCCCDC", "lw": 0.7},
        )

        if has_phase and ax_ph is not None and phase_result is not None:
            ax_ts.set_title("(a) Monte Carlo Trajectory Uncertainty Bands", pad=10)
            _draw_phase_on_axis(ax_ph, phase_result, colors, show_colorbar=True)
            ax_ph.set_title("(b) Phase Portrait & Equilibrium Stability", pad=10)
            fig.suptitle(title, fontsize=13.0, fontweight="bold", y=0.98)
            fig.subplots_adjust(top=0.86, bottom=0.13, left=0.06, right=0.93, wspace=0.26)
        else:
            ax_ts.set_title(title, pad=12)
            fig.tight_layout()

        if save_path is not None:
            save_figure(fig, save_path, dpi=dpi, vector_formats=vector_formats)
        return fig, axes


def plot_bifurcation(
    bif_result: BifurcationResult,
    *,
    title: str | None = None,
    palette: PaletteName = "nature",
    figsize: tuple[float, float] = (8.4, 4.8),
    save_path: str | Path | None = None,
    dpi: int = 300,
    vector_formats: Sequence[str] | None = None,
) -> tuple[Figure, Axes]:
    """Plot a 1D bifurcation diagram showing steady states and oscillation extrema vs control parameter."""
    with sci_style(palette=palette) as colors:
        fig, ax = plt.subplots(figsize=figsize)
        ax.scatter(
            bif_result.scatter_params,
            bif_result.scatter_extrema,
            s=18,
            color=colors[1],
            alpha=0.82,
            edgecolors="none",
            label="Asymptotic Extrema / Steady States",
            zorder=4,
        )
        ax.plot(
            bif_result.param_values,
            bif_result.mean_values,
            color=colors[0],
            linestyle="--",
            linewidth=1.5,
            alpha=0.85,
            label="Post-Transient Mean",
            zorder=3,
        )
        ax.set_xlabel(f"Control Parameter ({bif_result.param_name})")
        ax.set_ylabel(f"Asymptotic State ({bif_result.state_name})")
        ax.set_title(
            title or f"Bifurcation Diagram: {bif_result.state_name} vs. {bif_result.param_name}",
            pad=12,
        )
        ax.legend(loc="best", frameon=True)
        fig.tight_layout()
        if save_path is not None:
            save_figure(fig, save_path, dpi=dpi, vector_formats=vector_formats)
        return fig, ax
