"""Multi-algorithm convergence comparison charts with shaded confidence bands and inset zoom."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from numpy.typing import NDArray

from optivis.optimizers.base import ConvergenceHistory, OptimizationResult
from optivis.sciplot.theme import PaletteName, save_figure, sci_style

BandMode = Literal["ci95", "std", "iqr"]
CurveSource = Sequence[OptimizationResult] | Sequence[ConvergenceHistory] | NDArray[np.float64]


def _extract_matrix(runs: CurveSource) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert heterogeneous run inputs into (iterations, values[n_runs, n_steps])."""
    if isinstance(runs, np.ndarray):
        arr = np.asarray(runs, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        iters = np.arange(arr.shape[1], dtype=float)
        return iters, arr

    seq = list(runs)
    if not seq:
        raise ValueError("Algorithm run sequence cannot be empty.")

    curves: list[NDArray[np.float64]] = []
    iters_ref: NDArray[np.float64] | None = None
    for item in seq:
        if isinstance(item, OptimizationResult):
            hist = item.history
            curves.append(np.asarray(hist.best_fitness, dtype=float))
            if iters_ref is None:
                iters_ref = np.asarray(hist.iterations, dtype=float)
        elif isinstance(item, ConvergenceHistory):
            curves.append(np.asarray(item.best_fitness, dtype=float))
            if iters_ref is None:
                iters_ref = np.asarray(item.iterations, dtype=float)
        else:
            arr = np.asarray(item, dtype=float)
            curves.append(arr)
            if iters_ref is None:
                iters_ref = np.arange(arr.size, dtype=float)

    min_len = min(c.size for c in curves)
    mat = np.vstack([c[:min_len] for c in curves])
    assert iters_ref is not None
    return iters_ref[:min_len], mat


def plot_convergence_comparison(
    results_by_algorithm: Mapping[str, CurveSource],
    *,
    title: str = "Multi-Algorithm Convergence Comparison",
    subtitle: str | None = None,
    xlabel: str = "Iteration",
    ylabel: str = "Best Objective Value",
    band_mode: BandMode = "ci95",
    log_scale: bool = False,
    show_inset: bool = True,
    show_distribution: bool = True,
    palette: PaletteName = "nature",
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
    vector_formats: Sequence[str] | None = None,
) -> tuple[Figure, list[Axes]]:
    """Render a Nature/Science-style multi-algorithm convergence curve with shaded CI bands.

    Parameters
    ----------
    results_by_algorithm:
        Mapping from display name to a list of :class:`OptimizationResult`,
        :class:`ConvergenceHistory`, or 2D array ``(n_runs, n_iterations)``.
    band_mode:
        Shaded uncertainty band: ``"ci95"`` (95% confidence interval),
        ``"std"`` (mean ± 1 SD), or ``"iqr"`` (median with 25th–75th percentile).
    log_scale:
        Apply logarithmic y-axis scaling (safely clipped above small positive floor).
    show_inset:
        Embed a zoomed inset highlighting late-stage convergence separation.
    show_distribution:
        Include a companion right-hand panel showing final-fitness box + jitter distributions.
    """
    if not results_by_algorithm:
        raise ValueError("results_by_algorithm cannot be empty.")

    with sci_style(palette=palette) as colors:
        if figsize is None:
            figsize = (11.2, 4.9) if show_distribution else (7.8, 4.9)

        if show_distribution:
            fig, (ax, ax_dist) = plt.subplots(
                1,
                2,
                figsize=figsize,
                gridspec_kw={"width_ratios": [2.45, 1.05], "wspace": 0.24},
            )
            axes_list: list[Axes] = [ax, ax_dist]
        else:
            fig, ax = plt.subplots(1, 1, figsize=figsize)
            ax_dist = None
            axes_list = [ax]

        markers = ["o", "s", "^", "D", "v", "P"]
        band_label = {"ci95": "95% CI", "std": "±1 SD", "iqr": "IQR (25–75%)"}[band_mode]

        extracted: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
        for name, runs in results_by_algorithm.items():
            extracted[name] = _extract_matrix(runs)

        all_vals = np.concatenate([m.ravel() for _, m in extracted.values()])
        eps_floor = 1e-6 if log_scale else None

        final_groups: list[NDArray[np.float64]] = []
        algo_names = list(extracted.keys())
        max_iter_seen = 0.0

        for idx, name in enumerate(algo_names):
            iters, mat = extracted[name]
            max_iter_seen = max(max_iter_seen, float(iters[-1]))
            color = colors[idx % len(colors)]
            marker = markers[idx % len(markers)]

            if log_scale:
                mat_plot = np.maximum(mat, eps_floor)
            else:
                mat_plot = mat

            n_runs = mat_plot.shape[0]
            if band_mode == "iqr":
                center = np.median(mat_plot, axis=0)
                lo = np.percentile(mat_plot, 25, axis=0)
                hi = np.percentile(mat_plot, 75, axis=0)
            else:
                center = np.mean(mat_plot, axis=0)
                sd = np.std(mat_plot, axis=0, ddof=1) if n_runs > 1 else np.zeros_like(center)
                half = (1.96 * sd / np.sqrt(n_runs)) if band_mode == "ci95" else sd
                lo = center - half
                hi = center + half
                if log_scale:
                    lo = np.maximum(lo, eps_floor)

            final_mean = float(np.mean(mat[:, -1]))
            final_std = float(np.std(mat[:, -1], ddof=1)) if n_runs > 1 else 0.0
            legend_lbl = f"{name}  ({final_mean:.2f} ± {final_std:.2f})"

            stride = max(1, len(iters) // 10)
            ax.fill_between(iters, lo, hi, color=color, alpha=0.18, linewidth=0.0)
            ax.plot(iters, lo, color=color, alpha=0.35, linewidth=0.7, linestyle=":")
            ax.plot(iters, hi, color=color, alpha=0.35, linewidth=0.7, linestyle=":")
            ax.plot(
                iters,
                center,
                color=color,
                linewidth=2.3,
                marker=marker,
                markevery=stride,
                markersize=5.2,
                markeredgecolor="#FFFFFF",
                markeredgewidth=0.7,
                label=legend_lbl,
                zorder=4,
            )
            final_groups.append(mat[:, -1])

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, max_iter_seen)
        if log_scale and np.all(all_vals > -1e-9):
            ax.set_yscale("log")

        leg = ax.legend(
            loc="upper right",
            title=f"Algorithm (Final Mean ± SD; shaded: {band_label})",
            frameon=True,
            borderpad=0.65,
        )
        leg.get_title().set_fontweight("bold")

        # Late-stage zoomed inset for crisp visual separation
        if show_inset and max_iter_seen >= 20:
            axins = inset_axes(
                ax,
                width="41%",
                height="37%",
                loc="center right",
                bbox_to_anchor=(0.0, -0.06, 0.98, 0.96),
                bbox_transform=ax.transAxes,
            )
            zoom_start = int(0.60 * max_iter_seen)
            inset_vals: list[float] = []
            for idx, name in enumerate(algo_names):
                iters, mat = extracted[name]
                mask = iters >= zoom_start
                sub_it = iters[mask]
                sub_mat = np.maximum(mat[:, mask], eps_floor) if log_scale else mat[:, mask]
                color = colors[idx % len(colors)]
                mean_sub = np.mean(sub_mat, axis=0)
                sd_sub = (
                    np.std(sub_mat, axis=0, ddof=1)
                    if sub_mat.shape[0] > 1
                    else np.zeros_like(mean_sub)
                )
                half_sub = (1.96 * sd_sub / np.sqrt(sub_mat.shape[0])) if band_mode == "ci95" else sd_sub
                lo_s = np.maximum(mean_sub - half_sub, eps_floor) if log_scale else mean_sub - half_sub
                hi_s = mean_sub + half_sub
                axins.fill_between(sub_it, lo_s, hi_s, color=color, alpha=0.18, linewidth=0.0)
                axins.plot(sub_it, mean_sub, color=color, linewidth=1.8)
                inset_vals.extend(lo_s.tolist())
                inset_vals.extend(hi_s.tolist())

            axins.set_xlim(zoom_start, max_iter_seen)
            if log_scale:
                axins.set_yscale("log")
            else:
                ymin, ymax = min(inset_vals), max(inset_vals)
                pad = max(1e-6, 0.12 * (ymax - ymin))
                axins.set_ylim(ymin - pad, ymax + pad)
            axins.tick_params(labelsize=7.5)
            axins.set_title("Tail Zoom (60–100%)", fontsize=8.0, fontweight="bold", pad=3)
            for spine in axins.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#7B8794")
                spine.set_linewidth(0.8)
            mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="#9AA5B1", lw=0.75, ls="--")

        # Companion panel: Final fitness distribution (box + individual run dots)
        if ax_dist is not None:
            positions = np.arange(1, len(algo_names) + 1)
            bp = ax_dist.boxplot(
                final_groups,
                positions=positions,
                widths=0.48,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "#1F2933", "linewidth": 1.8},
                whiskerprops={"color": "#52606D", "linewidth": 1.1},
                capprops={"color": "#52606D", "linewidth": 1.1},
            )
            rng = np.random.default_rng(7)
            for idx, (patch, vals) in enumerate(zip(bp["boxes"], final_groups)):
                color = colors[idx % len(colors)]
                patch.set_facecolor(color)
                patch.set_alpha(0.32)
                patch.set_edgecolor(color)
                patch.set_linewidth(1.3)
                jitter = rng.uniform(-0.14, 0.14, size=len(vals))
                ax_dist.scatter(
                    np.full_like(vals, positions[idx], dtype=float) + jitter,
                    vals,
                    color=color,
                    s=26,
                    alpha=0.88,
                    edgecolors="#FFFFFF",
                    linewidths=0.5,
                    zorder=4,
                )

            short_labels = [n.split("(")[-1].rstrip(")") if "(" in n else n for n in algo_names]
            ax_dist.set_xticks(positions)
            ax_dist.set_xticklabels(short_labels, fontweight="bold")
            ax_dist.set_ylabel("Final Best Value")
            ax_dist.set_title("Final Run Distribution", fontsize=11.0, fontweight="bold")
            if log_scale and np.all(np.concatenate(final_groups) > 0):
                ax_dist.set_yscale("log")

        full_title = title
        if subtitle:
            fig.suptitle(full_title, fontsize=13.5, fontweight="bold", y=1.01)
            ax.set_title(subtitle, fontsize=10.0, fontweight="normal", color="#52606D", pad=8)
        else:
            if show_distribution:
                fig.suptitle(full_title, fontsize=13.5, fontweight="bold", y=1.00)
                ax.set_title("Convergence Trajectory", fontsize=11.0, fontweight="bold")
            else:
                ax.set_title(full_title)

        if show_distribution:
            fig.subplots_adjust(left=0.075, right=0.98, top=0.87, bottom=0.13, wspace=0.26)
        else:
            fig.subplots_adjust(left=0.10, right=0.97, top=0.87, bottom=0.13)
        if save_path is not None:
            save_figure(fig, save_path, dpi=dpi, vector_formats=vector_formats)

        return fig, axes_list
