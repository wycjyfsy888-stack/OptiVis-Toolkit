"""Dynamic GIF animators for grid pathfinding search (A* vs Dijkstra) and 2D swarm convergence."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from numpy.typing import NDArray

from optivis.optimizers.base import BoundsType, OptimizationResult
from optivis.optimizers.pathfinding import Coord, GridMap, PathResult
from optivis.sciplot.theme import PaletteName, sci_style


def animate_pathfinding_comparison(
    grid: GridMap,
    start: Coord,
    goal: Coord,
    results: Sequence[PathResult],
    save_path: str | Path,
    *,
    title: str = "Grid Path Planning Dynamics: Wavefront Exploration & Optimal Route",
    fps: int = 16,
    max_search_frames: int = 58,
    path_frames: int = 16,
    hold_frames: int = 20,
    dpi: int = 135,
    palette: PaletteName = "nature",
) -> Path:
    """Export an animated GIF showing grid exploration wavefronts and optimal path reconstruction.

    Passing two :class:`PathResult` objects (e.g., ``[dijkstra_res, astar_res]``) renders a
    synchronized side-by-side comparison highlighting A*'s dramatic node-expansion reduction.
    """
    if not results:
        raise ValueError("Provide at least one PathResult to animate.")

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_panels = len(results)
    rows, cols = grid.shape

    # Pre-render static background RGB image (passable ivory, hazard sand, slate walls)
    base_rgb = np.full((rows, cols, 3), np.array([0.975, 0.980, 0.988]), dtype=float)
    assert grid.cost_grid is not None
    hazard_mask = (~grid.obstacles) & (grid.cost_grid > 1.05)
    base_rgb[hazard_mask] = np.array([0.996, 0.922, 0.784])  # Soft amber hazard terrain
    base_rgb[grid.obstacles] = np.array([0.169, 0.212, 0.278])  # Deep slate walls

    wave_cmap = LinearSegmentedColormap.from_list(
        "optivis_wave",
        ["#D4F1F4", "#75E6DA", "#189AB4", "#05445E"],
        N=256,
    )

    max_nodes = max(max(1, len(r.explored_order)) for r in results)
    steps_per_frame = max(1, int(np.ceil(max_nodes / max_search_frames)))
    n_search = int(np.ceil(max_nodes / steps_per_frame))
    total_frames = n_search + path_frames + hold_frames

    # Precompute finite max g-score per result for smooth color mapping
    max_g_list = []
    for res in results:
        finite_g = res.g_score_map[np.isfinite(res.g_score_map)]
        max_g_list.append(float(finite_g.max()) if finite_g.size > 0 and finite_g.max() > 0 else 1.0)

    with sci_style(palette=palette, grid=False) as colors:
        fig, axes = plt.subplots(
            1,
            n_panels,
            figsize=(6.2 * n_panels, 5.7),
            squeeze=False,
        )
        ax_list = list(axes[0])

        img_artists = []
        path_lines = []
        frontier_scatters = []
        stat_texts = []

        for idx, (ax, res) in enumerate(zip(ax_list, results)):
            im = ax.imshow(base_rgb.copy(), interpolation="nearest", origin="upper")
            img_artists.append(im)

            # Subtle gridlines
            ax.set_xticks(np.arange(-0.5, cols, 6), minor=False)
            ax.set_yticks(np.arange(-0.5, rows, 6), minor=False)
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#BCCCDC")
                spine.set_linewidth(1.0)

            # Start & goal markers
            ax.scatter(
                [start[1]],
                [start[0]],
                s=130,
                marker="o",
                facecolor="#00A087",
                edgecolor="#FFFFFF",
                linewidth=1.8,
                zorder=8,
            )
            ax.scatter(
                [goal[1]],
                [goal[0]],
                s=200,
                marker="*",
                facecolor="#E64B35",
                edgecolor="#FFFFFF",
                linewidth=1.2,
                zorder=9,
            )

            front_sc = ax.scatter([], [], s=18, c="#F39B7F", edgecolors="none", alpha=0.95, zorder=5)
            frontier_scatters.append(front_sc)

            (p_line,) = ax.plot(
                [],
                [],
                color="#E64B35" if idx == n_panels - 1 else "#F59E0B",
                linewidth=3.0,
                solid_capstyle="round",
                zorder=7,
            )
            path_lines.append(p_line)

            ax.set_title(res.algorithm, fontsize=12.0, fontweight="bold", pad=8)
            txt = ax.text(
                0.5,
                -0.045,
                "",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=9.4,
                fontweight="bold",
                color="#334E68",
            )
            stat_texts.append(txt)

        legend_items = [
            Patch(facecolor="#2B3647", edgecolor="#2B3647", label="Obstacle"),
            Patch(facecolor="#FEEBC8", edgecolor="#D69E2E", label="High-Cost Terrain (2.5×)"),
            Patch(facecolor="#189AB4", edgecolor="#05445E", label="Explored Wavefront"),
            Patch(facecolor="#00A087", edgecolor="#FFFFFF", label="Start"),
            Patch(facecolor="#E64B35", edgecolor="#FFFFFF", label="Goal / Optimal Path"),
        ]
        fig.legend(
            handles=legend_items,
            loc="lower center",
            ncol=5,
            frameon=True,
            fontsize=8.6,
            bbox_to_anchor=(0.5, 0.015),
        )
        fig.suptitle(title, fontsize=13.4, fontweight="bold", y=0.97)
        fig.subplots_adjust(left=0.03, right=0.97, top=0.87, bottom=0.175, wspace=0.08)

        def update(frame: int) -> list[object]:
            artists: list[object] = []
            for idx, res in enumerate(results):
                explored = res.explored_order
                n_total = len(explored)
                k = min(n_total, (frame + 1) * steps_per_frame)

                canvas = base_rgb.copy()
                max_g = max_g_list[idx]
                for r_i, c_i in explored[:k]:
                    g_val = res.g_score_map[r_i, c_i]
                    t = min(1.0, max(0.0, float(g_val) / max_g))
                    rgb_wave = np.array(wave_cmap(0.15 + 0.78 * t)[:3])
                    # Gently blend over hazard zones so terrain stays recognizable
                    if hazard_mask[r_i, c_i]:
                        canvas[r_i, c_i] = 0.65 * rgb_wave + 0.35 * base_rgb[r_i, c_i]
                    else:
                        canvas[r_i, c_i] = rgb_wave

                img_artists[idx].set_data(canvas)
                artists.append(img_artists[idx])

                # Highlight recent search wavefront tip
                if k < n_total:
                    tip = explored[max(0, k - steps_per_frame) : k]
                    offsets = np.array([[c, r] for r, c in tip], dtype=float)
                    frontier_scatters[idx].set_offsets(offsets)
                else:
                    frontier_scatters[idx].set_offsets(np.empty((0, 2)))
                artists.append(frontier_scatters[idx])

                # Trace optimal path once this planner finishes expanding
                finish_frame = int(np.ceil(n_total / steps_per_frame))
                if res.found and frame >= finish_frame - 1:
                    frac = min(1.0, (frame - finish_frame + 2) / max(1, path_frames))
                    n_pts = max(2, int(round(frac * len(res.path))))
                    sub_path = res.path[:n_pts]
                    xs = [p[1] for p in sub_path]
                    ys = [p[0] for p in sub_path]
                    path_lines[idx].set_data(xs, ys)
                    status = f"Expanded: {k} nodes  |  Optimal Cost: {res.total_cost:.2f}"
                else:
                    path_lines[idx].set_data([], [])
                    status = f"Exploring... {k} / {n_total} nodes"

                stat_texts[idx].set_text(status)
                artists.extend([path_lines[idx], stat_texts[idx]])

            return artists

        anim = animation.FuncAnimation(
            fig,
            update,
            frames=total_frames,
            interval=1000 / fps,
            blit=False,
        )
        writer = animation.PillowWriter(fps=fps)
        anim.save(str(out_path), writer=writer, dpi=dpi)
        plt.close(fig)

    return out_path


def animate_swarm_convergence(
    objective_fn: Callable[[NDArray[np.float64]], float],
    bounds: BoundsType,
    result: OptimizationResult,
    save_path: str | Path,
    *,
    title: str = "2D Metaheuristic Swarm Convergence Dynamics",
    fps: int = 12,
    grid_resolution: int = 90,
    dpi: int = 130,
    palette: PaletteName = "nature",
) -> Path:
    """Export an animated GIF of a 2D population converging on a contour fitness landscape.

    Requires ``record_snapshots=True`` when invoking ``optimizer.optimize(...)``.
    """
    if len(bounds) != 2:
        raise ValueError("animate_swarm_convergence requires a 2D optimization problem.")
    snapshots = result.history.population_snapshots
    if not snapshots:
        raise ValueError(
            "OptimizationResult contains no population snapshots. "
            "Run optimizer.optimize(..., record_snapshots=True)."
        )

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    xs = np.linspace(bounds[0][0], bounds[0][1], grid_resolution)
    ys = np.linspace(bounds[1][0], bounds[1][1], grid_resolution)
    gx, gy = np.meshgrid(xs, ys)
    gz = np.empty_like(gx)
    for i in range(grid_resolution):
        for j in range(grid_resolution):
            gz[i, j] = float(objective_fn(np.array([gx[i, j], gy[i, j]])))

    n_snaps = len(snapshots)
    max_frames = 55
    frame_indices = np.unique(np.linspace(0, n_snaps - 1, min(n_snaps, max_frames)).round().astype(int))
    frame_schedule = list(frame_indices) + [int(frame_indices[-1])] * 12

    iters = np.asarray(result.history.iterations, dtype=float)
    best_fits = np.asarray(result.history.best_fitness, dtype=float)
    mean_fits = np.asarray(result.history.mean_fitness, dtype=float)

    with sci_style(palette=palette) as colors:
        fig, (ax_map, ax_curve) = plt.subplots(
            1,
            2,
            figsize=(12.0, 4.95),
            gridspec_kw={"width_ratios": [1.28, 1.0]},
        )

        cf = ax_map.contourf(gx, gy, gz, levels=28, cmap="cividis", alpha=0.92)
        ax_map.contour(gx, gy, gz, levels=12, colors="#FFFFFF", linewidths=0.45, alpha=0.35)
        cbar = fig.colorbar(cf, ax=ax_map, fraction=0.046, pad=0.03)
        cbar.set_label("Objective f(x, y)", fontsize=9.0)

        swarm_sc = ax_map.scatter(
            [],
            [],
            s=42,
            facecolor="#FFFFFF",
            edgecolor="#1F2933",
            linewidth=0.9,
            alpha=0.92,
            label="Swarm Particles",
            zorder=5,
        )
        best_sc = ax_map.scatter(
            [],
            [],
            s=180,
            marker="*",
            facecolor=colors[0],
            edgecolor="#FFFFFF",
            linewidth=1.1,
            label="Global Best",
            zorder=7,
        )
        (trail_line,) = ax_map.plot([], [], color=colors[0], linewidth=1.6, alpha=0.8, zorder=6)

        ax_map.set_xlim(bounds[0][0], bounds[0][1])
        ax_map.set_ylim(bounds[1][0], bounds[1][1])
        ax_map.set_xlabel("$x_1$")
        ax_map.set_ylabel("$x_2$")
        ax_map.set_title(f"{result.algorithm} Search Space", fontsize=11.0, fontweight="bold")
        ax_map.legend(loc="upper right", fontsize=8.3)
        ax_map.grid(False)

        # Right panel: live convergence trace
        (best_line,) = ax_curve.plot([], [], color=colors[0], linewidth=2.4, label="Global Best")
        (mean_line,) = ax_curve.plot([], [], color=colors[3], linewidth=1.6, linestyle="--", alpha=0.85, label="Population Mean")
        (head_dot,) = ax_curve.plot([], [], marker="o", color=colors[0], markersize=6.5, zorder=5)

        ax_curve.set_xlim(0, float(iters[-1]))
        y_hi = max(float(np.percentile(mean_fits, 98)), float(best_fits.max())) * 1.05
        y_lo = min(0.0, float(best_fits.min())) - 0.03 * max(1.0, abs(y_hi))
        ax_curve.set_ylim(y_lo, y_hi)
        ax_curve.set_xlabel("Iteration")
        ax_curve.set_ylabel("Objective Value")
        ax_curve.set_title("Live Convergence Trajectory", fontsize=11.0, fontweight="bold")
        ax_curve.legend(loc="upper right", fontsize=8.5)

        status_txt = ax_curve.text(
            0.96,
            0.54,
            "",
            transform=ax_curve.transAxes,
            ha="right",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color="#1F2933",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD2D9"},
        )

        fig.suptitle(title, fontsize=13.4, fontweight="bold", y=0.97)
        fig.subplots_adjust(left=0.065, right=0.975, top=0.84, bottom=0.13, wspace=0.38)

        def update(frame_pos: int) -> list[object]:
            idx = frame_schedule[frame_pos]
            pop = snapshots[idx]
            gbest = result.history.best_positions[idx]

            swarm_sc.set_offsets(pop[:, :2])
            best_sc.set_offsets(gbest[:2].reshape(1, 2))
            trail = np.vstack(result.history.best_positions[: idx + 1])
            trail_line.set_data(trail[:, 0], trail[:, 1])

            best_line.set_data(iters[: idx + 1], best_fits[: idx + 1])
            mean_line.set_data(iters[: idx + 1], mean_fits[: idx + 1])
            head_dot.set_data([iters[idx]], [best_fits[idx]])
            status_txt.set_text(
                f"Iter {int(iters[idx]):03d}  |  Best = {best_fits[idx]:.4f}\n"
                f"x* = ({gbest[0]:+.3f}, {gbest[1]:+.3f})"
            )
            return [swarm_sc, best_sc, trail_line, best_line, mean_line, head_dot, status_txt]

        anim = animation.FuncAnimation(
            fig,
            update,
            frames=len(frame_schedule),
            interval=1000 / fps,
            blit=False,
        )
        writer = animation.PillowWriter(fps=fps)
        anim.save(str(out_path), writer=writer, dpi=dpi)
        plt.close(fig)

    return out_path
