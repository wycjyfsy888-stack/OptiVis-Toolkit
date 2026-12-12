"""Sensitivity visualization: Tornado charts, Saltelli-Sobol variance charts, and dual 2D/3D response surfaces."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from optivis.evaluation.sensitivity import SobolResult, SurfaceResult, TornadoResult
from optivis.sciplot.theme import PaletteName, save_figure, sci_style


def plot_tornado(
    result: TornadoResult,
    *,
    title: str = "One-At-a-Time (OAT) Sensitivity Tornado Chart",
    xlabel: str = "Model Output Response",
    max_params: int = 12,
    show_elasticity: bool = True,
    palette: PaletteName = "nature",
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
    vector_formats: Sequence[str] | None = None,
) -> tuple[Figure, Axes]:
    """Plot a publication-grade horizontal Tornado sensitivity chart centered at baseline output."""
    df = result.table.head(max_params).iloc[::-1].reset_index(drop=True)  # Largest impact on top
    base = result.base_output
    pct = int(round(result.perturbation * 100))

    if figsize is None:
        figsize = (9.4, max(4.2, 0.56 * len(df) + 1.8))

    with sci_style(palette=palette) as colors:
        fig, ax = plt.subplots(figsize=figsize)
        low_color = colors[0]   # e.g., NPG vermilion for -delta input
        high_color = colors[1]  # e.g., NPG navy for +delta input

        y_pos = np.arange(len(df))
        bar_h = 0.56

        # Plot horizontal bars extending from baseline to low_output and high_output
        ax.barh(
            y_pos,
            df["low_delta"],
            left=base,
            height=bar_h,
            color=low_color,
            alpha=0.88,
            edgecolor="#FFFFFF",
            linewidth=0.8,
            label=f"Parameter -{pct}%",
            zorder=3,
        )
        ax.barh(
            y_pos,
            df["high_delta"],
            left=base,
            height=bar_h,
            color=high_color,
            alpha=0.88,
            edgecolor="#FFFFFF",
            linewidth=0.8,
            label=f"Parameter +{pct}%",
            zorder=3,
        )

        ax.axvline(base, color="#1F2933", linestyle="--", linewidth=1.35, zorder=4)

        all_x = np.concatenate([df["low_output"].to_numpy(), df["high_output"].to_numpy(), [base]])
        x_span = max(1e-6, float(all_x.max() - all_x.min()))
        pad_left = 0.17 * x_span
        pad_right = 0.33 * x_span if show_elasticity else 0.17 * x_span
        ax.set_xlim(float(all_x.min()) - pad_left, float(all_x.max()) + pad_right)

        # Direct value callouts at bar tips
        offset = 0.018 * x_span
        for i, row in df.iterrows():
            lo_d = float(row["low_delta"])
            hi_d = float(row["high_delta"])
            lo_out = float(row["low_output"])
            hi_out = float(row["high_output"])

            for delta_val, out_val in ((lo_d, lo_out), (hi_d, hi_out)):
                if abs(delta_val) < 1e-9:
                    continue
                if delta_val < 0:
                    ax.text(
                        out_val - offset,
                        i,
                        f"{delta_val:+.2f}",
                        va="center",
                        ha="right",
                        fontsize=8.3,
                        color="#334E68",
                        fontweight="normal",
                    )
                else:
                    ax.text(
                        out_val + offset,
                        i,
                        f"{delta_val:+.2f}",
                        va="center",
                        ha="left",
                        fontsize=8.3,
                        color="#334E68",
                        fontweight="normal",
                    )

            if show_elasticity:
                x_badge = float(all_x.max()) + 0.165 * x_span
                ax.text(
                    x_badge,
                    i,
                    f"E = {float(row['elasticity']):+.2f}",
                    va="center",
                    ha="left",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#1F2933",
                    bbox={
                        "boxstyle": "round,pad=0.22",
                        "facecolor": "#F0F4F8",
                        "edgecolor": "#BCCCDC",
                        "linewidth": 0.7,
                    },
                )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(df["parameter"], fontsize=9.8, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_title(title, pad=16)

        ax.text(
            base,
            len(df) - 0.35,
            f"Baseline = {base:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#1F2933",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFBEA", "edgecolor": "#D69E2E", "lw": 0.8},
        )
        ax.set_ylim(-0.65, len(df) + 0.35)
        ax.grid(axis="y", visible=False)
        ax.legend(loc="lower left", frameon=True)

        fig.tight_layout()
        if save_path is not None:
            save_figure(fig, save_path, dpi=dpi, vector_formats=vector_formats)

        return fig, ax


def plot_response_surface(
    surface: SurfaceResult,
    *,
    mode: Literal["dual", "contour", "3d"] = "dual",
    title: str | None = None,
    cmap: str = "viridis",
    optimize_direction: Literal["max", "min"] = "max",
    palette: PaletteName = "nature",
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
    vector_formats: Sequence[str] | None = None,
) -> tuple[Figure, list[Axes]]:
    """Plot a multi-parameter sensitivity response surface (2D contour, 3D surface, or dual panel)."""
    gx, gy, gz = surface.grid_x, surface.grid_y, surface.grid_z
    flat_idx = int(np.argmax(gz) if optimize_direction == "max" else np.argmin(gz))
    opt_i, opt_j = np.unravel_index(flat_idx, gz.shape)
    opt_x, opt_y, opt_z = float(gx[opt_i, opt_j]), float(gy[opt_i, opt_j]), float(gz[opt_i, opt_j])

    if title is None:
        title = f"Multi-Parameter Response Surface: {surface.output_name}"

    with sci_style(palette=palette) as colors:
        axes_out: list[Axes] = []
        if mode == "dual":
            fig = plt.figure(figsize=figsize or (12.2, 5.1))
            ax2d = fig.add_subplot(1, 2, 1)
            ax3d = fig.add_subplot(1, 2, 2, projection="3d")
            axes_out = [ax2d, ax3d]
        elif mode == "contour":
            fig, ax2d = plt.subplots(figsize=figsize or (7.2, 5.4))
            ax3d = None
            axes_out = [ax2d]
        else:
            fig = plt.figure(figsize=figsize or (7.8, 5.8))
            ax2d = None
            ax3d = fig.add_subplot(1, 1, 1, projection="3d")
            axes_out = [ax3d]

        if ax2d is not None:
            cf = ax2d.contourf(gx, gy, gz, levels=24, cmap=cmap, alpha=0.94)
            cs = ax2d.contour(gx, gy, gz, levels=9, colors="#FFFFFF", linewidths=0.75, alpha=0.68)
            ax2d.clabel(cs, inline=True, fontsize=8.0, fmt="%.1f", colors="#FFFFFF")

            ax2d.scatter(
                [surface.base_x],
                [surface.base_y],
                s=95,
                marker="o",
                facecolor="#FFFFFF",
                edgecolor="#1F2933",
                linewidth=1.5,
                label=f"Baseline ({surface.base_z:.2f})",
                zorder=5,
            )
            ax2d.scatter(
                [opt_x],
                [opt_y],
                s=165,
                marker="*",
                facecolor=colors[0],
                edgecolor="#FFFFFF",
                linewidth=1.1,
                label=f"Optimum ({opt_z:.2f})",
                zorder=6,
            )

            cbar = fig.colorbar(cf, ax=ax2d, fraction=0.046, pad=0.03)
            cbar.set_label(surface.output_name, fontsize=9.5, fontweight="bold")
            cbar.outline.set_linewidth(0.7)

            ax2d.set_xlabel(surface.param_x)
            ax2d.set_ylabel(surface.param_y)
            ax2d.set_title("2D Iso-Response Contour Map", fontsize=11.0, fontweight="bold")
            ax2d.legend(loc="lower right", frameon=True, fontsize=8.5)
            ax2d.grid(False)

        if ax3d is not None:
            surf = ax3d.plot_surface(
                gx,
                gy,
                gz,
                cmap=cmap,
                edgecolor="#FFFFFF",
                linewidth=0.2,
                alpha=0.92,
                antialiased=True,
                rcount=40,
                ccount=40,
            )
            z_min = float(np.min(gz))
            z_max = float(np.max(gz))
            z_floor = z_min - 0.14 * max(1e-6, z_max - z_min)
            ax3d.contourf(gx, gy, gz, zdir="z", offset=z_floor, levels=16, cmap=cmap, alpha=0.45)

            # Vertical drop-line highlighting optimum
            ax3d.plot([opt_x, opt_x], [opt_y, opt_y], [z_floor, opt_z], color=colors[0], ls="--", lw=1.4)
            ax3d.scatter(
                [opt_x],
                [opt_y],
                [opt_z],
                color=colors[0],
                edgecolor="#FFFFFF",
                s=115,
                marker="*",
                depthshade=False,
                zorder=10,
            )

            ax3d.set_zlim(z_floor, z_max + 0.05 * max(1e-6, z_max - z_min))
            ax3d.set_xlabel(surface.param_x, labelpad=7)
            ax3d.set_ylabel(surface.param_y, labelpad=7)
            ax3d.set_zlabel(surface.output_name, labelpad=6)
            ax3d.set_title("3D Parameter Landscape", fontsize=11.0, fontweight="bold", pad=8)
            ax3d.view_init(elev=27, azim=-130)

            # Clean white 3D panes (no murky default gray boxes)
            for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
                axis.pane.fill = False
                axis.pane.set_edgecolor("#D9E2EC")
            if mode == "3d":
                cbar3d = fig.colorbar(surf, ax=ax3d, shrink=0.68, pad=0.08)
                cbar3d.set_label(surface.output_name)

        fig.suptitle(title, fontsize=13.5, fontweight="bold", y=1.01)
        fig.tight_layout()
        if save_path is not None:
            save_figure(fig, save_path, dpi=dpi, vector_formats=vector_formats)

        return fig, axes_out


def plot_sobol_indices(
    result: SobolResult,
    *,
    title: str = "Saltelli–Sobol Global Variance Decomposition ($S_1$ vs. $S_T$)",
    xlabel: str = "Sobol Sensitivity Index (Fraction of Output Variance)",
    max_params: int = 12,
    show_interactions: bool = True,
    palette: PaletteName = "nature",
    figsize: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
    vector_formats: Sequence[str] | None = None,
) -> tuple[Figure, Axes]:
    """Plot publication-grade paired horizontal bars for First-Order ($S_1$) and Total-Order ($S_T$) Sobol indices."""
    df = result.table.head(max_params).iloc[::-1].reset_index(drop=True)  # Largest ST on top
    if figsize is None:
        figsize = (9.4, max(4.3, 0.62 * len(df) + 1.8))

    with sci_style(palette=palette) as colors:
        fig, ax = plt.subplots(figsize=figsize)
        s1_color = colors[2] if len(colors) > 2 else "#4DBBD5"  # Sky/teal for S1 main effect
        st_color = colors[1]                                     # Deep navy for ST total effect

        y_pos = np.arange(len(df), dtype=float)
        bar_h = 0.34

        s1_vals = df["S1"].to_numpy(dtype=float)
        st_vals = df["ST"].to_numpy(dtype=float)
        s1_err = df["S1_conf"].to_numpy(dtype=float)
        st_err = df["ST_conf"].to_numpy(dtype=float)

        ax.barh(
            y_pos + bar_h / 2.0,
            s1_vals,
            height=bar_h,
            xerr=s1_err,
            color=s1_color,
            alpha=0.90,
            edgecolor="#FFFFFF",
            linewidth=0.7,
            error_kw={"ecolor": "#334E68", "elinewidth": 1.0, "capsize": 2.4, "alpha": 0.85},
            label=r"First-Order Main Effect ($S_1$, 95% CI)",
            zorder=3,
        )
        ax.barh(
            y_pos - bar_h / 2.0,
            st_vals,
            height=bar_h,
            xerr=st_err,
            color=st_color,
            alpha=0.92,
            edgecolor="#FFFFFF",
            linewidth=0.7,
            error_kw={"ecolor": "#1F2933", "elinewidth": 1.0, "capsize": 2.4, "alpha": 0.90},
            label=r"Total-Order Effect ($S_T$, 95% CI)",
            zorder=3,
        )

        max_bar = float(max(np.max(s1_vals + s1_err), np.max(st_vals + st_err), 0.1))
        min_bar = float(min(0.0, np.min(s1_vals - s1_err)))
        x_right = max_bar * (1.46 if show_interactions else 1.24)
        ax.set_xlim(min(0.0, min_bar - 0.025), max(x_right, 0.25))
        ax.axvline(0.0, color="#1F2933", linewidth=0.9, zorder=4)

        offset = 0.016 * max(x_right, 0.25)
        for i in range(len(df)):
            s1_v = float(s1_vals[i])
            st_v = float(st_vals[i])
            s1_tip = max(s1_v, 0.0) + float(s1_err[i])
            st_tip = max(st_v, 0.0) + float(st_err[i])
            ax.text(
                s1_tip + offset,
                y_pos[i] + bar_h / 2.0,
                f"{s1_v:.3f}",
                va="center",
                ha="left",
                fontsize=8.1,
                color="#334E68",
            )
            ax.text(
                st_tip + offset,
                y_pos[i] - bar_h / 2.0,
                f"{st_v:.3f}",
                va="center",
                ha="left",
                fontsize=8.2,
                fontweight="bold",
                color="#1F2933",
            )
            if show_interactions:
                inter = float(df["interaction"].iloc[i])
                badge_x = max_bar * 1.21
                is_strong = inter >= 0.03
                ax.text(
                    badge_x,
                    y_pos[i],
                    rf"$\Delta_{{\mathrm{{int}}}} = {inter:.3f}$",
                    va="center",
                    ha="left",
                    fontsize=8.0,
                    fontweight="bold" if is_strong else "normal",
                    color="#9B2C2C" if is_strong else "#486581",
                    bbox={
                        "boxstyle": "round,pad=0.22",
                        "facecolor": "#FFF5F5" if is_strong else "#F0F4F8",
                        "edgecolor": "#FEB2B2" if is_strong else "#BCCCDC",
                        "linewidth": 0.7,
                    },
                )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(df["parameter"], fontsize=9.6, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_title(title, pad=26)
        ax.set_ylim(-0.62, len(df) - 0.35)
        ax.grid(axis="y", visible=False)
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.01),
            ncol=2,
            frameon=False,
            fontsize=8.5,
            columnspacing=1.4,
            handlelength=1.8,
        )
        ax.text(
            1.0,
            1.022,
            f"Saltelli QMC  |  N = {result.n_evaluations:,} evals",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.1,
            color="#334E68",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "lw": 0.7},
        )

        fig.tight_layout()
        if save_path is not None:
            save_figure(fig, save_path, dpi=dpi, vector_formats=vector_formats)
        return fig, ax
