"""Multi-criteria evaluation & decision-making summary charts (TOPSIS, AHP, GRA, Rank Stability)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from optivis.evaluation.ahp import AHPResult
from optivis.evaluation.gra import GRAResult
from optivis.evaluation.sensitivity import RankStabilityResult
from optivis.evaluation.topsis import TOPSISResult
from optivis.sciplot.theme import PaletteName, save_figure, sci_style


def plot_mcda_dashboard(
    topsis_result: TOPSISResult,
    *,
    gra_result: GRAResult | None = None,
    ahp_result: AHPResult | None = None,
    rank_stability: RankStabilityResult | None = None,
    title: str = "Comprehensive Multi-Criteria Decision Analysis (MCDA)",
    palette: PaletteName = "nature",
    figsize: tuple[float, float] = (16.4, 5.5),
    save_path: str | Path | None = None,
    dpi: int = 300,
    vector_formats: Sequence[str] | None = None,
) -> tuple[Figure, list[Axes]]:
    """Render an MCM O-Award multi-panel MCDA dashboard: weights, composite scores, and rank stability."""
    n_panels = 2 + (1 if rank_stability is not None else 0)

    with sci_style(palette=palette) as colors:
        fig, axes = plt.subplots(
            1,
            n_panels,
            figsize=figsize if n_panels == 3 else (11.6, 5.3),
        )
        axes_list: list[Axes] = list(np.atleast_1d(axes))

        # ------------------------------------------------------------------
        # Panel A: Criteria Weight Profile (Entropy vs AHP vs Combined)
        # ------------------------------------------------------------------
        ax_w = axes_list[0]
        criteria = topsis_result.weights.index.tolist()
        y_w = np.arange(len(criteria))

        if ahp_result is not None and topsis_result.entropy_result is not None:
            ent_w = topsis_result.entropy_result.weights.reindex(criteria)
            ahp_w = ahp_result.weights.reindex(criteria)
            comb_w = topsis_result.weights.reindex(criteria)
            h = 0.26
            ax_w.barh(y_w + h, ent_w, height=h, color=colors[2], label="Entropy (Obj.)", alpha=0.9)
            ax_w.barh(y_w, ahp_w, height=h, color=colors[1], label="AHP (Subj.)", alpha=0.9)
            ax_w.barh(y_w - h, comb_w, height=h, color=colors[0], label="Combined", alpha=0.92)
            ax_w.legend(
                loc="upper center",
                bbox_to_anchor=(0.48, -0.17),
                ncol=3,
                fontsize=8.0,
                columnspacing=0.9,
                handletextpad=0.4,
            )
        elif ahp_result is not None:
            ent_w = topsis_result.weights.reindex(criteria)
            ahp_w = ahp_result.weights.reindex(criteria)
            h = 0.34
            ax_w.barh(y_w + h / 2, ent_w, height=h, color=colors[2], label="Entropy", alpha=0.9)
            ax_w.barh(y_w - h / 2, ahp_w, height=h, color=colors[1], label="AHP", alpha=0.9)
            ax_w.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.17),
                ncol=2,
                fontsize=8.2,
            )
        else:
            w = topsis_result.weights.reindex(criteria)
            ax_w.barh(y_w, w, height=0.55, color=colors[1], alpha=0.9)
            for i, val in enumerate(w):
                ax_w.text(float(val) + 0.008, i, f"{val:.3f}", va="center", fontsize=8.4)

        ax_w.set_yticks(y_w)
        ax_w.set_yticklabels(criteria, fontsize=9.0, fontweight="normal")
        ax_w.invert_yaxis()
        ax_w.set_xlabel("Normalized Weight")
        w_title = "A. Criteria Weights"
        if ahp_result is not None:
            w_title += f" (AHP CR={ahp_result.cr:.3f})"
        ax_w.set_title(w_title, fontsize=10.8, fontweight="bold")
        ax_w.grid(axis="y", visible=False)

        # ------------------------------------------------------------------
        # Panel B: Alternative Ranking (TOPSIS Closeness + GRA Grade)
        # ------------------------------------------------------------------
        ax_r = axes_list[1]
        ordered_alts = topsis_result.ranking_table.index.tolist()
        y_a = np.arange(len(ordered_alts))
        topsis_scores = topsis_result.scores.reindex(ordered_alts).to_numpy(dtype=float)

        if gra_result is not None:
            gra_scores = gra_result.relational_grades.reindex(ordered_alts).to_numpy(dtype=float)
            h = 0.34
            ax_r.barh(y_a - h / 2, topsis_scores, height=h, color=colors[0], alpha=0.9, label="Entropy-TOPSIS")
            ax_r.barh(y_a + h / 2, gra_scores, height=h, color=colors[3], alpha=0.9, label="Grey Relational (GRA)")
            for i, (ts, gs) in enumerate(zip(topsis_scores, gra_scores)):
                ax_r.text(ts + 0.015, i - h / 2, f"{ts:.3f}", va="center", fontsize=7.8, color="#1F2933")
                ax_r.text(gs + 0.015, i + h / 2, f"{gs:.3f}", va="center", fontsize=7.8, color="#334E68")
            ax_r.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.17),
                ncol=2,
                fontsize=8.2,
                columnspacing=1.0,
            )
        else:
            ax_r.barh(y_a, topsis_scores, height=0.52, color=colors[0], alpha=0.9)
            for i, ts in enumerate(topsis_scores):
                ax_r.text(ts + 0.015, i, f"{ts:.3f}", va="center", fontsize=8.4)

        ax_r.set_yticks(y_a)
        ax_r.set_yticklabels(
            [f"#{idx + 1}  {name}" for idx, name in enumerate(ordered_alts)],
            fontsize=8.9,
            fontweight="bold",
        )
        ax_r.invert_yaxis()
        ax_r.set_xlim(0.0, 1.14)
        ax_r.set_xlabel("Composite Score")
        ax_r.set_title("B. Multi-Method Evaluation Ranking", fontsize=10.8, fontweight="bold")
        ax_r.grid(axis="y", visible=False)

        # ------------------------------------------------------------------
        # Panel C: Monte Carlo Weight-Perturbation Rank Stability Matrix
        # ------------------------------------------------------------------
        if rank_stability is not None:
            ax_s = axes_list[2]
            prob_df = rank_stability.rank_probabilities.reindex(ordered_alts)
            mat = prob_df.to_numpy(dtype=float) * 100.0
            im = ax_s.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="auto")

            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    val = mat[i, j]
                    if val >= 0.5:
                        ax_s.text(
                            j,
                            i,
                            f"{val:.0f}%",
                            ha="center",
                            va="center",
                            fontsize=8.0,
                            fontweight="bold" if val >= 50 else "normal",
                            color="#FFFFFF" if val >= 55 else "#1F2933",
                        )

            ax_s.set_xticks(range(mat.shape[1]))
            ax_s.set_xticklabels([f"R{j + 1}" for j in range(mat.shape[1])], fontsize=8.8)
            ax_s.set_yticks(range(len(ordered_alts)))
            ax_s.set_yticklabels([f"#{i + 1}" for i in range(len(ordered_alts))], fontsize=8.8, fontweight="bold")
            ax_s.grid(False)
            ax_s.set_xlabel(
                f"Rank Prob. (±{int(rank_stability.perturbation_scale * 100)}% weights, n={rank_stability.n_trials})"
            )
            ax_s.set_title(
                f"C. Rank Stability (ρ={rank_stability.mean_spearman:.3f}, Top1={rank_stability.top1_stability:.0%})",
                fontsize=10.4,
                fontweight="bold",
            )
            cbar = fig.colorbar(im, ax=ax_s, fraction=0.052, pad=0.04)
            cbar.set_label("Probability (%)", fontsize=8.6)

        fig.suptitle(title, fontsize=13.8, fontweight="bold", y=0.97)
        if n_panels == 3:
            fig.subplots_adjust(left=0.095, right=0.945, top=0.84, bottom=0.22, wspace=0.52)
        else:
            fig.subplots_adjust(left=0.12, right=0.96, top=0.84, bottom=0.22, wspace=0.54)
        if save_path is not None:
            save_figure(fig, save_path, dpi=dpi, vector_formats=vector_formats)

        return fig, axes_list
