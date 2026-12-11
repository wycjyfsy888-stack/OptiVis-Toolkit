"""Tests for LaTeX booktabs table and single-source-of-truth macro exporter."""

from __future__ import annotations

import pandas as pd
import pytest

from optivis.export import escape_latex, export_latex_macros, to_booktabs_table


def test_escape_latex_preserves_inline_math() -> None:
    raw = "Efficiency (%) & Cost (M$) & ($C_i$) for model_1 at 20\\% ($10M vs $12M)"
    escaped = escape_latex(raw)
    assert r"\%" in escaped
    assert r"\\\%" not in escaped
    assert r"\&" in escaped
    assert r"\_" in escaped
    assert r"Cost (M\$)" in escaped
    assert "$C_i$" in escaped
    assert r"\$10M vs \$12M" in escaped


def test_to_booktabs_table_output_and_bolding(tmp_path) -> None:
    df = pd.DataFrame(
        {
            "RMSE": [4.12, 2.35, 3.08],
            "R2": [0.812, 0.941, 0.895],
            "MAPE (%)": [5.2, 2.8, 3.9],
            "Rank": [3, 1, 2],
        },
        index=["Ridge", "Gradient Boosting", "Random Forest"],
    )
    out_tex = tmp_path / "tab_cv.tex"
    tex = to_booktabs_table(
        df,
        caption="Rolling-CV performance ($R^2$ and RMSE).",
        label="tab:cv_test",
        save_path=out_tex,
        bold_best={"RMSE": "min", "R2": "max"},
        float_fmt={"RMSE": ".2f", "R2": ".3f", "MAPE (%)": ".1f"},
        note="Best values per column are highlighted in bold.",
    )
    assert out_tex.is_file()
    assert r"\toprule" in tex and r"\midrule" in tex and r"\bottomrule" in tex
    assert r"\textbf{2.35}" in tex
    assert r"\textbf{0.941}" in tex
    assert r" & 1 \\" in tex
    assert "1.0000" not in tex
    assert r"\label{tab:cv_test}" in tex
    assert r">{\raggedright\arraybackslash}X" in tex
    assert r"\setlength{\tabcolsep}{4.5pt}" in tex

    wide_df = df.assign(Extra=1.0)
    wide_tex = to_booktabs_table(wide_df, caption="Wide table.", label="tab:wide")
    assert r"\setlength{\tabcolsep}{3.2pt}" in wide_tex


def test_export_latex_macros(tmp_path) -> None:
    out_tex = tmp_path / "macros.tex"
    tex = export_latex_macros(
        {"best_rmse": 2.3541, "rank1_prob": "96.5%", "pareto_count": 48},
        save_path=out_tex,
        prefix="Mcm",
        float_fmt=".2f",
    )
    assert out_tex.is_file()
    assert r"\newcommand{\McmBestRmse}{2.35}" in tex
    assert r"\newcommand{\McmRankProb}{96.5\%}" in tex
    assert r"\newcommand{\McmParetoCount}{48}" in tex

    with pytest.raises(ValueError):
        export_latex_macros({"123": 1.0})
