"""Publication-grade LaTeX booktabs table and numerical macro exporter for COMAP MCM/ICM papers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal, Mapping

import numpy as np
import pandas as pd

_SPECIAL_CHARS = {
    "&": r"\&",
    "%": r"\%",
    "#": r"\#",
    "_": r"\_",
}


def escape_latex(text: str) -> str:
    """Escape LaTeX special characters outside valid paired $...$ math spans (idempotent)."""
    s = str(text)
    # Match paired unescaped inline math spans $...$ while ignoring currency units like (M$) or $10M
    math_pat = re.compile(r"(?<!\\)(?<![A-Za-z0-9])\$(?!\s|\))([^$\n&]+?)(?<!\s)(?<!\\)\$")

    out_parts: list[str] = []
    pos = 0

    def _escape_plain(chunk: str) -> str:
        # Idempotently escape &, %, #, _, and stray unpaired $ without double-escaping
        chunk = re.sub(r"(?<!\\)&", r"\\&", chunk)
        chunk = re.sub(r"(?<!\\)%", r"\\%", chunk)
        chunk = re.sub(r"(?<!\\)#", r"\\#", chunk)
        chunk = re.sub(r"(?<!\\)_", r"\\_", chunk)
        chunk = re.sub(r"(?<!\\)\$", r"\\$", chunk)
        return chunk

    for match in math_pat.finditer(s):
        out_parts.append(_escape_plain(s[pos : match.start()]))
        out_parts.append(match.group(0))  # Preserve valid inline math verbatim
        pos = match.end()
    out_parts.append(_escape_plain(s[pos:]))
    return "".join(out_parts)


def _format_cell(val: object, float_fmt: str) -> str:
    if isinstance(val, (bool, np.bool_)):
        return "Yes" if bool(val) else "No"
    if isinstance(val, (int, np.integer)):
        return f"{int(val)}"
    if isinstance(val, (float, np.floating)):
        if not np.isfinite(float(val)):
            return "--"
        return format(float(val), float_fmt)
    return escape_latex(str(val))


def to_booktabs_table(
    df: pd.DataFrame,
    *,
    caption: str,
    label: str,
    save_path: str | Path | None = None,
    bold_best: Mapping[str, Literal["max", "min"]] | None = None,
    bold_row_index: object | None = None,
    float_fmt: str | Mapping[str, str] = ".4f",
    col_align: str | None = None,
    note: str | None = None,
    use_tabularx: bool = True,
    include_index: bool = True,
    index_name: str | None = None,
    position: str = "H",
    tabcolsep: str | None = None,
) -> str:
    """Convert a pandas DataFrame into a COMAP-ready LaTeX ``booktabs`` three-line table.

    Parameters
    ----------
    df : pd.DataFrame
        Input results table.
    caption : str
        LaTeX table caption (supports inline ``$...$`` math).
    label : str
        LaTeX ``\\label{...}`` identifier (e.g., ``"tab:forecast_cv"``).
    save_path : str | Path | None
        Optional output ``.tex`` path. Parent directories are created automatically.
    bold_best : Mapping[str, {'max', 'min'}] | None
        Highlight the optimal value in specified numeric columns with ``\\textbf{...}``.
    bold_row_index : object | None
        If provided, bold the entire row whose DataFrame index matches this key.
    float_fmt : str | Mapping[str, str]
        Python format spec for floats (default ``".4f"``), or per-column dict.
    note : str | None
        Optional italicized footnote placed cleanly beneath ``\\bottomrule``.
    """
    if df.empty:
        raise ValueError("Cannot export an empty DataFrame to LaTeX.")

    work = df.copy()
    cols = list(work.columns)
    total_cols = len(cols) + (1 if include_index else 0)

    if col_align is None:
        if use_tabularx:
            lead_col = r">{\raggedright\arraybackslash}X"
            col_align = (
                f"@{{}} {lead_col} " + " ".join(["c"] * (total_cols - 1)) + " @{}"
                if total_cols > 1
                else f"@{{}} {lead_col} @{{}}"
            )
        else:
            col_align = "l" + "c" * (total_cols - 1)

    resolved_tabcolsep = tabcolsep if tabcolsep is not None else ("3.2pt" if total_cols >= 6 else "4.5pt")

    # Precompute best value positions per column
    best_targets: dict[str, set[int]] = {}
    if bold_best:
        for col, direction in bold_best.items():
            if col not in work.columns:
                continue
            vals = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=float)
            if not np.any(np.isfinite(vals)):
                continue
            target = float(np.nanmax(vals)) if direction == "max" else float(np.nanmin(vals))
            best_targets[col] = {
                r_i for r_i, v in enumerate(vals) if np.isfinite(v) and abs(v - target) <= 1e-12
            }

    idx_header = index_name or (str(work.index.name) if work.index.name else "Item")
    header_cells: list[str] = []
    if include_index:
        header_cells.append(f"\\textbf{{{escape_latex(idx_header)}}}")
    for c in cols:
        header_cells.append(f"\\textbf{{{escape_latex(str(c))}}}")
    header_line = "        " + " & ".join(header_cells) + r" \\"

    body_lines: list[str] = []
    for row_pos in range(len(work)):
        idx_val = work.index[row_pos]
        is_bold_row = bold_row_index is not None and idx_val == bold_row_index
        cells: list[str] = []
        if include_index:
            txt = escape_latex(str(idx_val))
            cells.append(f"\\textbf{{{txt}}}" if is_bold_row else txt)
        for col in cols:
            fmt = float_fmt.get(col, ".4f") if isinstance(float_fmt, Mapping) else float_fmt
            cell_txt = _format_cell(work[col].iloc[row_pos], fmt)
            should_bold = is_bold_row or (col in best_targets and row_pos in best_targets[col])
            cells.append(f"\\textbf{{{cell_txt}}}" if should_bold else cell_txt)
        body_lines.append("        " + " & ".join(cells) + r" \\")

    env_open = (
        f"    \\begin{{tabularx}}{{\\linewidth}}{{{col_align}}}"
        if use_tabularx
        else f"    \\begin{{tabular}}{{{col_align}}}"
    )
    env_close = "    \\end{tabularx}" if use_tabularx else "    \\end{tabular}"

    lines = [
        "% Auto-generated by OptiVis-Toolkit (optivis.export.to_booktabs_table)",
        f"\\begin{{table}}[{position}]",
        "    \\centering",
        f"    \\caption{{{escape_latex(caption)}}}",
        f"    \\label{{{label}}}",
        "    \\small",
        f"    \\setlength{{\\tabcolsep}}{{{resolved_tabcolsep}}}",
        env_open,
        "        \\toprule",
        header_line,
        "        \\midrule",
        *body_lines,
        "        \\bottomrule",
        env_close,
    ]
    if note:
        lines.append("    \\vspace{0.25em}")
        lines.append(f"    \\par\\raggedright\\footnotesize\\textit{{Note:}} {escape_latex(note)}")
    lines.append("\\end{table}")
    lines.append("")
    tex = "\n".join(lines)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(tex, encoding="utf-8")

    return tex


def export_latex_macros(
    metrics: Mapping[str, object],
    save_path: str | Path | None = None,
    *,
    prefix: str = "Opti",
    float_fmt: str = ".4f",
) -> str:
    """Export key numerical results as LaTeX ``\\newcommand`` macros for single-source-of-truth papers."""
    lines = ["% Auto-generated numerical macros by OptiVis-Toolkit (optivis.export.export_latex_macros)"]
    for raw_key, val in metrics.items():
        # LaTeX command names may only contain ASCII letters
        clean_parts = re.findall(r"[A-Za-z]+", str(raw_key))
        camel = "".join(p.capitalize() for p in clean_parts)
        if not camel:
            raise ValueError(f"Metric key '{raw_key}' must contain at least one ASCII letter.")
        cmd = f"{prefix}{camel}"
        formatted = _format_cell(val, float_fmt)
        lines.append(f"\\newcommand{{\\{cmd}}}{{{formatted}}}")
    lines.append("")
    tex = "\n".join(lines)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(tex, encoding="utf-8")

    return tex
