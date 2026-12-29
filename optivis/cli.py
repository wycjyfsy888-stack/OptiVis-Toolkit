"""Command-line interface for OptiVis-Toolkit (`uvx --from ... optivis demo`)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path


def _cmd_info(_args: argparse.Namespace) -> int:
    from optivis import __version__

    print(f"OptiVis-Toolkit v{__version__}")
    print("Subpackages : preprocessing, optimizers, evaluation, modeling, export, sciplot")
    print("Palettes    : nature, science, okabe_ito")
    print("Companion QA: figgate (https://github.com/wycjyfsy888-stack/figgate)")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import pandas as pd

    from optivis import PSO, SA, benchmarks, sciplot, to_booktabs_table

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    func = benchmarks.sphere
    bounds = [(-5.0, 5.0)] * 4

    pso_runs = [PSO(seed=s, max_iter=40).optimize(func, bounds) for s in range(3)]
    sa_runs = [SA(seed=s, max_iter=40).optimize(func, bounds) for s in range(3)]

    histories = {
        "PSO": [r.history for r in pso_runs],
        "SA": [r.history for r in sa_runs],
    }

    fig_base = out_dir / f"convergence_{args.style}"
    sciplot.plot_convergence_comparison(
        histories,
        palette=args.style,
        title=f"Multi-Seed Benchmark Convergence ({args.style.title()} Style)",
        save_path=str(fig_base),
        dpi=300,
        vector_formats=["pdf"],
    )

    df = pd.DataFrame(
        [
            {
                "Algorithm": "PSO",
                "Best": min(r.best_fitness for r in pso_runs),
                "Mean": sum(r.best_fitness for r in pso_runs) / len(pso_runs),
            },
            {
                "Algorithm": "SA",
                "Best": min(r.best_fitness for r in sa_runs),
                "Mean": sum(r.best_fitness for r in sa_runs) / len(sa_runs),
            },
        ]
    )
    tex = to_booktabs_table(
        df,
        caption="Benchmark Optimization Summary (4D Sphere, 3 Seeds)",
        label="tab:optivis_demo",
    )
    tex_path = out_dir / "summary_table.tex"
    tex_path.write_text(tex, encoding="utf-8", newline="\n")

    print(f"[ok] Exported 300-DPI PNG + Vector PDF -> {fig_base}.png / {fig_base}.pdf")
    print(f"[ok] Exported LaTeX booktabs table     -> {tex_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="optivis",
        description="OptiVis-Toolkit: Scientific modeling, optimization, LaTeX export & Nature/Science visualization.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Print installed OptiVis-Toolkit capabilities.")
    p_info.set_defaults(func=_cmd_info)

    p_demo = sub.add_parser("demo", help="Generate a 300-DPI PNG + Vector PDF + LaTeX booktabs demo in 10s.")
    p_demo.add_argument("--style", choices=["nature", "science", "okabe_ito"], default="nature")
    p_demo.add_argument("--out", default="./optivis_demo", help="Output directory (default: ./optivis_demo).")
    p_demo.set_defaults(func=_cmd_demo)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
