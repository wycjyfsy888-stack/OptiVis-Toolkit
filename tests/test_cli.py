"""Smoke tests for the optivis CLI entrypoint."""

from __future__ import annotations

from pathlib import Path

from optivis.cli import main as cli_main


def test_optivis_cli_info_and_demo(tmp_path: Path, capsys) -> None:
    assert cli_main(["info"]) == 0
    info_out = capsys.readouterr().out
    assert "OptiVis-Toolkit" in info_out
    assert "figgate" in info_out

    out_dir = tmp_path / "demo_out"
    assert cli_main(["demo", "--style", "nature", "--out", str(out_dir)]) == 0
    assert (out_dir / "convergence_nature.png").is_file()
    assert (out_dir / "convergence_nature.pdf").is_file()
    assert (out_dir / "summary_table.tex").is_file()
