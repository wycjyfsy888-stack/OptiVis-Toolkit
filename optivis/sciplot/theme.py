"""Publication-grade academic themes, color palettes (Nature/Science/Okabe-Ito), and vector export."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Literal, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

PaletteName = Literal["nature", "science", "lancet", "okabe_ito"]

PALETTES: dict[PaletteName, list[str]] = {
    # Nature Publishing Group (NPG)
    "nature": [
        "#E64B35",  # Vermilion Red
        "#3C5488",  # Deep NPG Navy
        "#00A087",  # Emerald Teal
        "#4DBBD5",  # Sky Cyan
        "#F39B7F",  # Soft Coral
        "#8491B4",  # Slate Blue
        "#7E6148",  # Warm Umber
        "#91D1C2",  # Mint
    ],
    # Science (AAAS)
    "science": [
        "#3B4992",
        "#EE0000",
        "#008B45",
        "#631879",
        "#008280",
        "#BB0021",
        "#5F559B",
        "#A20056",
    ],
    # The Lancet
    "lancet": [
        "#00468B",
        "#ED0000",
        "#42B540",
        "#0099B4",
        "#925E9F",
        "#FDAF91",
        "#AD002A",
        "#546E7A",
    ],
    # Okabe-Ito colorblind-safe academic standard
    "okabe_ito": [
        "#0072B2",
        "#D55E00",
        "#009E73",
        "#CC79A7",
        "#E69F00",
        "#56B4E9",
        "#000000",
        "#F0E442",
    ],
}


def get_palette(name: PaletteName = "nature", n_colors: int | None = None) -> list[str]:
    """Return a list of hex colors from an academic journal palette."""
    if name not in PALETTES:
        raise ValueError(f"Unknown palette '{name}'. Available: {list(PALETTES.keys())}.")
    colors = PALETTES[name]
    if n_colors is None:
        return list(colors)
    return [colors[i % len(colors)] for i in range(n_colors)]


def build_rcparams(
    palette: PaletteName = "nature",
    font_scale: float = 1.0,
    grid: bool = True,
) -> dict[str, object]:
    """Construct Matplotlib rcParams tuned for top-tier journal figures."""
    colors = get_palette(palette)
    base_font = 10.5 * font_scale
    ink = "#1F2933"
    muted = "#52606D"
    grid_color = "#CBD2D9"

    return {
        "figure.facecolor": "#FFFFFF",
        "figure.edgecolor": "#FFFFFF",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.facecolor": "#FFFFFF",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.14,
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": muted,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": ink,
        "axes.labelsize": base_font * 1.05,
        "axes.labelweight": "bold",
        "axes.labelpad": 6.0,
        "axes.titlesize": base_font * 1.22,
        "axes.titleweight": "bold",
        "axes.titlepad": 10.0,
        "axes.grid": grid,
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=colors),
        "grid.color": grid_color,
        "grid.linestyle": "--",
        "grid.linewidth": 0.65,
        "grid.alpha": 0.55,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.labelsize": base_font * 0.92,
        "ytick.labelsize": base_font * 0.92,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#D9E2EC",
        "legend.framealpha": 0.92,
        "legend.fontsize": base_font * 0.90,
        "legend.title_fontsize": base_font * 0.95,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "Liberation Sans"],
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,  # TrueType fonts in PDF/PS for Illustrator editing
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }


def apply_theme(
    palette: PaletteName = "nature",
    font_scale: float = 1.0,
    grid: bool = True,
) -> list[str]:
    """Globally apply an academic publication theme and return the active palette."""
    mpl.rcParams.update(build_rcparams(palette=palette, font_scale=font_scale, grid=grid))
    return get_palette(palette)


@contextmanager
def sci_style(
    palette: PaletteName = "nature",
    font_scale: float = 1.0,
    grid: bool = True,
) -> Iterator[list[str]]:
    """Context manager that temporarily applies a scientific publication style."""
    params = build_rcparams(palette=palette, font_scale=font_scale, grid=grid)
    with plt.rc_context(params):
        yield get_palette(palette)


def save_figure(
    fig: Figure,
    save_path: str | Path,
    dpi: int = 300,
    vector_formats: Sequence[str] | None = None,
    transparent: bool = False,
) -> list[Path]:
    """Save figure at publication DPI and optionally export companion vector formats (PDF/SVG)."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", transparent=transparent)
    saved.append(out_path)

    if vector_formats:
        for fmt in vector_formats:
            ext = fmt.lstrip(".").lower()
            vec_path = out_path.with_suffix(f".{ext}")
            fig.savefig(vec_path, bbox_inches="tight", transparent=transparent)
            saved.append(vec_path)

    return saved
