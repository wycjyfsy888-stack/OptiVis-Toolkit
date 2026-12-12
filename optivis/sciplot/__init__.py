"""Publication-grade scientific visualization & animation engine (Nature/Science themes)."""

from optivis.sciplot.animation import animate_pathfinding_comparison, animate_swarm_convergence
from optivis.sciplot.convergence import BandMode, plot_convergence_comparison
from optivis.sciplot.correlation import HeatmapStyle, plot_correlation_heatmap
from optivis.sciplot.dynamics_plots import (
    plot_bifurcation,
    plot_ode_ensemble,
    plot_phase_portrait,
)
from optivis.sciplot.evaluation_plots import plot_mcda_dashboard
from optivis.sciplot.explain_plots import plot_shap_summary, plot_shap_waterfall
from optivis.sciplot.forecast_plots import plot_forecast_comparison
from optivis.sciplot.pareto import plot_pareto_front
from optivis.sciplot.sensitivity import plot_response_surface, plot_sobol_indices, plot_tornado
from optivis.sciplot.theme import (
    PALETTES,
    PaletteName,
    apply_theme,
    build_rcparams,
    get_palette,
    save_figure,
    sci_style,
)

__all__ = [
    "BandMode",
    "HeatmapStyle",
    "PALETTES",
    "PaletteName",
    "animate_pathfinding_comparison",
    "animate_swarm_convergence",
    "apply_theme",
    "build_rcparams",
    "get_palette",
    "plot_bifurcation",
    "plot_convergence_comparison",
    "plot_correlation_heatmap",
    "plot_forecast_comparison",
    "plot_mcda_dashboard",
    "plot_ode_ensemble",
    "plot_pareto_front",
    "plot_phase_portrait",
    "plot_response_surface",
    "plot_shap_summary",
    "plot_shap_waterfall",
    "plot_sobol_indices",
    "plot_tornado",
    "save_figure",
    "sci_style",
]
