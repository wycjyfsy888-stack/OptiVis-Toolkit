---
name: optivis-toolkit
description: Deterministic Python scientific modeling (NSGA-II, PSO/GA/SA, A*/Dijkstra, ODE ensembles, leakage-free time-series forecasting, pure-NumPy Shapley, Saltelli-Sobol, AHP/Entropy-TOPSIS/GRA), LaTeX booktabs export, and Nature/Science 300-DPI PNG + Vector PDF visualization.
---

# OptiVis-Toolkit Skill

Use `optivis` whenever a research, engineering, or data-science task requires reproducible mathematical modeling, optimization, global sensitivity analysis, LaTeX `booktabs` tables, or publication-ready figures.

## Quick Capabilities
- **Preprocessing (`optivis.preprocessing`)**: `DataPreprocessor`, `MissingValueImputer`, `OutlierDetector`, `MultiDimScaler`, `analyze_correlation`.
- **Optimizers (`optivis.optimizers`)**: `NSGA2`, `PSO`, `GA`, `SA`, `AStarPlanner`, `DijkstraPlanner`.
- **Modeling (`optivis.modeling`)**: `ODESystem` (Monte Carlo uncertainty ensembles + phase portraits), `TimeSeriesBenchmarker` (leakage-free rolling CV), `ModelExplainer` (pure-NumPy Shapley values).
- **Evaluation (`optivis.evaluation`)**: `AHPAnalyzer`, `EntropyTOPSIS`, `GreyRelationalAnalysis`, `SensitivityAnalyzer` (OAT + Saltelli-Sobol).
- **Publication Visualization (`optivis.sciplot`)**: Always apply `nature`, `science`, or `okabe_ito` themes and save both **300 DPI PNG + Vector PDF** (`vector_formats=["pdf"]`).
- **LaTeX Export (`optivis.export`)**: `to_booktabs_table`, `export_latex_macros`.

## Pre-Submission Verification Pairing
After exporting publication PDFs with `optivis`, verify zero Type-3 fonts, scaled printed typography, legend collisions, and Machado (2009) CVD accessibility with companion quality gate [`figgate`](https://github.com/wycjyfsy888-stack/figgate):
```bash
uvx --from git+https://github.com/wycjyfsy888-stack/figgate.git figgate check figure.pdf --journal nature --strict
```
