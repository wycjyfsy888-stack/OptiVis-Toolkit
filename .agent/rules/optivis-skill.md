---
trigger: always_on
description: >-
  Project-local rule for OptiVis-Toolkit: always run commands via the local
  .venv Python, export 300 DPI PNG + PDF vector charts using optivis.sciplot,
  and protect private files in inbox/ and outputs/.
---

# OptiVis-Toolkit Workspace Rule

1. **Dedicated Python Environment**: Always execute scripts and tests with `C:\Users\38511\.gemini\antigravity\scratch\OptiVis-Toolkit\.venv\Scripts\python.exe`.
2. **Modular First**: Use `optivis.preprocessing`, `optivis.optimizers` (incl. `NSGA2`), `optivis.modeling` (`ODESystem`, `TimeSeriesBenchmarker`, `ModelExplainer`), `optivis.evaluation`, `optivis.sciplot`, and `optivis.export` (`to_booktabs_table`, `export_latex_macros`) instead of ad-hoc default Matplotlib plotting.
3. **Publication Export Standard**: Export figures at `dpi=300` with companion PDF vector files (`vector_formats=["pdf"]`) and provide clear Chinese scientific interpretations.
4. **Data Privacy**: Place private modeling datasets in `inbox/` and experiment outputs in `outputs/`. Never force-add or commit files from `inbox/` or `outputs/` (other than `.gitkeep`) to Git.
