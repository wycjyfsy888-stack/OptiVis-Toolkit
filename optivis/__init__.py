"""OptiVis-Toolkit v2.0: Scientific Computing, MCM/ICM Mathematical Modeling & Publication Visualization."""

from optivis import evaluation, export, modeling, optimizers, preprocessing, sciplot
from optivis.evaluation import (
    AHPAnalyzer,
    EntropyTOPSIS,
    EntropyWeightMethod,
    GreyRelationalAnalysis,
    SensitivityAnalyzer,
    SobolResult,
    combine_weights,
)
from optivis.export import export_latex_macros, to_booktabs_table
from optivis.modeling import (
    ModelExplainer,
    ODESystem,
    TimeSeriesBenchmarker,
)
from optivis.optimizers import (
    GA,
    NSGA2,
    PSO,
    SA,
    AStarPlanner,
    DijkstraPlanner,
    GeneticAlgorithm,
    GridMap,
    ParticleSwarmOptimizer,
    SimulatedAnnealing,
    benchmarks,
)
from optivis.preprocessing import (
    DataPreprocessor,
    MissingValueImputer,
    MultiDimScaler,
    OutlierDetector,
    analyze_correlation,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "evaluation",
    "export",
    "modeling",
    "optimizers",
    "preprocessing",
    "sciplot",
    "AHPAnalyzer",
    "AStarPlanner",
    "DataPreprocessor",
    "DijkstraPlanner",
    "EntropyTOPSIS",
    "EntropyWeightMethod",
    "GA",
    "GeneticAlgorithm",
    "GreyRelationalAnalysis",
    "GridMap",
    "MissingValueImputer",
    "ModelExplainer",
    "MultiDimScaler",
    "NSGA2",
    "ODESystem",
    "OutlierDetector",
    "PSO",
    "ParticleSwarmOptimizer",
    "SA",
    "SensitivityAnalyzer",
    "SimulatedAnnealing",
    "SobolResult",
    "TimeSeriesBenchmarker",
    "analyze_correlation",
    "benchmarks",
    "combine_weights",
    "export_latex_macros",
    "to_booktabs_table",
]
