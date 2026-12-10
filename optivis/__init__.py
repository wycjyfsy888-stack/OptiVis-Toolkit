"""OptiVis-Toolkit: Scientific Computing, Mathematical Modeling & Publication Visualization."""

from optivis import evaluation, optimizers, preprocessing, sciplot
from optivis.evaluation import (
    AHPAnalyzer,
    EntropyTOPSIS,
    EntropyWeightMethod,
    GreyRelationalAnalysis,
    SensitivityAnalyzer,
    combine_weights,
)
from optivis.optimizers import (
    GA,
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

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "evaluation",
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
    "MultiDimScaler",
    "OutlierDetector",
    "PSO",
    "ParticleSwarmOptimizer",
    "SA",
    "SensitivityAnalyzer",
    "SimulatedAnnealing",
    "analyze_correlation",
    "benchmarks",
    "combine_weights",
]
