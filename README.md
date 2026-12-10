<div align="center">

# OptiVis-Toolkit

**Scientific Computing, Mathematical Modeling & Publication-Grade Visualization Toolkit in Python**  
**面向数学建模竞赛（MCM/ICM）与科研论文的一站式 Python 算法与顶刊级可视化工具库**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-00A087?style=flat-square)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-Pytest%20Passing-3C5488?style=flat-square&logo=pytest&logoColor=white)](tests/)
[![SciPlot](https://img.shields.io/badge/SciPlot-Nature%20%2F%20Science%20Style-E64B35?style=flat-square)](#visual-gallery--实测视觉成果展示)

[**English**](#english-documentation) · [**简体中文**](#中文文档) · [**Visual Gallery / 实测图库**](#visual-gallery--实测视觉成果展示) · [**3-Line Quickstart / 三行上手**](#3-line-quickstart) · [**Architecture / 架构图**](#architecture--系统架构)

</div>

---

## Visual Gallery / 实测视觉成果展示

> All figures and animations below are generated directly from scratch by [`examples/run_all_demos.py`](examples/run_all_demos.py) using `optivis` (300 DPI PNG + optimized GIF).  
> 以下所有高分辨率科研配图与动态演示图均由 [`examples/run_all_demos.py`](examples/run_all_demos.py) 实际运行一键导出至 [`assets/gallery/`](assets/gallery/)。

### Dynamic Algorithm Animations / 动态算法收敛与路径规划演示

<table>
  <tr>
    <td align="center" width="52%">
      <img src="assets/gallery/06_pathfinding_astar_vs_dijkstra.gif" alt="Dijkstra vs A* Grid Pathfinding Animation" width="100%"/>
      <br/>
      <sub><b>Grid Path Planning: Dijkstra vs. A* (Octile)</b><br/>Dijkstra 扩展 1487 节点 vs. A* 仅扩展 440 节点（3.38× 加速，同等最优代价 58.28），自动绕开高代价地形区</sub>
    </td>
    <td align="center" width="48%">
      <img src="assets/gallery/07_pso_landscape_convergence.gif" alt="PSO 2D Ackley Convergence Animation" width="100%"/>
      <br/>
      <sub><b>2D PSO Swarm Convergence on Ackley Landscape</b><br/>粒子群在多峰 Ackley 曲面上的动态聚拢轨迹与实时最优/均值收敛曲线同步演化</sub>
    </td>
  </tr>
</table>

### Publication-Grade Static Figures (300 DPI, Nature/Science Style) / 科研顶刊级静态配图

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/gallery/02_convergence_comparison.png" alt="Multi-Algorithm Convergence Comparison" width="100%"/>
      <br/>
      <sub><b>Multi-Algorithm Convergence with 95% CI & Tail Zoom</b><br/>PSO / GA / SA 在 5D Rastrigin 上的多随机种子置信带状对比 + 局部放大 + 终值分布箱线散点图</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/gallery/01_correlation_heatmap.png" alt="Split Correlation and Significance Heatmap" width="100%"/>
      <br/>
      <sub><b>Split Bubble & Significance Correlation Matrix</b><br/>上三角气泡面积映射 |r|、下三角精确数值 + 显著性星号（* / ** / ***）学术相关性热力图</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/gallery/04_sensitivity_tornado.png" alt="OAT Sensitivity Tornado Chart" width="100%"/>
      <br/>
      <sub><b>One-At-a-Time (OAT) Sensitivity Tornado Chart</b><br/>±20% 参数扰动双向龙卷风图，含基准线标注、净变化量及无量纲局部弹性系数徽章</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/gallery/05_sensitivity_surface.png" alt="2D Contour and 3D Response Surface" width="100%"/>
      <br/>
      <sub><b>Dual 2D Iso-Contour & 3D Response Landscape</b><br/>多参数耦合灵敏度响应曲面：左 2D 等值线图 + 右 3D 立体曲面底面投影，自动标注全局最优点</sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="assets/gallery/03_mcda_evaluation_dashboard.png" alt="MCDA AHP Entropy-TOPSIS GRA Rank Stability Dashboard" width="94%"/>
      <br/>
      <sub><b>MCM O-Award Signature MCDA Dashboard: AHP + Entropy-TOPSIS + GRA + Monte Carlo Rank Stability</b><br/>主客观组合权重（含 AHP CR 一致性校验）+ TOPSIS / 灰色关联双方法综合排序 + 400 次蒙特卡洛权重扰动排名稳定性热力矩阵</sub>
    </td>
  </tr>
</table>

---

## Architecture / 系统架构

```mermaid
flowchart LR
    RAW["Raw Tabular / Spatial / Model Data"] --> P

    subgraph P["1. preprocessing/"]
        P1["MissingValueImputer<br/>Mean · Median · KNN · MICE · Spline"]
        P2["OutlierDetector<br/>IQR · Z-Score · Mod-Z · IsoForest"]
        P3["MultiDimScaler<br/>MinMax · Z-Score · Robust · Vector · Positivize"]
        P4["Correlation & VIF<br/>Pearson · Spearman · Kendall · p-values"]
        P1 --> P2 --> P3 --> P4
    end

    subgraph O["2. optimizers/"]
        O1["Heuristic Suite<br/>SA · GA · PSO + ConvergenceHistory"]
        O2["Graph & Grid Planners<br/>A* (Octile/Euclid/Manhattan) · Dijkstra"]
    end

    subgraph E["3. evaluation/"]
        E1["Entropy Weight + TOPSIS<br/>Subjective/Objective Blending"]
        E2["AHPAnalyzer<br/>Eigen/Geom Weights · Saaty CR Diagnostics"]
        E3["GreyRelationalAnalysis<br/>Deng's GRA Ranking & Factor Association"]
        E4["SensitivityAnalyzer<br/>OAT Tornado · 2D Surface · MC Rank Stability"]
    end

    subgraph V["4. sciplot/"]
        V1["Themes & Export<br/>Nature · Science · Lancet · Okabe-Ito<br/>300+ DPI PNG / PDF / SVG"]
        V2["Statistical Plots<br/>CI Convergence · Split Heatmap<br/>Tornado · 3D Surface · MCDA Dashboard"]
        V3["GIF Animators<br/>Pathfinding Wavefront · 2D Swarm Landscape"]
    end

    P --> E
    P --> V
    O --> V
    E --> V
```

---

<a id="english-documentation"></a>
## English Documentation

### Why `OptiVis-Toolkit`?

During high-intensity mathematical modeling competitions (**MCM/ICM**) and scientific research projects, teams repeatedly spend precious hours stitching together boilerplate preprocessing scripts, tuning inconsistent heuristic implementations, verifying AHP consistency matrices by hand, and fighting raw Matplotlib defaults to produce publication-ready figures.

**`OptiVis-Toolkit`** unifies the entire modeling lifecycle into four clean, type-annotated, thoroughly tested Python subpackages:

| Module | Core Capabilities | Key Classes & Functions |
| :--- | :--- | :--- |
| **`optivis.preprocessing`** | One-click missing-value imputation, multivariate anomaly detection & remediation, criterion direction positivization, multidimensional scaling, correlation p-value & VIF diagnostics | `DataPreprocessor`, `MissingValueImputer`, `OutlierDetector`, `MultiDimScaler`, `positivize_series`, `analyze_correlation`, `compute_vif` |
| **`optivis.optimizers`** | Unified metaheuristic API with built-in `ConvergenceHistory` & population snapshot recording; 2D weighted-terrain & general graph shortest-path solvers | `SimulatedAnnealing` (`SA`), `GeneticAlgorithm` (`GA`), `ParticleSwarmOptimizer` (`PSO`), `AStarPlanner`, `DijkstraPlanner`, `GridMap`, `benchmarks` |
| **`optivis.evaluation`** | Objective Entropy weighting, TOPSIS, AHP with Saaty CR consistency test & pairwise inconsistency diagnostics, Deng's Grey Relational Analysis, OAT & 2D sensitivity + Monte Carlo rank stability | `EntropyTOPSIS`, `EntropyWeightMethod`, `combine_weights`, `AHPAnalyzer`, `GreyRelationalAnalysis`, `SensitivityAnalyzer` |
| **`optivis.sciplot`** | Authentic *Nature* / *Science* / *Lancet* / *Okabe-Ito* palettes, 300+ DPI raster & PDF/SVG vector export, CI convergence curves with inset zoom, split bubble heatmaps, Tornado charts, dual 2D/3D surfaces, MCDA dashboards, and GIF animators | `apply_theme`, `sci_style`, `save_figure`, `plot_convergence_comparison`, `plot_correlation_heatmap`, `plot_tornado`, `plot_response_surface`, `plot_mcda_dashboard`, `animate_pathfinding_comparison`, `animate_swarm_convergence` |

### Installation

```bash
git clone https://github.com/wycjyfsy888-stack/OptiVis-Toolkit.git
cd OptiVis-Toolkit
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -e ".[dev]"
```

<a id="3-line-quickstart"></a>
### 3-Line Quickstart

#### 1) One-Click Data Cleaning & Split Correlation Heatmap
```python
from optivis.preprocessing import DataPreprocessor
from optivis.sciplot import plot_correlation_heatmap

report = DataPreprocessor(impute_strategy="knn", outlier_method="isolation_forest").run(df_raw)
plot_correlation_heatmap(report.correlation, style="split", save_path="corr.png")
```

#### 2) Multi-Algorithm Heuristic Benchmark with 95% CI Shaded Band
```python
from optivis.optimizers import PSO, GA, SA, benchmarks
from optivis.sciplot import plot_convergence_comparison

runs = {name: [cls(seed=i).optimize(benchmarks.rastrigin, [(-5.12, 5.12)] * 5) for i in range(10)]
        for name, cls in [("PSO", PSO), ("GA", GA), ("SA", SA)]}
plot_convergence_comparison(runs, band_mode="ci95", show_inset=True, save_path="convergence.png")
```

#### 3) Entropy-TOPSIS + AHP + Sensitivity Analysis
```python
from optivis.evaluation import EntropyTOPSIS, SensitivityAnalyzer
from optivis.sciplot import plot_tornado

topsis = EntropyTOPSIS().evaluate(sites_df, directions={"Cost": "negative", "Yield": "positive"})
tornado = SensitivityAnalyzer.one_at_a_time(my_model_fn, base_params, perturbation=0.20)
plot_tornado(tornado, save_path="tornado.png")
```

#### 4) A* vs. Dijkstra Pathfinding & Dynamic GIF Export
```python
from optivis.optimizers import GridMap, DijkstraPlanner, AStarPlanner
from optivis.sciplot import animate_pathfinding_comparison

grid, start, goal = GridMap.create_demo_map()
res = [DijkstraPlanner().plan_grid(grid, start, goal), AStarPlanner("octile").plan_grid(grid, start, goal)]
animate_pathfinding_comparison(grid, start, goal, res, save_path="pathfinding.gif")
```

### Reproduce All Gallery Demos & Run Unit Tests

```bash
# Generate all 5 high-DPI PNG figures + 2 dynamic GIF animations in assets/gallery/
python examples/run_all_demos.py

# Run the complete pytest test suite
pytest -v
```

---

<a id="中文文档"></a>
## 中文文档

### 项目简介

**`OptiVis-Toolkit`** 是一套专为 **美国大学生数学建模竞赛（MCM/ICM）**、**全国大学生数学建模竞赛（CUMCM）** 以及科研论文实验设计的模块化 Python 科学计算与顶刊级可视化工具库。

项目遵循高内聚、低耦合的工程规范，全量提供 **Python Type Hints**、详尽注释、`pyproject.toml` 标准打包配置与完整的 `pytest` 单元测试，开箱即可完成从“脏数据清洗 → 启发式/路径优化 → 综合评价与灵敏度校验 → *Nature/Science* 风格高颜值图表与动态 GIF 导出”的全链路工作流。

### 四大核心模块一览

1. **`optivis/preprocessing/`（数据预处理流水线）**
   - **一键缺失值插补**（`MissingValueImputer`）：支持均值、中位数、众数、KNN、MICE 多重迭代插补及时间序列插值，并输出清洗前后缺失审计报告。
   - **多策略异常值检测**（`OutlierDetector`）：内置箱线图 `IQR`、`Z-score`、稳健 `Modified Z-score (MAD)` 及多维孤立森林 `Isolation Forest`，支持截断（Winsorize）、剔除、置空再插补等一键修复。
   - **指标正向化与多维归一化**（`MultiDimScaler` / `positivize_series`）：支持极小型、中间型、区间型指标一键正向化，并提供 `MinMax`、`Z-score`、`Robust`、`L2 向量归一化` 与 `MaxAbs`。
   - **统计相关性与共线性诊断**（`analyze_correlation` / `compute_vif`）：同步输出 Pearson/Spearman/Kendall 相关系数矩阵、双尾检验 `p-value`、显著性星号与方差膨胀因子（VIF）。

2. **`optivis/optimizers/`（启发式与路径优化算法库）**
   - **统一元启发式接口**（`BaseHeuristicOptimizer`）：无缝切换 **模拟退火（`SA`）**、**实数编码遗传算法（`GA`，含锦标赛选择、BLX-α 交叉与精英保留）** 和 **粒子群优化（`PSO`，含线性衰减惯性权重与速度限幅）**。
   - **内置收敛追踪器**（`ConvergenceHistory`）：自动记录每代最优值、种群均值、最优坐标及可选种群快照（直接驱动 2D 寻优动态 GIF）。
   - **图论与网格路径规划**（`AStarPlanner` / `DijkstraPlanner` / `GridMap`）：同时支持 2D 含障碍物/多代价地形网格（支持 4/8 邻域与防穿角约束）和一般加权有向/无向图，完整记录节点扩展序列用于动画回放。

3. **`optivis/evaluation/`（综合评价与决策模块）**
   - **熵权法 + TOPSIS**（`EntropyWeightMethod` / `EntropyTOPSIS`）：自动完成指标正向化、信息熵客观赋权、正负理想解距离及相对贴近度排序；支持 `combine_weights` 实现主观+客观组合赋权。
   - **层次分析法**（`AHPAnalyzer`）：支持特征值法/几何平均法/算术平均法求权，自动执行 Saaty 一致性检验（`CI` / `RI` / `CR < 0.10`），并在未通过时自动定位偏差最大的判断矩阵元素对。
   - **灰色关联分析**（`GreyRelationalAnalysis`）：支持面向方案排序的理想序列关联度计算与面向因子挖掘的母序列关联分析。
   - **灵敏度扰动分析器**（`SensitivityAnalyzer`）：涵盖单因素 OAT 扰动（含无量纲弹性系数）、双参数响应曲面网格扫描以及蒙特卡洛权重扰动排名稳定性验证（平均 Spearman $\rho$ 与 Top-1 保持率）。

4. **`optivis/sciplot/`（美赛 O 奖 / 科研顶刊级绘图引擎）**
   - **顶刊配色与矢量导出**（`apply_theme` / `sci_style` / `save_figure`）：内置 *Nature (NPG)*、*Science (AAAS)*、*The Lancet* 与色盲友好的 *Okabe-Ito* 色板，支持 300+ DPI PNG 及 TrueType 内嵌 PDF / SVG 矢量图一键同步保存。
   - **五大科研图表模板**：多算法 95% 置信区间收敛带状图（含尾部放大插图与终值箱线散点图）、上下三角分离式显著性气泡相关性热力图、双向灵敏度龙卷风图、2D 等值线 + 3D 响应曲面双联图、MCDA 综合评价与排名稳定性三联仪表盘。
   - **双动态 GIF 演示引擎**：路径规划搜索波前对比动画（Dijkstra vs. A*）与 2D 群体智能收敛地形动画。

### 仓库目录结构

```text
OptiVis-Toolkit/
├── optivis/
│   ├── __init__.py
│   ├── preprocessing/          # 数据清洗、异常值检测、正向化归一化、相关性与 VIF
│   ├── optimizers/             # SA / GA / PSO 统一优化器 + A* / Dijkstra 路径规划
│   ├── evaluation/             # 熵权 TOPSIS、AHP 一致性校验、灰色关联、灵敏度分析
│   └── sciplot/                # Nature/Science 配色主题、静态顶刊图与动态 GIF 引擎
├── examples/
│   └── run_all_demos.py        # 一键跑通四大模块并导出全部实测图表与动图
├── assets/
│   └── gallery/                # 实测 300 DPI PNG 配图与动态 GIF 作品集
├── tests/                      # 覆盖全部模块的 pytest 单元测试套件
├── pyproject.toml
├── LICENSE
└── README.md
```

### 快速开始

```bash
# 1. 创建并激活虚拟环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Linux/macOS 请使用 source .venv/bin/activate

# 2. 以可编辑模式安装工具库及测试依赖
pip install -e ".[dev]"

# 3. 一键复现全部 Showcase 实测图表与动态 GIF（输出至 assets/gallery/）
python examples/run_all_demos.py

# 4. 运行全部单元测试
pytest -v
```

---

## License

Released under the [MIT License](LICENSE). Feel free to star, fork, and customize for your mathematical modeling competitions and scientific research!
