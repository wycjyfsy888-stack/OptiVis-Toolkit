<div align="center">

# OptiVis-Toolkit

**Deterministic Scientific Computing, Multi-Objective Optimization & Publication-Grade Visualization Toolkit in Python**  
**一站式 Python 科学计算、多目标优化、灵敏度分析与顶刊级科研可视化引擎**

[![Live Showcase](https://img.shields.io/badge/Showcase-GitHub%20Pages-0EA5E9?style=flat-square&logo=githubpages&logoColor=white)](https://wycjyfsy888-stack.github.io/OptiVis-Toolkit/)
[![Version](https://img.shields.io/badge/Version-v2.2.0-1B365D?style=flat-square)](https://github.com/wycjyfsy888-stack/OptiVis-Toolkit/releases)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-00A087?style=flat-square)](LICENSE)
[![CI](https://github.com/wycjyfsy888-stack/OptiVis-Toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/wycjyfsy888-stack/OptiVis-Toolkit/actions/workflows/ci.yml)
[![Companion QA: figgate](https://img.shields.io/badge/Figure%20QA-figgate%20v1.0-E11D48?style=flat-square)](https://github.com/wycjyfsy888-stack/figgate)

[**English**](#english-documentation) · [**简体中文**](#中文文档) · [**Visual Gallery / 实测图库**](#visual-gallery--实测视觉成果展示) · [**10-Second CLI**](#10-second-zero-install-cli) · [**Architecture / 架构图**](#architecture--系统架构)

</div>

---

## 10-Second Zero-Install CLI

Generate a 300-DPI Nature-style convergence figure (PNG + Vector PDF) and a ready-to-paste LaTeX `booktabs` summary table in one command:

```bash
uvx --from git+https://github.com/wycjyfsy888-stack/OptiVis-Toolkit.git optivis demo --style nature --out ./demo_figs
```

> **Agent Skill Ready**: Includes a root [`SKILL.md`](./SKILL.md) for Claude Code, Cursor, Antigravity & Codex, plus [`CITATION.cff`](./CITATION.cff) for academic citation. Pair with [**`figgate`**](https://github.com/wycjyfsy888-stack/figgate) to run zero-execution Nature/Science/IEEE/NeurIPS pre-submission checks on exported PDFs.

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
      <sub><b>Multi-Criteria Decision Dashboard: AHP + Entropy-TOPSIS + GRA + Monte Carlo Rank Stability</b><br/>主客观组合权重（含 AHP CR 一致性校验）+ TOPSIS / 灰色关联双方法综合排序 + 400 次蒙特卡洛权重扰动排名稳定性热力矩阵</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/gallery/08_pareto_nsga2.png" alt="NSGA-II Multi-Objective Pareto Frontier and Hypervolume" width="100%"/>
      <br/>
      <sub><b>NSGA-II Pareto Front, Knee Optimum &amp; Hypervolume</b><br/>混合极小/极大双目标帕累托前沿、理想点（Utopia）、折中拐点（Knee Point）自动标注与超体积收敛曲线</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/gallery/09_ode_phase_ensemble.png" alt="Coupled ODE Uncertainty Bands and Phase Portrait" width="100%"/>
      <br/>
      <sub><b>Coupled ODE Uncertainty Ensemble &amp; Phase Portrait</b><br/>连续动力学利器：蒙特卡洛 50%/95% 置信轨迹带 + 流场相平面图 + 雅可比特征值平衡点稳定性自动分类</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/gallery/10_forecast_comparison.png" alt="Rolling-Origin Time-Series Forecast Benchmark and Diagnostics" width="100%"/>
      <br/>
      <sub><b>Leakage-Free TimeSeriesSplit Forecast &amp; Diagnostics</b><br/>防泄露滚动时间交叉验证（4 模型对比）+ 80%/95% 自助法预测区间 + 残差正态性/Ljung-Box 白噪声诊断</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/gallery/11_shap_explainability.png" alt="Shapley Global Bar and Beeswarm Attribution" width="100%"/>
      <br/>
      <sub><b>Model-Agnostic Shapley Explainability (Bar + Beeswarm)</b><br/>纯 NumPy 对偶置换采样（效率误差 &lt; 10⁻¹⁴，零 C 扩展依赖），全局特征重要度条形图 + 样本级蜂群分布</sub>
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
        O1["Single-Objective Heuristics<br/>SA · GA · PSO + ConvergenceHistory"]
        O2["Multi-Objective &amp; Pathfinding<br/>NSGA-II (Pareto + HV) · A* · Dijkstra"]
    end

    subgraph M["3. modeling/ (v2.0 A/C-Track)"]
        M1["ODESystem<br/>RK45/Radau · MC Bands · Phase · Bifurcation"]
        M2["TimeSeriesBenchmarker<br/>TimeSeriesSplit · Bootstrap PI · Ljung-Box"]
        M3["ModelExplainer<br/>Exact-Efficiency Shapley · Perm Importance"]
    end

    subgraph E["4. evaluation/"]
        E1["Entropy Weight + TOPSIS<br/>Subjective/Objective Blending"]
        E2["AHPAnalyzer<br/>Eigen/Geom Weights · Saaty CR Diagnostics"]
        E3["GreyRelationalAnalysis<br/>Deng's GRA Ranking &amp; Factor Association"]
        E4["SensitivityAnalyzer<br/>OAT Tornado · 2D Surface · MC Rank Stability"]
    end

    subgraph V["5. sciplot/ &amp; 6. export/"]
        V1["Themes &amp; LaTeX Export<br/>Nature/Science/Okabe-Ito · 300 DPI + PDF<br/>booktabs Tables &amp; Auto-Metric Macros"]
        V2["Publication Plots &amp; GIFs<br/>Pareto · Phase · Forecast · SHAP Beeswarm<br/>Heatmap · Tornado · 3D Surface · MCDA"]
    end

    P --> M
    P --> E
    P --> V
    O --> V
    M --> V
    E --> V
```

---

<a id="english-documentation"></a>
## English Documentation

### Why `OptiVis-Toolkit`?

During high-intensity mathematical modeling competitions (**MCM/ICM**) and scientific research projects, teams repeatedly spend precious hours stitching together boilerplate preprocessing scripts, tuning inconsistent heuristic implementations, verifying AHP consistency matrices by hand, and fighting raw Matplotlib defaults to produce publication-ready figures.

**`OptiVis-Toolkit`** unifies the entire modeling lifecycle into six clean, type-annotated, thoroughly tested Python subpackages:

| Module | Core Capabilities | Key Classes & Functions |
| :--- | :--- | :--- |
| **`optivis.preprocessing`** | One-click missing-value imputation, multivariate anomaly detection & remediation, criterion direction positivization, multidimensional scaling, correlation p-value & VIF diagnostics | `DataPreprocessor`, `MissingValueImputer`, `OutlierDetector`, `MultiDimScaler`, `positivize_series`, `analyze_correlation`, `compute_vif` |
| **`optivis.optimizers`** | Unified metaheuristic API (`SA`/`GA`/`PSO`), **NSGA-II multi-objective Pareto optimizer** (mixed min/max, knee-point detection, exact 2D Hypervolume), and 2D/graph pathfinding | `SA`, `GA`, `PSO`, `NSGA2`, `compute_hypervolume`, `AStarPlanner`, `DijkstraPlanner`, `GridMap`, `benchmarks`, `zdt1`, `zdt2`, `kursawe` |
| **`optivis.modeling`** *(v2.0)* | A-track continuous ODE solver with Monte Carlo bands, Jacobian-classified phase portraits & bifurcation scans; C-track leakage-free `TimeSeriesSplit` forecasting + Ljung-Box diagnostics; model-agnostic exact-efficiency Shapley explainer | `ODESystem`, `lotka_volterra`, `seir_epidemic`, `van_der_pol`, `TimeSeriesBenchmarker`, `create_lag_features`, `ModelExplainer` |
| **`optivis.evaluation`** | Objective Entropy weighting, TOPSIS, AHP with Saaty CR consistency test & pairwise inconsistency diagnostics, Deng's Grey Relational Analysis, OAT & 2D sensitivity + Monte Carlo rank stability | `EntropyTOPSIS`, `EntropyWeightMethod`, `combine_weights`, `AHPAnalyzer`, `GreyRelationalAnalysis`, `SensitivityAnalyzer` |
| **`optivis.sciplot`** | Authentic *Nature* / *Science* / *Lancet* / *Okabe-Ito* palettes, 300+ DPI raster & PDF/SVG vector export, **Pareto/HV, ODE phase/ensemble, rolling-CV forecast, SHAP beeswarm/waterfall**, CI convergence, heatmaps, Tornado, 3D surface, MCDA & GIFs | `apply_theme`, `sci_style`, `save_figure`, `plot_pareto_front`, `plot_ode_ensemble`, `plot_phase_portrait`, `plot_bifurcation`, `plot_forecast_comparison`, `plot_shap_summary`, `plot_shap_waterfall`, `plot_convergence_comparison`, `plot_correlation_heatmap`, `plot_tornado`, `plot_response_surface`, `plot_mcda_dashboard` |
| **`optivis.export`** *(v2.0)* | One-click COMAP-ready LaTeX `booktabs` three-line tables (idempotent math-safe escaping + bold-best) and single-source-of-truth `\newcommand` metric macros | `to_booktabs_table`, `export_latex_macros`, `escape_latex` |

### Installation

```bash
# Direct one-line install from GitHub
pip install git+https://github.com/wycjyfsy888-stack/OptiVis-Toolkit.git

# Or editable install for local development & running tests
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
# Generate all 9 high-DPI PNG figures + 2 dynamic GIF animations in assets/gallery/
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

### 六大核心模块一览（v2.0）

1. **`optivis/preprocessing/`（数据预处理流水线）**
   - **一键缺失值插补**（`MissingValueImputer`）：支持均值、中位数、众数、KNN、MICE 多重迭代插补及时间序列插值，并输出清洗前后缺失审计报告。
   - **多策略异常值检测**（`OutlierDetector`）：内置箱线图 `IQR`、`Z-score`、稳健 `Modified Z-score (MAD)` 及多维孤立森林 `Isolation Forest`，支持截断（Winsorize）、剔除、置空再插补等一键修复。
   - **指标正向化与多维归一化**（`MultiDimScaler` / `positivize_series`）：支持极小型、中间型、区间型指标一键正向化，并提供 `MinMax`、`Z-score`、`Robust`、`L2 向量归一化` 与 `MaxAbs`。
   - **统计相关性与共线性诊断**（`analyze_correlation` / `compute_vif`）：同步输出 Pearson/Spearman/Kendall 相关系数矩阵、双尾检验 `p-value`、显著性星号与方差膨胀因子（VIF）。

2. **`optivis/optimizers/`（单/多目标启发式与路径优化）**
   - **统一元启发式接口**（`BaseHeuristicOptimizer`）：无缝切换 **模拟退火（`SA`）**、**实数编码遗传算法（`GA`）** 和 **粒子群优化（`PSO`）**，内置收敛追踪器。
   - **NSGA-II 多目标帕累托优化器（v2.0 新增）**：支持混合极大/极小多目标（SBX 交叉 + 多项式变异 + 快速非支配排序 + 拥挤距离），自动追踪精确 2D 超体积收敛并定位折中拐点（Knee Point）。
   - **图论与网格路径规划**（`AStarPlanner` / `DijkstraPlanner` / `GridMap`）：支持 2D 障碍+高代价地形网格与一般加权图，记录搜索波前用于动画回放。

3. **`optivis/modeling/`（v2.0 新增：美赛 A/C 题核心建模引擎）**
   - **连续动力学求解与稳定性分析（`ODESystem`）**：封装 `RK45/Radau/BDF` 积分器、蒙特卡洛参数不确定性 50%/95% 置信轨迹带、2D 相平面流场 + 雅可比特征值平衡点分类以及 1D 分岔扫描（内置 Lotka-Volterra / SEIR / Van der Pol 预设）。
   - **防泄露滚动时序预测基准（`TimeSeriesBenchmarker`）**：严格采用 `TimeSeriesSplit` 杜绝未来数据泄露，内置 4 类基线模型滚动对比、递归多步残差自助法 80%/95% 预测区间与 Shapiro-Wilk / Ljung-Box 残差诊断。
   - **模型无关可解释性（`ModelExplainer`）**：基于对偶置换采样的精确效率 Shapley 值（$\max |\sum \phi_j + \phi_0 - f(x)| < 10^{-14}$，纯 NumPy 零 C 扩展依赖）与带 95% 置信区间的置换重要度。

4. **`optivis/evaluation/`（综合评价与决策模块）**
   - **熵权法 + TOPSIS**（`EntropyWeightMethod` / `EntropyTOPSIS`）+ 主客观组合赋权 `combine_weights`。
   - **层次分析法（`AHPAnalyzer`）**：自动执行 Saaty `CR < 0.10` 一致性检验与最大偏差元素定位。
   - **灰色关联分析（`GreyRelationalAnalysis`）** 与 **灵敏度分析器（`SensitivityAnalyzer`）**（OAT 龙卷风、2D 响应曲面、蒙特卡洛权重排名稳定性）。

5. **`optivis/sciplot/`（美赛 O 奖 / 科研顶刊级绘图引擎）**
   - 内置 *Nature (NPG)*、*Science (AAAS)*、*The Lancet*、*Okabe-Ito* 色板，支持 300+ DPI PNG 及 TrueType 内嵌 PDF / SVG 矢量图一键导出。
   - 共计 **11 套高颜值模板与动图**：包含 v2.0 新增的 **NSGA-II 帕累托与超体积双联图、ODE 置信带 + 相平面图、3 联时序预测与残差诊断面板、SHAP 双栏条形+蜂群图 & 瀑布图**，以及收敛带状图、分离式气泡热力图、龙卷风图、2D/3D 曲面、MCDA 三联仪表盘与双动态 GIF。

6. **`optivis/export/`（v2.0 新增：LaTeX `booktabs` 论文直连导出）**
   - `to_booktabs_table`：自动把 `DataFrame` 转为 COMAP 规范三线表（幂等防冲突数学转义 + 自动最优值/最优行加粗 + 表注）。
   - `export_latex_macros`：将关键模型数值导出为 `\newcommand` 单源宏，彻底杜绝摘要、正文与表格数字打架。

### 仓库目录结构

```text
OptiVis-Toolkit/
├── optivis/
│   ├── __init__.py
│   ├── preprocessing/          # 数据清洗、异常值检测、正向化归一化、相关性与 VIF
│   ├── optimizers/             # SA / GA / PSO + NSGA-II 多目标帕累托 + A* / Dijkstra
│   ├── modeling/               # [v2.0] ODE 动力学、TimeSeriesSplit 滚动预测、Shapley 可解释性
│   ├── evaluation/             # 熵权 TOPSIS、AHP 一致性校验、灰色关联、灵敏度分析
│   ├── sciplot/                # Nature/Science 配色主题、11 套顶刊图与动态 GIF 引擎
│   └── export/                 # [v2.0] LaTeX booktabs 三线表与单源数值宏导出
├── examples/
│   ├── run_all_demos.py        # 一键跑通全部模块并导出 11 套实测图表与动图
│   └── run_v2_demos.py         # 单独复现 v2.0 四大美赛 A/C 题重磅图（08..11）
├── assets/
│   └── gallery/                # 实测 300 DPI PNG 配图（9 张）与动态 GIF（2 张）
├── tests/                      # 覆盖全部六大模块的 49 项 pytest 单元测试（0 warnings）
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
