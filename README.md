# v2g-twin：电池数字孪生驱动的 365 天车–算–网协同 Safe-RL 调度平台

> 在修改版 20 kV IEEE 33 节点配电馈线上，面向 **EV/V2G 充放电枢纽 × 边缘计算与跨区算力调度 × 电池电热老化数字孪生** 全年 365 天闭环优化的科研与工程平台。  
> 核心主算法为基于 16 分位分布裁判与两阶段因果锚定的 **`CVaR-SAC`（Conditional Value-at-Risk Soft Actor-Critic）**，配以 **`GNN-MAPPO`**（零样本跨站规模泛化 `Z=4..20`）及数学规划/启发式/蒸馏共十余种严格同框对比基线。

---

## 一、快速了解核心成绩（未见 106 天测试集 Case B）

所有算法均在统一物理方程、统一传感观测契约、统一两级安全护盾与同一经济折旧账本下运行（所有含护盾方案硬越限率均压至 **`0.00%`**）：

- **理想理论下界 `Oracle-MILP (Bound)`**：总成本 **`204,562.3`**（`CVaR90 = 234,171.3`，全知未来不可实现，仅作尺子）。
- **主方法 `CVaR-SAC`（集中式风险感知 Safe-RL）**：总成本 **`205,040.3`**（距理论极限仅差 **`+0.23%`**），`CVaR90 = 233,532.9`，单步推理 **`0.581 ms`**；相对因果滚动基线 `KF-Rolling`（`216,318.3`）节省 **`11,278.1`**（配对检验 `p = 3.99e-19`）。
- **其他对照代表**：`Centralized-PPO`（`209,677.4`）、`Centralized-TD3`（`209,921.1`）、`ARO`（`210,734.8`）、`Distributed-ADMM`（`212,698.0`）、分布式图网络 `GNN-MAPPO`（`213,729.7`，原生支持 `Z=4..20` 站数零样本迁移）、`Net-MPC` / `Rolling-MILP`（`214,025.4`）、`Network-EA`（`214,688.6`）、`SSD`（`214,817.3`）、`G-MPC`（`214,970.7`）、`OPD-Distill`（`223,434.9`）。
- **AC 全潮流与 4 秒调频补充验证**：护盾设置极其克制的 `ac_voltage_margin_pu = 0.002` 后，全牛顿 AC 潮流复核越限率从 `5.50%` 直接降至 **`0.00%`**（成本 `204,876.3`）；4 秒 AGC 快速响应配合共址小容量储能（`Hybrid-BESS+Ramp+Deadband-4s`）可将 EV 年折返次数从 `123.7` 次降至 **`12.0`** 次（跟踪性能分 **`0.995`**）。

---

## 二、为什么文件夹要这么设计？—— 顶层结构与四层单向架构意图

早期仓库存在“单站微观仿真”和“全年聚合调度”两套脱节实现，不仅公式重复定义，还容易出现策略直读物理真值或日前泄漏未来数据的科研隐患。重整后的仓库彻底贯彻**“问题定义与算法求解严格分离、物理公式全仓单源、信息边界契约强制、实验分阶段落盘”**原则。

### 2.1 顶层目录树与职责边界

```text
v2g-twin/
├── src/v2g/                  # 唯一规范核心包：严格划分为 core / problem / solvers / runtime 四层
├── tests/                    # 45 项自动化测试与 AST 架构依赖防火墙（防反向依赖与公式漂移）
├── scripts/                  # P1/P2/P3 主实验、S1..S4 四维独立长耗时分析与论文出图脚本
├── docs/                     # 原理说明、论文规范、重构契约、规划蓝图与外文参考 PDF
├── paper/                    # Energy 论文 LaTeX 源码、参考文献库、结构自检脚本与成稿图件
├── data/ & data_raw/         # 已清洗标准数据源（带列级公开/场景溯源登记）与原始外部数据
├── results/                  # 各阶段跑出的 JSON 日志、摘要报告与分析图片（含大文件忽略约定）
├── initial_materials/        # 立项初期资料与参考文献沉淀归档
└── DATA_LICENSE.md           # 数据许可与公开来源引用声明
```

之所以这样划界，意图非常明确：
- **`src/v2g/` 只放可复用、无脚本杂质的纯粹数学模型、求解器与闭环引擎**，任何论文调参或扫参代码都不能塞进库包里污染主逻辑。
- **`scripts/` 把耗时的 P3 四维深度实验彻底拆分成四个独立脚本（`run_p3_s1_seeds.py` 到 `run_p3_s4_ablation.py`）加共享基建 `p3_deep_common.py`**：每个维度跑完即单独落盘 JSON（`results/p3_dispatch/p3_s*.json`），哪怕中途某个环节报错，也绝不需要把前面跑了几个小时的阶段全部重来；画图脚本 `render_p3_deep_figures.py` 只读取这些 JSON，渲染完全解耦。
- **`tests/` 用程序保证科研可信度**：其中 [test_architecture_ast.py](file:///E:/papers/v2g-twin/tests/test_architecture_ast.py) 在导入级别用 AST 语法树全扫描 `src/v2g/`，从代码构建阶段就物理封堵 `problem/` 去偷调 `solvers/` 的任何后门。

### 2.2 `src/v2g/` 四层单向依赖架构与每一层的意图

依赖关系严格遵守单向箭头的层级契约（**`core <- problem <- solvers <- runtime`**，绝对禁止下层反向引用上层）：

- **第一层：[src/v2g/core/](file:///E:/papers/v2g-twin/src/v2g/core/)** —— **全仓地基层（零内部业务依赖）**
  - **包含模块**：`paths.py`（统一路径定位）、`protocols.py`（跨模块标准契约接口）、`rng.py`（可复现随机数流隔离）、`timebase.py`（统一 4s/15m/1h/365d 时标换算）、`units.py`（标幺值与物理单位换算）、`training_progress.py`（训练进度管理）。
  - **设计意图**：把随机种子、时间步长和单位换算锁定在一个角落，全仓库任何人引用时都遵守同一套时钟和单位标尺。

- **第二层：[src/v2g/problem/](file:///E:/papers/v2g-twin/src/v2g/problem/)** —— **客观物理与游戏规则层（只定义“世界是什么”，绝不包含求解器）**
  - **电池子域（`problem/battery/`）**：[electro_thermal_dynamics.py](file:///E:/papers/v2g-twin/src/v2g/problem/battery/electro_thermal_dynamics.py)（2RC 等效电路电–热耦合）、[cycle_and_calendar_aging.py](file:///E:/papers/v2g-twin/src/v2g/problem/battery/cycle_and_calendar_aging.py)（循环+日历老化单源实现）、[sensor_measurement_model.py](file:///E:/papers/v2g-twin/src/v2g/problem/battery/sensor_measurement_model.py)（观测噪声与丢包注入）、`battery_spec.py`、`battery_contracts.py`、`battery_calibration_loader.py`。
  - **柔性子域（`problem/flexibility/`）**：`flex_definition.py` 与 `flex_contracts.py`，定义电池物理边界与包络数学表达。
  - **调度子域（`problem/dispatch/`）**：[instance.py](file:///E:/papers/v2g-twin/src/v2g/problem/dispatch/instance.py)（全年 365 天闭环环境）、[grid_model.py](file:///E:/papers/v2g-twin/src/v2g/problem/dispatch/grid_model.py)（IEEE 33 节点配电网物理参数）、[edge_workload.py](file:///E:/papers/v2g-twin/src/v2g/problem/dispatch/edge_workload.py)（FDL/BDL/IDL 三级算力队列）、[agc_and_bess.py](file:///E:/papers/v2g-twin/src/v2g/problem/dispatch/agc_and_bess.py)（4 秒 AGC 与固定储能）、`markets.py`、`traffic_model.py`、`annual_data_loader.py`、`information_contracts.py`、`problem_spec.py`。
  - **设计意图**：所有基线和主算法必须下到同一个“物理考场”里考试，环境只通过契约暴露有限且带噪的传感观测量，杜绝算法偷看未来电价或真实 SOH。

- **第三层：[src/v2g/solvers/](file:///E:/papers/v2g-twin/src/v2g/solvers/)** —— **算法智能决策层（百花齐放的求解器插件）**
  - **状态估计（`solvers/estimation/`）**：`battery_observers.py`（Dual-EKF 与车队观测器）、`kalman_filters.py`、`pinn_soh_estimator.py`、`sequence_soh_models.py`（PG-Mamba 等序列模型）、`conformal_uncertainty.py`（ACI 共形区间）、`continual_tta_adapter.py`。
  - **柔性计算与安全护盾（`solvers/flexibility/`）**：`day_ahead_envelope.py`（日前 CVaR 健康包络）、`reachable_flexibility.py`（后向可达集与老化降额）、`aggregate_flexibility.py`、`shields.py`（Stage-1 解析裁剪 + Stage-2 LinDistFlow 电压灵敏度 LP 护盾）。
  - **潮流求解（`solvers/network/`）**：`lindistflow_solver.py`、`exact_distflow_slsqp.py`、`ac_power_flow.py`（全牛顿 AC 潮流复核）。
  - **调度策略家族（`solvers/dispatch/`）**：[rl_annual.py](file:///E:/papers/v2g-twin/src/v2g/solvers/dispatch/rl_annual.py)（核心 `CVaR-SAC` 与 `Centralized-PPO`/`Centralized-TD3`/`GNN-MAPPO`）、`common_rl.py`、`milp_solvers.py`、`mpc_solvers.py`、`distributed.py`、`evolutionary.py`、`opd_distill.py`、`rule_based.py`、`param_policy.py`、`rl_station.py`。
  - **设计意图**：算法之间通过共同继承 `solvers/base.py` 成为可插拔、可平替的标准化选手；换算法时不需要动任何一句物理方程或账本结算代码。

- **第四层：[src/v2g/runtime/](file:///E:/papers/v2g-twin/src/v2g/runtime/)** —— **闭环引擎与公平裁判层（胶水组装层）**
  - **包含模块**：`loop.py`（串联“估计 -> 日前包络 -> 实时求解器 -> 安全护盾 -> 环境步进与次日 SOH 回写”的时间循环引擎）与 `evaluate.py`（统一指标汇总、统计显著性检验与评测驱动）。
  - **设计意图**：把“游戏循环怎么一小时接一小时跑起来”从问题定义和具体策略里抽出来，确保每个对比算法走过的每一步时间戳、护盾链路和扣费口径完全一致。

---

## 三、仓库全部文档索引与阅读指南

- **[ALGORITHM_EXPLAINED.md](file:///E:/papers/v2g-twin/docs/ALGORITHM_EXPLAINED.md)**（**强烈推荐首读**）：从零用大白话+准确代码参数完整讲透整套四阶段算法、`CVaR90` 含义、卡尔曼滤波如何融入 RL、普通 SAC 的三个毛病及我们的四项核心改造，以及 S1–S4 四维实测发现（全篇无复杂表格）。
- **[PAPER1_SPEC.md](file:///E:/papers/v2g-twin/docs/PAPER1_SPEC.md)**：第一篇 *Energy* 论文的唯一权威数学与实验规范，涵盖全套物理方程、三时间尺度建模、单时段数值走查与 Case A–D 代码映射。
- **[PAPER2_SITING_PLAN.md](file:///E:/papers/v2g-twin/docs/PAPER2_SITING_PLAN.md)**：第二篇“充电站/桩选址定容与 Safe-RL 全年运行双层协同规划”论文的技术蓝图，说明如何把本仓毫秒级 Safe-RL 当成下层快速评估器打通城市级规划与运行耦合。
- **[REFACTOR_DESIGN.md](file:///E:/papers/v2g-twin/docs/REFACTOR_DESIGN.md)**：仓库从早期双栈重整为四层单向架构（先在过渡包开发再转正并清理旧代码的完整迁徙方案）的工程设计契约与缺陷核销清单。
- **[TECHNICAL_DEEP_DIVE.md](file:///E:/papers/v2g-twin/docs/TECHNICAL_DEEP_DIVE.md)**：面向电池跨实验室数据集（HUST / MIT / TJU / XJTU 387 芯 + Stanford 232 芯）与技术脉络的早期深度拆解笔记（注：其中部分脚本路径反映重整前目录组织，当前源码请以本文第二章及 `ALGORITHM_EXPLAINED.md` 为准）。
- **[EAAI_Manuscript.pdf](file:///E:/papers/v2g-twin/docs/references/EAAI_Manuscript.pdf)**：同门参考的 *EAAI* 投稿稿，用作学术写作与实验编排参照。
- **[paper/README.md](file:///E:/papers/v2g-twin/paper/README.md)**：第一篇 *Energy* 论文 `LaTeX` 文件索引、7 张 300 DPI 主图对应脚本及校验命令说明。
- **[data/README.md](file:///E:/papers/v2g-twin/data/README.md)**、[battery_README.md](file:///E:/papers/v2g-twin/data/battery_README.md) 与 [DATA_LICENSE.md](file:///E:/papers/v2g-twin/DATA_LICENSE.md)：严格区分“公开实测（MATPOWER、Open-Meteo、四合一电池库）”与“场景衍生参数”的列级数据溯源档案。

---

## 四、快速上手与验证命令

以下命令在仓库根目录执行（假设虚拟环境位于 `.venv\`）：

### 4.1 一键检查代码规范、编译与全量 45 项测试

```powershell
# 静态编译检查全部源码、脚本与测试
.\.venv\Scripts\python.exe -m compileall -q scripts src tests

# 运行全量单元测试与 AST 四层架构依赖校验（预期 45 passed）
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 4.2 校验论文结构与文献引用完整性

```powershell
Push-Location paper
..\.venv\Scripts\python.exe check_structure.py
Pop-Location
```

### 4.3 运行各阶段实验与四维深度分析脚本

```powershell
# 阶段 P1（电池孪生）、P2（柔性包络）、P3（10-ZEA 全年主对比与 4s AGC / AC 审计）
.\.venv\Scripts\python.exe scripts\run_p1_battery_experiments.py
.\.venv\Scripts\python.exe scripts\run_p2_flex_dispatch_experiments.py
.\.venv\Scripts\python.exe scripts\run_p3_dispatch_experiments.py

# P3 四维深度体检（断点独立、各自写回 results/p3_dispatch/p3_s1..s4.json）
.\.venv\Scripts\python.exe scripts\run_p3_s1_seeds.py
.\.venv\Scripts\python.exe scripts\run_p3_s2_sensitivity.py
.\.venv\Scripts\python.exe scripts\run_p3_s3_uncertainty.py
.\.venv\Scripts\python.exe scripts\run_p3_s4_ablation.py

# 独立出图（读取已落盘 JSON）
.\.venv\Scripts\python.exe scripts\render_p3_figures.py
.\.venv\Scripts\python.exe scripts\render_p3_deep_figures.py
```
