# v2g-twin：电池数字孪生驱动的 365 天车–算–网协同 Safe-RL 调度平台

> 在修改版 20 kV IEEE 33 节点配电馈线上，面向 **EV/V2G 充放电枢纽 × 边缘计算与跨区算力调度 × 电池电热老化数字孪生** 全年 365 天闭环优化的科研与工程平台。  
> 核心主算法为基于 16 分位分布裁判与两阶段因果锚定的 **`CVaR-SAC`（Conditional Value-at-Risk Soft Actor-Critic）**，配以零样本跨站规模泛化的 **`GNN-MAPPO`** 及数学规划、鲁棒、分布式与启发式全家族严格同台基准。

---

## 一、核心数值基准对比与结果分析（未见 106 天测试集 Case B）

所有可部署方法均受同一物理电热老化方程、同一含噪观测契约以及同一两级硬安全护盾保护，硬越限率全线保持 **0.00%**：

| 算法名称 | 算法类别 | 日均总成本 (CNY/d) | 极端日 CVaR90 (CNY/d) | 硬越限率 (%) | 单步推理耗时 (ms) | 相对 KF-Rolling 降本 |
|---|---|---|---|---|---|---|
| Oracle-MILP (Bound) | 全知未来理论下界 | 204,562.3 | 234,171.3 | 0.00 | 14.691 | +11,756.1 |
| CVaR-SAC (本文主方法) | 因果可部署 Safe-RL | 205,040.3 | 233,532.9 | 0.00 | 0.581 | +11,278.1 (p=3.99e-19) |
| Centralized-PPO | 集中式同策略 RL | 209,677.4 | 233,343.7 | 0.00 | 0.609 | +6,640.9 |
| Centralized-TD3 | 集中式确定性 RL | 209,921.1 | 233,645.7 | 0.00 | 0.394 | +6,397.3 |
| ARO | 两阶段自适应鲁棒 | 210,734.8 | 233,953.3 | 0.00 | 0.022 | +5,583.6 |
| Distributed-ADMM | 分布式交替乘子 | 212,698.0 | 235,630.5 | 0.00 | 0.115 | +3,620.3 |
| GNN-MAPPO | 分布式图网络 MARL | 213,729.7 | 236,564.8 | 0.00 | 0.566 | +2,588.6 |
| Net-MPC | 全网模型预测控制 | 214,025.4 | 237,059.9 | 0.00 | 3.028 | +2,293.0 |
| KF-Rolling | 因果卡尔曼规则基准 | 216,318.3 | 240,940.0 | 0.00 | 0.022 | 0.0 (基准) |

**核心结果分析**：
- **逼近全知最优且满足毫秒级实时响应**：`CVaR-SAC` 距不可实现的未来全知理论界 `Oracle-MILP` 仅差 **`+0.23%`**，却无需未来信息且推理提速 25 倍以上（仅 `0.581 ms`/步），相对因果基线 `KF-Rolling` 日均稳省 `11,278.1 CNY`（`p = 3.99e-19`）。
- **四维深化实证支撑完整结论**（完整结果表与机理拆解见 [ALGORITHM_EXPLAINED.md](file:///E:/papers/v2g-twin/docs/ALGORITHM_EXPLAINED.md) 第 8 章）：
  - **S1 多种子（Seeds 0–4 训练 vs Seeds 0–9 部署）**：`CVaR-SAC` 前 4 个训练种子稳在 `204,644.4–214,805.1`，Seed 4 出现一次 `bdl_backlog` 离群退化（`594,444.1`），实证了多起点筛查加独立验证早停的工程必要性；固定最优模型在部署阶段抗噪极其稳定（Case B `205,029.0 ± 9.5`，1.8×噪声+15%丢包 Case C `204,920.1 ± 17.0`）。
  - **S2 参数与 AC 审计**：`risk_weight = 0.30` 取得经济与尾部风险最优平衡；仅设 `ac_voltage_margin_pu = 0.002` 即把全牛顿 AC 潮流复核越限率从 `5.50%` 彻底降至 `0.00%`（成本 `204,876.3`）；4s 共址混合储能将 EV 年方向反转由 `123.7` 次砍至 `12.0` 次（AGC 性能 `0.995`）。
  - **S3 不确定性定量评估**：噪声/丢包从 `0×/0%` 加剧至 `4×/35%` 时，P1 `SOC MAE` 仅微升至 `0.040%`、`CVaR-SAC` 仅波动 `±48.0 CNY/d`；16 分位 Critic 在前 10% 极端高危日自发拉宽 `[Q10, Q90]` 区间 `+16.9%`（`0.6201` vs `0.5303`，成本相关系数 `r = +0.4749`）。
  - **S4 九组件消融实证**：剥离 Stage-2 锚定恶化 `+83,067.2`，回放未映射动作恶化 `+9,796.0`，拆掉安全护盾导致馈线越限飙升至 `30.78%`（电压跌穿至 `0.9268 p.u.`）与 SOH 加快衰减 `+7.8%`，剥离健康孪生使 SOH 加快衰减 `+6.0%`。

---

## 二、文件夹为什么这么设计？—— 顶层职责与四层单向架构意图

早期仓库并存单站与全年两套孤立实现，容易引发物理公式各写各的、策略直接偷读真值以及日前泄漏未来等科研硬伤。重构后的架构严格贯彻**问题定义与算法求解分离、物理公式全仓单源、信息边界契约强制、长耗时实验分段隔离落盘**。

### 2.1 顶层目录与职责划分

```text
v2g-twin/
├── src/v2g/                  # 唯一规范核心包：划分为 core / problem / solvers / runtime 四层
├── tests/                    # 45 项单元测试与 AST 导入依赖防火墙（禁止反向依赖与公式漂移）
├── scripts/                  # P1/P2/P3 主基准、S1..S4 四维独立实验及论文出图脚本
├── docs/                     # 算法指南、论文数学规范、重构契约、第二篇蓝图与参考 PDF
├── paper/                    # Energy 论文 LaTeX 源码、BibTeX 文献库、结构自检与出版图件
├── data/ & data_raw/         # 已清洗标准化数据（带列级公开/场景溯源档案）与原始外部数据
├── results/                  # P1/P2/P3 与 S1..S4 实测 JSON/Markdown 结果摘要
├── initial_materials/        # 立项初期调研文档沉淀归档
└── DATA_LICENSE.md           # 公开数据引用合规声明
```

设计考量说明：
- **为什么 `src/v2g/` 保持纯净**：库代码只放数学物理与标准可插拔求解器，不混杂任何特定论文出图逻辑。
- **为什么 `scripts/` 将 P3 深度实验拆为四阶段独立文件**：`run_p3_s1_seeds.py`、`run_p3_s2_sensitivity.py`、`run_p3_s3_uncertainty.py` 与 `run_p3_s4_ablation.py` 共享公共基建 `p3_deep_common.py`，跑完一个维度立即写入 `results/p3_dispatch/p3_s*.json`。这样任一长耗时实验阶段中途失败都不影响其余阶段已有成果，出图脚本 `render_p3_deep_figures.py` 只读取 JSON 独立渲染。
- **为什么需要 AST 防火墙**：[test_architecture_ast.py](file:///E:/papers/v2g-twin/tests/test_architecture_ast.py) 利用语法树扫描强制拦截任何逆向导入，防止任何人在 `problem/` 层顺手调用 `solvers/` 或绕过观测契约读取真值。

### 2.2 `src/v2g/` 四层单向依赖架构与每一层意图

依赖方向严格固定为单向层级契约（**`core <- problem <- solvers <- runtime`**）：

- **第一层：[src/v2g/core/](file:///E:/papers/v2g-twin/src/v2g/core/)** —— **地基基础设施层（零内部业务依赖）**
  - 包含 `paths.py`、`protocols.py`、`rng.py`、`timebase.py`、`units.py`、`training_progress.py`。
  - **设计意图**：锁定全局随机数隔离流、标幺值/物理单位换算及 4s/15m/1h/365d 多时间尺度，确保全仓库共守同一把标尺。

- **第二层：[src/v2g/problem/](file:///E:/papers/v2g-twin/src/v2g/problem/)** —— **客观物理世界与规则契约层（只定义考题，绝不含求解器）**
  - **电池子域（`problem/battery/`）**：[electro_thermal_dynamics.py](file:///E:/papers/v2g-twin/src/v2g/problem/battery/electro_thermal_dynamics.py)（2RC 电热耦合）、[cycle_and_calendar_aging.py](file:///E:/papers/v2g-twin/src/v2g/problem/battery/cycle_and_calendar_aging.py)（循环+日历单源退化）、`sensor_measurement_model.py`（传感噪声/丢包注入）、`battery_spec.py`、`battery_contracts.py`、`battery_calibration_loader.py`。
  - **柔性子域（`problem/flexibility/`）**：`flex_definition.py`、`flex_contracts.py`。
  - **调度子域（`problem/dispatch/`）**：[instance.py](file:///E:/papers/v2g-twin/src/v2g/problem/dispatch/instance.py)（365 天 10-ZEA 闭环环境）、`grid_model.py`（IEEE 33 节点配电网参数）、`edge_workload.py`（FDL/BDL/IDL 三级队列）、`agc_and_bess.py`、`markets.py`、`traffic_model.py`、`annual_data_loader.py`、`information_contracts.py`、`problem_spec.py`。
  - **设计意图**：让所有基线方法在完全一致的物理方程、成本账本和含噪观测接口下同台比试，禁止算法直读后台真值。

- **第三层：[src/v2g/solvers/](file:///E:/papers/v2g-twin/src/v2g/solvers/)** —— **可插拔智能体与优化算法层（全部遵守 `solvers/base.py` 接口）**
  - **状态估计（`solvers/estimation/`）**：`battery_observers.py`（Dual-EKF 与聚合车队观测器）、`kalman_filters.py`、`pinn_soh_estimator.py`、`sequence_soh_models.py`、`conformal_uncertainty.py`、`continual_tta_adapter.py`。
  - **柔性计算与安全护盾（`solvers/flexibility/`）**：`day_ahead_envelope.py`、`reachable_flexibility.py`、`aggregate_flexibility.py`、`shields.py`（Stage-1 解析投影 + Stage-2 LinDistFlow 灵敏度 HiGHS 线性规划）。
  - **潮流分析（`solvers/network/`）**：`lindistflow_solver.py`、`exact_distflow_slsqp.py`、`ac_power_flow.py`（全牛顿 AC 潮流复核）。
  - **调度决策（`solvers/dispatch/`）**：[rl_annual.py](file:///E:/papers/v2g-twin/src/v2g/solvers/dispatch/rl_annual.py)（`CVaR-SAC`、`Centralized-PPO`、`Centralized-TD3`、`GNN-MAPPO`）、`common_rl.py`、`milp_solvers.py`、`mpc_solvers.py`、`distributed.py`、`evolutionary.py`、`opd_distill.py`、`rule_based.py`、`param_policy.py`、`rl_station.py`。
  - **设计意图**：替换新算法只需在 `solvers/` 注册新选手，无需改写任何环境物理和扣费规则。

- **第四层：[src/v2g/runtime/](file:///E:/papers/v2g-twin/src/v2g/runtime/)** —— **时间闭环引擎与统计裁判层**
  - 包含 `loop.py`（贯通估计 → 日前包络 → 实时求解 → 安全护盾 → 环境步进与次日 SOH 回写）与 `evaluate.py`（汇总成本风险、显著性检定与推理耗时统计）。
  - **设计意图**：把时间推进循环抽离到统一入口，彻底保证所有方法经过同一条安全执行链路。

---

## 三、仓库文档导读与核心参考文献超链接

### 3.1 仓库内全套文档索引

- **[ALGORITHM_EXPLAINED.md](file:///E:/papers/v2g-twin/docs/ALGORITHM_EXPLAINED.md)**（**强烈推荐先读**）：用通俗加精准参数的方式从头讲透整套四阶段算法、`CVaR90` 含义、卡尔曼与共形不确定性、普通 SAC 的三个痛点与四项改造，并收录 P1/P3/S1–S4 全部定量实验结果表格与深度分析。
- **[PAPER1_SPEC.md](file:///E:/papers/v2g-twin/docs/PAPER1_SPEC.md)**：第一篇 *Energy* 论文的唯一权威数学与实验规范，涵盖耦合状态转移方程、三时间尺度建模与 Case A–D 映射关系。
- **[PAPER2_SITING_PLAN.md](file:///E:/papers/v2g-twin/docs/PAPER2_SITING_PLAN.md)**：第二篇充电站选址定容与 Safe-RL 全年运行双层协同规划的技术路线图。
- **[REFACTOR_DESIGN.md](file:///E:/papers/v2g-twin/docs/REFACTOR_DESIGN.md)**：阐述从早期双栈重整为单源四层架构、并对旧缺陷逐项核销的工程契约文档。
- **[TECHNICAL_DEEP_DIVE.md](file:///E:/papers/v2g-twin/docs/TECHNICAL_DEEP_DIVE.md)**：早期整理的跨实验室 387 芯循环与 232 芯日历公开数据集溯源及技术背景拆解笔记（注意其部分目录路径对应重整前版本，当前规范代码以本文第二章和 `ALGORITHM_EXPLAINED.md` 为准）。
- **[EAAI_Manuscript.pdf](file:///E:/papers/v2g-twin/docs/references/EAAI_Manuscript.pdf)**：同门参考的 *EAAI* 投稿稿 PDF。
- **[paper/README.md](file:///E:/papers/v2g-twin/paper/README.md)**：*Energy* 稿件 `LaTeX` 结构索引、7 张主图对应生成脚本及校对方法。
- **[data/README.md](file:///E:/papers/v2g-twin/data/README.md)**、[battery_README.md](file:///E:/papers/v2g-twin/data/battery_README.md) 与 [DATA_LICENSE.md](file:///E:/papers/v2g-twin/DATA_LICENSE.md)：列级公开实测数据与场景衍生数据溯源及许可声明。

### 3.2 核心基础文献直达超链接

- **DSAC（分布风险敏感 SAC）**：Ma et al., *JAIR* 2025 — [DOI 链接](https://doi.org/10.1613/jair.1.17526)
- **WCSAC（最坏情况 CVaR 安全 SAC）**：Yang et al., *AAAI* 2021 — [DOI 链接](https://doi.org/10.1609/aaai.v35i12.17272)
- **SAC（最大熵连续控制基座）**：Haarnoja et al., *ICML* 2018 — [PMLR 链接](https://proceedings.mlr.press/v80/haarnoja18b.html)
- **QR-DQN（分位数分布价值）**：Dabney et al., *AAAI* 2018 — [DOI 链接](https://doi.org/10.1609/aaai.v32i1.11791)
- **CVaR 凸规划优化理论**：Rockafellar & Uryasev, *Journal of Risk* 2000 — [DOI 链接](https://doi.org/10.21314/JOR.2000.038)
- **日前风险感知 EV–边缘协同基线**：Ge et al., *Applied Energy* 2026 — [DOI 链接](https://doi.org/10.1016/j.apenergy.2026.128600)
- **PINN4SOH 四合一跨实验室电芯库**：Wang et al., *Nature Communications* 2024 — [DOI 链接](https://doi.org/10.1038/s41467-024-48779-z)
- **Dual-EKF 双扩展卡尔曼滤波**：Plett, *Journal of Power Sources* 2004 — [DOI 链接](https://doi.org/10.1016/j.jpowsour.2004.02.033)
- **ACI 自适应共形不确定性**：Gibbs & Candes, *NeurIPS* 2021 — [arXiv 链接](https://arxiv.org/abs/2106.00170)
- **MAPPO 多智能体基准**：Yu et al., *NeurIPS* 2022 — [arXiv 链接](https://arxiv.org/abs/2103.01955)

---

## 四、快速上手与验证命令

以下命令在仓库根目录执行（默认已创建 `.venv\` 虚拟环境）：

### 4.1 代码编译与全量 45 项单元测试（含四层架构 AST 校验）

```powershell
.\.venv\Scripts\python.exe -m compileall -q scripts src tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 4.2 校验论文目录引用与文献完整性

```powershell
Push-Location paper
..\.venv\Scripts\python.exe check_structure.py
Pop-Location
```

### 4.3 运行各阶段实验与四维深度分析脚本

```powershell
.\.venv\Scripts\python.exe scripts\run_p1_battery_experiments.py
.\.venv\Scripts\python.exe scripts\run_p2_flex_dispatch_experiments.py
.\.venv\Scripts\python.exe scripts\run_p3_dispatch_experiments.py

.\.venv\Scripts\python.exe scripts\run_p3_s1_seeds.py
.\.venv\Scripts\python.exe scripts\run_p3_s2_sensitivity.py
.\.venv\Scripts\python.exe scripts\run_p3_s3_uncertainty.py
.\.venv\Scripts\python.exe scripts\run_p3_s4_ablation.py

.\.venv\Scripts\python.exe scripts\render_p3_figures.py
.\.venv\Scripts\python.exe scripts\render_p3_deep_figures.py
```
