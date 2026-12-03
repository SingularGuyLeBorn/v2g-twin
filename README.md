# v2g-twin

**Full-Year Health-Aware Coupled EV Charging and Edge-Service Coordination under Distribution-Network Constraints**  
面向全年（365 天）跨日连续演进的**电池数字孪生–边缘算力–配电网**耦合仿真、风险感知安全强化学习（`CVaR-SAC` / 拓扑感知 `GNN-MAPPO`）与全家族统一基准平台。

---

## 统一架构（`src/v2g/`）

严格遵循单向依赖门禁 `core <- problem <- solvers <- runtime`（由 [test_architecture_ast.py](tests/test_architecture_ast.py) 在 AST 层强制校验）：

1. **`src/v2g/core/`**：统一路径定位（`paths.py`）、物理单位与常数（`units.py`）、离散时间基（`timebase.py`）、跨层抽象协议（`protocols.py`）与随机源/进度监控。
2. **`src/v2g/problem/`**：零求解器依赖的物理真值与契约层：
   - **电池数字孪生（`battery/`）**：2RC+迟滞等效电路、双节点电热模型、XJTU 24 芯循环老化 + Stanford Joule 232 芯 Arrhenius 日历老化、以及 4 实验室 387 芯 SOH 数据加载与传感器信道模型；
   - **柔性契约（`flexibility/`）**：P2 可达柔性域规格（`FlexSpec`）、日前健康耦合包络契约（`DayAheadEnvelope`）与共形 SOH 收缩公式；
   - **耦合调度环境（`dispatch/`）**：IEEE 33 节点配电网规格、`10–20` 异构零排放区（ZEA）边缘算力与 EV/V2G 耦合环境（`AnnualCoupledDispatchEnv` / `SingleStationDispatchEnv`）、4s AGC 混合储能微反转平抑，以及统一 `ProblemSpec` 与 `Case A–D` 规格。
3. **`src/v2g/solvers/`**：
   - **状态估计（`estimation/`）**：`EKF` / `Dual-EKF`、区域卡尔曼信念滤波、线性/自监督 `PINN4SOH`、`PG-Mamba` 序列模型、持续测试时自适应（TTA）与 `Split / ACI` 共形不确定度校准；
   - **柔性优化与安全护盾（`flexibility/`）**：单车后向可达集与聚合柔性、因果日前场景 CVaR 包络合成，以及两级硬安全护盾（Stage-1 电池+包络裁剪 + Stage-2 LinDistFlow 电压灵敏度 HiGHS 缓解 LP）；
   - **潮流求解与事后审计（`network/`）**：辐射状 `LinDistFlow`、精确前推回代交流潮流（`ac_power_flow.py`）与 `SLSQP` 精确 DistFlow；
   - **调度求解器全家族（`dispatch/`）**：16 分位分布安全 RL（`CVaR-SAC`）、零样本跨区扩展 `GNN-MAPPO`（CTDE）、集中式 `PPO/TD3`、滚动与特权 `HiGHS MILP`（`Rolling-MILP` / `Oracle-MILP`）、`Net-MPC` / `G-MPC`、`ARO` / `SSD` / `KF-Rolling`、分布式 `ADMM`、`Network-EA` 与 `OPD-Distill`。
4. **`src/v2g/runtime/`**：统一闭环运行器（`loop.py`）与统计评测（`evaluate.py`：上尾 $\mathrm{CVaR}_{90}$、分块自助 95% CI 与配对 Wilcoxon 检验）。

---

## 核心实测成果摘要（严格未见测试轨 & P1–P3 验证）

- **P1 电池数字孪生（`results/p1_battery/`）**：
  - 强压噪（$\sigma_V = 0.50\text{ V}$）下 `DualEKF-Voltage` 实现 SOC RMSE `0.0108`、SOH RMSE `0.0653`（基准噪声 SOC RMSE `0.0103`、SOH `0.0607`）；
  - 4 实验室 387 芯多循环 SOH 预测：`PG-Mamba+MonoFilter` MAPE 达 **`1.367%`**、单调违约率 **`0.0%`**；留一实验室零样本偏移下 `ACI` 稳定维持 `89–95%` 经验覆盖率（vs `Split Conformal` `0%`）。
- **P3 10-ZEA 全网未见 106 天闭环基准（Case B，`results/p3_dispatch/`）**：
  - **`Oracle-MILP (Bound)`（特权上界）**：日均 **`204,562.3 CNY/天`**，$\mathrm{CVaR}_{90} = 234,171.3$，越限 `0.00%`；
  - **`CVaR-SAC`（主方法）**：日均 **`205,040.3 CNY/天`**，$\mathrm{CVaR}_{90} = 233,532.9$，较 `KF-Rolling`（`216,318.3`）降本 **`+11,278.1 CNY/天`**（$p = 3.99\times 10^{-19}$），距 `Oracle-MILP` 最优缺口仅 **`+0.23%`**，单步推理 `0.581 ms`，馈线越限 **`0.00%`**；
  - **`GNN-MAPPO`（分布式图 MARL）**：日均 `213,729.7`（5 训练种子 `213,859.1 ± 139.0`），原生支持 $Z\in\{4..20\}$ 零样本扩展；
  - **精确 AC 裕度与 4s 电池保护**：安全护盾注入 `ac_voltage_margin_pu = 0.002` 后 106 天精确交流潮流越限降为 **`0.00%`**（`204,876.3 CNY/天`）；4s AGC 混合储能+斜率+死区使电池微反转从 `123.7` 次骤降至 **`12.0` 次**（`Perf = 0.995`）。
- **P3 四维深化分析（`results/p3_dispatch/p3_s1..s4*.json`）**：提供 5 训练种子 + 10 部署种子双维稳定性（`p3_s1_seeds.json`）、全量参数敏感性（`p3_s2_sensitivity.json`）、P1→P2→P3 端到端不确定性传播与 16 分位 Critic 校准（`p3_s3_uncertainty.json`）及 9 组组件消融（`p3_s4_ablation.json`）。

---

## 目录结构

```text
v2g-twin/
├── src/v2g/                  # 统一四层包（core / problem / solvers / runtime）
├── tests/                    # 45 项单元、数值对拍、物理不变量与架构 AST 测试
├── scripts/                  # P1–P3 全实验脚本、四维深度分析与绘图脚本
├── data/                     # IEEE 33 节点拓扑、365 天耦合数据与公开电池标定参数
├── docs/                     # 论文规范、技术拆解与参考资料 (docs/references/)
└── paper/                    # LaTeX 论文源码与图表
```

---

## 快速安装与复现

```bash
# 1. 安装（开发模式）
pip install -r requirements.txt scipy
pip install -e . --no-deps

# 2. 运行全部 45 项单元与架构门禁测试
python -m unittest discover -s tests -v

# 3. 复现 P1 / P2 / P3 实验与图表
python scripts/run_p1_battery_experiments.py
python scripts/run_p2_flex_dispatch_experiments.py
python scripts/run_p3_dispatch_experiments.py
python scripts/render_p3_figures.py

# 4. 运行 P3 多种子、敏感性、不确定性传播与组件消融分阶段脚本
python scripts/run_p3_s1_seeds.py
python scripts/run_p3_s2_sensitivity.py
python scripts/run_p3_s3_uncertainty.py
python scripts/run_p3_s4_ablation.py
python scripts/render_p3_deep_figures.py
```
