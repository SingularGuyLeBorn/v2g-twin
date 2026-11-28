# v2g-twin

**Physics-Informed Battery Digital Twin & Health-Aware V2G Dispatch Benchmark**  
基于物理信息电池数字孪生、动态健康柔性包络与配电网 V2G 协同调度的全链路可复现实验平台。

---

## 核心闭环架构

整个工程严格围绕**“电池本体状态 → 柔性边界翻译 → 入网优化调度 → 安全与寿命反馈”**四段闭环设计：

1. **电池数字孪生（[twin.py](v2g/twin.py), [pinn.py](v2g/pinn.py), [mamba_soh.py](v2g/mamba_soh.py), [calendar_aging.py](v2g/calendar_aging.py), [soh.py](v2g/soh.py)）**
   - 快尺度电化学–热耦合观测：支持 1-RC Thevenin + EKF 以及完整动态 `B5` 模式（2-RC 极化扩散 + OCV 迟滞 + 温度/老化耦合内阻 $R_0(h, T_c)$ + Dual-EKF + 核心/表面双节点热模型 + 静置析锂潜伏衰减池 + BMS 量测/执行延迟 + 个体随机制造差异）。
   - SOH 与长时退化建模：`PINN`（XJTU 24 颗电芯单会话观测）、`PG-Mamba`（387 颗 XJTU/MIT/HUST/TJU 电芯时序 SOH 观测）、跨化学体系 `Few-Shot` 与 `Continual-TTA + Adaptive Conformal Inference (ACI)` 漂移自适应，以及 Stanford Arrhenius 日历老化拟合。
2. **动态健康柔性包络（[flex.py](v2g/flex.py), [agg.py](v2g/agg.py)）**
   - 通过**后向可达集（Backward-Reachable Set）+ 二分法**，将 SOH、温升/端电压降额、爬坡速率与离站电量约束实时翻译为单车可控区间 $[\underline{p}_{i,k}, \overline{p}_{i,k}]$，结合 `RobustTubeFlex` / `Dynamic Conformal Departure Shield` 保障零离站缺口；使用 3 段 SOC 分箱边际损伤定价与阻抗优先级分选形成站级柔性供给与报价。
3. **调度规划、学习与边缘蒸馏（[solvers.py](v2g/solvers.py), [mpc.py](v2g/mpc.py), [heuristics.py](v2g/heuristics.py), [rl_algos.py](v2g/rl_algos.py), [distributed.py](v2g/distributed.py), [market.py](v2g/market.py)）**
   - 耦合弹性交通排队与 CTM 拥堵（[traffic.py](v2g/traffic.py)，`T0–T3`）、IEEE 33 节点配电网（`LinDistFlow` / `DistFlow SOCP-OPF` / AC 前推回代，[grid.py](v2g/grid.py)、[grid_ac.py](v2g/grid_ac.py)）及两级市场 / Stackelberg 动态定价。
   - 横向评测四大算法族：数学规划与控制（`Rule`, `DP-MPC`, `TwoStage-Stoch`, `Std-MILP`, `Rolling-MILP`, `DRO-MILP`, `SOCP-OPF`, `Async-Gossip-ADMM`, `ReserveMax-MILP`, `CausalAGC-ReserveMax+DynShield`, `ExactTrajectoryCeilingSolver`）、进化与多目标搜索（`CEM`, `PSO`, `GA`, `DE`, `DE-Adaptive`, `SA`, `CMA-ES`, `SA-CMA-ES`, `Memetic-PSODE`, `NSGA-II`, `NSGA-III`）、深度强化学习（`PPO`, `SAC-Full`, `ShieldedWarmSAC`, `DDPG`, `TD3`, `QR-DQN`, `HRL`, `GRU-IQN`, `Residual-MILP-PPO`, `Guided-TD3`, `Reserve-Guided-TD3`, `CTDE-MAPPO`, `GNN-MAPPO`），以及大模型式**特权在线蒸馏（Privileged OPD Edge Student）**。
4. **安全锁、亚分钟 AGC 结算与跨日寿命反馈（[safety.py](v2g/safety.py), [agc.py](v2g/agc.py), [env.py](v2g/env.py)）**
   - 执行前经 `project_action` 功率–备用联合投影与斜坡带宽限报（$\dot{R}_{\mathrm{fleet}}\tau_{\mathrm{reg}}+P_{\mathrm{BESS}}$）；站内按低损伤/低内阻优劣顺序分摊吞吐；共址快充 BESS 高通分流 4 s 高频调频反转；环境真值扣除当步损伤并在 4 s PJM `RegD` 绩效得分清算后将最新 SOH、$R_0$ 与热状态回写至下一拍与 30 天长周期闭环。

---

## 快速开始与复现

要求：Python 3.10+、`numpy`、`matplotlib`；求解器/优化实验需 `highspy` / `scipy`；深度学习训练与 GPU 评测见 `requirements-train.txt` / `requirements-gpu.txt`。

```bash
# 1. 运行完整单元测试与集成测试（145 项，严格零警告）
python -W error -m unittest discover -s tests -v

# 2. 论文结构、引用、图表清单与交叉引用检查
cd paper && python check_structure.py && cd ..

# 3. 命令行单日闭环示例（rule / public / thermal / zones）
python -m v2g --policy rule --seed 0 --out results/verify
python -m v2g --public --zones 6,18,30 --thermal --out results/public_case

# 4. 一键快速复现（单元测试 + 默认闭环 + PINN 闭环）与全套批量实验
python scripts/reproduce.py
python scripts/reproduce.py --all

# 5. 生成全套出版级论文插图（paper/figures/）
python scripts/render_pub_figures.py
```

---

## 代表性实验结论

- **SOH 跨库观测与漂移自适应**：`PINN` 在 XJTU 6 颗留出电芯达到 **1.042%** MAPE；`PG-Mamba` 在 387 颗多体系电芯经 `Train/Val/Test` HPO 与高原逃逸训练达到 **1.1274%** 盲测 MAPE，并在 130 颗未见 TJU 电芯上仅用 3–5 颗标定把零样本误差从 `11.55%` 压至 **2.65%**；在 *Nature 2024* 工况漂移流上，`Continual-TTA + ACI` 将 OOD MAE 从 `7.92` 降至 **1.41 pt**（覆盖率 **89.70%**）。
- **2×2 柔性包络归因**：在 `MPC` 下启用状态相关健康包络可将 5 种子日净成本从 `-432.0` 改善至 **-378.3 CNY/day**；改回单一线性损伤价后收益消失（`-438.3 CNY/day`），验证了“按电池实时健康与 SOC 状态定价”的核心机理。
- **因果调度与物理上限突破**：真实全知物理天花板 `ExactTrajectoryCeilingSolver` 为 **-207.39 CNY/day**（`Test`）/ **-205.27 CNY/day**（`Unseen`）；因果端 `CausalAGC-ReserveMax+DynShield` 实现 **-249.06 ± 22.70 / -251.13 ± 18.72 CNY/day** 与 **0.0000 kWh** 严格零缺口（将因果最优间隙缩半至 **41.7 CNY/day**）；在完整动态 `B5`（2RC+迟滞+析锂+双延迟+40%电芯异质性+真实 PJM/UrbanEV）下，30 天 SOH 衰减压低至 **0.6965%** 并以 **+399.84 CNY/day** 显著领先未补偿 MILP。
- **4 s PJM 绩效清算与 0.15 ms 特权蒸馏**：盲目虚报纯 EV 备用会导致 4 s 绩效分跌至 `0.3492` 并触发 `-34.95 CNY/day` 净扣款；斜坡限报恢复盈利 `+9.20 CNY/day`，配合 `75 kW / 25 kWh` 混储 BESS 解锁 **0.9934** 绩效分与 **+147.41 CNY/day** 备用净收益。`Privileged OPD` 将 `2.53 ms` 慢速特权 DRO 老师蒸馏为 **0.15 ms** 因果边缘学生，在严苛 `0.5 ms` 红线内实现 **0 超时**。

---

## 目录结构

```text
data/              33 节点拓扑、日曲线、公开 30 天曲线、真实 PJM/UrbanEV 数据、XJTU/Stanford 参数与导出模型权重
data_raw/          原始开源归档数据说明与预处理入口
v2g/               核心算法与仿真库
  contracts.py     跨模块统一数据契约
  model.py         电池参数、老化参数与车队状态结构
  twin.py          1-RC/2-RC ECM、Dual-EKF、两节点热模型、分箱与析锂延迟退化
  pinn.py          PINN4SOH NumPy 前向推理
  mamba_soh.py     387 电芯时序 PG-Mamba 与 Continual-TTA+ACI 在线适应
  calendar_aging.py Arrhenius 日历老化模型
  traffic.py       双人群弹性到达 + Wardrop 排队 + CTM 路网拥堵
  soh.py           闭环 SOH 观测器统一接口
  flex.py          后向可达集柔性包络与动态 Conformal 出行护盾
  agg.py           聚合器、边际损伤定价与缺口/阻抗分选分摊
  safety.py        功率—备用联合投影与斜坡带宽限报截断
  grid.py / grid_ac.py IEEE 33 节点 LinDistFlow、SOCP-OPF 与 AC 前推回代校验
  env.py           96 步/30 天物理仿真环境、真实账本、延迟注入与 PJM 4 s 绩效清算
  policy.py / mpc.py / stochastic.py 规则、CEM、DP-MPC 与两阶段随机规划
  solvers.py       HiGHS MILP 族（Std / Rolling / DRO / ReserveMax / CausalAGC / ExactCeiling）
  heuristics.py    进化与多目标搜索（PSO / GA / DE / SA / CMA-ES / SA-CMA-ES / Memetic-PSODE / NSGA-II / NSGA-III）
  sac.py / rl_algos.py 分位数 SAC、PPO、TD3、DDPG、QR-DQN、HRL、GRU-IQN、Guided-TD3、GNN-MAPPO 与 OPD 蒸馏
  distributed.py   异步 Gossip-ADMM 与分布式协调
  market.py        Stackelberg 动态电价与 DA–RT 两阶段市场清算
  tuning.py        验证集高原逃逸与三集隔离 HPO 引擎
  agc.py           4 s AGC 跟踪与快充 BESS 高通混合控制
  experiments.py / data_check.py 实验编排、统计检验与数据溯源门禁
scripts/           复现入口、数据拟合与 300 DPI 出图脚本
  run/             全部实验与消融运行脚本（闭环、HPO、求解器、RL、压力测试）
  train/           模型训练脚本（PINN、PG-Mamba、跨体系迁移）
paper/             论文 TeX 源码（sections/）、300 DPI 插图（figures/）与 structure/citation 校验器
tests/             145 项核心单元测试与集成测试
docs/              架构说明、物理边界假设、数据/模型详述与工程记录
```

---

## 数据、许可与可复现说明

- 所有数据列溯源登记于 `data/sources.csv`，环境启动前经 [data_check.py](v2g/data_check.py) 强校验，详见 [DATA_LICENSE.md](DATA_LICENSE.md)。
- 本地全量 *Nature 2024*（387 电芯，92 MB）存放于 `data/nature2024/`（已列入 `.gitignore`），核心导出权重（`data/pinn_soh_F.npz`、`data/mamba_soh_387.pt`）与小样本评测数据均随仓库提供，支持离线直接复现全部测试与主实验。
