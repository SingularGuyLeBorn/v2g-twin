# v2g-twin

**Full-Year Health-Aware Coupled EV Charging and Edge-Service Coordination under Distribution-Network Constraints**  
面向全年（365 天）跨日连续演进的**电池数字孪生–边缘算力–配电网**三尺度耦合仿真、安全强化学习（CVaR-SAC / 拓扑感知 GNN-MAPPO）与全网三大家族（数学规划 / 进化启发式 / 强化学习）基准平台。

---

## 核心闭环架构（四阶段解耦）

本仓库严格按四阶段闭环设计与实现，**物理环境层与算法求解层零反向耦合**：

1. **电池数字孪生（[`src/v2g/battery/`](src/v2g/battery/)）**：2RC 等效电路、焦耳热模型、低温析锂延迟池、Dual-EKF 在线状态与内阻联合估计；XJTU 24 芯 NMC 循环老化与 Stanford Joule 232 芯四化学体系 Arrhenius 日历老化；跨 4 实验室 387 芯（HUST 77 + MIT 125 + TJU 130 + XJTU 55，共 310,705 条循环）的 PINN4SOH 与物理引导有限差分 Mamba（**PG-Mamba**）。
2. **状态翻译与电池柔性核算（[`src/v2g/flexibility/`](src/v2g/flexibility/)）**：多步后向可达集、高低温与内阻降额、自适应共形推理（ACI）离网防缺口护盾与状态相关边际退化单价 $c^{\text{deg}}$，将高维电化学状态降维为配电网可直接调用的凸功率区间与价格信号。
3. **大规模多区耦合调度入网（[`src/v2g/annual/`](src/v2g/annual/)）**：10–20 个异构零排放区（ZEA，耦合双向 EV/V2G 枢纽与 FDL/BDL/IDL+VFC 三类边缘算力）接入 20 kV 强化 IEEE 33 节点配电网；中尺度日前 CVaR-PSO 健康包络叠加快尺度三大全网求解器家族：
   - **强化学习家族**：分布式拓扑感知 **GNN-MAPPO**、集中式 16 分位 **CVaR-SAC (Safe-RL)**、全网集中式 **PPO**、全网集中式 **TD3** 与无护盾 **Vanilla-SAC**；
   - **数学规划家族**：全网 33 节点电压联立 **Net-MPC**、按区解耦 **G-MPC**、**SSD**、**ARO** 与 **KF-Rolling**；
   - **进化与启发式家族**：全网拓扑感知物理结构策略优化 **Network-PSO**、**Network-DE** 与 **Network-CMA-ES**（以及日前层 **CVaR-PSO**）。
   - 全部训练与长周期评估均内置实时进度条、已用耗时、预计剩余时间（ETA）与实时 loss / 适应度监控（[`training_progress.py`](src/v2g/annual/training_progress.py)）。
4. **闭环反馈与硬安全保护（[`src/v2g/edge_service/safety_shield_and_filter.py`](src/v2g/edge_service/safety_shield_and_filter.py) & [`src/v2g/grid/`](src/v2g/grid/)）**：Stage 1 解析包络与电池电热护盾、Stage 2 基于辐射状精确电压灵敏度的 HiGHS 缓解 LP、8,760 小时精确前推回代 AC 潮流审计，以及 365 天跨日 SOH 与内阻连续回写（不重置）。

---

## 核心实测成果摘要（10-ZEA IEEE 33 节点全网 365 天）

所有结果均来自仓库实跑落盘日志（`results/energy_paper/case_{a,b,c,d}.json` 与 `results/energy_paper/network_families_benchmark.json`）：

- **全网强化学习家族（端到端神经网络策略，GPU 训练）**：
  - **GNN-MAPPO（分布式图 MARL）**：全年日均成本 **`163,838.2 CNY/d`**（总成本 `59,800.9 kCNY/yr`），$\text{CVaR}_{0.90} = 195,743.4$，106 天未见四季 `161,572.8 CNY/d`，37 天原生实测 `139,032.0 CNY/d`，越限 **`0.00%`**，单步 `2.49–2.66 ms`。相比 `KF-Rolling` 全年降本 **13.8%**（$p=1.43\times 10^{-61}$）、EV 缺口降 **73.2%**、BDL 积压降 **90.7%**；支持 $Z\in\{4..20\}$ 零样本跨规模迁移，30% 通信丢包下成本漂移仅 **`+0.23%`**。
  - **Network-PPO（全网集中式）**：日均 `167,645.4 CNY/d`，$\text{CVaR}_{0.90} = 199,690.0$，越限 `0.00%`，单步 `2.26 ms`（对比可见图结构消息传递为 `GNN-MAPPO` 额外节省 `3,807 CNY/d`）。
  - **Safe-RL（集中式 16 分位 CVaR-SAC）**：日均 `177,308.0 CNY/d`，$\text{CVaR}_{0.90} = 214,663.9$，越限 `0.00%`，单步 `2.04–2.29 ms`（较 `KF-Rolling` 降本 **6.7%**，$p=1.44\times 10^{-57}$）。
  - **Network-TD3（全网集中式）**：日均 `186,137.6 CNY/d`，$\text{CVaR}_{0.90} = 219,948.5$，越限 `0.00%`，单步 `2.17 ms`。
  - **Vanilla-SAC（无硬安全层对照）**：日均 `173,795.8 CNY/d`，$\text{CVaR}_{0.90} = 220,480.8$，出现馈线越限。
- **全网数学规划家族（显式优化与状态滤波）**：
  - **Net-MPC（全网 33 节点电压灵敏度联立 HiGHS LP）**：日均 **`166,109.7 CNY/d`**，$\text{CVaR}_{0.90} = 199,609.8$，越限 `0.00%`，单步 **`6.05 ms`**（成本与耗时同时优于按区解耦的 `G-MPC` `166,222.2 CNY/d` / `10.36 ms`）。
  - **SSD / ARO**：日均分别为 `165,931.2` / `165,958.3 CNY/d`，越限 `0.00%`，单步 `1.36–1.41 ms`。
  - **KF-Rolling（线性卡尔曼滚动基线）**：日均 `190,013.2 CNY/d`，$\text{CVaR}_{0.90} = 234,715.0$，越限 `0.00%`，单步 `1.45–1.81 ms`。
- **全网进化与启发式家族（18 维物理结构化拓扑策略全局进化）**：
  - **Network-PSO / Network-DE / Network-CMA-ES**：在 10-ZEA 33 节点全网闭环训练后，全年日均成本分别达 **`157,645.3` / `157,765.5` / `158,248.3 CNY/d`**（106 天未见四季 `155.5–156.1 kCNY/d`，37 天实测 `134.1–134.7 kCNY/d`），越限 `0.00%`，单步仅 `1.68–1.73 ms`，展现了物理结构先验与无梯度全局进化结合的极高经济上限。
- **电池数字孪生与 AC 物理审计**：
  - **PG-Mamba（387 芯跨实验室数据）**：多循环 SOH 预测 MAPE 降至 **`1.224%`**（MIT `0.420%`、XJTU `1.278%`、TJU `1.522%`、HUST `1.683%`），训练速度比二阶微分 PINN-Mamba 快 **5.1×**；跨化学体系整库留出 TJU 130 芯仅 3 芯微调即压至 **`3.69%`**。
  - **安全护盾与 8,760 小时精确 AC 审计**：移除两级硬安全层（`Abl-5`）将使馈线越限率飙升至 **`13.39%`**；全年 8,760 小时非线性前推回代 AC 潮流最大电压差仅 **`2.16–2.20 milli-p.u.`**。

---

## 文档导航（零重叠、职责清晰）

- **[docs/TECHNICAL_DEEP_DIVE.md](docs/TECHNICAL_DEEP_DIVE.md)** — **深度技术拆解（推荐先读）**：按电池孪生 → 算出电池柔性 → 调度电池入网 → 反馈保护电池四阶段，无表格长文详述每块算法原理、代码落地、改进动机、全部公开数据来源与文献超链接，以及全网 13 方法三大家族对比。
- **[docs/PAPER1_SPEC.md](docs/PAPER1_SPEC.md)** — 第一篇（*Energy*）完整数学模型规范、单时段数值走查与 Case A–D 实验协议。
- **[docs/PAPER2_SITING_PLAN.md](docs/PAPER2_SITING_PLAN.md)** — 第二篇规划蓝图：上层车–路–网选址定容（耦合 Wardrop / CTM）↔ 下层毫秒级 Safe-RL 全年评估双层优化。
- **[paper/README.md](paper/README.md)** — 第一篇 *Energy* 英文 LaTeX 论文结构与校验说明。
- **[data/README.md](data/README.md)** — 公开数据集来源、文件清单与溯源门禁规范。

---

## 仓库目录结构

```text
v2g-twin/
├── src/v2g/
│   ├── core/                     # 统一数据契约、路径管理与数据溯源门禁（data_check.py）
│   ├── battery/                  # 电池数字孪生：2RC-ECM/Dual-EKF、XJTU循环+Stanford日历老化、PINN & PG-Mamba
│   ├── flexibility/              # 状态翻译层：后向可达集、热/电压降额、ACI共形护盾与边际折寿定价
│   ├── edge_service/             # ZEA 车–算物理与安全子包
│   │   ├── zea_workload.py             # 10/可扩展 ZEA 配置、凸算力电耗与 FDL/BDL/IDL+VFC 三类队列
│   │   ├── safety_shield_and_filter.py # Stage-1 解析护盾、Stage-2 HiGHS 缓解 LP 与卡尔曼信念滤波器
│   │   └── kf_rolling_policy.py        # 线性卡尔曼滤波滚动控制基线（KF-Rolling）
│   ├── annual/                   # 全年 365 天健康感知车–算–网三尺度仿真与三大家族求解子包
│   │   ├── annual_dataset.py           # 365 天耦合数据集加载与多规模 ZEA 构造
│   │   ├── day_ahead_cvar_envelope.py  # 中尺度日前 CVaR 健康基线包络与协同 PSO 搜索
│   │   ├── annual_coupled_env.py       # 365 天跨日闭环物理环境（与求解器零耦合）
│   │   ├── rolling_rl_agents.py        # 集中式 16 分位 CVaR-SAC 与分布式拓扑感知 GNN-MAPPO
│   │   ├── rolling_benchmarks.py       # OpenLoop / KF-Rolling / SSD / ARO / G-MPC 与多日评测引擎
│   │   ├── network_family_solvers.py   # 全网联立 Net-MPC、全网进化 PSO/DE/CMA-ES 与全网 TD3/PPO
│   │   └── training_progress.py        # 训练/评测实时进度条、已用耗时、ETA 与实时 loss 监控器
│   ├── grid/                     # IEEE 33 节点 LinDistFlow / SOCP-OPF 与精确前推回代 AC 潮流
│   ├── traffic/                  # 多站 Wardrop 排队与 CTM 路网拥堵（供第二篇选址复用）
│   ├── problem/ & algorithms/    # 底层单站多车高频 AGC 闭环、MILP/ADMM/进化/RL 原语库
├── scripts/                      # 数据构建、Case A–D 脚本、全网三大家族基准脚本与 300 DPI 出图脚本
├── data/                         # IEEE 33 节点拓扑、365 天耦合数据（annual_365d_zea.npz）与公开标定参数
├── paper/                        # Energy 期刊 LaTeX 源码（elsarticle）与 7 张 300 DPI 高清插图
├── docs/                         # 技术深度拆解、论文规范与二期选址蓝图
└── tests/                        # 全仓 156 项单元与集成测试（-W error 零警告门禁）
```

---

## 快速安装与复现

需要 Python 3.10+（推荐带 CUDA 的 PyTorch 以加速 GPU 训练；SciPy 内置 HiGHS 求解器用于 LP/MILP）。

```bash
# 1. 安装项目（开发模式）
pip install -e .

# 2. 运行全仓 156 项单元与集成测试（严格零警告）
python -W error -m unittest discover -s tests -v

# 3. （可选）重新构建 365 天耦合数据集（仓库已附带构建好的 data/annual_365d_zea.npz）
python scripts/build_annual_365d_data.py

# 4. 运行 Energy 论文 Case A–D 全部实验并渲染 7 张 300 DPI 插图（自带实时进度条与 loss 监控）
python scripts/run_energy_all.py

# 5. 运行 10-ZEA IEEE 33 节点全网三大家族 13 方法统一基准
python scripts/run_network_family_benchmarks.py

# 6. 检查 Energy 论文 LaTeX 结构、交叉引用与插图完整性
cd paper && python check_structure.py && cd ..
```
