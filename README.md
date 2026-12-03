# v2g-twin

**Full-Year Health-Aware Coupled EV Charging and Edge-Service Coordination under Distribution-Network Constraints**  
面向全年（365 天）跨日连续演进的**电池数字孪生–边缘算力–配电网**三尺度耦合仿真、安全强化学习（CVaR-SAC / 拓扑感知 GNN-MAPPO）与全谱系优化基准平台。

---

## 核心闭环架构（四阶段）

本仓库严格按以下四阶段闭环设计与解耦实现，**问题/物理环境层与算法求解层零反向耦合**：

1. **电池数字孪生（[`src/v2g/battery/`](src/v2g/battery/)）**：2RC 等效电路、焦耳热模型、低温析锂延迟池、Dual-EKF 在线状态/内阻联合估计；XJTU 24 芯实测循环老化 + Stanford *Joule* 十年 Arrhenius 日历老化；跨 387 电芯（HUST / MIT / TJU / XJTU）的 PINN 与物理引导有限差分 Mamba（**PG-Mamba**）。
2. **状态翻译与电池柔性核算（[`src/v2g/flexibility/`](src/v2g/flexibility/)）**：多步后向可达集 + 高/低温与内阻降额 + 自适应共形推理（ACI）离网防缺口护盾 + 状态相关边际退化单价 $c^{\text{deg}}$，将高维电化学状态降维为配电网可直接调用的凸功率区间与价格信号。
3. **大规模多区耦合调度入网（[`src/v2g/annual/`](src/v2g/annual/) & [`src/v2g/algorithms/`](src/v2g/algorithms/)）**：10–20 个异构零排放区（ZEA，耦合双向 EV/V2G 枢纽与 FDL/BDL/IDL+VFC 三类边缘算力）接入 20 kV 强化 IEEE 33 节点馈线；中尺度日前 CVaR-PSO 风险感知包络 + 快尺度集中式 16 分位 **CVaR-SAC** 与分布式拓扑感知 **GNN-MAPPO**，同台对标 `KF-Rolling`、`SSD`、`ARO`、`G-MPC`（HiGHS）、`Vanilla-SAC` 及 MILP / ADMM / CMA-ES / NSGA-III 等全谱系算法。
4. **闭环反馈与硬安全保护（[`src/v2g/edge_service/safety_shield_and_filter.py`](src/v2g/edge_service/safety_shield_and_filter.py) & [`src/v2g/grid/`](src/v2g/grid/)）**：Stage 1 解析包络与电池电热护盾 + Stage 2 基于辐射状精确电压灵敏度的 HiGHS 缓解 LP + 8,760 小时精确前推回代 AC 潮流审计 + 365 天跨日 SOH 与内阻连续回写（不重置）。

---

## 核心实测成果一览（全部可复现）

### 1. 全年 365 天 10-ZEA 车–算–网闭环主实验（`results/energy_paper/case_{a,c,d}.json`）

| 调度方法 | 全年 365d 总成本 (kCNY/yr) | 日均成本 (CNY/d) | 尾部风险 $\text{CVaR}_{0.90}$ | 106d 未见四季 (CNY/d) | 37d 原生实测 UrbanEV (CNY/d) | 馈线越限率 | 在线耗时 (ms/slot, $Z=10$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `KF-Rolling`（线性卡尔曼滚动基线） | 69,354.8 | 190,013.2 | 234,715.0 | 185,528.3 | 155,718.6 | 0.00% | 1.81 |
| `Vanilla-SAC`（无安全层纯 RL） | 63,435.5 | 173,795.8 | 220,480.8 | 170,456.1 | 146,748.3 | 0.03% | 1.86 |
| `G-MPC`（多步 HiGHS 线性 MPC） | 60,671.1 | 166,222.2 | 199,767.9 | 163,904.3 | 141,639.7 | 0.00% | 10.24 |
| `ARO`（自适应鲁棒对冲） | 60,574.8 | 165,958.3 | 198,396.9 | 163,315.9 | 140,100.5 | 0.00% | 1.41 |
| `SSD`（情景随机规划追索） | 60,564.9 | 165,931.2 | 201,192.0 | 163,475.4 | 140,900.2 | 0.00% | 1.36 |
| **`Safe-RL`（集中式 CVaR-SAC）** | 64,717.4 | 177,308.0 | 214,663.9 | 174,954.1 | 151,835.1 | **0.00%** | **2.29** |
| **`GNN-MAPPO`（分布式图 MARL）** | **59,800.9** | **163,838.2** | **195,743.4** | **161,572.8** | **139,032.0** | **0.00%** | **2.66** |

- **显著经济与服务增益**：`GNN-MAPPO` 较 `KF-Rolling` 全年降本 **13.8%**（$p=1.43\times 10^{-61}$）、$\text{CVaR}_{0.90}$ 降 **16.6%**、EV 未满足负荷降 **73.2%**、BDL 算力积压降 **90.7%**，且在全年 365 天 / 106 天未见四季 / 37 天原生实测三条轨道上**全部排名第一**。
- **跨规模零样本与抗丢包**：`GNN-MAPPO` 在 $Z=10$ 上训练后可零样本迁移至 $Z\in\{4,6,8,15,20\}$（$Z=20$ 耗时仅 `4.57 ms/slot`，比 `G-MPC` 快 **4.4×**）；云–边丢包率达 30% 时成本漂移仅 **`+0.23%`**。
- **安全护盾与 AC 审计**：移除两级安全层（`Abl-5`）将导致全年馈线越限率飙升至 **`13.39%`**；全年 8,760 小时精确非线性前推回代 AC 潮流审计最大电压偏差仅 **`2.16–2.20 milli-p.u.`**。

### 2. 电池数字孪生与 SOH 标定亮点
- **PG-Mamba（387 颗跨实验室电芯）**：多循环 SOH 预测 MAPE 降至 **`1.224%`**（全面优于单循环 PINN `1.941%`、CNN-1D `1.715%`、MLP-Seq `1.458%`、Transformer `1.425%` 与纯 Mamba `1.313%`），单调性违背由 `41.39%` 降至 `37.37%`，训练耗时比二阶微分 PINN-Mamba 快 **5.1×**。
- **双老化机制标定**：XJTU 24 芯循环退化中位 $R^2=0.832$；Stanford *Joule* 十年日历老化 NMC 体系拟合 **$R^2=0.9848$**（LFP $R^2=0.9622$）。

---

## 文档导航（零重叠、职责清晰）

- **[docs/TECHNICAL_DEEP_DIVE.md](docs/TECHNICAL_DEEP_DIVE.md)** — **深度技术拆解（推荐先看）**：按“电池孪生 → 算出电池柔性 → 调度电池入网 → 反馈保护电池”四阶段，详细阐述每块实现了什么算法、代码实现细节、改进动机、理论与论文支撑及对比 Baseline 的实测提升。
- **[docs/PAPER1_SPEC.md](docs/PAPER1_SPEC.md)** — 第一篇（目标期刊：***Energy***）完整数学规范、单时段数值走查、365 天数据溯源与 Case A–D 实验协议。
- **[docs/PAPER2_SITING_PLAN.md](docs/PAPER2_SITING_PLAN.md)** — 第二篇规划蓝图：上层车–路–网选址定容（耦合 Wardrop / CTM）↔ 下层毫秒级 Safe-RL 全年评估双层优化。
- **[paper/README.md](paper/README.md)** — 第一篇 *Energy* 英文 LaTeX 论文结构与自动检查脚本说明。
- **[data/README.md](data/README.md)** — 公开数据集来源、文件清单与溯源标注规范。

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
│   ├── annual/                   # 全年 365 天健康感知车–算–网三尺度仿真与求解子包
│   │   ├── annual_dataset.py           # 365 天耦合数据集加载与多规模 ZEA 构造
│   │   ├── day_ahead_cvar_envelope.py  # 中尺度日前 CVaR 健康基线包络与协同 PSO 搜索
│   │   ├── annual_coupled_env.py       # 365 天跨日闭环物理环境（与求解器零耦合）
│   │   ├── rolling_rl_agents.py        # 集中式 16 分位 CVaR-SAC 与分布式拓扑感知 GNN-MAPPO
│   │   └── rolling_benchmarks.py       # OpenLoop / KF-Rolling / SSD / ARO / G-MPC 与多日统计评测引擎
│   ├── grid/                     # IEEE 33 节点 LinDistFlow / SOCP-OPF 与精确前推回代 AC 潮流
│   ├── traffic/                  # 多站 Wardrop 排队与 CTM 路网拥堵（供第二篇选址扩展复用）
│   ├── problem/                  # 单站多车底层闭环环境、AGC 调频与动态安全护盾
│   └── algorithms/               # 全谱系算法库（MILP / MPC / ADMM / GA / DE / PSO / CMA-ES / NSGA-III / SAC / TD3 / QR-DQN）
├── scripts/                      # 365 天数据构建、Case A–D 运行脚本与 300 DPI 投稿插图渲染脚本
├── data/                         # IEEE 33 节点拓扑、365 天耦合数据（annual_365d_zea.npz）与公开标定参数
├── paper/                        # Energy 期刊 LaTeX 源码（elsarticle）与 7 张 300 DPI 高清插图
├── docs/                         # 技术深度拆解、论文规范与二期选址蓝图
└── tests/                        # 全仓 155 项单元与集成测试（-W error 零警告门禁）
```

---

## 数据溯源说明

本仓库严格执行公开实测与衍生扩展的透明分离：
- **第 0–180 天（2022-09-01 至 2023-02-28）**：深圳 **UrbanEV** 275 站真实 EV 充电负荷与分时电价（`Scientific Data 2025`）+ 深圳 **Open-Meteo** 真实历史逐时气温与辐照；
- **第 181–364 天（2023-03-01 至 2023-08-31）**：深圳 **Open-Meteo** 真实全年春夏气温与热浪（4.7–36.9 °C），叠加基于 UrbanEV 工作日形态 + **OPSD** 季节系数 + 温度负荷灵敏度的透明季节外推，由布尔字段 `is_native_urbanev_day` 显式标记，确保 181 天实测轨与 365 天全年轨均可独立验证；
- **电池老化与拓扑**：**XJTU** 24 芯循环数据集、**Nature Commun. 2024** 387 芯跨实验室数据、**Stanford Joule 2025** 十年日历老化数据与 MATPOWER **IEEE 33-bus** 辐射状配电网。

---

## 快速安装与复现

需要 Python 3.10+（推荐带 CUDA 的 PyTorch 以加速 GPU 训练；SciPy 内置 HiGHS 求解器用于 LP/MILP）。

```bash
# 1. 安装项目（开发模式）
pip install -e .

# 2. 运行全仓 155 项单元与集成测试（严格零警告）
python -W error -m unittest discover -s tests -v

# 3. （可选）重新构建 365 天耦合数据集（仓库已附带构建好的 data/annual_365d_zea.npz）
python scripts/build_annual_365d_data.py

# 4. 一键运行 Case A–D 全部实验并渲染 7 张 300 DPI 投稿级插图
python scripts/run_energy_all.py

# 5. 检查 Energy 论文 LaTeX 结构、交叉引用与插图完整性
cd paper && python check_structure.py && cd ..
```

> 单独运行某组实验可直接执行 `scripts/run_energy_case_a.py`、`run_energy_case_b.py`、`run_energy_case_c.py`、`run_energy_case_d.py` 或 `render_energy_figures.py`。
