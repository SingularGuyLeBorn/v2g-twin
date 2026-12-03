# v2g-twin 重构设计文档（执行版）

> 本文档是重构的**唯一权威依据**。目标读者：执行重构的工程师。
> 内容：设计意图、架构与文件夹结构、接口契约、全量算法迁移清单、已确诊缺陷核销表、执行阶段与验收标准。
> 旧代码保持冻结，只读不改，作为对拍参照（golden baseline）。

---

## 1. 背景与为什么重构

现有仓库有两套互不相通的技术栈：

- **单站栈**：`problem/env.py`（96 步 × 15 min、逐车 2RC/Dual-EKF）+ `algorithms/`（MILP/DP/RL 家族）；
- **全年栈**：`annual/annual_coupled_env.py`（24 步 × 1 h、聚合车队、365 天）+ `annual/rolling_rl_agents.py` 等。

主论文实验跑在全年栈上，但全年栈**没有使用** `battery/`、`flexibility/` 的任何实现——电池热/老化公式在环境内联了一套简化版，SOH 观测直接读真值退化量，观测器契约（`BatterySohEstimate`）无人接线。此外还存在基线问题实例不一致、策略直读环境真值、日前场景未来泄漏等语义缺陷（见第 8 节核销表）。

继续补丁式修补的成本高于按清晰架构重建，因此重构。但**采用绞杀者模式**：旧栈冻结保留，新栈逐模块迁移并对拍，不做一次性推倒重写。

## 2. 核心设计原则（不可协商）

1. **问题定义与问题求解分离，代码与语义双层面。**
   - 代码：`problem/` 禁止依赖 `solvers/`（CI 用 AST 扫描强制）；
   - 语义：所有算法在同一 `ProblemSpec`（同一物理、同一约束、同一账本、同一信息结构）上评测。改变物理能力（如允许 V2G）就是新的问题实例，结果分行呈现，禁止跨实例直接比成本。
2. **问题层只有定义。** 状态方程、约束、账本、信息结构、市场规则是定义；估计、投影、潮流、优化等一切**计算**都是 solver。
3. **单一物理来源。** 每个物理公式全仓只写一次。保真度（逐车/聚合）是档位，不允许第二份内联实现。
4. **信息结构强制。** 策略与观测器只接触契约对象，禁止直读环境内部真值；特权信息走显式 `PrivilegedContext`，仅训练期可构造。
5. **护盾是环境执行语义的一部分**（见第 5 节）：进入 env、参与 reward、部署永不撤。
6. **一切算法可注册、可复现、可对拍。**

## 3. 问题域分解：三个问题 + 一个闭环

论文叙事"电池孪生 → 算出电池柔性 → 调度电池入网 → 再反馈保护电池"对应：

| 阶段 | 问题 | 定义内容 | 求解器（举例） |
|---|---|---|---|
| 1 电池孪生 | **P1 电池建模问题** | 状态方程（1RC/2RC+Hys）、热模型、老化定律、量测模型（可测什么、噪声/延迟/丢包） | EKF、Dual-EKF、PINN、PG-Mamba、ACI、TTA |
| 2 柔性计算 | **P2 柔性计算问题** | 后向可达集、爬坡/SOC/离站目标、热/电压降额、聚合与边际定价规则、不确定度收缩规则 | 可达集计算、盒聚合、日前包络合成、柔性投影 |
| 3 调度入网 | **P3 优化调度问题** | 目标账本、全部约束、时间基、保真度、信息结构、市场规则 | MPC/MILP/RL/EA/分布式/蒸馏全家族 |
| 4 反馈保护 | **不是第四个问题**，是 P3 的约束补全 + 闭环执行 | 约束交集陈述、投影语义与干预计费（均在 ProblemSpec 中声明） | 护盾计算由 Stage 1 解析投影、Stage 2 缓解 LP 提供；**投影执行与干预计费发生在 env 内** |

**整体上只有一个优化问题**，其可行域为：

```
min_u  C(u)
s.t.   u ∈ F_batt ∩ F_grid ∩ F_svc
```

- `F_batt`：电池侧约束。成百上千块电池的电化学语言（SOC/内阻/温度）经 P1 状态方程 + P2 柔性算法**逐车投影、聚合成区域功率盒**——这是"翻译"，因为电网听不懂电化学。
- `F_grid`：电网侧约束。潮流方程 `V = f(P_inj)` 把"电压 ≥ 0.94、支路不过载"直接翻译成**净注入空间的约束**——潮流计算结果天然是电网听得懂的语言，无需翻译。潮流计算本身是 solver。
- `F_svc`：算力队列、共享接入等其他约束。

**内嵌式 vs 投影式是同一问题的两种合法求解路线：**

- 内嵌式：约束写进优化模型（MILP、Net-MPC），解天然可行；
- 投影式：RL/EA 输出未受约束的原始动作 `a_raw`，**由环境（env）内置的护盾**在执行环节投影回交集（最近点/最小成本缓解），得到实发动作 `a_exec`。

注意：护盾**不是环境外部的后处理补丁**，而是环境执行语义的一部分——如同真实 BMS 的硬件限功率。环境只按 `a_exec` 推进物理与记账，奖励同时包含真实成本与护盾干预惩罚 `-λ·||a_raw - a_exec||²`，使 RL 学会自己产出可行动作（详见第 5 节）。

论文中"RL+两级护盾 vs Net-MPC"的准确表述是**投影式求解 vs 内嵌式求解**。护盾是投影式路线的必要组成、所有无约束算法共用，不是给 RL 的单独恩惠。

闭环：实发设定点回写电池状态方程 → 下一拍 P1→P2 重算 → 重新求解带双约束的优化问题。

## 4. 目标文件夹结构与职责

```
src/v2g/
├── core/                          # 单位、时间基、随机源、通用 Protocol（零内部依赖）
│
├── problem/                       # 只有定义。禁止 import solvers（CI 强制）
│   ├── battery/                   # 【P1 电池建模问题】
│   │   ├── dynamics.py            #   状态方程：1RC / 2RC+Hys、热(集总/双节点)、析锂潜伏池
│   │   ├── aging.py               #   老化定律：XJTU 循环分箱 + Arrhenius 日历（全部系数含出处）
│   │   ├── measurement.py         #   量测模型：可测量、噪声、延迟、丢包结构
│   │   └── data.py                #   参数与标定数据门禁（XJTU / Stanford / 387 芯 / manifest）
│   ├── flexibility/               # 【P2 柔性计算问题】
│   │   ├── definition.py          #   柔性集数学定义：可达集、降额、聚合、c_deg 定价、不确定度收缩
│   │   └── contract.py            #   输出契约：FlexBox / 聚合区间 / 边际价（P1→P3 的接缝）
│   └── dispatch/                  # 【P3 优化调度问题】
│       ├── spec.py                #   ProblemSpec：账本(全部成本项与单价)、约束陈述、
│       │                          #   时间基(15min/1h)、保真度(per_ev/aggregate)、能力开关(V2G等)
│       ├── information.py         #   信息结构：因果观测清单 / PrivilegedContext（仅训练可构造）
│       ├── markets.py             #   市场规则定义：单阶段结算、DA-RT 清算、AGC 绩效、Stackelberg 规则
│       ├── network.py             #   电网模型定义：33 节点参数、LinDistFlow/AC 方程陈述、拓扑重构
│       ├── traffic.py             #   交通行为定义：T0–T3、T3_REROUTE、早走扰动
│       └── instance.py            #   可执行问题实例(环境)：只做状态推进、真值记账、观测生成。
│                                  #   不做任何估计/优化；护盾通过依赖注入接入（见第 5 节）
│
├── solvers/                       # 只依赖 problem/core 的契约，禁止访问 instance 内部状态
│   ├── estimation/                # 【解 P1】状态/SOH 推断算法（observer 属于这里，不属于 problem）
│   │   ├── kalman.py              #   EKF、Dual-EKF、ZEAKalmanBeliefFilter
│   │   ├── pinn.py                #   PINN(NumPy 推理)、PG-Mamba/Mamba、MLP/CNN/Transformer 基线
│   │   ├── conformal.py           #   Split-Conformal、ACI、在线 HI 提取
│   │   └── tta.py                 #   持续 TTA + L2-SP 防遗忘
│   ├── network/                   # 【电网约束的计算】LinDistFlow、AC 前推回代(含收敛检查)、
│   │                              #   电压灵敏度提取、SOCP 或正名 ExactDistFlow-SLSQP
│   ├── flexibility/               # 【解 P2】把定义算成数值
│   │   ├── reachable.py           #   后向可达集、柔性盒构造、不可行判定
│   │   ├── aggregate.py           #   盒聚合、merit-order 分摊、边际报价
│   │   ├── envelope_da.py         #   日前包络：快速分位数 / CVaR-PSO
│   │   └── shields.py             #   Stage 1 解析投影、Stage 2 电压灵敏度 HiGHS 缓解 LP
│   ├── dispatch/                  # 【解 P3】全部调度算法
│   │   ├── rule_based/            #   规则法、OpenLoop、KF-Rolling（滤波器来自 estimation/）
│   │   ├── mpc/                   #   DP-MPC、G-MPC、Net-MPC、SOCP 耦合 MILP
│   │   ├── milp/                  #   Standard / Rolling / Oracle / ExactPerEV / ReserveMax /
│   │   │                          #   CausalAGC / ExactTrajectoryCeiling
│   │   ├── robust/                #   场景 DP、SSD、ARO、ScenarioTreeDRO
│   │   ├── evolutionary/          #   CEM、PSO、GA、DE、SA、CMA-ES、Memetic、NSGA-II/III、
│   │   │                          #   自适应 SA-CMA-ES / DE、Network-EA
│   │   ├── rl/                    #   SAC 系、TD3/DDPG、PPO 系、QR-DQN、GRU-IQN、HRL、
│   │   │                          #   CVaR-SAC、GNN-MAPPO、Guided/Reserve-Guided、Residual-MILP-PPO
│   │   ├── distributed/           #   ADMM、AsyncGossip-ADMM
│   │   └── distill/               #   OPD 特权蒸馏 + NumPy 边缘导出
│   └── base.py                    #   Policy / Observer / Projection 协议、注册表、超时回退装饰器
│
├── runtime/                       # 唯一允许同时依赖 problem 与 solvers 的地方
│   ├── loop.py                    #   闭环装配：环境 ↔ observer ↔ 柔性求解器 ↔ 调度器（护盾由 env 注入）
│   └── evaluate.py                #   账本汇总、CVaR、配对检验(块自助)、纯策略耗时计量
│
└── experiments/                   # ProblemSpec × 算法注册表的实验矩阵、数据划分、对拍报告
```

依赖方向：`core ← problem ← solvers ← runtime ← experiments`，**严格单向**。
`runtime/loop.py` 是唯一知道"哪个 observer 配哪个调度器"的地方；问题实例对算法一无所知。

## 5. 护盾设计（重点，与旧架构的关键差异）

**护盾是执行机构的一部分，如同真实 BMS 的硬件限功率。** 它进入 env、参与 reward、部署永不撤。

### 5.1 环境内语义

```
策略输出 a_raw
  → env 调用注入的护盾，投影到 F_batt ∩ F_grid，得到 a_exec
  → 用 a_exec 推进物理、结算成本
  → reward = -cost(a_exec) - λ · ||a_raw - a_exec||²      # λ: 护盾干预单价
  → info 中返回 a_exec、干预量、护盾触发标志
```

### 5.2 训练机制：让 RL 学会自己合规

- **成本通道**：被改过的动作偏离意图，真实成本变差；
- **干预惩罚通道**：`||a_raw - a_exec||` 让 RL 有明确信号预先产出可行动作；
- **经验池必须存 `a_exec`（投影后动作）**。旧实现存的是投影前动作（`rolling_rl_agents.py:400-402`），导致 critic 学到"投影前后不同动作→相同结果"的伪差异，必须修正；
- **动作参数化贴着可行域**：网络输出在当前 FlexBox 内的归一化位置（旧 `decode_normalized_rl_action` 的备用走廊思路的完整版），护盾只处理电网侧残差；
- 训练成熟标志 = **护盾干预率趋近 0**；部署时护盾常备（硬安全最后防线），但应几乎不触发。

### 5.3 分层兼容性

- `ProblemSpec` 声明投影语义：`projection = {rule: "nearest_point", intervention_price: λ}`；
- `instance.py` 构造函数接收 `shield: ProjectionProtocol | None`，**默认 None 即无护盾消融**（Abl-5 不再需要 if 分支）；
- 实现仍在 `solvers/flexibility/shields.py`，runtime 装配时注入；
- env 只依赖 Protocol，单向依赖不变；训练与部署环境语义完全一致。

## 6. 接口契约（地基，先评审后动工）

### 6.1 P1 输出：`SohEstimate`

```python
@dataclass(frozen=True)
class SohEstimate:
    soh_est: np.ndarray          # (Z,) 或逐车 (N,)，健康点估计
    uncertainty: np.ndarray      # 同形，共形半宽（供柔性收缩）
    r0_est: np.ndarray           # 同形，内阻估计（Ω）
    cell_temp_est: np.ndarray    # 同形，电芯温度估计（°C）
    soc_est: np.ndarray          # 同形，SOC 估计
    marginal_aging_cny_kwh: np.ndarray  # 边际折寿价
    calendar_rate_pct_h: np.ndarray     # 日历老化速率
    method: str                  # "ekf" / "dual_ekf" / "pinn" / "pg_mamba" / ...
```

**P2 的输入只接受 `SohEstimate`，绝不接受真值。** 这一约束从机制上保证全年主实验也必须过 observer。

### 6.2 P2 输出：`FlexBox`（沿用旧语义并扩展）

```python
@dataclass(frozen=True)
class FlexBox:
    lo_kw: np.ndarray            # 功率下界（负=允许 V2G）
    hi_kw: np.ndarray            # 功率上界（含热/SOC/电压降额）
    c_deg: np.ndarray            # 边际老化价（CNY/kWh）
    gap_kwh: np.ndarray          # 离站/服务缺口
    feasible: np.ndarray         # bool，不可行即告警
```

### 6.3 P3 定义：`ProblemSpec`（不可变、可序列化、可哈希）

```python
@dataclass(frozen=True)
class ProblemSpec:
    timebase: str                # "15min" | "1h"
    fidelity: str                # "per_ev" | "aggregate"
    horizon_days: int            # 1 | 30 | 365
    capabilities: frozenset      # {"v2g", "health_feedback", ...}
    constraints: ConstraintSpec  # F_batt ∩ F_grid ∩ F_svc 的完整陈述
    ledger: LedgerSpec           # 全部成本项与单价（含一切原魔数：0.45/0.55/0.35 等，
                                 #   每个字段命名并注明标定依据）
    information: InfoSpec        # 因果观测清单、噪声/延迟/丢包
    projection: ProjectionSpec   # 投影规则与干预单价 λ
    markets: MarketSpec          # 结算规则
    data_split: DataSplitSpec    # 训练/验证/测试日划分
```

### 6.4 求解器协议

```python
class Observer(Protocol):        # 解 P1
    def reset(self, ctx) -> None: ...
    def estimate(self, measurements) -> SohEstimate: ...

class FlexSolver(Protocol):      # 解 P2
    def compute(self, est: SohEstimate, spec: ProblemSpec) -> FlexBox: ...

class Policy(Protocol):          # 解 P3
    name: str
    style: str                   # "embedded"（内嵌约束） | "projected"（投影式）
    def act(self, obs: Observation) -> np.ndarray: ...

class Projection(Protocol):      # 护盾
    def project(self, a_raw, flex: FlexBox, grid: GridConstraints) -> ProjectionResult: ...
    # ProjectionResult: a_exec, intervention_norm, triggered
```

`embedded` 策略直接读 `ProblemSpec.constraints` 建模；`projected` 策略由护盾末端兜底。评测报告必须分组标注 style。

## 7. 全量算法迁移清单（一个都不许丢）

### 7.1 数学规划 / 优化基线

| 旧实现 | 处置 | 备注 |
|---|---|---|
| `MPCPolicy`（8 步能量网格 DP） | 移植 | 时钟由 obs 直接给出，不再 atan2 反解 |
| `StochasticPlanner`（场景 DP+CVaR） | 移植 | 场景生成器独立 |
| `StandardMILPPolicy` | 移植 | 修正过时注释 |
| `RollingMILPPolicy`（分段 SOC 老化） | 移植（优先，多个 RL 的教师） | |
| `OracleMILPPolicy`（全知上界） | 移植 | 显式 PrivilegedContext，禁止在线评测 |
| `ExactPerEVOracleMILP` | 移植 | optimality gap 基准 |
| `ScenarioTreeDROMILPPolicy` | 移植 | 文档改述为场景法，或补真正的 Wasserstein DRO |
| `SOCPRollingMILPPolicy` | 移植+正名 | 底层换真 SOCP（Clarabel/SCS）或改名 ExactDistFlowMILP |
| `ReserveMaxMILPPolicy` | 移植 | |
| `CausalAGCReserveMaxMILPPolicy` + `CausalAGCPredictor` | 移植 | 预测器做成通用组件 |
| `ExactTrajectoryCeilingSolver` | 移植 | 依赖 env 实现可靠 `clone()/snapshot()` |
| `WallClockTimedPolicy` | 下沉为通用装饰器 | `solvers/base.py`，所有策略可用 |
| `GridAwareMPCPolicy`（G-MPC） | 移植+修模型 | 修 mig 覆盖 BDL 的错误约束（旧 rolling_benchmarks.py:252） |
| `NetworkCoupledMPCPolicy`（Net-MPC） | 移植+修信息 | 前瞻 PV 改用预测，不用真实未来值（旧 network_family_solvers.py:145） |
| `OpenLoopStaticPolicy` / `KFRollingPolicy` / `SSD` / `ARO` | 移植 | KF 控制器去掉无用的滤波器继承 |

### 7.2 进化与启发式

| 旧实现 | 处置 |
|---|---|
| PSO / GA / DE / SA | 移植，适应度走统一 Evaluator |
| CMA-ES | 两份旧实现合并为一份 |
| MemeticHealthPSODE | 移植 |
| NSGA-II（成本×SOH） | 移植 |
| NSGA-III（+电压偏移） | 移植 |
| SA-CMA-ES / DE-Adaptive（平台期逃逸） | 移植，逃逸监控器进公共库 |
| CEM | 移植 |
| Network-EA（18 参数全网策略） | 移植；与 RL 锚定教师的同源参数显式声明为同一 `ParametricCausalPolicy`，论文披露 |

### 7.3 强化学习

统一基建先行：一套 ReplayBuffer、一套 Welford 归一化（评估冻结）、一套 PlateauEscapeMonitor、统一 checkpoint。

| 旧实现 | 处置 |
|---|---|
| `SACAgent`（分位数+CVaR+老化拉格朗日） | 移植为通用组件 |
| SAC-Full / ShieldedWarmSAC | 移植 + 修验证集种子重叠（旧 sac_warm.py:98） |
| TD3 / DDPG | 移植 |
| **CVaR-SAC（Safe-RL，16 分位）** | 移植，主方法 |
| **GNN-MAPPO（全年栈 CTDE）** | 移植，主方法；零样本 Z∈{4..20} 测试保留 |
| Network-TD3 / Network-PPO | 与单站 TD3/PPO 合并为同一实现 + 观测适配器 |
| PPO（单站）/ HRL | 移植 |
| QR-DQN / GRU-IQN | 移植 |
| `rl/mappo.py`、`rl/gnn.py`（无 PPO 截断的伪 MAPPO） | 归档或正名 MAPG；不抢救 |
| Residual-MILP-PPO | 移植（零初始化残差保留） |
| Guided-TD3-IQL / Reserve-Guided-TD3(+AGC) | 移植（软优势门控保留） |
| OPD 特权蒸馏（含纯 BC 对照） | 移植；NumPy 导出做成通用工具 |
| `train_rl_adaptive` 分派 + AdaptiveHPO | 由注册表 + HPO 模块替代 |

### 7.4 其余模块

- 分布式：DistributedADMM、AsyncGossipADMM 移植；文档注明启发式共识，不承诺收敛性。
- 市场：`TwoStageElectricityMarket` 移入 `problem/dispatch/markets.py`（它是规则不是算法）；Stackelberg 拆成"定价问题定义 + 候选搜索求解器"。
- AGC 4 s 重放 / PJM 绩效 / 混储 BESS：保留在 problem 的定义层，计算函数归 solver。
- 交通 T0–T3_REROUTE：保留；"M/M/c"正名为 BPR 近似；Wardrop-MSA 加收敛判据。
- 观测器全套（EKF/Dual-EKF/PINN/PG-Mamba/TTA/ACI/在线 HI）：迁入 `solvers/estimation/`，全年栈强制接入。
- PG-Mamba 训练侧与 MLP/CNN/Transformer/PINN-Mamba 基线：不动，仅归位。

## 8. 已确诊缺陷核销表（重构必须逐项关闭）

| # | 缺陷 | 旧位置 | 核销方式 |
|---|---|---|---|
| 1 | 前 14 天日前场景含未来日，因果泄漏 | day_ahead_cvar_envelope.py:108 | 空池回退到"当日预测+参数化噪声"；测试断言 `max(hist_pool) < day_idx` |
| 2 | AC 审计指标名实不符、不查收敛 | ac.py:79 | 拆 `convergence_residual` / `ldf_ac_gap`；不收敛显式计数或报错 |
| 3 | 车队 SOC 不守恒（未服务到达也扣 SOC） | annual_coupled_env.py:471 | 按实际服务能量扣减；加能量守恒测试 |
| 4 | 跨日仅 SOH 连续，SOC/队列午夜重置 | annual_coupled_env.py:211-215 | 全状态跨日连续；如日初重置须为显式问题变体 |
| 5 | 日历老化 ×0.45、折寿 ×0.55 等无出处魔数 | annual_coupled_env.py:504,515 | 进 LedgerSpec 命名字段+标定依据 |
| 6 | Z>10 时 `server_idle_kw` 缩放遗漏 | zea_workload.py:102-116 | 修；加跨规模一致性测试 |
| 7 | PPO 截断动作 log_prob 有偏 | rolling_rl_agents.py:692 等 | 换 tanh-squashed 或截断修正 |
| 8 | 耗时统计混入环境步进 | rolling_benchmarks.py:385-392 | 策略推理与环境分开计时 |
| 9 | 显著性检验假设逐日独立 | rolling_benchmarks.py:301 | 块自助/季节分层 |
| 10 | 头条指标含 259 训练日 | run_energy_case_a.py | 头条用 106 天未见轨；365 天标注含训练日 |
| 11 | Case A 基线物理能力与 RL 不同（禁 V2G/无健康） | run_energy_case_a.py:63-68 | 补同配置基线；或明确改述为"现状运行方式 vs 所提系统" |
| 12 | 策略直读 env 真值（fleet_soc/cell_temp 等） | rolling_rl_agents.py:96+、network_family_solvers.py:328+ | 信息契约强制+lint |
| 13 | RL 教师与 EA 基线同参数族未披露 | network_family_solvers.py:299 | 同一 ParametricCausalPolicy 显式声明 |
| 14 | 经验池存投影前动作 | rolling_rl_agents.py:400-402 | 存 a_exec（见 5.2） |
| 15 | 数据门禁不覆盖全年 npz/manifest | annual_dataset.py:115 | 数据校验扩展到主数据集 |
| 16 | 主实验 SOH 观测直接用真值退化量 | annual_coupled_env.py:509 | P2 只接受 SohEstimate（机制性杜绝） |
| 17 | 双栈电池实现不一致（Dual-EKF 名不副实等） | 全年栈内联简化模型 | 单一 dynamics 实现+保真度档位 |
| 18 | ShieldedWarmSAC 训练/验证种子重叠 | sac_warm.py:98 vs :107 | 独立 val_seeds |
| 19 | "SOCP"实为 SLSQP；"M/M/c"实为 BPR；伪 MAPPO | distflow.py:324、traffic.py:64、rl/mappo.py | 正名或换实现 |
| 20 | 代码卫生：重复 import、重复元组、双 docstring、6 处 atan2 反解时钟 | rl/*、adaptive.py:66、solvers.py:257 | 迁移时统一清理 |

## 9. 实验协议（公平性硬约束）

1. 同一结果表内所有算法共享同一 `ProblemSpec`（含能力开关与信息结构）；
2. 基线不得被剥夺能力后与原方法同列对比；跨实例比较必须分行；
3. 内嵌式与投影式分组标注；护盾配置（含 λ）全组一致；
4. 训练/验证/测试严格分离（沿用 259 训练 / 106 未见划分精神）；头条结论只用未见轨；
5. 耗时报告分"纯策略推理"与"环境步进"两项；
6. 显著性：配对 Wilcoxon + 块自助 95% CI；
7. RL 报告护盾干预率（训练收敛证据）。

## 10. 执行阶段与验收

| 阶段 | 内容 | 验收 |
|---|---|---|
| Phase 0 冻结（0.5–1 天） | 旧栈打 tag；落盘 155 测试结果、Case A–D 数字、单站对照表 | 对拍参照就绪 |
| Phase 1 内核（2–3 天） | core 契约 + battery/flexibility/network 定义层 + 数据门禁扩展 | 同策略（规则法）新旧环境逐拍对拍一致（除预期变化项） |
| Phase 2 环境与护盾（2–3 天） | instance.py + 信息契约 + 护盾注入 + clone/snapshot | 架构 AST 测试通过；0 越限不变量；能量守恒；无 env 直读 lint |
| Phase 3 算法迁移（4–6 天） | 按 7.1→7.2→7.3→7.4；MILP 教师先于 RL | 每族过"规则/MILP/Oracle 三点对拍"；全量测试 -W error 通过 |
| Phase 4 实验协议（2 天） | ProblemSpec 矩阵化 Case A–D；同配置基线；统计修正 | 协议公平性审查通过 |
| Phase 5 复跑对齐（1–2 天+GPU 时间） | 重训 CVaR-SAC/GNN-MAPPO（3 种子）、重出图、回填数字 | 106 天未见轨结论成立 |

总工程量估算 **12–18 个工作日**（不含 GPU 训练墙钟）。

**风险预警**：修复基线不公平与信息泄漏后，旧头条数字（如 13.8% 降本）大概率变化。先在新环境复现旧成绩、再修缺陷，分离"迁移损失"与"修复影响"。对拍报告分两列管理："应一致项"（潮流/队列/账本）与"预期变化项"（SOC 轨迹等）。

## 11. 开工顺序

1. 评审第 6 节接口契约（SohEstimate / FlexBox / ProblemSpec / 四个 Protocol）——这是地基；
2. Phase 0 冻结；
3. Phase 1 内核动工。

旧栈在整个重构期间只读。任何对旧栈的修改需求，先回到本文档登记。

---

## 12. 评审修订记录（开工前已确认）

1. **护盾与 RL 经验池存储语义（修订第 5.2 节与缺陷 #14）**：采用标准内置护盾 MDP 语义（无偏做法 2）——经验池与 PPO 轨迹均存储策略原始动作 `a_raw`，环境执行投影后动作 `a_exec` 推进物理与记账，奖励为 `reward = -cost(a_exec) - λ · ||a_raw - a_exec||²`（`λ > 0` 消除零惩罚混叠），PPO / GNN-MAPPO 对 `a_raw` 计算精确 `tanh-squashed log_prob`，并在 `info` 中显式返回 `a_exec`、`intervention_norm` 与 `shield_triggered` 以便监控干预率收敛。
2. **绞杀者模式并行路径**：在独立 Git worktree（`../v2g-twin-refactor`，分支 `refactor/unified-arch`）中先以 `src/v2g_v2/` 构建新栈，保持旧 `src/v2g/` 完全只读并逐拍对拍（避免 `src/v2g/experiments/` 遮蔽旧 `src/v2g/experiments.py`）；全量算法迁移、20 项缺陷核销与对拍验收通过后，正式切换为 `src/v2g/` 并合并回 `master`。
3. **依赖与预测列口径**：零新增第三方求解器依赖——SLSQP 版正名为 `ExactDistFlowMILP`，场景树正名为 `ScenarioTreeStochMILP`；`annual_365d_zea.npz` 的 `ev_fc` 保留并在 manifest 中显式标注为合成预测误差代理（便于与旧基线对拍），另在数据契约中派生严格因果的前 7 日滑动 `pv_forecast_kw`（第 0–6 天用首日/历史滞后估计）。
4. **接口契约补全**：在 `core/problem` 中显式补充 `ServiceFlexBox`、`DayAheadEnvelope`、`ForecastWindow`、`GridObservation`、`Observation`（含整型时钟 `(day_idx, slot_idx, step_idx)` 消灭 `atan2` 反解）与 `DispatchAction`。

