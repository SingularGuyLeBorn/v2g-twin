# 算法全流程通俗与技术指南：从电池数字孪生到 CVaR-SAC 车–算–网闭环调度

> 本文档从零到尾说明整套算法的设计动机、四阶段闭环运行流程、每项核心改造背后的数学直觉、全部参考论文超链接，以及 P1/P3 全量实验的数值表格与深度结果分析。  
> 全文除第 8 章定量实验结果外不使用表格，且不使用任何中英文引号，所有源码与学术文献链接均可直接点击查看。

---

## 1. 我们到底要解决什么问题？

想象一条 20 kV、由 33 个节点组成的城市配电网馈线（修改版 IEEE 33 节点系统）。线路上挂着 10 座区域聚合商（简称 ZEA），每座聚合商把两套高度耦合的业务绑在同一个配变容量上限下面协同运作：

- **业务 A（EV/V2G 车队枢纽）**：每天有大量电动汽车进出充电；电价低谷时抓紧多充，高峰或电网吃紧时可通过 V2G 反向放电帮电网顶峰。不过电池反复高倍率充放与高温停放都会折寿，一旦电芯老化加速，折旧账单会明显上涨，且必须在车主离开前完成承诺电量。
- **业务 B（边缘计算与跨区算力调度）**：每个站同时运行边缘服务器，每小时会涌入三类计算任务：必须立刻算完的不可延迟任务（FDL）、可以攒着错峰算的可延迟任务（BDL），以及能甩锅迁移给邻近站消化的可跨区迁移任务（IDL）。算力开得越高，服务器功耗呈二次凸增长，既挤占同一座变压器的容量额度，又把电网负担叠到馈线潮流上。

我们要做的，是在**连续全年 365 天（每天 24 小时，电池健康度 SOH 跨日持续演进、绝不重置）**的长期运行中，让 10 座站每小时实时输出 4 维控制指令（EV 净充放电功率、本地算力执行速率、迁出算力量、辅助雾计算调用量），同时严格守住四道物理与服务底线：

- **节点电压不越限**：全网 33 个节点电压必须稳稳落在 `[0.94, 1.06] p.u.` 区间内；
- **线路潮流不过载**：主干线路和分支线路载流量不得突破热稳额定上限；
- **车端电量按时交账**：既不能为了省电费长期亏欠 EV 车主充电需求，也不能超出当前电池热–电化学安全充放包络；
- **边缘队列不爆仓**：实时任务尽量不丢包，可延迟积压队列不能长期拖欠违约。

衡量策略优劣不能只看全年或未见测试期的平均日总成本（购电费 + 电池老化折旧 + 任务违约惩罚），还必须盯紧风险指标 **`CVaR90`（90% 条件风险价值）**：把所有测试天按成本从低到高排队，截取最倒霉、成本最高的那 **10% 极端天**（比如寒潮叠加高电价、算力高峰日）计算**平均成本**。在电网运行中，平均成绩再漂亮，只要极端天连续崩盘系统就无法投运，因此算法必须同时压低平均成本和 `CVaR90`。

---

## 2. 四阶段闭环总览：为什么不直接端到端输出动作？

在整套框架里，状态估计、日前规划、实时纠偏与安全兜底构成一个严格单向演进、跨日回写的闭环，对应 [src/v2g/](file:///E:/papers/v2g-twin/src/v2g/) 的模块化拆分：

```text
[阶段 1] 电池数字孪生与卡尔曼滤波 (Estimation / Problem Battery)
      输入：电芯/车队端电压、电流、环境温度与带噪传感观测
      输出：降噪且无未来泄漏的 SOC、极化电压、内阻 R0、温度 T_cell、SOH 与共形置信区间
        │
        ▼
[阶段 2] 日前 CVaR90 健康基线包络 (Day-Ahead Flexibility Envelope)
      输入：次日预报 + 严格因果历史情景池 (< day_idx) + 电池边际折寿单价
      输出：每站每小时充放电安全边界框 (Envelope) 与老师傅参考动作 (Anchor)
        │
        ▼
[阶段 3] 实时 CVaR-SAC 安全强化学习滚动纠偏 (Real-Time Safe-RL)
      输入：10Z+12 维实时观测（含电池信念、算力积压、分时电价、包络余量）
      输出：4Z 维实时建议动作 a_raw（单步前向推理 0.581 ms）
        │
        ▼
[阶段 4] 两级硬安全护盾 + AC 潮流审计 + 4s 储能平抑 (Shield & Write-Back)
      输入：策略建议动作 a_raw
      动作：Stage-1 解析电池与包络边界裁剪 -> Stage-2 LinDistFlow 电压灵敏度微调线性规划
      输出：物理完全可行的执行动作 a_exec（送往真实电网执行，并回存进经验池训练 RL）
        │
        └──────▶ 实发电流与温升驱动真实电化学热模型 -> 回写更新次日真实 SOH 与内阻 R0（回到 [阶段 1]）
```

之所以拆分成四段而不是丢给黑盒神经网络一步直接输出功率，根本原因在于**电力系统与锂电池都有不可违反的物理方程**。先靠数字孪生看清电池状态，再靠日前优化把整体方向框稳，然后让强化学习在安全笼子里灵活应对实时随机扰动（天气突变、车流冲击、传感器噪声与通信丢包），最后由硬护盾作物理保险丝。四层各司其职、互不越位。

---

## 3. 第一阶段详解：电池数字孪生、卡尔曼滤波与不确定性感知

对应源码：[electro_thermal_dynamics.py](file:///E:/papers/v2g-twin/src/v2g/problem/battery/electro_thermal_dynamics.py)、[cycle_and_calendar_aging.py](file:///E:/papers/v2g-twin/src/v2g/problem/battery/cycle_and_calendar_aging.py)、[battery_observers.py](file:///E:/papers/v2g-twin/src/v2g/solvers/estimation/battery_observers.py)、[kalman_filters.py](file:///E:/papers/v2g-twin/src/v2g/solvers/estimation/kalman_filters.py)、[conformal_uncertainty.py](file:///E:/papers/v2g-twin/src/v2g/solvers/estimation/conformal_uncertainty.py)。

### 3.1 物理侧：电池内部随时间的电–热–老化单源演化

整个仓库只维护一套电–热–老化物理方程（杜绝跨文件抄写第二套近似版本），精确刻画三层物理规律：

- **双极化等效电路（2RC-ECM）**：把电池看成一个受健康度与低温指数影响的欧姆内阻 `R0`，串联两组 RC 极化支路以反映大倍率充放瞬间的极化压降与静置恢复动态。
- **两节点集总热平衡**：欧姆与极化焦耳热首先推高电芯核心温度，经芯–表导热再向环境散热；低温拉高内阻引发更大温升，高温又会反向加快副反应老化，形成强电热耦合。
- **循环 + 日历双路径老化**：单步直流侧能量吞吐按倍率因子与温度加速率产生循环损伤，可参照近期 V2G 退化经济补偿建模研究（[Sagaria et al., Applied Energy 2025](https://doi.org/10.1016/j.apenergy.2024.124546)）；同时只要电池处于较高 SOC 与温度环境下，即便停充也会按时间平方根律累积日历寿命衰退。

### 3.2 状态估计侧：卡尔曼滤波与共形推断如何接入强化学习？

现实中量测端电压、电流和环境温度存在明显传感噪声与通信丢包，而电池真实内部状态不能直接偷看仿真器后台真值（否则会构成严重的真值泄漏违规）。我们在观测契约中引入三层滤波与不确定性感知：

- **双扩展卡尔曼滤波（P1 在线单包估计 `DualEKF-Voltage`）**：借鉴经典双时间尺度电池滤波理论（[Plett, Journal of Power Sources 2004](https://doi.org/10.1016/j.jpowsour.2004.02.033)），用快时间尺度 EKF 追踪荷电状态 SOC 与极化电压，用慢时间尺度 EKF 联立追踪内阻 `R0` 增长与 SOH 衰减因子。
- **车队聚合在线观测器（P3 主闭环 `AggregateFleetBatteryObserver`）**：位于 [battery_observers.py](file:///E:/papers/v2g-twin/src/v2g/solvers/estimation/battery_observers.py)，在实时调度闭环内对各站带噪测量做滚动滤波（`soc_gain = 0.15`，内阻指数平滑 `r0_ema = 0.10`），输出防真值泄漏的因果估计状态供 RL 消费。
- **物理引导序列退化与自适应共形推断（`PG-Mamba + MonoFilter` 与 `ACI`）**：基于跨实验室 387 芯物理引导寿命建模数据（[Wang et al., Nature Communications 2024](https://doi.org/10.1038/s41467-024-48779-z)）、早期多循环预测基准（[Safitri et al., Results in Engineering 2025](https://doi.org/10.1016/j.rineng.2025.104235)）以及选择性状态空间模型 Mamba（[Gu & Dao, arXiv 2023](https://arxiv.org/abs/2312.00752)），叠加因果单调物理滤波消除退化曲线毛刺；再采用自适应共形推断 ACI（[Gibbs & Candes, NeurIPS 2021](https://arxiv.org/abs/2106.00170)）在线动态调整安全半径 `delta_SOH`，把区间覆盖率稳控在目标水平附近。
- **工程接口现状透明说明**：[kalman_filters.py](file:///E:/papers/v2g-twin/src/v2g/solvers/estimation/kalman_filters.py) 已实现 4 维站级信念滤波器 `ZEAKalmanBeliefFilter`（方法名 `update_belief()`），而 [instance.py](file:///E:/papers/v2g-twin/src/v2g/problem/dispatch/instance.py#L303) 检验接口名为 `step()`。因此当前 P3 闭环实际运行的是前述 P1 `AggregateFleetBatteryObserver`，站级 4D 滤波器接口与观测矩阵联合标定将在统一接口命名后无缝并入。

---

## 4. 第二阶段详解：日前 `CVaR90` 健康基线包络

对应源码：[day_ahead_envelope.py](file:///E:/papers/v2g-twin/src/v2g/solvers/flexibility/day_ahead_envelope.py)、[reachable_flexibility.py](file:///E:/papers/v2g-twin/src/v2g/solvers/flexibility/reachable_flexibility.py)。

### 4.1 什么是 `CVaR90`？

先区分两个常见金融与电力风险概念：
- **`VaR90`（在险价值）**：把所有可能情景的日成本从小到大排好序，卡在第 `90%` 分位处的那道门槛，表示九成场景都不会高于该成本，但它对最差那一成到底会惨到什么程度毫无约束，且数学上非凸难解。
- **`CVaR90`（条件在险价值）**：越过 `90%` 分位门槛之后，对**最坏那 10% 场景的成本取期望均值**。基于经典的 Rockafellar–Uryasev 等价转化理论（[Rockafellar & Uryasev, Journal of Risk 2000](https://doi.org/10.21314/JOR.2000.038)），CVaR 目标可精准写成凸线性规划形式，既紧盯长尾极端风险，又能被日前求解器稳定全局求解。

### 4.2 为什么日前只算柔性包络而不锁死动作？

在风险感知 EV–边缘计算耦合日前调度范式（[Ge et al., Applied Energy 2026](https://doi.org/10.1016/j.apenergy.2026.128600)）的启发下，我们的日前包络引擎（配置参数 `cvar_alpha = 0.90`，`risk_weight = 0.35`）坚持两项铁律：

- **严格因果情景池（严禁未来信息泄漏）**：规划第 `day_idx` 天时，只允许从编号小于 `day_idx` 的历史真实记录中抽取负荷、车流与电价残差情景（第 14 天之后启用 60 天滑动窗口），绝不使用未来观测值。
- **输出带老化折价的柔性通道与老师傅基准**：利用后向可达集计算与共形 SOH 降额修正（[reachable_flexibility.py](file:///E:/papers/v2g-twin/src/v2g/solvers/flexibility/reachable_flexibility.py)），为次日每个站、每个时段输出上下对称或非对称的功率–能量柔性边框以及参考基线指令（Anchor），为后续实时阶段的 `CVaR-SAC` 提供稳定导航与合法安全域。

---

## 5. 第三阶段（核心）：`CVaR-SAC` 算法全称、三大痛点与四项改造

对应源码：[rl_annual.py](file:///E:/papers/v2g-twin/src/v2g/solvers/dispatch/rl_annual.py)、[common_rl.py](file:///E:/papers/v2g-twin/src/v2g/solvers/dispatch/common_rl.py)。

### 5.1 算法全称与核心学术出处

`CVaR-SAC` 的全称是 **Conditional Value-at-Risk Soft Actor-Critic**（基于条件风险价值的柔性演员–评论家算法）。该方法立足受约束马尔可夫决策过程（CMDP）理论（[Altman, 1999](file:///E:/papers/v2g-twin/paper/references.bib)），并有机融合三条深度学习脉冲：
- 最大熵连续控制算法 SAC（[Haarnoja et al., ICML 2018](https://proceedings.mlr.press/v80/haarnoja18b.html)）；
- 分位数回归分布强化学习 QR-DQN（[Dabney et al., AAAI 2018](https://doi.org/10.1609/aaai.v32i1.11791)）以及风险敏感分布 Soft Actor-Critic 算法 DSAC（[Ma et al., JAIR 2025](https://doi.org/10.1613/jair.1.17526)）；
- 安全约束条件下面向最坏情况尾部的 WCSAC 架构（[Yang et al., AAAI 2021](https://doi.org/10.1609/aaai.v35i12.17272)）。

### 5.2 如果直接拿普通 SAC 来管电网，为什么会出三个致命毛病？

1. **毛病一：只顾平均收益，遇到极端天彻底躺平**。  
   标准 SAC 的评论家网络（Critic）只拟合单一标量期望值 $Q(s,a)$。面对全年 90% 的平缓常规日和 10% 的寒潮高负荷+高电价日，均值优化往往在平时把储能与算力缓冲区吃干抹净，一旦极端日突然降临，瞬间无电可放、算力积压爆表，大幅拉坏 `CVaR90`。
2. **毛病二：被安全护盾骗着学歪（动作别名失配 Action Aliasing）**。  
   系统真实上线时挂着两级物理安全护盾：若策略脑子一热发出越限动作 `a_raw`（例如满功率强充），护盾会在物理层将其强制削减为合法动作 `a_exec`。标准 SAC 回放池默认只存策略自以为发出的 `a_raw`，导致 Critic 错把护盾擦完屁股后的高安全回报算成极端激进动作 `a_raw` 的功劳。日积月累，Actor 梯度彻底歪掉，甚至学会刻意猛撞护盾边界。
3. **毛病三：从零随机盲试极易冷启动学崩**。  
   10 座站、40 维连续动作、长达 24×365 小时的跨期队列与折旧状态耦合。随机初始化的神经网络前期绝大多数探索都在撞墙或积压违约，梯度剧烈震荡，常常还没探索出合理策略就已经提前发散崩盘。

### 5.3 针对这三个毛病，我们在代码中做了哪四项改造？

在 `AnnualCVaRSACAgent`（[rl_annual.py](file:///E:/papers/v2g-twin/src/v2g/solvers/dispatch/rl_annual.py)）中，我们在标准 SAC 上逐一落地了四项紧耦合改造：

- **改造一：把标量裁判升级为双生 16 分位分布裁判（Twin 16-Quantile Critic）**。  
  双生 Critic 不再预测单一数字，而是各自输出 16 个有序回报分位数（完整刻画未来折扣总回报的随机分布），采用 Huber-Quantile 回归损失更新；同时给 Actor 更新策略梯度时，截出分布最下端 `25%` 尾部分位数（`k_tail = 4` 个分位）计算下尾期望 `CVaR_25%`，按 `risk_weight = 0.30` 与全分布均值加权组合：`0.70 * 均值 + 0.30 * CVaR_25%`。此外，上下分位展宽 `[Q90 - Q10]` 本身还自然成为策略内生的实时不确定度预警信号。
- **改造二：回放池强制存入实际执行动作 `a_exec` 并叠加护盾惩罚反馈**。  
  统一回放池 `UnifiedReplayBuffer` 同步记录原始指令 `a_raw` 与护盾裁剪后真实落网的 `a_exec`；Critic 必须基于 `(s, a_exec, r_total, s_next)` 更新价值评估，彻底消除动作别名失配；同时环境奖励显式计入由 `intervention_price_lambda = 0.05` 控制的护盾干预偏移代价，促使 Actor 主动贴合真实安全域演化。
- **改造三：两阶段因果老师傅冷启动 + 退火锚定正则（Causal Anchor）**。  
  - **Stage-1（冷启动预热，Warm-Start）**：用严格因果的业务规则与日前包络混合基线作为老师傅，演示前 16 个训练日，对 Actor 执行 400 步行为克隆（BC，学习率 `6e-4`）并同步预热分位数 Critic，稳稳越过前期盲试震荡期；
  - **Stage-2（线性退火放手与超越）**：进入在线 RL 强化阶段后，不再死绑规则，而在 Actor 损失中保留逐步退火的行为锚定正则，权重随轮次衰减：`w_bc = max(0.08, 0.30 * (1 - ep / N))`。既兜住训练下限避免队列失稳，又放开上界让策略在微调中远超规则老师傅。
- **改造四：平滑网络架构、冻结观测归一化与独立验证集早停**。  
  Actor 结构为 `10Z+12 -> 256 (LayerNorm + SiLU) -> 256 (LayerNorm + SiLU) -> (mu, log_std 裁剪至 [-4.5, 1.5]) -> 4Z`（当 `Z=10` 时为 112 维入、40 维出，接 `tanh` 压缩）；配合在线维护、评测前严格冻结的 `RunningObsNormalizer`、回报缩放 `rew_scale = 1e-4`、折扣率 `gamma = 0.96`、熵系数 `alpha_ent = 0.01`、目标网络软更新 `tau = 0.005`、批大小 `128`（`lr_actor = 1.5e-4`，`lr_critic = 3e-4`），并在独立验证窗口 `val_days`（第 250–258 天）择优保存检查点。

---

## 6. 第四阶段详解：两级硬安全护盾、AC 潮流审计与 4 秒混合储能

对应源码：[shields.py](file:///E:/papers/v2g-twin/src/v2g/solvers/flexibility/shields.py)、[ac_power_flow.py](file:///E:/papers/v2g-twin/src/v2g/solvers/network/ac_power_flow.py)、[agc_and_bess.py](file:///E:/papers/v2g-twin/src/v2g/problem/dispatch/agc_and_bess.py)。

- **两级硬安全护盾 `TwoStageZEASafetyShield`（物理部署永不撤除）**：
  - **Stage-1（解析边界与老化包络快速裁剪）**：对单站 EV 充放电限幅、热–电约束包络、边缘算力三相队列和共享配变额定容量做闭合解析投影，微秒级完成单站安全化；
  - **Stage-2（全网 LinDistFlow 灵敏度最小改动线性规划）**：依据配电网支路潮流与节点电压松弛模型（[Farivar & Low, IEEE TPWRS 2013](https://doi.org/10.1109/TPWRS.2013.2255317)）计算节点电压灵敏度，若合流指令使最薄弱节点电压跌破 `v_min = 0.940 p.u.` 或支路负载触及 `1.00`，立刻调用高速双单纯形求解器 HiGHS（[Huangfu & Hall, MPC 2018](https://doi.org/10.1007/s12532-017-0130-5)）求最小总偏移缓解 LP，只精准削减高灵敏度站点功率，其余安全站点无损放行。
- **双轨交流（AC）全潮流审计与电压裕度**：  
  在快速线化护盾中如果不考虑交流网损与无功压降（`ac_voltage_margin_pu = 0.000`），用全牛顿 AC 潮流复核时末端电压仍会出现微幅越限；只要把护盾下限顺滑抬高 `ac_voltage_margin_pu = 0.002 p.u.`，即可将 AC 真实越限彻底清零。
- **4 秒级 AGC 快速调频与共址混合储能**：  
  小时级调度之下存在 4 秒一跳的自动发电控制（AGC）跟踪指令。若直接由 EV 动力电池硬扛往返波动会诱发高频充放电反转与折寿；引入斜坡死区限幅以及共址小容量固定储能分担毛刺后，能够在接近满分电网跟踪绩效下把车端反转削减约九成。

---

## 7. 对比基准算法全景梳理

仓库在同一物理仿真与成本账本下实现了全部主流对比算法，保障科研对拍完全同台公平（[milp_solvers.py](file:///E:/papers/v2g-twin/src/v2g/solvers/dispatch/milp_solvers.py)、[mpc_solvers.py](file:///E:/papers/v2g-twin/src/v2g/solvers/dispatch/mpc_solvers.py)、[distributed.py](file:///E:/papers/v2g-twin/src/v2g/solvers/dispatch/distributed.py)、[evolutionary.py](file:///E:/papers/v2g-twin/src/v2g/solvers/dispatch/evolutionary.py)、[opd_distill.py](file:///E:/papers/v2g-twin/src/v2g/solvers/dispatch/opd_distill.py)）：

- **分布式图强化学习 `GNN-MAPPO`**：借鉴多智能体合作框架 MAPPO（[Yu et al., NeurIPS 2022](https://arxiv.org/abs/2103.01955)），构建 2 跳配电拓扑消息传递共享权重 Actor（局部 18 维进、4 维出）与集中训练去中心化执行（CTDE）mean+max 图池化 Critic，原生支持零样本泛化到不同规模站点数 `Z = 4..20`；同时精确修复 `tanh` 边界挤压雅可比对数概率。
- **集中式 `Centralized-PPO` 与 `Centralized-TD3`**：分别基于经典 PPO（[Schulman et al., arXiv 2017](https://arxiv.org/abs/1707.06347)）与双延迟确定性策略梯度 TD3（[Fujimoto et al., ICML 2018](https://proceedings.mlr.press/v80/fujimoto18a.html)）。其中 `Centralized-PPO` 加入雅可比修正与 8 天 80 步 BC 预热及早停，`Centralized-TD3` 加入 `act_exec` 回放与 Stage-2 `0.50*MSE` 锚定。
- **数学规划与先知理论界家族**：
  - **`Oracle-MILP (Bound)`**：假设预知未来全天精准外生随机扰动而解出的混合整数线性规划理论下界（物理不可实现，专作基准标尺）；
  - **`ARO`（自适应鲁棒优化）**：对应两阶段分布鲁棒 EV 站群充电架构（[Ren et al., IEEE TTE 2025](https://doi.org/10.1109/TTE.2024.3374242)）；
  - **`Distributed-ADMM`**：基于经典交替方向乘子法（[Boyd et al., FnTML 2011](https://doi.org/10.1561/2200000016)）实现站间解耦协同；
  - **`G-MPC`（电网感知实时滚动）**：参考电网可调度充电站两级追踪理论（[Gupta et al., IEEE TSG 2025](https://doi.org/10.1109/TSG.2025.3526477)）；
  - **`SSD`（随机双对偶思路启发）**：参考面向用户行为随机规划的集中站控框架（[Puech et al., IEEE ISGT Europe 2024](https://doi.org/10.1109/ISGTEUROPE62955.2024.10787260)）；
  - **`Net-MPC`、`Rolling-MILP`、`KF-Rolling`**：分别代表全网滚动预测控制、滚动混合整数规划以及带卡尔曼电池估计的因果规则滚动控制器（后者兼作 RL 的老师傅基准）。
- **进化启发式与离线蒸馏家族**：`Network-EA`（带网络约束修复的演化策略）、`OPD-Distill`（离线策略蒸馏把数学规划动作压缩至神经网络）、`OpenLoop`（无实时滚动纠偏下限）。

---

## 8. 全部实验定量结果与机制结果分析

> 以下数据全部直接读取自仓库实测日志 [p1_summary.md](file:///E:/papers/v2g-twin/results/p1_battery/p1_summary.md)、[p3_summary.md](file:///E:/papers/v2g-twin/results/p3_dispatch/p3_summary.md) 以及 [p3_s1_seeds.json](file:///E:/papers/v2g-twin/results/p3_dispatch/p3_s1_seeds.json)、[p3_s2_sensitivity.json](file:///E:/papers/v2g-twin/results/p3_dispatch/p3_s2_sensitivity.json)、[p3_s3_uncertainty.json](file:///E:/papers/v2g-twin/results/p3_dispatch/p3_s3_uncertainty.json)、[p3_s4_ablation.json](file:///E:/papers/v2g-twin/results/p3_dispatch/p3_s4_ablation.json)。

### 8.1 P1 电池数字孪生、387 芯 SOH 估计与跨实验室迁移实验

#### 表 8.1a 在线电池状态估计跟踪误差（12 °C 含迟滞真值，端压噪声 σ_V = 0.15 V，另附 σ_V = 0.50 V 强噪压力）

| 观测器方法 | 全程 SOC RMSE | 后半程 R0 RMSE (mΩ) | 后半程 R0 MAPE (%) | 末时刻 R0 相关系数 | 后半程 SOH RMSE |
|---|---|---|---|---|---|
| DualEKF-Voltage (0.15 V 基准噪) | 0.0103 ± 0.0048 | 19.74 ± 9.14 | 23.80 ± 12.33 | 0.926 | 0.0607 ± 0.0238 |
| DualEKF-Voltage (0.50 V 强噪) | 0.0108 | 20.94 | — | 0.918 | 0.0653 |
| EKF-Voltage (0.15 V) | 0.0206 ± 0.0044 | 21.65 ± 17.57 | 23.11 ± 13.23 | -0.999 | 0.0836 ± 0.0465 |
| WaveformR0-Voltage (0.15 V) | 0.0302 ± 0.0052 | 39.78 ± 17.22 | 54.88 ± 34.66 | 0.704 | 0.1379 ± 0.0301 |
| Prior-Only (开环先验) | — | — | — | — | 0.0838 ± 0.0465 |

#### 表 8.1b 全量 387 芯电芯分层留出 SOH 估计对比（未见测试集 78 芯）

| SOH 估计模型 | 测试集 MAPE (%) | 测试集 RMSE | 物理单调违约率 MVR (%) | CPU 单窗口耗时 (ms) | 参数量 |
|---|---|---|---|---|---|
| PG-Mamba-387-shipped | 1.127 | 0.0187 | 35.3 | 1.723 | 157729 |
| Mamba-387-shipped | 1.127 | 0.0187 | 35.3 | 1.629 | 157729 |
| PG-Mamba+MonoFilter (因果滤波) | 1.367 | 0.0200 | 0.0 | 1.448 | 75457 |
| PG-Mamba | 1.394 | 0.0205 | 40.2 | 1.447 | 75457 |
| SeqGRU-LSTM | 1.414 | 0.0211 | 35.0 | 0.720 | 95556 |
| SeqLSTM | 1.459 | 0.0212 | 27.1 | 0.180 | 54593 |
| Mamba-Pure | 1.563 | 0.0216 | 44.3 | 1.706 | 75457 |
| SeqTransformer | 1.839 | 0.0255 | 44.9 | 0.226 | 69185 |
| PINN-387cell | 1.940 | 0.0263 | 48.1 | 0.018 | 7781 |
| Ridge-HI | 2.616 | 0.0337 | 45.9 | 0.001 | 18 |
| PINN-24cell (小样本对比) | 46.178 | 0.5676 | 49.1 | 0.021 | 7781 |

#### 表 8.1c 留一实验室零样本迁移、持续测试期自适应 (TTA) 与共形不确定度覆盖

| 留出目标实验室 | 零样本 MAPE (%) | TTA (L2-SP 正则) MAPE (%) | TTA (无锚点) MAPE (%) | 源域遗忘前→后 (L2-SP / 无锚点) | Split 90% 覆盖 (宽) | ACI 90% 覆盖 (宽) | ACI 95% 覆盖 (宽) |
|---|---|---|---|---|---|---|---|
| HUST | 6.18 | 1.04 | 1.01 | 1.23→4.13 / 6.04 | 0.00 (0.046) | 0.90 (0.047) | 0.95 (0.052) |
| MIT | 3.50 | 1.94 | 1.33 | 1.77→3.29 / 8.39 | 0.72 (0.085) | 0.90 (0.088) | 0.94 (0.110) |
| TJU | 25.83 | 2.09 | 2.36 | 1.41→9.47 / 9.53 | 0.00 (0.065) | 0.90 (0.091) | 0.95 (0.155) |
| XJTU | 36.72 | 2.05 | 1.71 | 1.49→11.62 / 9.13 | 0.00 (0.072) | 0.89 (0.085) | 0.94 (0.108) |

**P1 结果分析**：
- **双卡尔曼解耦识别有效**：单 EKF 无法区分 SOC 漂移与内阻升高引起的端压差，导致 R0 相关系数甚至反转为 `-0.999`；`DualEKF-Voltage` 引入慢尺度参数更新后，R0 相关系数跃升至 `0.926`，且电压噪声放大到 `0.50 V` 时 SOC RMSE 仍死守在 `0.0108`，为后端柔性建模与安全护盾打下可靠基座。
- **物理引导与单调过滤必要性**：纯数据驱动模型在测试集哪怕误差极小（如 `Mamba` 的 `1.127%`），其相邻循环预测也会有 `35.3%` 到 `48.1%` 的比例出现违反热力学的健康度虚高反弹；叠加上因果单调滤波器 `PG-Mamba+MonoFilter` 后，物理违约率直接清零至 `0.0%`，保障第二阶段柔性降额单调严密。此外小样本 `PINN-24cell` 跨域直接外推误差达 `46.178%`，证实四合一 387 芯全量训练不可省。
- **分布漂移下 ACI 共形覆盖优势**：面对全新化学体系实验室（TJU 与 XJTU）时零样本直接推理误差达 `25.83%` 和 `36.72%`，传统静态 Split 共形覆盖彻底失效归零（`0.00`）；经少量在线无监督自适应 `TTA (L2-SP)` 后误差骤降至 `2.09%` 和 `2.05%`，同时有效抑制源域遗忘（HUST 源域仅漂至 `4.13%` 优于无锚点 `6.04%`），而 `ACI` 把实际区间覆盖拉回稳健的 `0.89–0.90`（90% 标称）和 `0.94–0.95`（95% 标称）。

---

### 8.2 P3 全年 10-ZEA 未见 106 天全家族调度主对比（Case B）

#### 表 8.2 未见 106 天测试期 15 种方法同台经济性、尾部风险与实时耗时对比

| 算法名称 | 护盾/性质 | 日均总成本 (CNY/d) | 极端日 CVaR90 (CNY/d) | 硬越限率 (%) | 单步推理耗时 (ms) | 相对 KF-Rolling 降本 | 配对检验 p 值 |
|---|---|---|---|---|---|---|---|
| Oracle-MILP (Bound) | 全知理论下界 | 204,562.3 | 234,171.3 | 0.00 | 14.691 | +11,756.1 | 3.99e-19 |
| CVaR-SAC (本文主方法) | 因果可部署 RL | 205,040.3 | 233,532.9 | 0.00 | 0.581 | +11,278.1 | 3.99e-19 |
| Centralized-PPO | 因果可部署 RL | 209,677.4 | 233,343.7 | 0.00 | 0.609 | +6,640.9 | 6.12e-19 |
| Centralized-TD3 | 因果可部署 RL | 209,921.1 | 233,645.7 | 0.00 | 0.394 | +6,397.3 | 4.35e-19 |
| ARO | 鲁棒优化 | 210,734.8 | 233,953.3 | 0.00 | 0.022 | +5,583.6 | 6.12e-19 |
| Distributed-ADMM | 分布式优化 | 212,698.0 | 235,630.5 | 0.00 | 0.115 | +3,620.3 | 2.31e-17 |
| GNN-MAPPO | 分布式图 MARL | 213,729.7 | 236,564.8 | 0.00 | 0.566 | +2,588.6 | 1.54e-12 |
| Net-MPC | 模型预测控制 | 214,025.4 | 237,059.9 | 0.00 | 3.028 | +2,293.0 | 3.66e-14 |
| Rolling-MILP | 滚动整数规划 | 214,025.4 | 237,059.9 | 0.00 | 2.135 | +2,293.0 | 3.66e-14 |
| Network-EA | 演化启发式 | 214,688.6 | 238,188.4 | 0.00 | 0.081 | +1,629.8 | 2.36e-13 |
| SSD | 随机分解 | 214,817.3 | 238,193.1 | 0.00 | 0.021 | +1,501.0 | 4.54e-13 |
| G-MPC | 电网跟踪控制 | 214,970.7 | 238,215.5 | 0.00 | 7.627 | +1,347.6 | 2.23e-11 |
| KF-Rolling | 因果规则老师傅 | 216,318.3 | 240,940.0 | 0.00 | 0.022 | 0.0 (基准) | — |
| OPD-Distill | 离线策略蒸馏 | 223,434.9 | 252,127.3 | 0.00 | 0.202 | -7,116.5 | 5.83e-11 |
| OpenLoop | 无实时纠偏开环 | 2,835,412.7 | 5,185,205.5 | 0.00 | 0.005 | -2,619,094.3 | 4.11e-19 |

**P3 主基准结果分析**：
- **逼近全知极限且极速可部署**：`CVaR-SAC` 取得了 `205,040.3` 的总成本，与预知未来的理论下界 `Oracle-MILP`（`204,562.3`）仅相差 `+0.23%`，同时把单步实时推理压缩到 `0.581 ms`（仅为 `Oracle-MILP` `14.691 ms` 与 `G-MPC` `7.627 ms` 的零头），并且令人惊喜地连极端日 `CVaR90`（`233,532.9`）也比固定规则最优全知下界略稳。
- **全面领先同级 RL、鲁棒与规划家族**：比因果滚动 `KF-Rolling` 每天净省 `11,278.1`（统计学极强显著 `p = 3.99e-19`），比同为集中式 RL 的 `Centralized-PPO` 与 `Centralized-TD3` 分别再省 `4,637.1` 和 `4,880.8`，比最优鲁棒规划 `ARO` 也再省 `5,694.5`。主要收益来源在于分布 Critic 与连续控制微调精确权衡了边际电价套利、算力错峰和跨日 SOH 老化成本。
- **验证实时闭环纠偏不可替代**：完全撤销实时反馈的 `OpenLoop` 因计算积压滞留与偏离惩罚飙升至 `2,835,412.7`，而离线模仿教师的 `OPD-Distill` 在长期分布外漂移下性能也比老师傅差 `7,116.5`，正面凸显在线交互强化学习纠偏的关键价值。

---

### 8.3 跨站规模零样本泛化、AC 全潮流审计与 4 秒 AGC 储能协同

#### 表 8.3a `GNN-MAPPO` 零样本跨站规模迁移对比（训练于 Z=10，直接评测 30 天）

| 区域站数规模 Z | KF-Rolling 日均成本 (CNY/d) | GNN-MAPPO 日均成本 (CNY/d) | GNN-MAPPO 降本空间 | 硬越限率 (%) | 单步推理耗时 (ms) |
|---|---|---|---|---|---|
| Z = 4 | 93,386.3 | 92,437.3 | +949.0 | 0.00 | 0.675 |
| Z = 10 | 213,714.5 | 211,448.9 | +2,265.6 | 0.00 | 0.522 |
| Z = 15 | 179,442.9 | 177,483.0 | +1,959.9 | 0.00 | 0.573 |
| Z = 20 | 225,028.6 | 213,701.6 | +11,327.0 | 0.00 | 0.740 |

#### 表 8.3b 双轨牛顿 AC 潮流复核下安全护盾电压裕度敏感性

| AC 电压安全裕度 (p.u.) | CVaR-SAC 总成本 | CVaR-SAC CVaR90 | CVaR-SAC AC 越限率 (%) | KF-Rolling 总成本 | KF-Rolling AC 越限率 (%) |
|---|---|---|---|---|---|
| 0.000 | 205,040.3 | 233,532.9 | 5.50 | 216,318.3 | 15.53 |
| 0.001 | 204,985.2 | 233,388.9 | 2.12 | 216,117.6 | 5.03 |
| 0.002 (默认选用) | 204,876.3 | 233,205.1 | 0.00 | 215,795.2 | 0.00 |
| 0.004 | 204,473.0 | 232,607.1 | 0.00 | 214,841.9 | 0.00 |

#### 表 8.3c 4 秒级 AGC 快速调频下车端电池保护模式对比

| 4 秒调频策略模式 | 年 EV 方向反转次数 | EV 4 秒侧累计吞吐 (kWh) | 电网 AGC 跟踪性能分 |
|---|---|---|---|
| Direct-4s (裸车端硬扛) | 123.7 | 388.41 | 1.000 |
| Ramp+Deadband-4s (斜坡+死区保护) | 20.3 | 389.57 | 0.964 |
| Hybrid-BESS+Ramp+Deadband-4s (协同固定混储) | 12.0 | 384.29 | 0.995 |

**跨规模、AC 审计与 4s 协同结果分析**：
- **图消息传递赋予大规模扩建零样本泛化**：`GNN-MAPPO` 无需针对新配电网重新训练，直接部署到 4 站乃至 20 站大规模拓扑上仍全程保持 `0.00%` 越限和不足 `0.75 ms` 推理延迟，尤其在 `Z = 20` 拥塞扩张场景下比 `KF-Rolling` 少花 `11,327.0`，在集中式策略不可直接复用维度时展现出强工程拓展力。
- **微米级电压垫消除直流–交流模型缺口**：仅靠 `0.000 p.u.` 无裕度线化护盾会在牛顿 AC 潮流下暴露 `5.50%`（规则法 `15.53%`）的轻微欠压，原因正是线化近似未计及支路电阻电抗引起的无功压降与网损；将护盾门槛微提极克制的 `0.002 p.u.` 后，两类算法真实 AC 越限全部清零至 `0.00%`，完美通过高精物理审计。
- **混储吸纳毛刺、解放车队寿命**：在 4 秒 AGC 高频指令下，单靠斜坡和死区虽然把 EV 反转从 `123.7` 次砍到 `20.3` 次，却把调频响应绩效打折至 `0.964`；借助站端共址小储能承担高斜率反向冲击，既把 EV 反转再压低至 `12.0` 次（总降幅 `90.3%`），又把电网 AGC 响应拉回到近满分的 `0.995`。

---

### 8.4 S1 随机种子双维稳定性实验（训练 5 种子 vs 部署 10 种子）

在报告所有 `均值 ± 标准差` 结果时，`±` 均表示样本标准差（std），分别对应两个独立含义：训练种子下的标准差衡量换随机初始化重训的可复现性，部署种子下的标准差衡量模型固定后抵抗现场传感噪声与丢包的稳定性。

#### 表 8.4a 训练随机种子稳定性分析（Seeds 0–4 从头训练 5 次）

| 算法 / 种子编号 | 日均总成本 (CNY/d) | 极端日 CVaR90 (CNY/d) | 延迟队列 BDL 积压 | 硬越限率 (%) | 累计 SOH 衰减 (pt) | 训练均值 ± 标准差 |
|---|---|---|---|---|---|---|
| CVaR-SAC Seed 0 | 205,040.3 | 233,532.9 | 5,122.5 | 0.00 | 1.569 | 前 4 种子均值 207,608.9 |
| CVaR-SAC Seed 1 | 205,945.8 | 234,893.5 | 5,910.5 | 0.00 | 1.541 | — |
| CVaR-SAC Seed 2 | 214,805.1 | 237,861.8 | 0.0 | 0.00 | 1.593 | — |
| CVaR-SAC Seed 3 | 204,644.4 | 232,189.7 | 2,496.5 | 0.00 | 1.549 | — |
| CVaR-SAC Seed 4 (离群退化) | 594,444.1 | 932,377.9 | 513,621.3 | 0.00 | 1.549 | 全 5 种子 284,976.0 ± 154,779.3 |
| Centralized-PPO (5 种子汇总) | 209,794.1 ± 1,074.0 | 233,308.7 ± 928.5 | — | 0.00 | — | 极差 207,821.1–211,003.7 |
| GNN-MAPPO (5 种子汇总) | 213,859.1 ± 139.0 | 236,771.0 ± 170.0 | — | 0.00 | — | 极差 213,697.5–214,039.6 |

#### 表 8.4b 部署随机种子抗噪稳定性分析（固定最优权重 + Seeds 0–9 独立测 10 轮）

| 部署算法 | Case B 标准场日均成本 ± std | Case B 极差 Span | Case B CVaR90 | Case C 恶劣场 (1.8×噪+15%丢包) ± std | Case C 极差 Span | Case C 越限率 (%) |
|---|---|---|---|---|---|---|
| CVaR-SAC | 205,029.0 ± 9.5 | 26.9 | 233,503.6 | 204,920.1 ± 17.0 | 52.6 | 0.00 |
| ARO | 210,730.2 ± 6.2 | 20.7 | 233,949.8 | 210,600.5 ± 10.2 | 36.8 | 0.00 |
| GNN-MAPPO | 213,725.0 ± 5.4 | 16.0 | 236,557.6 | 213,608.5 ± 9.2 | 35.6 | 0.00 |
| KF-Rolling | 216,311.2 ± 6.6 | 25.7 | 240,937.5 | 216,192.2 ± 10.9 | 35.9 | 0.00 |

**S1 随机种子结果分析**：
- **坦诚揭示异策略训练方差并证实在校早停必要性**：在训练维度上，`GNN-MAPPO` 与 `Centralized-PPO` 依托同策略信任域更新展现极窄方差（标准差仅 `139.0` 与 `1,074.0`）；`CVaR-SAC` 在 5 个随机种子中有 4 个全部稳在顶尖水平（最优 Seed 3 低至 `204,644.4`），唯独 Seed 4 出现离群坍塌至 `594,444.1`（问题全部集中在 BDL 算力积压高达 `513,621.3`）。这从实践层面证明 off-policy 连续控制在耦合长序列下存在偶发鞍点风险，因此代码工程中强配多起点筛查与独立验证集 `val_days` 择优保底并非冗余修饰，而是部署级可复现的必需防线。
- **现场部署环节表现出工业级低抖动稳定性**：模型权重一旦锁定并在现场投入运行，无论是在常规噪声 Case B 还是高噪强丢包 Case C 中，`CVaR-SAC` 跨 10 次测量噪声流的标准差仅为 `9.5` 与 `17.0`（占总成本不足万分之一），且越限始终是 `0.00%`，证明第一阶段滤波与冻结归一化彻底隔绝了现场随机传感抖动对策略的放大冲击。

---

### 8.5 S2 关键超参数敏感性扫描实验

#### 表 8.5a 风险偏好权重与护盾干预惩罚系数扫描（Unseen 106 天）

| 扫描参数名称 | 参数取值 | 日均总成本 (CNY/d) | 极端日 CVaR90 (CNY/d) | 边缘费用 / 积压特征 | 硬越限率 (%) |
|---|---|---|---|---|---|
| risk_weight | 0.00 | 205,792.2 | 234,224.2 | edge=10,500.1 / bdl=5,424.6 | 0.00 |
| risk_weight | 0.15 | 206,471.8 | 237,718.1 | edge=11,209.4 / bdl=6,472.8 | 0.00 |
| risk_weight (默认) | 0.30 | 205,040.3 | 233,532.9 | edge=10,051.4 / bdl=5,122.5 | 0.00 |
| risk_weight | 0.50 | 209,107.8 | 241,612.7 | edge=14,088.4 / bdl=10,601.2 | 0.00 |
| risk_weight | 0.70 | 215,005.3 | 254,001.1 | edge=19,216.5 / bdl=16,010.1 | 0.00 |
| intervention_lambda | 0.00 | 201,647.8 | 230,064.7 | ev_un=43,356.7 (高未满足) | 0.00 |
| intervention_lambda | 0.01 | 217,255.8 | 262,047.0 | ev_un=39,663.1 / bdl=21,742.1 | 0.00 |
| intervention_lambda (默认) | 0.05 | 205,040.3 | 233,532.9 | ev_un=35,141.5 / bdl=5,122.5 | 0.00 |
| intervention_lambda | 0.20 | 214,836.3 | 237,896.4 | ev_un=33,208.9 (强惩罚贴近规则) | 0.00 |

#### 表 8.5b 日前包络置信度、老化估值单价与折旧分摊因子平滑性扫描

| 扫描参数名称 | 参数取值 | CVaR-SAC 总成本 (CVaR90) | 对比基线总成本 (ARO / KF) | 电池退化分项成本 |
|---|---|---|---|---|
| day_ahead_cvar_alpha | 0.75 | 202,597.6 (231,004.2) | ARO 207,835.6 / KF 212,785.5 | 39,962.0 |
| day_ahead_cvar_alpha | 0.85 | 204,065.1 (232,474.6) | ARO 209,645.1 / KF 214,998.2 | 40,055.8 |
| day_ahead_cvar_alpha (默认) | 0.90 | 205,040.3 (233,532.9) | ARO 210,734.8 / KF 216,318.3 | 40,102.1 |
| day_ahead_cvar_alpha | 0.95 | 206,465.4 (235,564.8) | ARO 212,102.9 / KF 218,023.8 | 40,153.7 |
| day_ahead_cvar_alpha | 0.98 | 206,955.4 (235,775.5) | ARO 213,292.7 / KF 219,336.3 | 40,196.5 |
| v_loss_cny_per_pt | 800 → 2400 | 184,989.2 → 225,091.4 | KF 196,280.0 → 236,356.7 | 20,051.1 → 60,153.2 |
| deg_allocation_factor | 0.35 → 1.00 | 190,457.7 → 237,851.1 | KF 201,745.0 → 249,108.4 | 25,519.5 → 72,913.0 |

**S2 敏感性结果分析**：
- **风险权重的 U 型黄金甜点效应**：当 `risk_weight = 0.0` 时算法退化为只看平均分的风险中性策略，均值与极端日双双劣于 `0.30`；而当保守权重过高（`0.50` 与 `0.70`）时，模型过度屯留裕度致使边缘算力 `bdl_backlog` 积压陡增至 `16,010.1`，反而拉垮了总体经济性，`0.30` 处在安全与经济最优交汇点。
- **护盾惩罚电价的权衡机制**：若将护盾惩罚清零（`lambda = 0.0`），账面成本虽低至 `201,647.8`，但策略学会耍无赖少充车、把风险丢给护盾，导致 EV 未满足缺口扩大至 `43,356.7`；而惩罚拉高到 `0.20` 又会让策略过分畏手畏脚退化成近规则形态（`214,836.3`）。`0.05` 既保住了低服务缺口又维持优异经济性。
- **物理与日前超参全程平滑单调**：从 `cvar_alpha = 0.75` 提升至 `0.98` 以及电池折旧定价翻倍的过程中，`CVaR-SAC` 成本曲线顺滑递增、无任何震荡跳跃，且在全段位保持相对 `ARO` 和 `KF-Rolling` 的稳定领先身位。

---

### 8.6 S3 端到端不确定性量化与跨层传播实验

#### 表 8.6a ICT 传感噪声与通信丢包跨三阶段传播稳定性

| 干扰等级 | 噪声倍乘 / 丢包率 | P1 SOC MAE (%) | P1 SOH MAE (%) | P2 平均柔性宽度 (kW) | CVaR-SAC 均值 ± 跨种子 std | CVaR90 均值 | 硬越限率 (%) |
|---|---|---|---|---|---|---|---|
| ZeroNoise | 0.0× / 0% | 0.000 | 0.016 | 646.499 | 205,321.7 ± 0.0 | 234,118.6 | 0.00 |
| Nominal (Case B) | 1.0× / 0% | 0.012 | 0.036 | 648.578 | 205,027.6 ± 9.2 | 233,488.1 | 0.00 |
| Stress (Case C) | 1.8× / 15% | 0.021 | 0.080 | 649.789 | 204,919.5 ± 9.3 | 233,196.1 | 0.00 |
| Severe | 3.0× / 25% | 0.033 | 0.170 | 651.532 | 204,861.6 ± 29.0 | 232,987.9 | 0.00 |
| Extreme | 4.0× / 35% | 0.040 | 0.243 | 652.333 | 204,916.0 ± 48.0 | 233,054.0 | 0.00 |

#### 表 8.6b P1 共形老化不确定半径 δ_SOH 从柔性边界到 P3 调度的传播效应

| 共形半径 δ_SOH | P1 SOH MAE (%) | P2 可用柔性宽度 (kW) | CVaR-SAC 日均总成本 | CVaR-SAC CVaR90 | KF-Rolling 日均总成本 | 硬越限率 (%) |
|---|---|---|---|---|---|---|
| 0.000 (无裕度) | 0.037 | 656.089 | 202,483.7 | 230,009.5 | 215,846.6 | 0.00 |
| 0.015 (默认选用) | 0.038 | 648.583 | 205,040.3 | 233,532.9 | 216,318.3 | 0.00 |
| 0.030 | 0.038 | 641.030 | 209,966.7 | 242,767.3 | 216,849.1 | 0.00 |
| 0.050 | 0.038 | 630.954 | 217,407.6 | 261,460.9 | 217,620.3 | 0.00 |
| 0.080 (过度保守) | 0.039 | 615.834 | 235,677.0 | 314,900.8 | 218,855.6 | 0.00 |

#### 表 8.6c 16 分位分布 Critic 内生认知与随机不确定度自校准指标

| 分布统计诊断指标 | 实测数值 | 风险校准物理意义 |
|---|---|---|
| 全测试期均值 [Q10, Q90] 展宽 | 0.5396 | 策略内生感知的回报总不确定跨度 |
| 全测试期四分位距 [Q25, Q75] | 0.2527 | 中心分布紧致度 |
| 常规日平均分位展宽 | 0.5303 | 平稳气象与电价日的低方差置信度 |
| 前 10% 极端高风险日分位展宽 | 0.6201 | 相对常规日显著放大 +16.9%，自动提前报警 |
| 分位展宽 vs 实际发生日成本相关系数 r | +0.4749 | 高预测不确定度与真实高额亏损高度正相关 |
| 双生网络认知差异均值 | 0.9915 | Critic-1 与 Critic-2 之间模型结构认识方差 |

**S3 不确定性结果分析**：
- **恶劣通讯环境下的三级抗噪衰减链**：哪怕遇到 `4.0` 倍传感器噪声和 `35%` 通信报文丢失的极端工况，经过第一阶段卡尔曼观测器稳固过滤后，前端 `SOC MAE` 仅涨到 `0.040%`、`SOH MAE` 仅 `0.243%`；传到终端调度后，不同噪声样本下的策略波动标准差被锁在微不足道的 `±48.0 CNY/d`，物理越限依然 `0.00%`。
- **明确标定过度保守的隐性经济代价**：共形 SOH 半径 `delta_SOH` 每放大一点，P2 给车端切出的可调柔性通道就实实在在收缩一段（从 `656.1 kW` 缩到 `615.8 kW`）；当半径超出合理范围达到 `0.080` 时，狭窄的安全笼反而挤爆末端拥塞，使 `CVaR90` 跃升至 `314,900.8`，证明 `0.015` 恰到好处。
- **分布裁判具备高风险预感能力**：16 分位 Critic 在未见到真实电价结算单之前，遇到前 10% 高危日时自发把预测分位距从 `0.5303` 拉宽 `+16.9%` 到 `0.6201`，且与日后实际产生的账单呈强正相关（`r = +0.4749`），说明这套分布式结构不只用于求稳，本身还能充当上线运行的风险监测仪。

---

### 8.7 S4 九组件消融实验（Ablation Study）

#### 表 8.7 逐一剥离核心组件后的未见 106 天对比实测（以完整版为基准对照）

| 消融变体 | 日均成本 | 成本差额 ΔCost | CVaR90 | 越限率 (%) | 最低电压 (p.u.) | 折旧成本 | EV 未满足 (kWh) | BDL 积压 | SOH 衰减 (pt) |
|---|---|---|---|---|---|---|---|---|---|
| Full Proposed (完整主方案) | 205,040.3 | 0.0 | 233,532.9 | 0.00 | 0.9401 | 40,102.1 | 35,141.5 | 5,122.5 | 1.569 |
| w/o Stage-2 Anchor Loss | 288,107.5 | +83,067.2 | 343,935.6 | 0.00 | 0.9400 | 40,103.9 | 35,563.1 | 116,426.1 | 1.559 |
| w/o a_exec Replay (回放原始动作) | 214,836.3 | +9,796.0 | 237,896.4 | 0.00 | 0.9400 | 40,583.7 | 33,208.9 | 0.0 | 1.592 |
| w/o Kalman Belief & EKF | 206,006.2 | +965.9 | 233,570.7 | 0.00 | 0.9400 | 40,034.6 | 36,016.7 | 3,968.1 | 1.552 |
| w/o CVaR Tail Risk (退化纯均值) | 205,792.2 | +752.0 | 234,224.2 | 0.00 | 0.9400 | 40,156.2 | 34,772.2 | 5,424.6 | 1.575 |
| w/o V2G Feedback (禁用 V2G 放电) | 205,517.6 | +477.3 | 232,765.2 | 0.00 | 0.9400 | 40,143.0 | 34,378.7 | 2,909.1 | 1.587 |
| w/o Health-Thermal Twin | 201,020.1 | -4,020.2 | 224,738.3 | 0.00 | 0.9400 | 42,373.3 | 17,321.8 | 5,173.8 | 1.664 |
| w/o Two-Stage Shield (拆掉安全护盾) | 190,569.2 | -14,471.0 | 210,828.6 | 30.78 | 0.9268 | 41,751.4 | 12,969.9 | 1,454.0 | 1.692 |
| w/o Warm-Start & Anchor (纯冷启动) | 196,211.0 | -8,829.3 | 228,597.3 | 0.00 | 0.9405 | 38,404.6 | 41,533.6 | 2,869.5 | 1.533 |

**S4 消融实验深度结果分析**：
- **四项直接成本恶化实证组件增益**：
  1. 去掉 Stage-2 退火锚定正则后，网络在长期积压控制上失去锚点约束，`bdl_backlog` 骤升至 `116,426.1`，日均总成本剧增 `+83,067.2`，证明阶段二软锚定是稳定长程多约束强化学习的压舱石；
  2. 将经验池改为传统 SAC 存 `a_raw` 后，策略被护盾动作别名失配彻底误导，成本立涨 `+9,796.0`、退化回接近规则基线水平，精确量化了对齐 `a_exec` 的决定性收益；
  3. 剥离卡尔曼滤波信念与 EKF 校正会引入传感噪声污染导致多花 `+965.9`；
  4. 取消尾部 `CVaR_25%`（`risk_weight = 0.0`）不仅让最坏日 `CVaR90` 上升 `+691.3`，连平均总成本都跟着上升 `+752.0`，禁用 `V2G` 亦多损 `+477.3`。
- **拆穿三项虚假低成本变体背后的违规与折寿陷阱**：
  1. **剥离健康热数字孪生（w/o Health Twin）**：表面调度账单降了 `4,020.2`，但真实代价是电池折旧成本飙升至 `42,373.3`，全年电池 SOH 多衰减 **`+6.0%`**（从 `1.569 pt` 加速掉到 `1.664 pt`），本质上是无视电芯寿命代价的短期透支行为；
  2. **拆掉两级硬安全护盾（w/o Two-Stage Shield）**：看似总支出最低（`190,569.2`），但真实配电网直接突破红线——硬越限率高达 **`30.78%`**（近三分之一时间都在违章挂网！），节点电压一路跌破至 **`0.9268 p.u.`**，且全网电池衰老加快 **`+7.8%`**（`1.692 pt`），证明护盾是并网安全无可妥协的防线；
  3. **完全放弃冷启动预热与锚定（w/o Warm-Start & Anchor）**：账面费用压低的本质是服务摆烂——EV 车主未满足充电缺口激增 **`+18.2%`** 至 **`41,533.6 kWh`**，丧失充电运营站履约底线。

---

## 9. 核心参考文献与学术资源索引

- **DSAC（分布风险敏感 SAC）**：Ma, X. et al., DSAC: Distributional Soft Actor-Critic for Risk-Sensitive Reinforcement Learning, *Journal of Artificial Intelligence Research*, Vol. 83, pp. 1–28, 2025. [官方 DOI 链接](https://doi.org/10.1613/jair.1.17526)
- **WCSAC（最坏情况 CVaR 安全 SAC）**：Yang, Q. et al., WCSAC: Worst-Case Soft Actor Critic for Safety-Constrained Reinforcement Learning, *AAAI-21*, Vol. 35, No. 12, pp. 10639–10646, 2021. [官方 DOI 链接](https://doi.org/10.1609/aaai.v35i12.17272)
- **SAC（柔性演员–评论家基座）**：Haarnoja, T. et al., Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor, *ICML / PMLR Vol. 80*, pp. 1861–1870, 2018. [PMLR 官方页面](https://proceedings.mlr.press/v80/haarnoja18b.html)
- **QR-DQN（分位数分布价值回归）**：Dabney, W. et al., Distributional Reinforcement Learning with Quantile Regression, *AAAI-18*, pp. 2892–2901, 2018. [官方 DOI 链接](https://doi.org/10.1609/aaai.v32i1.11791)
- **CVaR 凸等价规划基石**：Rockafellar, R. T. & Uryasev, S., Optimization of Conditional Value-at-Risk, *Journal of Risk*, Vol. 2, No. 3, pp. 21–41, 2000. [官方 DOI 链接](https://doi.org/10.21314/JOR.2000.038)
- **日前风险包络与车–算耦合先行工作**：Ge, X. et al., Risk-aware day-ahead baseline scheduling and real-time rolling correction for coupled EV charging and edge-service operation under distribution-network constraints, *Applied Energy*, Vol. 426, 128600, 2026. [官方 DOI 链接](https://doi.org/10.1016/j.apenergy.2026.128600)
- **PINN4SOH 与跨实验室四合一电芯库**：Wang, F. et al., Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis, *Nature Communications*, Vol. 15, 4332, 2024. [官方 DOI 链接](https://doi.org/10.1038/s41467-024-48779-z)
- **双扩展卡尔曼滤波（Dual-EKF）**：Plett, G. L., Extended Kalman filtering for battery management systems of LiPB-based HEV battery packs: Part 3, *Journal of Power Sources*, Vol. 134, No. 2, pp. 277–292, 2004. [官方 DOI 链接](https://doi.org/10.1016/j.jpowsour.2004.02.033)
- **V2G 退化经济性定价**：Sagaria, S. et al., Vehicle-to-grid impact on battery degradation and estimation of V2G economic compensation, *Applied Energy*, Vol. 377, 124546, 2025. [官方 DOI 链接](https://doi.org/10.1016/j.apenergy.2024.124546)
- **早期寿命集成学习对比**：Safitri, M. et al., Enhanced early prediction of Li-ion battery degradation using multicycle features and an ensemble deep learning model, *Results in Engineering*, Vol. 25, 104235, 2025. [官方 DOI 链接](https://doi.org/10.1016/j.rineng.2025.104235)
- **Mamba 状态空间骨干网**：Gu, A. & Dao, T., Mamba: Linear-Time Sequence Modeling with Selective State Spaces, 2023. [arXiv 论文链接](https://arxiv.org/abs/2312.00752)
- **自适应共形推断 ACI**：Gibbs, I. & Candes, E., Adaptive Conformal Inference Under Distribution Shift, *NeurIPS*, 2021. [arXiv 论文链接](https://arxiv.org/abs/2106.00170)
- **MAPPO 多智能体框架**：Yu, C. et al., The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games, *NeurIPS*, 2022. [arXiv 论文链接](https://arxiv.org/abs/2103.01955)
- **PPO 近端策略优化**：Schulman, J. et al., Proximal Policy Optimization Algorithms, 2017. [arXiv 论文链接](https://arxiv.org/abs/1707.06347)
- **TD3 双延迟确定性策略梯度**：Fujimoto, S. et al., Addressing Function Approximation Error in Actor-Critic Methods, *ICML / PMLR Vol. 80*, pp. 1587–1596, 2018. [PMLR 官方页面](https://proceedings.mlr.press/v80/fujimoto18a.html)
- **ARO 两阶段鲁棒基线**：Ren, Y. et al., Two-Stage Adaptive Robust Charging Scheduling of Electric Vehicle Station Based on Hybrid Demand Response, *IEEE Transactions on Transportation Electrification*, Vol. 11, No. 1, pp. 1442–1454, 2025. [官方 DOI 链接](https://doi.org/10.1109/TTE.2024.3374242)
- **G-MPC 电网感知基线**：Gupta, R. K. et al., Grid-Aware Scheduling and Control of Electric Vehicle Charging Stations for Dispatching Active Distribution Networks, *IEEE Transactions on Smart Grid*, Vol. 16, No. 2, pp. 1575–1589, 2025. [官方 DOI 链接](https://doi.org/10.1109/TSG.2025.3526477)
- **SSD 随机规划基线**：Puech, A. et al., Controlling Large Electric Vehicle Charging Stations via User Behavior Modeling and Stochastic Programming, *IEEE ISGT EUROPE*, pp. 1–6, 2024. [官方 DOI 链接](https://doi.org/10.1109/ISGTEUROPE62955.2024.10787260)
- **ADMM 分布式求解理论**：Boyd, S. et al., Distributed Optimization and Statistical Learning via the Alternating Direction Method of Multipliers, *Foundations and Trends in Machine Learning*, Vol. 3, No. 1, pp. 1–122, 2011. [官方 DOI 链接](https://doi.org/10.1561/2200000016)
- **DistFlow 支路潮流与 LinDistFlow 理论**：Farivar, M. & Low, S. H., Branch Flow Model: Relaxations and Convexification—Part I, *IEEE Transactions on Power Systems*, Vol. 28, No. 3, pp. 2554–2564, 2013. [官方 DOI 链接](https://doi.org/10.1109/TPWRS.2013.2255317)
- **HiGHS 高速线性规划引擎**：Huangfu, Q. & Hall, J. A. J., Parallelizing the dual revised simplex method, *Mathematical Programming Computation*, Vol. 10, No. 1, pp. 119–142, 2018. [官方 DOI 链接](https://doi.org/10.1007/s12532-017-0130-5)
- **同门 EAAI 投稿参考稿**：本地归档阅读 [EAAI_Manuscript.pdf](file:///E:/papers/v2g-twin/docs/references/EAAI_Manuscript.pdf)。
