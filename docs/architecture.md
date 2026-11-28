# 架构说明

## 核心四段式闭环与模块职责

本仓库围绕电池数字孪生构建端到端 V2G 闭环实验链：

```text
[1. 电池孪生] 1-RC/2-RC ECM + Dual-EKF + 两节点热模型 + 析锂迟滞 + PINN / PG-Mamba / Continual-TTA+ACI + Arrhenius 日历老化
      ↓
[2. 柔性边界] 后向可达集柔性包络（Backward-Reachable Set）+ 动态 Conformal 出行护盾 + 分箱边际损伤定价 + 聚合/阻抗优先级
      ↓
[3. 入网调度] 耦合交通（T0–T3）+ IEEE 33 节点（LinDistFlow / SOCP-OPF / ADMM）+ 市场清算 + 规划 / 进化 / DRL / 特权 OPD 蒸馏
      ↓
[4. 安全反馈] 功率–备用联合投影 + 斜坡带宽限报 + 共址 BESS 高通分流 + 4 s PJM 绩效清算 + 跨日 SOH/内阻/热状态回写
```

## 依赖层级与防泄漏原则

策略执行器在闭环中仅通过 `env.ObsIndex` 读取观测与可行控制边界 `[LO, HI]`，严禁直接读取 `env.states`、`env.fleet` 或真实隐藏 SOH/异质性参数；唯一特权观测接口 `privileged_observation()` 仅用于训练期 **OPD（Privileged On-Policy Distillation）** 教师侧，学生部署仍严格遵守因果观测边界。

## 核心模块一览

| 文件 | 职责 |
|---|---|
| `src/v2g/core/contracts.py` | 电池/交通/电网跨层标准数据契约 |
| `src/v2g/core/model.py` | `BatteryParams`、`AgingParams`、`EVSpec`、`EVState`、`Action` 与车队构建 |
| `src/v2g/battery/twin.py` | 1-RC/2-RC 极化扩散、OCV 迟滞、Dual-EKF、双节点热模型、析锂延迟池与损伤核算 |
| `src/v2g/battery/pinn.py` | PINN4SOH F 网络 NumPy 推理 |
| `src/v2g/battery/mamba_soh.py` | 387 电芯时序 `PG-Mamba` 与 `Continual-TTA + ACI` 漂移在线适应 |
| `src/v2g/battery/calendar_aging.py` | Stanford Joule Decade Arrhenius 分亚组日历老化模型 |
| `src/v2g/battery/soh.py` | SOH 观测器统一入口（会话特征提取与状态演化） |
| `src/v2g/flexibility/flex.py` | 反向递推离站可达功率区间与动态 Conformal 出行护盾 |
| `src/v2g/flexibility/agg.py` | 柔性盒聚合、边际损伤定价、缺口优先与阻抗分选功率分摊 |
| `src/v2g/problem/safety.py` | 功率—备用联合投影与斜坡带宽限报截断 |
| `src/v2g/grid/distflow.py` / `src/v2g/grid/ac.py` | IEEE 33 节点 LinDistFlow、分支潮流 SOCP-OPF 与 AC 前推回代校验 |
| `src/v2g/traffic/traffic.py` | 双人群价格弹性到达、Wardrop 站点排队与 CTM 路段拥堵耦合 |
| `src/v2g/algorithms/market.py` | Stackelberg 动态零售电价与两阶段 DA–RT 风险对冲市场清算 |
| `src/v2g/problem/env.py` | 核心闭环编排环境（96 步/30 天、延迟注入、独立账本与 PJM 4 s 清算） |
| `src/v2g/algorithms/policy.py` / `src/v2g/algorithms/mpc.py` / `src/v2g/algorithms/stochastic.py` | 规则基线、CEM、8 步 DP-MPC 与场景加权两阶段随机规划 |
| `src/v2g/algorithms/solvers.py` | HiGHS MILP 系列（`Std`/`Rolling`/`DRO`/`ReserveMax`/`CausalAGC`）与真实物理天花板精化器 |
| `src/v2g/algorithms/heuristics.py` | 单/多目标启发式与进化算法（`PSO`/`GA`/`DE`/`SA`/`CMA-ES`/`SA-CMA-ES`/`Memetic-PSODE`/`NSGA-II`/`NSGA-III`） |
| `src/v2g/algorithms/sac.py` / `src/v2g/algorithms/rl/` | 分位数 CVaR SAC、`PPO`、`TD3`、`DDPG`、`QR-DQN`、`HRL`、`GRU-IQN`、`Guided-TD3`、`GNN-MAPPO` 与 `OPD` |
| `src/v2g/algorithms/distributed.py` | 同步/异步 `Gossip-ADMM` 多站分布式协调 |
| `src/v2g/algorithms/tuning.py` | 验证集高原逃逸监测与三集隔离自适应 HPO 引擎 |
| `src/v2g/problem/agc.py` | 4 s AGC 波形跟踪、快充 BESS 高通解耦与 PJM 复合绩效评分 |
| `src/v2g/experiments.py` / `src/v2g/core/data_check.py` | 批量消融/统计检验编排与数据溯源门禁 |
