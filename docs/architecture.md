# 架构说明

## 目标与边界

本仓库验证一条完整的 V2G 实验链：

```
ECM/EKF + PINN4SOH 观测 + 热模型 + 分档损伤
→ 离站可达健康柔性包络 → 聚合/安全层 → IEEE 33 节点
→ 规则 / MPC / 两阶段随机规划 / SAC
→ 备用激活、结算、跨日 SOH
```

包含：PINN 离线训练与 NumPy 推理、SAC（训练端 torch）、MPC、随机规划、
多节点注入、AC 复核、热模型与 4 s AGC 跟踪边界。不包含：在线 HI 提取、
真实车队、秒级频率支撑、多年寿命外推、三区独立控制。

## 分层与依赖方向

```
model.py        数据契约、电池/老化/热参数；不依赖任何模块
  ↑
twin.py         ECM、EKF、热模型、老化记账；只依赖 model
  ↑
flex.py         离站可达功率区间；只依赖 model + twin
  ↑
agg.py          柔性盒叠加、边际报价、缺口优先分摊；只依赖 flex
safety.py       功率—备用联合投影；纯函数
grid.py         LinDistFlow、多节点注入、并网区间；只依赖 data/
  ↑
env.py          唯一编排层：时钟、随机源、真值/估计、账本；依赖以上全部
  ↑
policy.py       规则/CEM，只读 ObsIndex
mpc.py          滚动时域 DP，只读观测与公开日曲线
stochastic.py   两阶段随机规划近似，只读观测与场景日曲线
sac.py          分布分量 SAC，训练端 torch；执行端输出 Action
agc.py          4 s 合成 AGC 与跟踪分析，独立于 15 min 经济调度
experiments.py  单日/多日/多种子/归因编排
__main__.py     参数解析、跑一天、写结果
```

物理模块不反向依赖环境和策略。策略执行时只拿到观测向量，不拿到
`env.states`、`env.fleet` 或真实 SOH。

## 文件职责

| 文件 | 职责 |
|---|---|
| `v2g/model.py` | `BatteryParams`（含热参数）、`AgingParams`、`EVSpec`、`EVState`、`TwinState`、`Action`、`make_fleet` |
| `v2g/twin.py` | ECM 推进、EKF、集总热模型、温度限功率、老化速率、储能换算 |
| `v2g/flex.py` | 反向递推离站最低储能、当前步功率上下界、柔性盒、可选 `p_max` |
| `v2g/agg.py` | 可行盒求和、缺口优先/老化价排序、功率分摊、备用空间、边际价 |
| `v2g/safety.py` | 三维动作到功率—备用联合可行集的精确投影 |
| `v2g/grid.py` | 33 节点 CSV、LinDistFlow、多节点注入、并网区间扫描 |
| `v2g/grid_ac.py` | AC 前推回代，用于复核 LinDistFlow 电压 |
| `v2g/data_check.py` | 默认环境列模式、行数、范围、列级溯源门禁 |
| `v2g/soh.py` | SOH 观测器（偏差/噪声与 PINN 会话）；控制器唯一入口 |
| `v2g/pinn.py` | PINN4SOH F 权重的 NumPy 推理 |
| `v2g/env.py` | 24 h 环境、观测、热/公开/多节点/跨日、安全层、结算、账本 |
| `v2g/policy.py` | 规则基线、CEM 线性策略 |
| `v2g/train.py` | CEM 采样—评估—精英更新 |
| `v2g/mpc.py` | 8 步能量网格 DP |
| `v2g/stochastic.py` | 场景加权 + CVaR 的两阶段近似 |
| `v2g/sac.py` | 分位数 critic、CVaR、老化预算拉格朗日、ReplayBuffer |
| `v2g/agc.py` | 4 s 合成 AGC 与车队跟踪误差 |
| `v2g/experiments.py` | 单日、多日、敏感性、多种子、PINN/MPC/SAC 编排 |
| `v2g/__main__.py` | 离线入口，支持 `--public/--thermal/--zones` |

## 单一来源（禁止第二套实现）

| 量 | 唯一来源 | 其他模块怎么用 |
|---|---|---|
| 额定能量 | `EVSpec.e_nom_kwh` | 通过 `ev.e_nom_kwh` 传入 |
| 当前储能 | `twin.energy_kwh` | flex/env 调用，不重写 `e_nom*h*z` |
| SOC/极化电压 | `twin.predict` | EKF 与真实推进共用 |
| 老化速率/价格 | `twin.aging_rate` | flex 取价、env 记账都调用它 |
| 温度限功率 | `twin.temperature_power_limit` | env 只调用 |
| 柔性上下界 | `flex.bounds` | agg/env 不重写反向递推 |
| 并网区间 | `grid.Case33.feasible_interval*` | env 只调用，不重写潮流 |
| 动作投影 | `safety.project_action` | env 唯一调用 |
| 观测下标 | `env.ObsIndex` | 策略和测试都用这一份 |
| 数据准入 | `data_check.validate_data` | 默认环境构造时唯一入口 |
| 老化参数 | `model.AgingParams` + `data/aging_fit.json` | `scripts/fit_aging.py` 生成 |
| SOH 估计 | `env.soh_observer` | flex/obs/EKF 只用 `env.h_est` |
| 控制区间 | `env._prepare` 的 `ctrl_lo/ctrl_hi` | 观测 `LO/HI` 唯一给出 |

约束：不保留旧接口、别名、兼容分支或 fallback；不在 `env` 里重写
`twin`/`flex`/`grid` 的公式；场景数据不能写成实测。

## 一步时序

0. 构造环境时先过 `data_check.validate_data`；不通过直接报错。
1. 环境按当前步计算各车柔性盒（`flex.flex_box`），可按温度降额。
2. 聚合器求和、排序、给出区间和边际价（`agg.aggregate`）。
3. 电网给出并网可行区间（默认单节点 `feasible_interval`；多节点取各节点
   单独扫描的交集），按步缓存。
4. 策略只读观测（含控制区间 `LO/HI`），输出 `Action(base, up, dn)`。
5. 安全层投影；离站临界区强制满充；空集抛 `DispatchConflict`。
6. AGC 激活备用，得到实际分区功率。
7. 分配器先保缺口再按老化价把功率分到车（`agg.allocate`）。
8. 每车推进 ECM/热模型、生成端电压量测、更新 EKF。
9. 按实际执行值结算电费、老化、备用和违约。
10. 重算潮流，生成下一时刻观测。
11. 重复 96 步；跨日由 `run_multiday` 保留 SOH/损伤。
