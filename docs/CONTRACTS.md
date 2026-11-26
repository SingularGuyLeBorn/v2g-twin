# B / T / G 三层统一接口契约

为了保证电池侧（B）、交通侧（T）、电网与调度侧（G）能够独立开发、独立出指标，并在合并阶段（D）无痛拼接，所有新增模块必须遵守 [contracts.py](file:///e:/papers/v2g-twin/v2g/contracts.py) 定义的边界契约。

## 1. 分层依赖原则

```
model.py / contracts.py        纯数据契约，不依赖上层模块
  ↑
twin.py / soh.py / pinn.py / calendar_aging.py / mamba_soh.py   (B 层)
traffic.py                                                      (T 层)
flex.py / agg.py / safety.py / grid.py / grid_ac.py             (G 物理层)
  ↑
env.py                         唯一编排层（保留默认 baseline 完全向后兼容）
  ↑
policy.py / mpc.py / stochastic.py / sac.py / rl_algos.py       (G 调度算法层)
experiments.py / scripts/*                                      (D 合并与归因)
```

## 2. 三层输入输出契约

| 层 | 核心职责 | 标准输入 | 标准输出 | 独立评估指标 |
|---|---|---|---|---|
| **B 层（电池）** | SOH 序列估计、日历老化、跨化学体系迁移 | 16 维充电 HI（单步或 $L$ 步序列）、循环号 `cycle`、`(SOC, T, age_days)` | `BatterySohEstimate`（`soh_est`、`uncertainty`、`marginal_aging_yuan_per_kwh`、`calendar_rate_pct_per_h`） | 电芯留出 MAPE/RMSE、跨体系迁移 MAPE、日历老化拟合 $R^2$ |
| **T 层（交通）** | 出行需求、站点排队、路网车流对电价/拥堵的反馈 | `TrafficRequest`（`n_ev`、`zone_buses`、电价曲线、站容） | `TrafficResponse`（标准 `List[EVSpec]` + 参与率、到站均值、停留均值、等待时长、最大排队、路网密度、拥堵指数） | 参与率变化、峰谷到站转移、平均排队等待（min）、Wardrop 均衡残差、CTM 路网密度 |
| **G 层（电网/调度）** | 多节点潮流安全、日前/日内联合调度与备用申报 | 22 维标准化观测 `ObsIndex`（含控制可行域 `LO/HI` 与边际老化价） | `Action(base_kw, up_kw, dn_kw)` 与 `GridDispatchSummary` | `reward`、`aging_cost`、`shortfall_kwh`、`CVaR`、电压越限 `v_min/v_max` |

## 3. 合并阶段（D）标准序列

```
B1 + T1 + G0  →  + B2 / B3  →  + T2  →  + T3  →  + G3  →  2×2 归因 + 消融 + 敏感性 + Pareto 前沿
```

1. **向后兼容约束**：`V2GEnv()` 默认参数（`traffic_layer="T0"`、`calendar_aging=False`）行为与原 baseline 100% 一致，所有 103 项既有测试必须零修改通过。
2. **单一来源约束**：所有物理量（额定容量 `ev.e_nom_kwh`、老化价格 `twin.aging_rate`、功率投影 `safety.project_action`）继续只保留一套公式。
