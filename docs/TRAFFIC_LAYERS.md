# T 层：交通-电力双向耦合阶梯（T0 – T3 与 Imp-7）

本模块实现 [TrafficLayerProtocol](file:///e:/papers/v2g-twin/v2g/contracts.py)，代码位于 [v2g/traffic.py](file:///e:/papers/v2g-twin/v2g/traffic.py)，评测脚本为 [scripts/run_traffic_layers.py](file:///e:/papers/v2g-twin/scripts/run_traffic_layers.py)。

## 1. 为什么不能简单假设“电价高了所有车主都推迟来”？（Imp-7 设计动机）

在工作地/园区场景中，如果直接把全部车辆的物理到达时刻随电价后移，会违背**刚性通勤约束**（上班族不会因为上午电价贵而上班迟到）。为此，**Imp-7** 在 T1 起将车队显式拆分为**双人群行为耦合模型**：

1. **刚性通勤车（约 65%）**：
   - 到公司/离开公司时刻刚性不变；
   - 电价高时通过 Logit 选择**延迟插枪启充步数 `plug_delay_steps`**（预约平谷或光伏时段再启动充电）或下调参与 V2G 的意愿。
2. **弹性社会/营运车（约 35%）**：
   - 出行时段与目标充电站均可迁移；
   - 电价/排队成本高时，可直接把充电行程平移到低价窗口，或在 T2/T3 中切换至综合成本更低的充电站。

---

## 2. T0 – T3 阶梯定义

| 层级 | 交通建模机制 | 输入信号 | 独立交通指标 |
|---|---|---|---|
| **T0** | 静态随机到站抽样（Baseline） | `n_ev, seed` | `participation=1.0`，`wait=0 min` |
| **T1** | 双人群 Logit 价格/拥堵弹性反馈（**Imp-7**） | 分时电价、站内负载率 | 参与率、高价弹性降幅、启充时刻迁移、排队等待 |
| **T2** | 多站 M/M/c 凸近似排队 + MSA Wardrop 用户均衡 | 多节点 `(6, 18, 30)` 节点电价、站容、路程 | 各站分流比例 `bus_shares`、均衡等待时长、最大排队 |
| **T3** | Daganzo CTM（LWR 元胞传输模型，1 min 子步）路网交通流 | 社会早晚高峰背景流 + EV 到达需求波 | 走廊车流密度（veh/km）、拥堵指数、动态行程时间反馈 |

---

## 3. 接入电网闭环

可通过 `V2GEnv(..., traffic_layer="T1"|"T2"|"T3", zone_buses=(6, 18, 30))` 无缝启用：
- 默认 `traffic_layer="T0"` 时行为与原版 baseline 100% 一致；
- 独立评测输出保存在 `results/traffic_layers/report.json` 与 `traffic_profiles.png`。
