# V3 全栈深度突破计划（反平台期自适应收敛 + 严格三集多超参 HPO + Imp-8 ~ Imp-19）

针对 V2 审校中提出的两个核心方法论问题与 12 项系统瓶颈，V3 计划在保持原有 113 项测试与 CPU 核心路径兼容的前提下，实现以下全面升级：

---

## 一、两条方法论底座

1. **Method-A：无硬设固定 Epoch/Episode 的「平台期探测 + 逃逸重探 + 渐近收敛」引擎（`v2g/tuning.py`）**
   - 取消固定 `epochs=N / episodes=500 / iters=30` 盲停；设置宽松防死循环外边界上限，由滑动验证窗口追踪真实收敛态；
   - **一阶停滞禁止早停**：连续 `patience_1` 窗口改善 `< tol` 时触发**退火/重激励逃逸探测**（`ReduceLROnPlateau` + Warm Restart 学习率回火 / 熵系数或搜索步长重加热），观察 `patience_2` 窗口是否冲出平台期；
   - 经历 `>=1` 次逃逸探测仍无改善才终止，并记录完整验证轨迹、逃逸节点与停止原因至 SwanLab 与 JSON。

2. **Method-B：严格防泄漏「Train / Val / Test 三集分离」多超参自动寻优（`v2g/tuning.py`）**
   - **训练集**：训练种子 / 训练电芯折；
   - **验证集**：独立未见验证种子 `val_seeds=(100, 101)` 或验证折——**全部 HPO 选优、平台期停训、Conformal 分位数校准仅在验证集进行**；
   - **盲测集**：独立测试种子 `0..4` 与 30 天长周期场景。
   - 覆盖 DRL（`SAC-Full, PPO, TD3, DDPG, QR-DQN, HRL, Imp-6, Residual-MILP-RL, GRU-IQN`）、启发式/进化算法（`CMA-ES, SA-CMA-ES, DE, PSO, GA, Memetic-PSODE`）及序列电池模型 `PG-Mamba` 多组超参搜索与敏感性分析。

---

## 二、十二项技术突破（`Imp-8` ~ `Imp-19`）

| 编号 | 模块 | 解决的 V2 痛点 | V3 核心机制与目标 |
|---|---|---|---|
| **Imp-8** | `v2g/soh.py` | 闭环仅回放外部 CSV 会话特征 | **在线部分周期 HI 提取**：从仿真端电压/功率/温升波形在线估算增量容量代理与等效内阻漂移 `R0` |
| **Imp-9** | `v2g/soh.py`, `flex.py` | 点估计 SOH 存在 `2.65%–5.36%` 最差偏差 | **Split Conformal 不确定性包络**：以校准残差构造 `[h_lo, h_hi]` 并驱动鲁棒柔性域收缩 |
| **Imp-10** | `v2g/twin.py` | 单节点集总热容 + 线性吞吐损伤 | **两节点 Core–Surface 电热耦合 + C-rate/半周期 DOD 非线性损伤**，联动热裕度包络 |
| **Imp-11** | `v2g/grid.py`, `env.py` | 多节点仅标量交集，无法转供与调压 | **分母线（Bus 6/18/30）有功转供 + 逆变器 Volt-VAR 无功支撑（P-Q 协调）** |
| **Imp-12** | `v2g/traffic.py` | 静态到达分配 + 外生固定电价 | **在途动态二次改派（En-route Rerouting）+ 净负荷内生电价弹性反馈** |
| **Imp-13** | `v2g/flex.py`, `env.py` | 30 天与公开日仍有 `0.22–1.15 kWh` 缺口 | **递归鲁棒可达管 `RobustTubeFlex`**：把最坏 AGC 消耗与热降额折入下界，压降至 **0.000 kWh** |
| **Imp-14** | `v2g/solvers.py` | `TwoStage-Stoch` 基于粗 DP（`-392.66`）且缺逐车全局 MILP | **逐车精确 `ExactPerEV-Oracle` + 两阶段场景树 `DRO-MILP`**，收紧 Gap 与尾部风险 |
| **Imp-15** | `v2g/agc.py` | 4 s AGC `nRMSE = 0.378–0.388`、饱和率 30% | **站内快响应混合储能（高通分频）+ 带宽感知备用折减**，将 4 s `nRMSE` 压降至 **`< 0.05`** |
| **Imp-16** | `v2g/heuristics.py` | 进化易单种子过拟合；NSGA-II 仅 3 点 | **多种子 CVaR 正则 + RBF 代理 `SA-CMA-ES` + 三目标 `NSGA-III`**（成本 × 老化 × 电压偏差） |
| **Imp-17** | `v2g/rl_algos.py` | 纯连续 DRL 跨种子方差极高（`std=29–64`） | **`Residual-MILP-PPO / Residual-SAC`**（安全基座 + 有界残差）与 **`GRU-IQN`**（时序隐状态 + 连续分位数） |
| **Imp-18** | `v2g/distributed.py` | 仅限 20 车集中式调度 | **多站一致性 ADMM + CTDE `MAPPO`**，并完成 **`n_ev = 20 → 50 → 100 → 200`** 规模化压测 |
| **Imp-19** | `v2g/env.py`, `scripts/` | 公开算例混用爱尔兰电价与深圳到达曲线 | **同源时空一致深圳校准基准算例**，与原混合公开算例双轨验证 |

---

## 三、整体验收结论（全部完成并实测验证）

- **Method-A & B（[v2g/tuning.py](file:///E:/papers/v2g-twin/v2g/tuning.py)）**：`PG-Mamba` 盲测 MAPE 由 `1.2235% → 1.1274%`（epoch 48 突破平台期）；`TD3` 由 `-332.16 → -250.49`（epoch 720）；`GRU-IQN -271.00`；`ShieldedWarmSAC -281.71`（未见 `-271.88`）；`SAC-Full -294.65`（`+79.5`）；`DE-Adaptive -302.68`；`NSGA-III` 演化出 21 个三维前沿点；
- **Imp-8~19（[run_v3_layers.py](file:///E:/papers/v2g-twin/scripts/run_v3_layers.py)）**：30 天场景/公开缺口 **归零（0.0000 kWh）**；4 s AGC `nRMSE` 由 `0.4296 → 0.0253`；双节点捕获 `4.88 °C` 核表温差；Volt-VAR 提升最低电压至 `0.94483 p.u.`；在途改派等待 `11.26 → 8.11 min`；`20→200` 车规模压测、ADMM/MAPPO 与深圳同源算例全通过；
- 全套 `unittest`（`-W error`）与 `scripts/reproduce.py` 全部通过并推送至 GitHub（详见 [V3_DEEP_UPGRADE.md](file:///E:/papers/v2g-twin/docs/V3_DEEP_UPGRADE.md)）。
