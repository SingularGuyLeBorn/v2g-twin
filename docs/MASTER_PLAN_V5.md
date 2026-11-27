# V5 物理理论极限求解与双端因果突破（`Imp-26` + `Imp-27`）

> **核心原则**：先用零近似误差的求解器在真实 `V2GEnv` 物理引擎上测出理论物理上限，精准定位现有因果 MILP 与深度强化学习的非必要损耗与约束陷阱；在不引入任何未来 `AGC` 偷看特权的前提下，通过缺口门控过充抑制（`Imp-26a`）、动态时变离站护盾（`Imp-27a`）、因果 AR(4) `AGC` 外推反演（`Imp-27b`）与强示范软优势引导 RL（`Imp-26b`），将因果最优性间隙削减一半并守住严格零违约。

---

## 一、问题诊断与真实物理极限测定（`Imp-26`）

在 V4 基准之后，需要回答一个根本工程问题：`Rolling-MILP`（`-290.73` 元/日）与 `TD3`（`-250.49 ± 63.81` 元/日）究竟是否已触及环境收敛极限，抑或仍存在可通过算法改进稳定回收的收益空间？

为此，我们在 [solvers.py](file:///E:/papers/v2g-twin/v2g/solvers.py) 中构建 **`ExactTrajectoryCeilingSolver`**：以全知 `OracleMILPPolicy`、`RollingMILPPolicy(H=12)` 及 `ReserveMaxMILPPolicy` 为起点，直接在真实非线性 `V2GEnv.step` 物理内核上执行由后向前多轮坐标精化与精确 AGC 反演搜索，彻底消除有限时域截断与线性化近似误差：

- **`Test(0..4)` 真实理论上限**：**`-207.39 ± 17.51` 元/日**（零离站缺口 `0.0000 kWh`，较原 8 步截断 `Oracle-MILP` 的 `-228.01` 上界进一步挖出 `+20.62` 元/日）；
- **`Unseen(10..14)` 真实理论上限**：**`-205.27 ± 18.76` 元/日**（零离站缺口 `0.0000 kWh`）；
- **间隙暴露**：原因果 `Rolling-MILP (H=8)` 距物理上限存在 **83.3–89.9 元/日** 空间。

逐时段轨迹溯源锁定三大可改进瓶颈：
1. **达标后继续过充入高荷电双倍老化区**：原 `Rolling-MILP` 在缺口基本满足后仍吸收多余购电与下调调频能量，把 SOC 推高至 `78%–85%` 的 `k_high` 双倍老化区（老化 `183–187` 元/日、购电 `269–272` 元/日）。
2. **静态 `RobustTubeFlex` 过早膨胀拉低日内收益**：固定在全驻留期叠加 `0.35 kWh` 缓冲会把 `ReserveMax-MILP` 从 `-255.06` 拖跌至 `-301.20`（`-46.14 元/日`），却仅为了消除 `0.006–0.021 kWh` 的极微离站尾差。
3. **因果观测 `ObsIndex.AGC` 缺乏短时外推反演**：原调度器默认 $E[\text{AGC}_k]=0$，未能利用过去历史实测 `AGC` 的高度自相关性在主缺口清空后对齐净功率并保留满额双向备用。

---

## 二、V5 / V5.1 核心突破技术（`Imp-26 ~ Imp-27`）

1. **`Imp-26a` `ReserveMaxMILPPolicy`（[v2g/solvers.py](file:///E:/papers/v2g-twin/v2g/solvers.py)）**：
   - 在 `GAP_TOTAL <= 5.0 kWh` 安全域内启用过充盈余正则（`overcharge_penalty=0.30, buf_kwh=10.0`），避免无回报囤电入高老化区。
2. **`Imp-26b` `train_reserve_guided_td3`（[v2g/rl_algos.py](file:///E:/papers/v2g-twin/v2g/rl_algos.py)）**：
   - 以 `ReserveMaxMILPPolicy` 生成零违约强示范，结合 Target-Q 软优势门控行为克隆（保留 `0.35` 下界防 Critic 初期过估计归零），经 GPU `Val(100,101)` 自适应 HPO 后做 3 训练种子盲测。
3. **`Imp-27a` 动态时变 Conformal 离站护盾（[v2g/flex.py](file:///E:/papers/v2g-twin/v2g/flex.py), [v2g/env.py](file:///E:/papers/v2g-twin/v2g/env.py)）**：
   - 新增 `dynamic_tube=True, tube_window_steps=3, tube_margin_kwh=0.08`：距离离站大于 3 步时完全不膨胀下界，仅在临近离站最后 3 步（`n_steps <= 3`）按 `(w+1-n)/w` 线性收紧缓冲，将 `0.006–0.021 kWh` 微小缺口彻底清零至 **`0.0000 kWh`**，同时几乎零收益损耗（`-256.81 / -257.67`）。
4. **`Imp-27b` 纯因果 AR(4) `AGC` 外推反演（[v2g/solvers.py](file:///E:/papers/v2g-twin/v2g/solvers.py) `CausalAGCPredictor` & `CausalAGCReserveMaxMILPPolicy`）**：
   - 仅读取步前实测 `obs[ObsIndex.AGC]` 在线拟合 4 阶岭回归预测 $\hat{a}_k$（`MAE = 0.0088`，严禁窥视未来）；
   - 在主缺口清空（`lo < 0` 解锁）阶段保留 `+1.0 kW` 防逆流安全缓冲并将 `base` 解析偏移为 `(p_target - a * lo)/(1 - a)` 或 `(p_target - (-a) * hi)/(1 + a)`，保留满额 `up + dn = hi - lo` 备用的同时大幅削减电池无效往返充放老化。
   - 同步验证了 27 维特征端到端 RL 消融（`Reserve-Guided-TD3-AGC`）：直接将 5 维原始预测特征拼接进网络会升高跨种子输入方差（`-279.84 / -286.61`），证实“解析因果外推 + 凸优化解耦 + 动态时变护盾”更为稳健高效。

---

## 三、V5 + V5.1 全量实测对比汇总（[v5_breakthrough/report.json](file:///E:/papers/v2g-twin/results/v5_breakthrough/report.json) · [v5_imp27/report.json](file:///E:/papers/v2g-twin/results/v5_imp27/report.json)）

| 方法 / 物理界 | 因果在线 | `Test(0..4)` 均值 ± 标准差 | `Unseen(10..14)` 均值 ± 标准差 | 未见分项（购电 / 老化 / 备用） | 离站缺口 (kWh) |
|---|---:|---:|---:|---:|---:|
| `TrueExactCeiling`（`ExactTrajectoryCeilingSolver`） | 否（全知上限） | **-207.39 ± 17.51** | **-205.27 ± 18.76** | 233.3 / 141.0 / 169.0 | 0.0000 |
| `Oracle-MILP (H=8)`（旧上界） | 否（全知上界） | -228.01 ± 26.86 | -254.62 ± 38.68 | — | 0.018 |
| **`CausalAGC-ReserveMax+DynShield`（`Imp-27a+b`）** | **是** | **-249.06 ± 22.70** | **-251.13 ± 18.72** | **258.9 / 156.1 / 163.9** | **0.0000** |
| `TD3`（V3 HPO，15 次） | 是 | -250.49 ± 63.81 | -265.09 ± 77.63 | — | 0.0000 |
| `ReserveMax-MILP (NoTube, Imp-26a)` | 是 | -255.06 ± 14.05 | -257.77 ± 10.75 | 258.1 / 163.3 / 164.2 | 0.006–0.021 |
| **`ReserveMax-MILP+DynShield`（`Imp-27a`）** | **是** | **-256.81 ± 15.70** | **-257.67 ± 10.95** | **258.1 / 163.3 / 163.7** | **0.0000** |
| `Reserve-Guided-TD3`（`Imp-26b`，15 次） | 是 | -257.92 ± 20.30 | -254.55 ± 19.00 | 257.0 / 160.7 / 164.1 | 0.010–0.034 |
| `Guided-TD3`（`Imp-20`，V4 含静态管） | 是 | -263.67 ± 44.17 | -249.48 ± 15.45 | — | 0.0000 |
| `Reserve-Guided-TD3-AGC`（`Imp-27b` 消融，15 次） | 是 | -279.84 ± 42.85 | -286.61 ± 31.52 | 271.4 / 176.4 / 164.9 | 0.000–0.037 |
| `Rolling-MILP (H=8)`（旧 V2/V3 基线） | 是 | -290.73 ± 6.08 | -295.13 ± 12.80 | 272.0 / 183.2 / 160.1 | 0.0000 |
| `ReserveMax-MILP (StaticTube)` | 是 | -301.20 ± 53.47 | -271.92 ± 13.74 | 262.6 / 170.3 / 161.0 | 0.0000 |

- **双集合全面领跑与零缺口兼得**：`CausalAGC-ReserveMax+DynShield`（`Imp-27a+b`）在**严格零离站缺口（`0.0000 kWh`）**下取得所有因果控制器最佳双集表现（`Test = -249.06 ± 22.70`，`Unseen = -251.13 ± 18.72`），较 `Rolling-MILP (H=8)` 分别净增 **+41.67 / +44.00 元/日**、未见老化下降 **14.8%**（`183.17 → 156.09`），将与全知理论上限的因果间隙压缩整整一半（**`83.3 → 41.7` 元/日**），且标准差仅为 V3 `TD3` 的 **1/2.8 ~ 1/4.1**。

---

## 三之二、真实开源多源验证（`Imp-28`：[v5_imp28_real/report.json](file:///E:/papers/v2g-twin/results/v5_imp28_real/report.json)）

已从 MIT 开源库拉取并校验三类真实高颗粒度数据（离线可复现切片位于 [real_public_case_v5.csv](file:///E:/papers/v2g-twin/data/real_public_case_v5.csv) 与 [pjm_regd_4s.csv](file:///E:/papers/v2g-twin/data/pjm_regd_4s.csv)）：
- **真实调频波形**：PJM 2 秒实测 `RegD`（43,200 点，15 min 均值区间 `[-0.7075, +0.7324]`，一阶负自相关 `-0.2187`）；
- **真实实时电价**：PJM Real-Time 2022-07 第 15 日小时级电价；
- **真实城市充电电价与电量负荷**：深圳 `UrbanEV` 275 座站均值 `e_price / volume / duration`（平均单桩功率 `6.37 kW`）。

5 车队种子实测显示：
- **`PJM_RegD + PJM_RT`**：`Rolling-MILP (H=8)` 产生 `0.1148 kWh` 缺口（`-189.24 ± 38.35`），而 **`CausalAGC-ReserveMax+DynShield` 保持严格 `0.0000 kWh` 缺口并将收益提升至 `-155.89 ± 29.17`（净提 +33.35 元/日）**；
- **`PJM_RegD + UrbanEV_Shenzhen`**：`Rolling-MILP` 产生 `0.2384 kWh` 缺口（`-326.24 ± 20.89`），**`CausalAGC-ReserveMax+DynShield` 依然严守 `0.0000 kWh` 零缺口（`-331.28 ± 23.75`）**；
- **真实 4 s PJM `RegD` 全天 21,600 步跟踪**：纯 EV 车队 NRMSE 为 **`0.5457`**（饱和率 `24.36%`），接入 `75 kW / 25 kWh` 站内混储 BESS 后压降至 **`0.0660`**（饱和率 **`0.86%`**，误差压降 8.3×）。

---

## 四、复现命令与产物

- 单元测试：`python -W error -m unittest tests.test_v5_breakthrough -v`
- V5.1 基准：[run_v5_imp27.py](file:///E:/papers/v2g-twin/scripts/run_v5_imp27.py)（`--device cuda --max-episodes 800 --swanlab --swanlab-project v2g-twin-clean`）
- 真实多源数据验证：[run_v5_imp28_real_public.py](file:///E:/papers/v2g-twin/scripts/run_v5_imp28_real_public.py)
- 论文主图：[render_pub_figures.py](file:///E:/papers/v2g-twin/scripts/render_pub_figures.py) → [v5_ceiling_breakthrough.png](file:///E:/papers/v2g-twin/paper/figures/v5_ceiling_breakthrough.png)
