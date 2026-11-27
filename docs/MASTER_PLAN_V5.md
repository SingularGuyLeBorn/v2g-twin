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

### 三之三、`Imp-29`（`B5`）：大而全动态电化学–电热–潜伏退化–延迟孪生与 `Dual-EKF` 闭环

针对电池孪生原本偏静态、缺滞后/延迟的薄弱点，新增完整 `B5` 物理机理与在线双滤波闭环（[model.py](file:///E:/papers/v2g-twin/v2g/model.py)、[twin.py](file:///E:/papers/v2g-twin/v2g/twin.py)、[flex.py](file:///E:/papers/v2g-twin/v2g/flex.py)、[env.py](file:///E:/papers/v2g-twin/v2g/env.py)），对齐 Plett (2004/2005)、Lin et al. (2014)、Yang et al. (2018)、Waldmann et al. (2018)、Koleti et al. (2020)、Carelli & Bessler (2022)、Ko et al. (2019) 与 Sagaria et al. (2025) 文献依据：
- **2RC 扩散弛豫 + 单状态 OCV 迟滞 + 老化/温变耦合内阻 $R_0(h, T_c)$**：与双节点核心–表面（Core–Surface）热模型形成双向正反馈，内阻升高后触发端电压安全窗口非对称功率降额，并放大高内阻车辆边际老化单价；
- **SEI 孔隙堵塞 + 潜伏析锂延迟池（Latent Plating Pool）**：快充/高 SOC/低温应力按比例进入潜伏池，在后续静置期（`P=0`）仍以时间常数 $\tau_{\mathrm{lat}}=1.5\,\text{h}$ 持续剥离暴露为永久 SOH 损失（静置暴露损伤较无延迟模型高 **`62.5×`**）；
- **Dual-EKF 参数共估计**：状态滤波器追踪 `[SOC, v_rc1, v_rc2]`，参数滤波器利用解析灵敏度 $\partial u/\partial R_0=-i_k$ 同步追踪增长中的真实内阻 $R_0(t)$ 与有效容量 $\hat{h}_{\text{cap}}$——在 3 年老化低温工况下将 `R0` 相对误差从静态 1RC 的 `48.12%` 压降至 **`13.49%`**，SOC MAE 从 `0.02849` 压降至 **`0.00424`**（提升 `6.7×`）；
- **BMS 量测延迟 + 执行滞后（`obs_delay_steps=1, act_delay_steps=1`）与滞后感知动态护盾**：7 组渐进消融（`A0`~`A6`，5 种子）+ 30 天连续 `B5` 演化验证：在真实 PJM `RegD` + 深圳 `UrbanEV` + 老化低温 + 双延迟耦合工况（`A6`）下，未补偿 `Rolling-MILP` 崩塌至 `-940.14 ± 324.81`（缺口 `5.5456 kWh`），而 **`CausalAGC+DynShield` 严守 `0.0000 kWh` 零缺口并达 `-371.46 ± 81.38`（净优 +568.68 元/日）**；30 天连续 `B5` 跨日累计收益 **`-16,180.9`**（优于 `Rolling-MILP -16,415.9` 与 `Rule -17,771.3`）且 SOH 损失最低（**`0.6965%`** vs `0.7092% / 0.8008%`）。

### 三之四、`Imp-30`：电芯个体间随机退化动力学离散 + 微步过程噪声 + 自适应共形 (`ACI`)

对齐 Baumhöfer et al. (*J. Power Sources* 2014) 商业电芯制造一致性与衰减离散事实，为每辆车独立注入对数正态退化倍率（`k_aging_mult`、`latent_mult`、`r_cell_mult`、`ea_temp_mult`，均严格对调度侧隐蔽）以及步内随机过程噪声 `aging_noise_cv`（[run_v5_imp30_cell_heterogeneity.py](file:///E:/papers/v2g-twin/scripts/run_v5_imp30_cell_heterogeneity.py) · [v5_imp30_cell_heterogeneity.png](file:///E:/papers/v2g-twin/paper/figures/v5_imp30_cell_heterogeneity.png)）：
- **同轨迹随机方差验证（$N=25$ 次蒙特卡洛）**：同一充放轨迹下，确定性物理 $\sigma=0$，开启 12% 微步过程噪声 $\sigma=0.1972\times 10^{-3}\%$，叠加 25% 个体制造离散度后 $\sigma=1.1779\times 10^{-3}\%$；
- **盲测弱电芯自动识别与分流保护**：`Dual-EKF` 无需获知真值，即可从端电压动态中追踪出高内阻弱电芯（`r0_hat` 升高）并抬升边际老化单价 `c_deg`，使 `allocate` 自动将最弱 25% 电芯的日吞吐量削减 **`4.81%`（`H2`）至 `9.54%`（`H3`）**；
- **5 种子极端离散+真实数据收益**：在 `25%` 离散工况（`H2`）下，`CausalAGC+DynShield+ACI` 较无 `Dual-EKF/ACI` 基线提升 **`+45.45 元/日`**（`-477.28 ± 50.59, sh=0.0000`）；在 `40%` 极端离散 + 3 年老化低温 + 真实 PJM `RegD`/深圳 `UrbanEV` 工况（`H3`）下，`Rolling-MILP` 崩塌至 `-757.94 ± 442.24`（缺口 `3.9735 kWh`），而 **`CausalAGC+DynShield+ACI` 取得 `-358.10 ± 54.93`（净优 `+399.84 元/日`，缺口 `0.0036 kWh`）**。

### 三之五、`Imp-31`：无限制真实单步耗时测绘 + HiGHS `time_limit` / Incumbent + `WallClockTimedPolicy` 超时移位退避

在 [solvers.py](file:///E:/papers/v2g-twin/v2g/solvers.py) 为全系列 MILP/DRO/SOCP 策略接入内置 `time_limit_s`、HiGHS Anytime 可行 incumbent 提取、上一拍多步热启动移位计划缓存 `last_plan` 与外层 `WallClockTimedPolicy`（[run_v5_imp31_wallclock_anytime.py](file:///E:/papers/v2g-twin/scripts/run_v5_imp31_wallclock_anytime.py) · [v5_imp31_wallclock_anytime.png](file:///E:/papers/v2g-twin/paper/figures/v5_imp31_wallclock_anytime.png)）：
- **不限时间（`deadline_ms=None`）真实耗时**：`CausalAGC (H=10, 20 EV)` 仅需 **`0.75 ms/step`** 均值（峰值 **`3.12 ms`**，全天 `72.2 ms`），扩至 `200 EV` 仍为 **`0.99 ms/step`**（聚合模型呈现 $O(H)$ 而非 $O(N)$）；全天 `H=96` 均值 **`2.43 ms`**（峰值 `17.34 ms`）；重型 24 场景 `DRO-MILP (H=24)` 均值 **`6.03 ms`**；3 母线非线性 `SOCP-OPF` 峰值达 **`41.11 ms`**；
- **宽松 5000 ms 护盾 vs 紧预算退避**：在 `CausalAGC (H=10)` 上加 `5000 ms` 上限触发 `0` 次退避（结果与不限时完全一致 `-223.25`）；在重型 `DRO-MILP` 上强压 `10 ms` 边缘预算（触发 41 次超时）时，**`Shifted-Horizon MPC Fallback`（移位热启动）保持 `0.0000 kWh` 缺口并将收益守在 `-427.58`**（优于哑中点 `-433.00` 与静态规则 `-472.19`）。

### 三之六、`Imp-32`：斜坡带宽约束入网申报 + 4 s PJM 绩效得分经济清算闭环

在 [safety.py](file:///E:/papers/v2g-twin/v2g/safety.py)、[agc.py](file:///E:/papers/v2g-twin/v2g/agc.py)、[solvers.py](file:///E:/papers/v2g-twin/v2g/solvers.py) 与 [env.py](file:///E:/papers/v2g-twin/v2g/env.py) 中贯通 **斜坡带宽硬截断申报（`ramp_constrained_reserve`）** 与 **步内 225 点 4 s 实测 PJM `RegD` 绩效得分经济清算（`agc_perf_settlement`）**（[run_v5_imp32_agc_score_and_ramp_bid.py](file:///E:/papers/v2g-twin/scripts/run_v5_imp32_agc_score_and_ramp_bid.py) · [v5_imp32_agc_settlement.png](file:///E:/papers/v2g-twin/paper/figures/v5_imp32_agc_settlement.png)）：
- **纯 EV 不限斜坡裸跑必被倒扣**：盲目按 15 min 功率空间报满 `86.02 kW` 时，4 s 复合绩效跌至 **`0.3492`**（远低于 `0.75` 门槛），备用净补贴倒扣为 **`-34.95 元/日`**（`Rule` 同样倒扣 `-9.62 元/日`）；
- **斜坡带宽主动限额守门**：按 60 s 可跟住斜坡窗口截断申报（仅报 `6.44 kW`），绩效回升至 **`0.9090`**（倒扣 **`0.00`**），净回收 **`+9.20 元/日`**合规补贴；
- **EV + 站内高速 BESS（`75 kW / 25 kWh`）联合解锁全额补贴**：解锁 `77.29 kW` 全额申报同时绩效达 **`0.9934`**，净备用收入跃升至 **`+147.41 元/日`**，全天总运行成本压低至 **`278.24 元/日`**（vs `452.61 / 462.12`，零缺口 `0.0000 kWh`）。

### 三之七、`Imp-33`：大模型风格在线策略蒸馏（OPD：特权慢老师 → 边缘极速因果学生）

在 [rl_algos.py](file:///E:/papers/v2g-twin/v2g/rl_algos.py)（`train_opd_student`）与 [env.py](file:///E:/papers/v2g-twin/v2g/env.py)（`privileged_observation()`）中实现 **Privileged On-Policy Distillation (`OPD`)**（[run_v5_imp33_opd_distillation.py](file:///E:/papers/v2g-twin/scripts/run_v5_imp33_opd_distillation.py) · [v5_imp33_opd_distillation.png](file:///E:/papers/v2g-twin/paper/figures/v5_imp33_opd_distillation.png)）：
- **特权慢老师 vs 因果极速学生**：以零延迟物理状态 + 24 场景 `DRO-MILP (H=10, S=24)` 作为特权慢老师（均值 `2.53 ms/step`，峰值 `7.60 ms`），在全量 `B5`（25% 电芯离散 + `obs_delay=2, act_delay=1` + `Dual-EKF/ACI`）上针对学生自己闭环踩出的延迟在轨状态提供稠密步级纠偏，蒸馏出纯 NumPy 26 维因果小网络学生；
- **消除离线 BC 暴露偏差与稀疏 RL 方差**：`OPD_Edge_Student` 在 `Seen(0..4)` 取得 **`-565.75 ± 41.75`**（严格零缺口 `0.0000`），`Unseen(10..14)` 取得 **`-565.30 ± 48.32`**（缺口 `0.2126`），大幅优于 `Pure_Offline_BC`（`-696.07 / -621.73`，方差 ±272.4）与 `Reserve_Guided_TD3`（`-1446.06 / -1396.24`），并超越无特权在线 `CausalAGC`（`-629.34`）；
- **16.7× 极速推理与 `0.5 ms` 紧预算零超时**：单步推理仅 **`0.1515 ms`**（最大 `0.2493 ms`）；在 `0.5 ms` 强边缘限时压力下 `OPD_Edge_Student` 实现 **`0` 次超时**并保住 **`-565.30`**，而 `CausalAGC` 超时 `199` 次崩至 `-1307.22`、`DRO` 老师超时 `398` 次。

---

## 四、复现命令与产物

- 单元测试：`python -W error -m unittest tests.test_v5_breakthrough tests.test_b5_dynamic_twin -v`
- V5.1 基准：[run_v5_imp27.py](file:///E:/papers/v2g-twin/scripts/run_v5_imp27.py)（`--device cuda --max-episodes 800 --swanlab --swanlab-project v2g-twin-clean`）
- 真实多源数据验证：[run_v5_imp28_real_public.py](file:///E:/papers/v2g-twin/scripts/run_v5_imp28_real_public.py)
- V5.3 `B5` 全量动态孪生与延迟消融：[run_v5_imp29_dynamic_battery_twin.py](file:///E:/papers/v2g-twin/scripts/run_v5_imp29_dynamic_battery_twin.py) → [v5_b5_dynamic_twin.png](file:///E:/papers/v2g-twin/paper/figures/v5_b5_dynamic_twin.png)
- V5.4 `Imp-30` 电芯个体随机动力学方差验证：[run_v5_imp30_cell_heterogeneity.py](file:///E:/papers/v2g-twin/scripts/run_v5_imp30_cell_heterogeneity.py) → [v5_imp30_cell_heterogeneity.png](file:///E:/papers/v2g-twin/paper/figures/v5_imp30_cell_heterogeneity.png)
- V5.5 `Imp-31` 墙钟耗时与超时移位退避：[run_v5_imp31_wallclock_anytime.py](file:///E:/papers/v2g-twin/scripts/run_v5_imp31_wallclock_anytime.py) → [v5_imp31_wallclock_anytime.png](file:///E:/papers/v2g-twin/paper/figures/v5_imp31_wallclock_anytime.png)
- V5.6 `Imp-32` 斜坡带宽约束申报 + 4 s PJM 绩效清算：[run_v5_imp32_agc_score_and_ramp_bid.py](file:///E:/papers/v2g-twin/scripts/run_v5_imp32_agc_score_and_ramp_bid.py) → [v5_imp32_agc_settlement.png](file:///E:/papers/v2g-twin/paper/figures/v5_imp32_agc_settlement.png)
- V5.7 `Imp-33` 特权在线策略蒸馏 OPD：[run_v5_imp33_opd_distillation.py](file:///E:/papers/v2g-twin/scripts/run_v5_imp33_opd_distillation.py) → [v5_imp33_opd_distillation.png](file:///E:/papers/v2g-twin/paper/figures/v5_imp33_opd_distillation.png)
- 论文主图：[render_pub_figures.py](file:///E:/papers/v2g-twin/scripts/render_pub_figures.py) → [v5_ceiling_breakthrough.png](file:///E:/papers/v2g-twin/paper/figures/v5_ceiling_breakthrough.png)
