# 技术深度拆解：从电池数字孪生到全年车–算–网闭环调度

> 本文按系统闭环的四个核心阶段——**① 电池数字孪生 → ② 算出电池柔性（状态翻译） → ③ 调度电池入网（多区耦合优化） → ④ 闭环反馈保护电池**——逐层讲清楚仓库中**每一块实现了什么算法、代码里具体怎么落地的、相对传统做法改了什么以及为什么要这么改、背后的理论与论文支撑、以及实测对比 Baseline 提升了多少**。  
> 文中所有数字均直接来自仓库已落盘的实测结果文件（`data/*.json`、`results/**/*.json`），所有模块均可直接点击跳转源码。

```mermaid
flowchart LR
    S1["1. 电池数字孪生<br/>ECM+Dual-EKF / PINN / PG-Mamba<br/>循环+日历老化模型"] -->|"SOC, T_cell, R_0, SOH"| S2["2. 算出电池柔性（状态翻译）<br/>后向可达集 + 热/电压降额<br/>ACI共形护盾 + 边际折寿单价 c_deg"]
    S2 -->|"凸功率边界 [P_lo, P_hi] + 单价 c_deg"| S3["3. 大规模多区调度入网<br/>日前CVaR-PSO包络 + 实时Safe-RL/GNN-MAPPO<br/>与 G-MPC / MILP / EA 等全谱系求解器"]
    S3 -->|"原始调度设定点 u_raw"| S4["4. 反馈保护电池与电网<br/>Stage-1包络/电池护盾 + Stage-2电压灵敏度LP<br/>AC潮流审计 + 365天SOH/R_0跨日回写"]
    S4 -->|"实发电流/温度/吞吐量 -> 更新次日 SOH & R_0"| S1
```

---

## 第一块：电池数字孪生（电–热–老化物理建模与状态/SOH 估计）

### 1.1 这一块的本质定位

电池数字孪生干的是**“状态观测 + 物理动力学预测”**两件事：
- **快尺度（秒～分钟）**：车辆只传回含噪的端电压、电流和环境温度，系统必须实时反推出不可直接测量的内部荷电状态（SOC）、极化电压、电芯核心温度 $T_{\text{cell}}$ 和已老化后的真实欧姆内阻 $R_0$。
- **慢尺度（循环～全年 365 天）**：根据历史充放电健康特征（HI）与日积月累的吞吐/搁置工况，精准预测当前真实健康度（SOH）并推演循环老化 + 日历老化 + 低温析锂的联合退化。

核心代码位于 [`src/v2g/battery/`](../src/v2g/battery/)：
- [`twin.py`](../src/v2g/battery/twin.py)：一阶/二阶 RC 等效电路（1RC/2RC-ECM）、电芯集中参数热模型、隐式析锂延迟池（Latent Plating）、EKF / Dual-EKF 状态与内阻联合估计器。
- [`calendar_aging.py`](../src/v2g/battery/calendar_aging.py)：基于 Stanford *Joule* 十年实测数据标定的多化学体系 Arrhenius 日历老化模型。
- [`pinn.py`](../src/v2g/battery/pinn.py)：物理信息神经网络（PINN4SOH）单循环特征 SOH 估计器。
- [`mamba_soh.py`](../src/v2g/battery/mamba_soh.py)：多循环序列状态空间模型（Mamba）及其改进版 **物理引导有限差分 Mamba（PG-Mamba）**，同时包含 `Transformer`、`CNN-1D`、`MLP-Seq` 完整对照实现。
- [`soh.py`](../src/v2g/battery/soh.py)：离线/在线 SOH 观测器封装与误差注入接口。

---

### 1.2 具体实现了什么算法、怎么落地的

#### （1）电–热–析锂动态本体 + Dual-EKF 在线参数跟踪（[`twin.py`](../src/v2g/battery/twin.py)）
- **2RC 等效电路 + 滞回 + 老化耦合内阻**：常规 V2G 论文用“恒定效率的蓄水池（库仑计数）”来代表电池，忽略电压降与内阻随 SOH 攀升。我们在 `twin.py` 中构建了含欧姆内阻 $R_0(h, T)$ 与快/慢双 RC 极化支路的动态等效电路：
  $$R_0(h, T_{\text{cell}}) = R_{0,\text{nom}}\big(1 + 2.2(1-h)\big)\exp\!\big(0.015\max(20 - T_{\text{cell}}, 0)\big)$$
  端电压 $V_t = \text{OCV}(\text{SOC}) + I R_0 + V_{\text{rc1}} + V_{\text{rc2}} + V_{\text{hyst}}$。老电池、低温电池内阻飙升后，同样充电功率会更快触顶截止电压。
- **集中参数焦耳热模型**：按 Bernardi 产热方程，用 $I^2 R_0$ 焦耳热与环境对流散热实时递推电芯温度 $T_{\text{cell}}$。
- **隐式析锂延迟老化池（Latent Plating）**：低温大倍率快充时，锂金属在负极表面析出形成可逆/不可逆死锂，退化不会只在充电那一拍爆发，而是在后续静置期缓慢释放。我们在 `twin.py` 里用带衰减时间常数的隐状态池刻画了这种延迟损伤。
- **双扩展卡尔曼滤波（Dual-EKF）**：一个 EKF 滤波快变状态 $[\text{SOC}, V_{\text{rc}}]$，另一个并行 EKF 缓慢跟踪漂移的欧姆内阻 $\hat{R}_0$。即使真实电池因为老化内阻涨了 2 倍，Dual-EKF 也能在线把 $\hat{R}_0$ 追准，不再用出厂铭牌内阻去误判电压边界。

#### （2）循环老化 + Stanford 十年日历老化双机制标定（[`aging_fit.json`](../data/aging_fit.json) & [`calendar_aging.py`](../src/v2g/battery/calendar_aging.py)）
- **循环老化**：基于 **XJTU 24 颗实测 NMC 2Ah 电芯**（2C / 3C / R2.5 工况）逐电芯拟合出容量衰减斜率中位数 $0.04171\,\text{pt/cycle}$（中位 $R^2=0.832$），换算为 50/60 kWh 车载电池包基准退化斜率 $k_{\text{mid}} = 4.1708\times 10^{-4}\,\text{SOH pt/kWh}$，再叠加高/中/低 SOC 分箱系数（高 SOC > 78% 时 $1.65\times$ 惩罚）与温度/内阻应力因子；同时对城市 0.35C 实际工况做合理倍率折算，避免直接拿 3C 加速试验斜率高估 5 倍折寿。
- **日历老化**：传统论文要么不写日历老化，要么随便拍一个常数。我们从 **Stanford *Joule* 2025（OSF `ju325`）** 公开的十年日历老化数据集，按化学体系（LCO / LFP / NCA / NMC）分层拟合了半经验 Arrhenius + 幂律模型：
  $$L_{\text{cal}}(\text{SOC}, T, t) = A_{25}\exp\!\left(-\frac{E_a}{R}\left(\frac{1}{T_K}-\frac{1}{298.15}\right)\right)\left(\frac{\text{SOC}}{100}\right)^\beta t^\alpha$$
  其中 **NMC 体系实测拟合 $R^2 = 0.9848$**（RMSE 仅 `1.0655%`，$E_a = 21.35\,\text{kJ/mol}$，$\alpha=0.5084$），**LFP 体系 $R^2 = 0.9622$**。运行中对其求关于时间 $t$ 的解析瞬时导数 $\partial L_{\text{cal}}/\partial t$，从而在全年 365 天仿真中精准捕捉“夏季 35°C 高温 + 高 SOC 停放”带来的巨大日历衰减。

#### （3）跨 387 颗电芯的 PINN 与物理引导 Mamba（PG-Mamba）SOH 估计（[`pinn.py`](../src/v2g/battery/pinn.py) & [`mamba_soh.py`](../src/v2g/battery/mamba_soh.py)）
- **PINN4SOH（单循环特征）**：用两个耦合子网络实现 $\mathcal{F}(x, t) \to \widehat{\text{SOH}}$ 与退化动力学残差网络 $\mathcal{G}(x, t, \hat{u}, \partial_x\hat{u}, \partial_t\hat{u}) \approx 0$，通过自动微分强加偏微分物理残差正则，防止纯黑箱 MLP 在未见电芯/外推区间胡乱震荡。
- **从纯 Mamba 到 PG-Mamba 的核心改进（为什么改？）**：
  1. 单循环特征看不到历史退化惯性，把输入扩展到连续 16 个循环的健康特征序列后，**选择性状态空间模型 Mamba**（线性复杂度 $O(L)$）天然适合刻画长程容量衰减趋势，精度显著高于 CNN-1D 和 Transformer。
  2. 但我们实测发现：**直接给 Mamba 套传统二阶自动微分 PINN-PDE 残差（`PINN-Mamba`），训练慢了 5.1 倍（472.7s vs 92.4s），精度反而没提升（MAPE 1.314% vs 1.3127%）**，因为离散循环序列对循环索引 $k$ 求连续二阶偏导物理失配，且纯数据 Mamba 仍有 **41.39%** 的预测步出现非物理的“容量越用越涨（单调性违背）”。
  3. 因此我们设计了 **PG-Mamba（Physics-Guided Temporal Finite-Difference Mamba）**：舍弃昂贵的二阶自动微分，改用与离散循环天然契合的**一阶时序有限差分物理约束**——在序列内显式惩罚 $\max(0, \widehat{\text{SOH}}_k - \widehat{\text{SOH}}_{k-1} - \delta_{\text{reg}})$（抑制非物理回弹，同时留出微小容差以包容真实锂离子静置再生现象）并约束二阶加速度曲率。

---

### 1.3 理论基础、论文支撑与实测提升

| 对比维度 | Baseline 方法 | 我们的改进方法 | 实测效果对比（全部来自仓库验证日志） | 理论与论文支撑 |
|---|---|---|---|---|
| **单循环 SOH（XJTU 24 芯）** | 线性回归（MAPE `16.85%`）、纯 MLP（MAPE `1.113%`） | **PINN4SOH**（物理残差正则） | MAPE 降至 **`1.042%`**（比线性降 93.8%，比 MLP 相对降 6.4%） | Wang et al., *Nature Communications* 2024 (`wang2024pinn`) |
| **跨 4 数据集 387 电芯多循环 SOH**（HUST / MIT / TJU / XJTU） | 单循环 PINN（`1.941%`）<br/>CNN-1D（`1.715%`）<br/>MLP-Seq（`1.458%`）<br/>Transformer（`1.425%`）<br/>Mamba-Pure（`1.313%`，单调违背 `41.39%`）<br/>2阶微分 PINN-Mamba（`1.314%`，`472.7s`） | **PG-Mamba**（一阶有限差分物理引导 Mamba） | MAPE 降至 **`1.224%`**（全部 4 个数据集均刷新最优：MIT `0.420%`、XJTU `1.278%`、TJU `1.522%`、HUST `1.683%`）；单调性违背压低至 **`37.37%`**；训练耗时仅 **`92.8s`**（比 2 阶 PINN-Mamba 快 **5.1×**） | Gu & Dao, *Mamba* 2023 (`gu2023mamba`); Wang et al., *Nature Commun.* 2024 (`wang2024pinn`) |
| **日历老化建模** | 忽略日历老化或静态常数 | **Stanford Arrhenius 分化学体系模型** | NMC 拟合 **`R² = 0.9848`**，LFP **`R² = 0.9622`**；365 天仿真揭示深圳高温下**日历退化占全年总退化 54%–58%**（`2.03–2.06 pt` vs 循环 `1.45–1.77 pt`） | Lam et al., *Joule* 2025 (`lam2025decade`); Schmalstieg et al., *J. Power Sources* 2014 (`schmalstieg2014holistic`) |
| **快尺度电热+析锂+延迟观测** | 静态库仑计数 + 铭牌内阻 | **2RC-ECM + 析锂延迟池 + Dual-EKF** | 在实测 PJM+UrbanEV 全动态强压力场景（`A6`）下，无保护传统 Rolling-MILP 出现 `5.55 kWh` 缺口与 `-940.14` 惨重代价，耦合 Dual-EKF 与动态护盾后恢复至 **`0.00 kWh` 缺口**、总代价压降 **60.5%**（`-371.46`） | Plett, *J. Power Sources* 2004 (`plett2004ekf2`, `plett2004ekf3`); Lin et al., *J. Power Sources* 2014 (`lin2014electrothermal`); Yang et al. 2018 / Waldmann et al. 2018 (`yang2018plating`, `waldmann2018plating`) |

---

## 第二块：状态翻译与电池柔性核算（高维电化学状态 → 电网听得懂的凸边界与单价）

### 2.1 这一块的本质定位

电网调度器（无论是 LP/MILP、MPC 还是 Safe-RL）根本看不懂“负极过电位、双 RC 极化电压、SEI 膜增厚速率”这些电化学变量。电网只听得懂两类语言：
1. **当前我最多能充多少、最多能放多少？** —— 即安全可行功率区间 $[P^{\min}_{t}, P^{\max}_{t}]$（kW）；
2. **你让我多充/多放 1 度电，电池折寿值多少钱？** —— 即边际退化单价 $c^{\text{deg}}_{t}$（CNY/kWh）。

因此，“算出电池柔性”的本质不是传统优化，而是**高维非线性电化学/热/出行约束向低维凸集合与凸成本价格的降维映射（State-to-Flexibility Translation）**。

核心代码位于：
- [`src/v2g/flexibility/flex.py`](../src/v2g/flexibility/flex.py)：单车后向可达集（Backward Reachability）、热降额功率上限、基于内阻/端电压上限的电压降额、动态共形推理（ACI）离网防缺口护盾、状态相关边际退化定价。
- [`src/v2g/flexibility/agg.py`](../src/v2g/flexibility/agg.py)：多车聚合（Minkowski 区间叠加）与边际价格优先分解（Merit-order Allocation）。
- [`src/v2g/annual/annual_coupled_env.py`](../src/v2g/annual/annual_coupled_env.py) 中的 `compute_battery_flexibility_and_price()`：面向 10–20 个大规模 ZEA 聚合车队的区域级电–热–SOH 柔性包络与边际折寿价实时翻译接口。

---

### 2.2 具体实现了什么算法、为什么要做三项核心改进

#### （1）后向可达集计算“不误出行的刚性下界”（[`flex.py`](../src/v2g/flexibility/flex.py)）
如果一辆车 75 分钟后就要开走、离目标电量还差 11.4 kWh、充电桩最大 11 kW，那么它哪怕现在电价很贵，这一拍至少也得充 +4 kW，绝对不能再去 V2G 放电，否则到点交不出车。
- 我们通过**多步后向可达性递推**（考虑剩余停留步数、充电效率 $\eta_{\text{ch}}$ 与功率爬坡率 $\Delta P_{\max}$），精确反推出每辆车当前步必须满足的最小功率下界 $P^{\text{lo}}_{\text{trip}}$ 和最大功率上界 $P^{\text{hi}}_{\text{trip}}$。

#### （2）电–热–电压三重物理降额收缩上/下界（改进传统“铭牌常数边界”）
- **传统 Baseline 的缺陷**：只用充电桩铭牌 $[-P_{\max}, +P_{\max}]$ 和静态 SOC 区间 $[0.2, 0.9]$，结果一到深圳盛夏 37°C 或寒冬/老龄电池高内阻场景，调度器下发的功率直接把电芯干到热失控边缘或端电压超限。
- **我们的改进**：将电池数字孪生的内部状态 $(h, T_{\text{cell}}, \hat{R}_0)$ 显式折叠进边界：
  - **高温热降额**：电芯温度超过 $37.5^\circ\text{C}$ 线性收缩功率上限（最低收缩至 55%）；
  - **低温高内阻降额**：电芯低于 $11^\circ\text{C}$ 或老电池内阻 $\hat{R}_0$ 升高时，按截止电压 $V_{\max}/V_{\min}$ 与 $I\hat{R}_0$ 压降反解安全电流上限，从根源阻断低温析锂与过压；
  - **SOH 衰减同步缩放**：容量随 365 天真实 SOH 衰减自动收紧，杜绝“按新电池容量过度放电”。

#### （3）自适应共形推理（ACI）抗离网不确定性护盾（[`flex.py`](../src/v2g/flexibility/flex.py)）
- **痛点**：现实中车主可能比申报时间提前 15–30 分钟拔枪走人。如果后向可达集死信申报离网时间，车主提前离网就会产生严重电量缺口。
- **改进**：在 `flex.py` 中引入 **Adaptive Conformal Inference（ACI，Gibbs & Candès, NeurIPS 2021）** 与动态鲁棒管（Dynamic Tube），根据在线观测到的预测残差自适应调整安全裕度分位数，动态抬高靠近离网前的充电下界，在分布漂移下仍保持理论覆盖率保证。

#### （4）状态相关边际退化单价 $c^{\text{deg}}$（让调度器自己“算账保护电池”）
- **传统 Baseline 的缺陷**：把电池折寿当成一个固定常数（如固定 0.25 CNY/kWh）甚至完全不计入实时决策。
- **我们的改进**：把 XJTU 分箱循环斜率、电芯温度应力与实测内阻比实时折算成边际折寿单价（CNY/kWh）：
  $$c^{\text{deg}}_{z,t} = V_{\text{loss}}\cdot k_{\text{mid}}\cdot s_{\text{crate}}\cdot m_{\text{soc}}(\text{SOC})\cdot \exp\!\big(0.032(T_{\text{cell}}-25)_+ + 0.022(12-T_{\text{cell}})_+\big)\cdot \frac{\hat{R}_0}{R_{0,\text{nom}}}$$
  这样一来，**高 SOC、高温、老龄高内阻的电池会自动报出更高的“出卖柔性的价格”**。上层调度器无需写死复杂的电化学规则，光靠最小化总成本，就会自然而然地让低温、中低 SOC、健康状态好的电池去承担峰谷套利和 V2G，而绕开脆弱电池！

---

### 2.3 如何衡量“状态翻译”的好坏？实测效果如何？

这一块不是单纯的“预测准确度”，而是用 **三个闭环可测指标** 衡量：
1. **物理可行性（不违约、不过温/过压）**：经翻译后的边界发给电网，真机执行时是否出现欠充缺口或越限？
2. **保守度损失（Price of Conservatism）**：边界不能缩得太死，否则白白浪费峰谷套利与调频空间。
3. **跨工况经济-寿命权衡响应**：当电池折寿估值 $V_{\text{loss}}$ 翻倍时，调度器能不能看懂升高的 $c^{\text{deg}}$ 并自动减载延寿？

**实测证据**：
- 在 Case B 的 $V_{\text{loss}}$ 敏感度扫描中（106 天未见四季测试集）：不具备状态翻译的 `KF-Rolling` 无论电池折寿单价是 `800` 还是 `3200 CNY/pt`，其累计 SOH 衰减都死死停在 `1.069 pt` 毫无反应；而接入状态翻译边界与边际单价的 `Safe-RL`，在 $V_{\text{loss}}$ 升至 `2.0× (3200 CNY/pt)` 时，**主动把 SOH 衰减压低至 `1.061 pt`（低于基线），同时日均总成本仍比基线低 `1,964 CNY/d`**！
- 在 B5 动态电热析锂+通信延迟实验（`results/dynamic_twin/report.json`）的真实 PJM+UrbanEV 压力工况 `A6` 中，使用动态共形翻译护盾的 `CausalAGC+DynShield` 将离网充电缺口从无护盾基准的 **`5.55 kWh` 直接压到 `0.00 kWh`**。
- **论文支撑**：Kempton & Tomić (*J. Power Sources* 2005, `kempton2005vehicle`)、Gibbs & Candès (*NeurIPS* 2021, `gibbs2021adaptive`)、Sagaria et al. (*Applied Energy* 2025, `sagaria2025v2g`)。

---

## 第三块：大规模多区耦合调度入网（车–算–网三尺度协同优化与求解器全谱系）

### 3.1 这一块的本质定位

拿到电池柔性边界和折寿单价后，进入真正的**大规模随机动态耦合优化问题**：
- **对象**：10 个（可扩展至 4–20 个）空间异质的**零排放区域聚合商（ZEA）**，接入 20 kV 强化 IEEE 33 节点配电网；每个 ZEA 同时管辖数百辆 EV 的充放电/V2G 枢纽和本地边缘计算服务器集群（承担三类异质算力：即时关键 FDL、可延迟积压 BDL、可跨区迁移 IDL + 应急雾计算 VFC），两者共享同一台配电变压器接入上限 $U^{\text{tot}}_z$。
- **难点**：
  1. **强时空耦合**：算力功耗呈凸二次增长、BDL 队列跨时段滚存、EV 未满足负荷滚存、33 节点辐射状馈线电压沿支路全局耦合；
  2. **部分可观测与随机性**：实时只能看到含 ICT 噪声和可能丢包的聚合遥测，不知道未来电价/负荷/到达量；
  3. **在线毫秒级时延硬约束**：多步优化器在区域数 $Z$ 扩大后计算耗时线性/超线性膨胀，难以满足实时滚动响应。

为了彻底回答“不同优化范式在这类问题上到底谁最强、各自边界在哪”，仓库实际上实现了 **完整覆盖五大方法家族的求解器体系**：
1. **全年三尺度主框架（*Energy* 论文核心，[`src/v2g/annual/`](../src/v2g/annual/)）**：
   - 中尺度日前层：**风险感知 CVaR + 卡尔曼滤波 mini-batch 协同 PSO（[`day_ahead_cvar_envelope.py`](../src/v2g/annual/day_ahead_cvar_envelope.py)）**
   - 快尺度实时主方法：**集中式 16 分位分布式 `CVaR-SAC`（Safe-RL）** & **分布式拓扑感知 `GNN-MAPPO`（[`rolling_rl_agents.py`](../src/v2g/annual/rolling_rl_agents.py)）**
   - 快尺度五大外部主流基准：**`KF-Rolling`**、**`SSD`（随机规划追索）**、**`ARO`（自适应鲁棒优化）**、**`G-MPC`（多步 HiGHS 线性 MPC）**、**`Vanilla-SAC`（无安全层纯 RL）**（[`rolling_benchmarks.py`](../src/v2g/annual/rolling_benchmarks.py)）
2. **底层单站/多区算法实验库（[`src/v2g/algorithms/`](../src/v2g/algorithms/)）**：
   - **数学规划家族**（[`solvers.py`](../src/v2g/algorithms/solvers.py), [`mpc.py`](../src/v2g/algorithms/mpc.py), [`stochastic.py`](../src/v2g/algorithms/stochastic.py), [`distributed.py`](../src/v2g/algorithms/distributed.py)）：`Std-MILP`、`Rolling-MILP`、`Oracle-MILP`（全知上界）、`DP-MPC`、`TwoStage-Stoch`、`ADMM` 分布式优化、`SOCP-OPF` 二阶锥精确潮流；
   - **进化与启发式算法家族**（[`heuristics.py`](../src/v2g/algorithms/heuristics.py), [`cem.py`](../src/v2g/algorithms/cem.py)）：`GA`、`DE`、`PSO`、`SA`、`CMA-ES`、`CEM`、`Memetic-PSODE`、`NSGA-II / NSGA-III` 多目标帕累托优化；
   - **强化学习家族**（[`sac.py`](../src/v2g/algorithms/sac.py), [`policy.py`](../src/v2g/algorithms/policy.py)）：`SAC`、`PPO`、`TD3`、`DDPG`、`QR-DQN`、`HRL` 分层 RL、`OPD` 特权蒸馏。

---

### 3.2 核心架构与两项核心 RL 算法是怎么设计、为什么这样改的

#### （1）为什么采用“日前 CVaR 包络 + 实时滚动 RL”的双层分解，而不是让 RL 直接从零裸控？
- **痛点**：如果让 `Vanilla-SAC` 直接在 40 维连续动作空间里盲目探索充放功率和算力，既学不会 24 小时跨期峰谷套利，又会高频撞穿 33 节点配电网电压红线。
- **我们的架构设计（[`day_ahead_cvar_envelope.py`](../src/v2g/annual/day_ahead_cvar_envelope.py)）**：
  - **中尺度日前层**在每天开始前，仅使用**严格早于当日的历史残差池**构建场景，优化未来 24 小时的参考轨迹 $(P^{\text{ref}}, S^{\text{ref}})$ 与双向弹性备用走廊 $(R^{\text{up}}, R^{\text{down}})$，目标中显式引入 Rockafellar–Uryasev **$\text{CVaR}_{0.90}$ 尾部风险**，并通过 LinDistFlow 预先筛除不可行日前基线。同时支持标量卡尔曼滤波 mini-batch 协同 PSO 搜索（离线仅耗时 `0.10 s` @ $Z=10$）。
  - **快尺度实时层**不从零猜功率，而是**在已发布的日前包络内输出归一化残差动作 $\tilde{\mathbf{a}}\in[-1,1]^{Z\times 4}$**。这把搜索空间缩小了一个数量级，还天然继承了日前层的全局 24h 远见。

#### （2）集中式 `CVaR-SAC`（Safe-RL，[`rolling_rl_agents.py`](../src/v2g/annual/rolling_rl_agents.py)）做了什么改进？
相比标准最大熵 SAC（Haarnoja et al., ICML 2018），我们做了三项针对能源高风险调度的关键改造：
1. **16 分位分布式 Critic + 低尾 CVaR 策略目标**：用双 `QuantileCritic` 替代标量 Q 网络，以非对称分位 Huber 损失学习回报完整分布（Dabney et al., AAAI 2018），Actor 直接最大化 $(1-w)\mathbb{E}[Q] + w\cdot \text{CVaR}_{0.25}(Q)$，专门压制极端高温日/晚高峰日的尾部天价罚金。
2. **因果信念观测 + 跨年 SOH 随机化训练**：输入经卡尔曼滤波平滑后的 4 维区域信念偏差、当前电池 $(\text{SOC}, \text{SOH}, T_{\text{cell}}, c^{\text{deg}})$ 与日/年周期正余弦编码；训练期每回合随机采样全年四个季节的日期与 $[0.905, 0.985]$ 全范围 SOH，保证模型从年初用到年末不退化。
3. **纯因果信念暖启动 + 冻结标准化**：前 32 天用严格零未来泄露的因果信念锚定动作做短暂热启动与衰减正则，并冻结观测标准化器，彻底消除了 off-policy RL 在跨季节非平稳电价下的多随机种子发散问题。

#### （3）为什么分布式 `GNN-MAPPO`（[`rolling_rl_agents.py`](../src/v2g/annual/rolling_rl_agents.py)）比集中式 `Safe-RL` 更强？
这是本仓库最有洞察力的工程与学术发现之一：
- **集中式 `Safe-RL` 的结构瓶颈**：它把 10 个 ZEA 的状态拉平成一条 112 维长向量喂给全连接 MLP，再一次性吐出 40 维动作。MLP 不知道哪个 ZEA 在馈线首端、哪个在电压最脆弱的末端，随着区域数 $Z$ 增加，维度灾难导致联合策略欠拟合。
- **`GNN-MAPPO` 的拓扑归纳偏置**：
  1. **馈线图邻接消息传递**：依据 IEEE 33 节点辐射状树上两两母线的最短跳数构造指数衰减邻接矩阵 $\mathbf{A}_{\text{feeder}}\in\mathbb{R}^{Z\times Z}$。每个 ZEA 共享同一个轻量级 **2 层图神经网络 Actor**（`GNNDecentralizedActor`），读取本区 18 维局部观测，经两跳邻域消息聚合输出本区 4 维动作。
  2. **CTDE 集中训练 + 去中心化执行**：训练期用置换不变图池化 `CTDEGraphCritic`（Mean + Max Pooling）计算全局价值与 GAE 优势；部署期完全丢弃 Critic，各 ZEA 仅靠本地传感器与邻区轻量消息即可并行推理。
  3. **三大天然优势**：① 参数共享极大提升了样本效率，策略质量反超扁平集中式 MLP；② **零样本跨规模迁移**——只在 $Z=10$ 上训练一次，无需重训即可直接部署到 $Z\in\{4, 6, 8, 15, 20\}$；③ **抗云–边通信丢包**——广域网丢包 30% 时，集中式云协调器拿不到远端全量状态，而本地边缘 GNN 智能体始终直读本区传感器，鲁棒性碾压集中式架构。
- **稳定训练关键工程技巧**：在早期版本中，在线 PPO 曾因观测分布滑动与初期 Critic 误差过大导致策略抖动；我们通过“热启动采样后立即冻结 `RunningObsNormalizer` + 提前 120 步预训练 `CTDEGraphCritic` + 前半程衰减锚定正则”，实现了 3 随机种子极低方差稳定收敛。

---

### 3.3 实测对比全谱系 Baseline：到底提升了多少？

#### A. 全年 365 天 10-ZEA 三轨道主实验（`results/energy_paper/case_{a,c,d}.json`）

| 调度方法 | 范式分类 | 全年 365d 日均成本 (CNY/d) | 全年总成本 (kCNY/yr) | 尾部风险 $\text{CVaR}_{0.90}$ (CNY/d) | 106d 严格未见四季 (CNY/d) | 37d 原生实测 UrbanEV (CNY/d) | 馈线越限率 (%) | 在线推理耗时 (ms/slot, Z=10) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`KF-Rolling`** | 线性卡尔曼滚动基线 | 190,013.2 | 69,354.8 | 234,715.0 | 185,528.3 | 155,718.6 | 0.00% | 1.81 |
| **`Vanilla-SAC`** | 无安全层纯 RL | 173,795.8 | 63,435.5 | 220,480.8 | 170,456.1 | 146,748.3 | 0.03% | 1.86 |
| **`G-MPC`** | 多步 HiGHS 线性 MPC | 166,222.2 | 60,671.1 | 199,767.9 | 163,904.3 | 141,639.7 | 0.00% | 10.24 |
| **`ARO`** | 自适应鲁棒盒式对冲 | 165,958.3 | 60,574.8 | 198,396.9 | 163,315.9 | 140,100.5 | 0.00% | 1.41 |
| **`SSD`** | 情景随机规划追索 | 165,931.2 | 60,564.9 | 201,192.0 | 163,475.4 | 140,900.2 | 0.00% | 1.36 |
| **`Safe-RL` (CVaR-SAC)** | **本文集中式安全 RL** | 177,308.0 | 64,717.4 | 214,663.9 | 174,954.1 | 151,835.1 | **0.00%** | **2.29** |
| **`GNN-MAPPO`** | **本文分布式图 MARL** | **163,838.2** | **59,800.9** | **195,743.4** | **161,572.8** | **139,032.0** | **0.00%** | **2.66** |

> **关键定量提升结论**：
> 1. **相对 `KF-Rolling` 线性滚动基线**：
>    - **`GNN-MAPPO`** 全年总成本直降 **13.8%**（省 **`9,553.9 kCNY/yr`**，365 天配对 Wilcoxon $p = 1.43\times 10^{-61}$），$\text{CVaR}_{0.90}$ 降 **16.6%**，EV 未满足需求降 **73.2%**（`5,099` vs `19,062 kWh/d`），BDL 算力积压降 **90.7%**（`115.5` vs `1,243.4 unit`）。
>    - **`Safe-RL`（CVaR-SAC）** 全年总成本降 **6.7%**（省 **`4,637.4 kCNY/yr`**，$p = 1.44\times 10^{-57}$），$\text{CVaR}_{0.90}$ 降 **8.5%**，EV 未满足需求降 **46.9%**，BDL 积压降 **53.3%**。
> 2. **相对全部外部主流范式（`SSD / ARO / G-MPC / Vanilla-SAC`）**：
>    - **`GNN-MAPPO` 在全年 365 天、106 天未见四季、37 天实测 UrbanEV 三条轨道上全部排名第 1**，日均成本与尾部风险双双击败最强外部基准 `SSD`/`ARO`/`G-MPC`。
> 3. **实时计算与大规模可扩展性（Case D）**：
>    - 在 $Z=10$ 时，`Safe-RL`（`2.29 ms/slot`）和 `GNN-MAPPO`（`2.66 ms/slot`）比多步 `G-MPC`（`10.24 ms/slot`）**快 3.8×–4.5×**；扩展到 $Z=20$ 时，`GNN-MAPPO` 零样本迁移仅需 **`4.57 ms/slot`**，而 `G-MPC` 已涨至 `19.92 ms/slot`（快 **4.4×**）。
> 4. **云–边通信丢包鲁棒性（Case D，丢包率 0% → 30%）**：
>    - 丢包率飙升至 30% 时，`GNN-MAPPO` 成本漂移仅 **`+0.23%`**（`164.22 → 164.61 kCNY/d`），稳定领先集中式 `Safe-RL` 超过 **`10.5 kCNY/d`**。

#### B. 底层单站多算法族横向基准（`results/{solvers,heuristics,rl}/report.json`，20 EV / 96 步）
仓库底层同时保留了完整的算法横向 benchmark（指标为单日净成本的负值 `reward_mean`，越大/越接近 0 越好）：
- **规则与数学规划**：`Rule (-447.39)` < `TwoStage-Stoch (-392.66)` < `DP-MPC (-378.26)` < `Std-MILP (-303.00)` < `Rolling-MILP (-290.73)` < `Oracle-MILP 全知理论上限 (-228.01)`；
- **进化与启发式算法**：`CEM (-388.97)` < `SA (-358.84)` < `GA (-286.87)` < `Memetic-PSODE (-279.53)` < `PSO (-277.24)` < `DE (-271.10)` < **`CMA-ES (-267.24)`**；
- **深度强化学习家族**：`PPO (-375.12)` / `HRL (-374.73)` / `SAC-Full (-374.11)` < `ShieldedWarmSAC (-355.58)` < `TD3 (-332.16)` < `DDPG (-313.08)` < **`QR-DQN (-289.22)`**。
> 这一组对比也从侧面解释了为什么我们在 *Energy* 论文主框架里把**“分布式分位数（QR 思想）+ 连续控制 SAC + 安全护盾 + 图网络多智能体（GNN-MAPPO）”**结合在一起——单打独斗的纯 PPO/SAC 在强约束多阶段问题上远远跑不过带物理先验和分布风险建模的融合架构。

**理论与论文支撑**：Rockafellar & Uryasev (*J. Risk* 2000, `rockafellar2000optimization`)、Haarnoja et al. (*ICML* 2018, `haarnoja2018sac`)、Dabney et al. (*AAAI* 2018, `dabney2018distributional`)、Yu et al. (*NeurIPS* 2022, `yu2022mappo`)、Ge et al. (*Applied Energy* 2026, `ge2026risk`)、Gupta et al. (*IEEE TSG* 2025, `gupta2025gmpc`)、Ren et al. (*IEEE TTE* 2025, `ren2025aro`)、Puech et al. (*IEEE ISGT Europe* 2024, `puech2024ssd`)、Huangfu & Hall (*MPC* 2018, `huangfu2018parallelizing`)。

---

## 第四块：闭环反馈与电池/电网硬安全保护

### 4.1 这一块到底指什么？本质是什么？

很多人以为“调度器算出功率指令”就结束了，其实真正的工程闭环在这里才形成。所谓**“再反馈保护电池（与配电网）”**包含 **快、慢两条闭环反馈链路**：

1. **快尺度物理硬安全层（实时拦截——绝不相信神经网络的原始输出）**：
   - 任何 RL 策略（无论奖励惩罚调得多大）在未见极端峰荷或传感器噪声下都有可能输出越限动作。
   - 因此在动作真正施加到物理电池和 33 节点配电网之前，必须经过**无条件执行的两级硬安全投影（Hard Safety Shield）**，把越界动作拉回物理安全域。
2. **慢尺度跨日健康状态回写（365 天滚雪球演进——不重置 SOH）**：
   - 每一拍真正执行下去的充放电流与热负荷，会通过真实 XJTU 循环老化与 Stanford 日历老化公式产生不可逆的 SOH 损耗和内阻增长 $R_0 \uparrow$；
   - 这些退化**严格跨日累计一整年（365 天绝不重置）**，并在第二天凌晨反哺回第一块的电池孪生和第二块的日前健康包络——昨天过度压榨了电池，今天可用功率上限就会收紧、折寿单价 $c^{\text{deg}}$ 就会涨价，逼迫系统在全生命周期尺度上真正学会“爱惜电池”。

核心代码位于：
- [`src/v2g/edge_service/safety_shield_and_filter.py`](../src/v2g/edge_service/safety_shield_and_filter.py)：Stage 1 解析包络/电池热护盾投影 `project_zea_setpoints_to_envelope` + Stage 2 馈线缓解线性规划 `solve_feeder_relief_allocation_lp` + 区域卡尔曼信念滤波器 `ZEAKalmanBeliefFilter`。
- [`src/v2g/annual/annual_coupled_env.py`](../src/v2g/annual/annual_coupled_env.py)：两级硬安全层联动、`LinDistFlow` 实时校核、精确前推回代 AC 潮流审计（[`src/v2g/grid/ac.py`](../src/v2g/grid/ac.py)）、单源物理账本与 365 天 SOH/内阻跨日状态推进。
- [`src/v2g/problem/safety.py`](../src/v2g/problem/safety.py)：单站多车动态共形安全护盾与电网安全投影。

---

### 4.2 关键技术实现与两项“血泪坑”换来的核心改进

#### （1）Stage 1 解析护盾：把“电池保护”写死在执行门口
`project_zea_setpoints_to_envelope` 对每个 ZEA 的 4 维原始设定点 $(P^{\text{raw}}, S^{\text{raw}}, x^{\text{mig}}, x^{\text{vfc}})$ 做闭式解析投影（亚毫秒级，零求解器开销）：
1. EV 功率先截断到 **日前备用走廊 $\cap$ 电池孪生电–热–SOC 安全区间 $[\underline{P}^{\text{twin}}, \bar{P}^{\text{twin}}]$**；
2. 边缘算力、IDL 迁移与 VFC 各自截断到日前允许走廊；
3. 检查区域共享配变上限 $P^{\text{ch}} + g_z(S) + \kappa^{\text{vfc}} x^{\text{vfc}} + P^{\text{bg}} \le U^{\text{tot}}_z$：若超限，优先按比例回退高凸功耗算力与充电增量，绝不击穿配变。

#### （2）Stage 2 精确电压灵敏度 HiGHS 缓解 LP（为什么比普通缓解 LP 强？）
- **曾经踩过的真实工程坑**：早期 Stage 2 缓解 LP 对所有 10 个 ZEA 按统一 1:1 权重削减总功率。结果在深圳盛夏晚高峰，LP 挑着便宜的馈线首端 ZEA（如母线 1、2）减负荷，但首端减负荷对馈线最末端（如 16、32 号母线）电压抬升微乎其微！导致即便开了安全层，全年依然残留 **3.69%–19.12%** 的电压越限。
- **我们的彻底改进（[`annual_coupled_env.py`](../src/v2g/annual/annual_coupled_env.py) L421–L449）**：
  1. 当 `LinDistFlow` 检出最薄弱母线 $n^* = \arg\min_n V_n < 0.94\,\text{p.u.}$ 时，直接从馈线拓扑路径矩阵中提取**精确的线性电压灵敏度向量**：
     $$\frac{\partial (V_{n^*}^2)}{\partial P_z} = \frac{2}{S_{\text{base}}}\,\mathbf{r}_{\text{path}(n^*)}^\top \mathbf{M}_{\text{sub}}[:, b_z]$$
  2. 用该精确灵敏度对各区削减能力与削减成本加权后送入 **HiGHS LP（`solve_feeder_relief_allocation_lp`）**，精准定位“花最少钱就能把最弱母线电压抬起来”的关键末端区域进行靶向微调；
  3. 设置两梯队保护：前 3 轮只在日前下调备用内优雅微调；若遇极端叠加尖峰仍不足，第 4–8 轮触发**紧急可行性截断**，允许下探至物理 V2G 支撑与 FDL 保底线，将全年 8,760 小时 `LinDistFlow` 越限率从 19% **彻底归零到 `0.00%`**！

#### （3）精确前推回代 AC 潮流事后审计（诚实揭示线性潮流的真实物理误差）
很多论文只跑直流潮流或简化 `LinDistFlow` 就宣称“100% 满足交流配电网约束”。我们在 [`src/v2g/grid/ac.py`](../src/v2g/grid/ac.py) 实现了完整的非线性前推回代交流潮流（Forward–Backward Sweep AC Power Flow），并在 Case D 中对全年 **8,760 个小时逐拍做离线 AC 审计**。

---

### 4.3 实测验证结果：没有第四块会怎样？

| 验证实验（来源：`results/energy_paper/case_{b,d}.json`） | 对照状态 | 实测结果与工程启示 |
|---|---|---|
| **拆掉硬安全层（Case B `Abl-5` vs `Safe-RL`）** | 关闭 Stage 1/2 护盾 vs 开启两级护盾 | 拆掉护盾后，全年馈线越限率从 **`0.00%` 飙升至 `13.39%`**，同时因为产生高额越限与失配罚金，全年总成本反增 **`+1,311 kCNY/yr`**（`66,028.7` vs `64,717.4 kCNY/yr`）。证明安全护盾不是拖累经济性的累赘，而是**安全与经济双赢的必需品**。 |
| **拆掉卡尔曼滤波（Case B 噪声扫描 `2.0×` ICT 噪声）** | `No-Filter` vs `KF-Rolling` vs `Belief + Safe-RL` | 当传感器噪声放大到 2 倍时，`Belief + Safe-RL` 日均成本几乎纹丝不动（`172,581 → 172,544 CNY/d`），$\text{CVaR}_{0.90}$ 稳定压低在 `210.4 kCNY/d`（比 `KF-Rolling` 低 `23.9 kCNY/d`）。 |
| **8,760 小时精确 AC 潮流审计（Case D）** | 全年 365 天 × 24h 非线性 AC 校核 | `LinDistFlow` 与精确非线性 AC 潮流之间的全年最大母线电压偏差仅 **`2.16–2.20 milli-p.u.`**（`Safe-RL`: `0.00216 p.u.`，`GNN-MAPPO`: `0.00220 p.u.`），但因为 RL 紧贴 `0.940 p.u.` 下限榨取经济性，这 `0.002 p.u.` 的线性化网损误差会造成约 `19.7%–26.7%` 时段的微幅 AC 电压略低于 `0.940`（落在 `0.9378–0.940`）。我们把这一诚实审计结果直接写入论文 Discussion，给出了极其具体的工程整定建议：**实际工程部署只需在 `LinDistFlow` 安全层内预设 `0.0025 p.u.`（即 0.9425 p.u.）电压收紧裕度，即可在几乎零成本代价下实现 100% 精确 AC 可行**。 |

**理论与论文支撑**：Baran & Wu (*IEEE TPD* 1989, `baran1989network`)、Farivar & Low (*IEEE TPS* 2013, `farivar2013branch`)、Altman (*Constrained MDPs* 1999, `altman1999constrained`)、Kalman (*J. Basic Eng.* 1960, `kalman1960`)。

---

## 全链路总结：四块如何扣成一个整体？

| 闭环阶段 | 数学本质 | 本项目核心算法与创新 | 关键实测收益（已验证） |
|---|---|---|---|
| **① 电池数字孪生** | 物理动力学建模 + 状态/SOH 估计 | 2RC-ECM + 析锂延迟 + Dual-EKF；XJTU 循环 + Stanford Arrhenius 日历；**PG-Mamba（一阶差分物理约束）** | 387 电芯 SOH MAPE 降至 **`1.224%`**，训练快 **5.1×**；NMC 日历拟合 **`R²=0.985`** |
| **② 算出电池柔性** | 高维电化学状态 → 凸边界 + 边际定价 | 后向可达集 + 高/低温与内阻降额 + **ACI 动态共形护盾** + 状态相关折寿单价 $c^{\text{deg}}$ | 真实压力工况缺口 **`5.55 → 0.00 kWh`**；$2\times V_{\text{loss}}$ 下自动降 SOH 衰减且降总成本 |
| **③ 调度电池入网** | 大规模随机多区耦合动态优化 | 日前 CVaR-PSO 健康包络 + 实时 **16 分位 CVaR-SAC** & **拓扑感知 GNN-MAPPO**（+ 全谱系 MILP/MPC/EA/RL 对照） | 全年 365 天成本降 **13.8%**（$p=1.43\times 10^{-61}$），三轨道全面第 1，比 G-MPC 快 **4.2×**，30% 丢包漂移仅 **0.23%** |
| **④ 反馈保护电池** | 实时硬安全投影 + 慢尺度寿命闭环 | Stage 1 解析包络/热护盾 + **Stage 2 精确电压灵敏度 HiGHS 缓解 LP** + 8760h AC 审计 + 365 天跨日 SOH 回写 | `LinDistFlow` 越限率 **`13.39% → 0.00%`**；8760h 精确 AC 误差仅 **`2.16–2.20 milli-p.u.`** |
