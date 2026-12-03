# 技术深度拆解：从电池数字孪生到全年车–算–网闭环调度

> 本文按系统闭环的四个核心阶段——**① 电池数字孪生 → ② 算出电池柔性 → ③ 调度电池入网 → ④ 闭环反馈保护电池**——分块详述仓库中每一块实现了什么算法、代码里如何落地、相对传统基线做了哪些改进以及原因、背后的理论与公开论文依据、所用公开数据来源，以及在 **10-ZEA IEEE 33 节点全网** 上实测对比数学规划、进化与启发式、强化学习三大家族共 13 种方法的定量结果。  
> 文中所有数字均直接来自仓库已落盘的实测日志（[`data/`](../data/) 与 `results/`），所有源码、数据来源与参考文献均可直接点击跳转。

```mermaid
flowchart LR
    S1[1. 电池数字孪生<br/>2RC-ECM + Dual-EKF / PINN / PG-Mamba<br/>387芯循环数据 + 232芯日历老化] -->|SOC, T_cell, R_0, SOH| S2[2. 算出电池柔性 / 状态翻译<br/>后向可达集 + 热/电压降额<br/>ACI共形护盾 + 边际折寿单价 c_deg]
    S2 -->|凸功率边界与边际单价| S3[3. 10-ZEA 33节点全网调度入网<br/>日前CVaR-PSO包络 + 实时三大家族13方法<br/>数学规划 / 进化启发式 / 强化学习]
    S3 -->|原始调度设定点| S4[4. 反馈保护电池与电网<br/>Stage-1包络与热护盾 + Stage-2电压灵敏度LP<br/>AC潮流审计 + 365天SOH/R_0跨日回写]
    S4 -->|实发电流与温升 -> 更新次日SOH与内阻| S1
```

---

## 零、公开数据来源与仓库各模块使用边界

本仓库严格区分公开实测数据与衍生外推数据，本地列级溯源登记于 [`data/README.md`](../data/README.md) 与 [`data/annual_365d_manifest.json`](../data/annual_365d_manifest.json)。全部数据源按电池侧与电力交通侧分列如下。

### 0.1 电池多实验室全量数据集（387 颗循环电芯 / 310,705 条循环 + 232 颗十年日历电芯）

由 [`initial_materials/13W/`](../initial_materials/13W/) 中 [Wang et al., Nature Communications 2024](https://doi.org/10.1038/s41467-024-48779-z) 论文引入的四合一跨实验室锂电池数据集（本地存放于 `data/nature2024/data/`，统一 16 维充电健康特征由 [PINN4SOH 官方仓库](https://github.com/wang-fujin/PINN4SOH) / [Zenodo 11046967](https://doi.org/10.5281/zenodo.11046967) 整理），叠加 Stanford 十年日历老化数据集，共同支撑第一块电池数字孪生：

- **HUST（华中科技大学）数据集** —— 官方来源：[Mendeley Data nsc7hnsg4s/2](https://data.mendeley.com/datasets/nsc7hnsg4s/2)
  - 化学体系与规模：磷酸铁锂 LiFePO4，1.1 Ah，30 °C，77 种多阶段放电协议，本地已核验 **77 颗电芯 / 144,366 条循环**。
  - 仓库使用位置：全量 387 芯 PINN4SOH 训练与评测（[`train_pinn_full.py`](../scripts/train/train_pinn_full.py)）、多循环序列 PG-Mamba / Mamba / Transformer / CNN-1D / MLP-Seq 训练与评测（[`train_mamba_soh.py`](../scripts/train/train_mamba_soh.py)、[`train_pg_mamba.py`](../scripts/train/train_pg_mamba.py)）、跨化学体系迁移源域（[`train_transfer.py`](../scripts/train/train_transfer.py)）。
- **MIT（MIT–Stanford）数据集** —— 官方来源：[MATR.io 官方数据门户](https://data.matr.io/1/projects/5c48dd2bc625d700019f3204)
  - 化学体系与规模：磷酸铁锂 LiFePO4，1.1 Ah，30 °C，3 个批次多步快充协议，本地已核验 **125 颗电芯 / 85,577 条循环**。
  - 仓库使用位置：与 HUST 共同参与全部 387 芯 SOH 训练评测与跨化学体系迁移源域；同时也是 `13W` 中第 4 篇文献 [Safitri et al., Results in Engineering 2025](https://doi.org/10.1016/j.rineng.2025.104235) 早期寿命预测所用核心公开基准。
- **TJU（同济大学）数据集** —— 官方来源：[Zenodo 6405084](https://zenodo.org/record/6405084)
  - 化学体系与规模：高镍三元 NCA / NCM / NCM+NCA 三个子集，2.5–3.5 Ah，25 / 35 / 45 °C，本地已核验 **130 颗电芯 / 57,465 条循环**。
  - 仓库使用位置：参与全量 387 芯 PINN4SOH 与 PG-Mamba 训练评测；同时在 [`train_transfer.py`](../scripts/train/train_transfer.py) 中作为**整库留出的未见目标域**，专门验证 Zero-shot、CORAL 无监督域适应与 1/3/5 芯 Few-shot 跨化学体系迁移。
- **XJTU（西安交通大学）数据集** —— 官方来源：[Zenodo 10963339](https://doi.org/10.5281/zenodo.10963339)
  - 化学体系与规模：三元 LiNi0.5Co0.2Mn0.3O2，2.0 Ah，6 个批次（2C / 3C / R2.5 等），本地已核验 **55 颗电芯 / 23,297 条循环**。
  - 仓库使用位置：全部 55 芯参与 387 芯 PINN4SOH、PG-Mamba 与迁移源域；另外 24 芯同温 2C / 3C / R2.5 同型号 NMC 专门用于标定乘用车 NMC 循环退化基准斜率 $k_{\text{mid}}$（[`fit_aging.py`](../scripts/fit_aging.py) 输出 [`data/aging_fit.json`](../data/aging_fit.json)）。
- **关于为何循环斜率 $k_{\text{mid}}$ 不把四个数据集混算平均的物理说明**：HUST 与 MIT 为磷酸铁锂 LFP，TJU 混有高镍 NCA 与 45 °C 加速子集，物理退化机理与斜率量级迥异，绝不能跨化学体系强行合并平均。仓库的做法是让 SOH 深度学习观测器吃进全部 4 库 387 芯 / 310,705 条循环并按各自额定容量独立归一化验证泛化力，而 NMC 乘用车物理仿真斜率严格选用同为 NMC 体系的 XJTU 24 芯标定，与下述 NMC 日历老化保持化学体系一致。
- **Stanford 十年日历老化数据集** —— 官方来源：[OSF ju325](https://osf.io/ju325/) / [官方 GitHub](https://github.com/viveklam/Joule-Decade-Calendar-Aging)（[Lam et al., Joule 2025](https://doi.org/10.1016/j.joule.2024.11.013)）
  - 化学体系与规模：本地含 **232 份电芯汇总 JSON**，覆盖 LCO（58 芯）、LFP（80 芯）、NCA（50 芯）、NMC（12 芯）多温度多 SOC 静置退化记录。
  - 仓库使用位置：由 [`fit_calendar_aging.py`](../scripts/fit_calendar_aging.py) 按化学体系分层拟合 Arrhenius 日历老化参数至 [`data/calendar_aging_fit.json`](../data/calendar_aging_fit.json)，全年 365 天仿真默认调用 NMC 并支持一键切换 LFP / NCA / LCO。

### 0.2 电力、交通、调频与气象公开数据集

- **深圳 UrbanEV 275 站充电与电价数据集** —— 官方来源：[Dryad 数据集](https://doi.org/10.5061/dryad.np5hqc04z) / [Li et al., Scientific Data 2025](https://doi.org/10.1038/s41597-025-04874-4)
  - 2022-09-01 至 2023-02-28 共 181 天（4,344 小时 × 275 站）真实充电负荷、时长与分时电价，确定性聚为 10 个空间异质 ZEA，构建 [`data/annual_365d_zea.npz`](../data/annual_365d_zea.npz) 的原生实测段（`is_native_urbanev_day=True`），对应 `13W` 第 3 篇 [Ge et al., Applied Energy 2026](https://doi.org/10.1016/j.apenergy.2026.128600) 城市测试场景。
- **Open-Meteo 深圳全年 8,760 小时气象归档** —— 官方来源：[Open-Meteo API](https://open-meteo.com/) / [Zenodo 7970649](https://doi.org/10.5281/zenodo.7970649)
  - 深圳 2022-09-01 至 2023-08-31 全年逐时实测气温（4.7–36.9 °C）与短波辐射 GHI，由 [`scripts/build_annual_365d_data.py`](../scripts/build_annual_365d_data.py) 写入全年数据集，驱动电池热平衡、温敏空调负荷与 240 kWp 屋顶光伏。
- **Open Power System Data (OPSD) 电网负荷序列** —— 官方来源：[OPSD 2020-10-06](https://doi.org/10.25832/time_series/2020-10-06)
  - 30 分钟级实测系统负荷与日前电价，用于公开单日/30 日算例（[`data/day_public.csv`](../data/day_public.csv)）以及第 181–364 天春夏透明季节外推（`is_native_urbanev_day=False`，实验按 181 天实测轨与 365 天全年轨独立汇报）。
- **PJM RegD 高频调频信号与实时电价** —— 本地切片：[`data/pjm_regd_4s.csv`](../data/pjm_regd_4s.csv) 与 [`data/real_public_case_v5.csv`](../data/real_public_case_v5.csv)
  - 开源自 IndFlex / PJM 历史公开记录，含 21,600 步 4 秒级真实 RegD 调频波形与 96 步真实驱动日，用于 [`scripts/run/run_real_public.py`](../scripts/run/run_real_public.py) 高频调频跟踪与 B5 动态孪生 `A6` 极限压力验证。
- **MATPOWER IEEE 33 节点配电网算例** —— 官方来源：[case33bw.m](https://github.com/MATPOWER/matpower/blob/master/data/case33bw.m) / [Zimmerman et al., IEEE TPS 2011](https://doi.org/10.1109/TPWRS.2010.2051168)
  - 33 节点辐射状馈线支路阻抗与负荷基准，按 20 kV 强化城网折算（`z_scale=0.32`，主干 9.0 MVA / 分支 4.8 MVA），用于 [`src/v2g/grid/distflow.py`](../src/v2g/grid/distflow.py) LinDistFlow 与 [`src/v2g/grid/ac.py`](../src/v2g/grid/ac.py) 精确前推回代 AC 潮流审计。

---

## 第一块：电池数字孪生（电–热–老化物理建模与状态/SOH 估计）

### 1.1 本质问题与源码分布

电池数字孪生解决物理状态观测与退化预测两个层面：快尺度（秒至分钟）从含噪端电压、电流与气温中在线反推不可直接测量的 SOC、极化电压、电芯核心温度 $T_{\text{cell}}$ 与老化漂移后的欧姆内阻 $R_0$；慢尺度（多循环至全年 365 天）从多循环健康特征与长期工况中精准估计当前真实 SOH，并推演循环、日历与析锂联合退化。

核心模块均位于 [`src/v2g/battery/`](../src/v2g/battery/)：
- [`twin.py`](../src/v2g/battery/twin.py)：一阶与二阶 RC 等效电路（1RC/2RC-ECM）、电芯集中参数焦耳热模型、隐式析锂延迟池、EKF 与 Dual-EKF 状态及内阻联合估计器。
- [`calendar_aging.py`](../src/v2g/battery/calendar_aging.py)：基于 [Stanford Joule 2025](https://doi.org/10.1016/j.joule.2024.11.013) 拟合的多化学体系 Arrhenius 日历老化模型。
- [`pinn.py`](../src/v2g/battery/pinn.py)：物理信息神经网络 PINN4SOH 单循环 SOH 估计器。
- [`mamba_soh.py`](../src/v2g/battery/mamba_soh.py)：多循环序列选择性状态空间模型 Mamba、改进版物理引导有限差分 Mamba（PG-Mamba）以及 Transformer、CNN-1D、MLP-Seq 全套对照实现。
- [`soh.py`](../src/v2g/battery/soh.py)：离线与在线 SOH 观测器封装及误差注入接口。

### 1.2 核心算法实现与改进逻辑

- **2RC 等效电路、焦耳热与隐式析锂延迟池（[`twin.py`](../src/v2g/battery/twin.py)）**：
  - 传统 V2G 论文常把电池简化为恒定效率的蓄水池，忽略端电压极化压降和老龄电池内阻攀升。我们构建了含欧姆内阻 $R_0(h, T)$ 与双 RC 极化支路的等效电路：
    $$R_0(h, T_{\text{cell}}) = R_{0,\text{nom}}\big(1 + 2.2(1-h)\big)\exp\!\big(0.015\max(20 - T_{\text{cell}}, 0)\big)$$
    端电压满足 $V_t = \text{OCV}(\text{SOC}) + I R_0 + V_{\text{rc1}} + V_{\text{rc2}} + V_{\text{hyst}}$。
  - 热动态遵循 [Bernardi et al. 1985](https://doi.org/10.1149/1.2113792) 与 [Lin et al. 2014](https://doi.org/10.1016/j.jpowsour.2014.01.097)，由焦耳热 $I^2 R_0$ 与环境对流散热共同驱动电芯温度演化。
  - 参考 [Yang et al. 2018](https://doi.org/10.1016/j.jpowsour.2018.05.073) 与 [Waldmann et al. 2018](https://doi.org/10.1016/j.jpowsour.2018.02.063)，引入隐式析锂延迟池刻画低温快充析锂损伤在后续静置期持续释放的非即时效应。
- **双扩展卡尔曼滤波 Dual-EKF（[`twin.py`](../src/v2g/battery/twin.py)）**：
  - 依据 [Plett 2004 Part 2](https://doi.org/10.1016/j.jpowsour.2004.02.032) 与 [Part 3](https://doi.org/10.1016/j.jpowsour.2004.02.033)，快滤波支路跟踪 $[\text{SOC}, V_{\text{rc}}]$，慢参数滤波支路在线追踪漂移后的欧姆内阻 $\hat{R}_0$，防止控制器沿用出厂内阻误判老龄/低温电池的电压安全上限。
- **循环 + Arrhenius 日历双老化标定（[`aging_fit.json`](../data/aging_fit.json) & [`calendar_aging.py`](../src/v2g/battery/calendar_aging.py)）**：
  - 循环老化基于 [XJTU 24 芯](https://doi.org/10.5281/zenodo.10963339) 拟合出基准斜率 $k_{\text{mid}} = 4.1708\times 10^{-4}\,\text{SOH pt/kWh}$（中位 $R^2=0.832$），叠加 SOC 分箱倍率（高 SOC > 78% 施加 $1.65\times$ 惩罚）、温度应力、内阻应力以及城市 0.35C 温和充放工况的倍率折算。
  - 日历老化基于 [Stanford OSF ju325](https://osf.io/ju325/) 分化学体系拟合 Arrhenius 幂律模型：
    $$L_{\text{cal}}(\text{SOC}, T, t) = A_{25}\exp\!\left(-\frac{E_a}{R}\left(\frac{1}{T_K}-\frac{1}{298.15}\right)\right)\left(\frac{\text{SOC}}{100}\right)^\beta t^\alpha$$
    在线求解析瞬时时间导数 $\partial L_{\text{cal}}/\partial t$，在 365 天仿真中真实还原高温高 SOC 停放带来的日历衰减高峰。
- **从 PINN4SOH 到 PG-Mamba 的核心改进（[`pinn.py`](../src/v2g/battery/pinn.py) & [`mamba_soh.py`](../src/v2g/battery/mamba_soh.py)）**：
  - 单循环 PINN4SOH（[Wang et al., Nature Commun. 2024](https://doi.org/10.1038/s41467-024-48779-z)）用双网络对退化偏微分残差施加正则，在单循环特征上优于纯 MLP，但缺少历史多循环轨迹记忆。
  - 将输入扩为连续 16 个循环序列并引入线性复杂度选择性状态空间模型 [Mamba（Gu & Dao 2023）](https://arxiv.org/abs/2312.00752) 后，精度显著超越 CNN-1D 与 Transformer。但实测发现两个痛点：第一，直接给离散多循环 Mamba 套传统二阶自动微分 PINN-PDE 损失（`PINN-Mamba`）会使训练耗时暴增 **5.1 倍**（`472.7s` 对比 `92.4s`）而精度毫无增益（MAPE `1.314%` 对比 `1.313%`）；第二，纯数据驱动的 `Mamba-Pure` 存在 **41.39%** 的非物理单调反弹（预测容量越用越涨）。
  - 因此我们提出 **PG-Mamba（物理引导时序有限差分 Mamba）**：放弃离散索引失配的二阶自动微分，改用一阶时序有限差分单调约束 $\max(0, \widehat{\text{SOH}}_k - \widehat{\text{SOH}}_{k-1} - \delta_{\text{reg}})$（保留微小容差 $\delta_{\text{reg}}$ 以兼容真实静置再生现象）与二阶曲率平滑项，以零速度惩罚同时打破全部四个实验室数据集的精度纪录。

### 1.3 实测效果与相对基线提升

- **单循环 SOH（XJTU 24 芯）**：PINN4SOH 将 MAPE 压至 **`1.042%`**，相对线性回归基线（`16.85%`）降误差 **93.8%**，相对无物理约束 MLP（`1.113%`）进一步降低 **6.4%**。
- **跨 4 实验室 387 芯 / 310,705 条循环多循环 SOH**：
  - 各对比基线总体 MAPE 依次为：单循环 PINN `1.941%`、CNN-1D `1.715%`、MLP-Seq `1.458%`、Transformer `1.425%`、二阶微分 PINN-Mamba `1.314%`（耗时 `472.7s`）、Mamba-Pure `1.313%`（单调违背 `41.39%`）。
  - **PG-Mamba** 总体 MAPE 降至 **`1.224%`**，在全部 4 个数据集上均取得最优（MIT `0.420%`、XJTU `1.278%`、TJU `1.522%`、HUST `1.683%`），单调性违背压低至 **`37.37%`**，训练耗时仅 **`92.8s`**（比二阶 PINN-Mamba 快 **5.1×**）。
- **跨化学体系迁移与域适应（B4，[`train_transfer.py`](../scripts/train/train_transfer.py)）**：用 HUST + MIT + XJTU（257 芯）训练并整库留出 TJU（130 芯 NCA/NCM/NCM+NCA），Zero-shot 迁移 MAPE 为 `11.55%`，CORAL 无监督域适应为 `16.27%`，而仅用 **3 颗**目标域电芯 Few-shot 微调即可将 MAPE 压降至 **`3.69%`**，**5 颗**电芯进一步压降至 **`2.65%`**。
- **十年日历老化拟合（[`calendar_aging_fit.json`](../data/calendar_aging_fit.json)）**：NMC 体系拟合达 **`R² = 0.9848`**（RMSE `1.066%`），LFP 体系 **`R² = 0.9622`**；在深圳全年 365 天闭环中，高温静置导致的日历退化占全年总退化的 **54%–58%**（`2.03–2.06 pt` 对比循环 `1.45–1.77 pt`）。
- **快尺度动态电热 + 析锂 + 延迟闭环（`results/dynamic_twin/report.json` 工况 `A6`）**：在真实 PJM RegD + UrbanEV 叠加全动态压力下，无保护传统 Rolling-MILP 出现 `5.55 kWh` 缺口与 `-940.14` 代价，耦合 Dual-EKF 与动态护盾后恢复至 **`0.00 kWh` 缺口**，综合代价降低 **60.5%**（`-371.46`）。

---

## 第二块：状态翻译与电池柔性核算（高维电化学状态到凸边界与边际单价）

### 2.1 本质问题与源码分布

电网侧优化器无法直接理解负极过电位、双 RC 极化或 SEI 膜增厚速率，只识别两类低维凸接口：当前时刻安全可调功率区间 $[P^{\min}_t, P^{\max}_t]$（kW）与状态相关边际退化单价 $c^{\text{deg}}_t$（CNY/kWh）。因此算出电池柔性的数学本质，是将高维非线性电化学、热力学与车主出行约束降维翻译为电网可直接调用的凸边界与边际价格。

核心源码位于 [`src/v2g/flexibility/flex.py`](../src/v2g/flexibility/flex.py)（单车后向可达集、热与电压降额、ACI 共形离网护盾、边际退化定价）、[`src/v2g/flexibility/agg.py`](../src/v2g/flexibility/agg.py)（Minkowski 区间聚合与边际价格优先分解），以及 [`src/v2g/annual/annual_coupled_env.py`](../src/v2g/annual/annual_coupled_env.py) 中的 `compute_battery_flexibility_and_price()`（面向 10–20 个大规模 ZEA 车队的区域级电–热–SOH 柔性包络与边际单价实时翻译）。

### 2.2 核心算法与三项关键改进

- **多步后向可达集保出行刚性下界**：综合剩余停留步数、充放电效率与功率爬坡上限 $\Delta P_{\max}$ 反推当前步必须满足的最小功率下界，确保高电价时段也不会为了 V2G 套利而导致车主离站时电量不足。
- **电–热–电压三重物理降额替代静态铭牌边界**：传统基线直接按固定充电桩铭牌 $[-P_{\max}, +P_{\max}]$ 与静态 SOC 区间 $[0.2, 0.9]$ 调度，高温热浪或寒冬老龄电池高内阻场景下极易触发过温与端电压越限。我们将电池孪生状态 $(h, T_{\text{cell}}, \hat{R}_0)$ 显式映射为三重动态收缩：电芯超 $37.5^\circ\text{C}$ 线性热降额（最低缩至 55%）；低温低于 $11^\circ\text{C}$ 或老电池内阻升高时按截止电压与 $I\hat{R}_0$ 压降反解安全电流上限；可用容量随 365 天真实 SOH 衰减同步收紧。
- **自适应共形推理 ACI 抗提前离网不确定性**：针对车主比申报时刻提前拔枪离站引发的欠充风险，引入 [Gibbs & Candès, NeurIPS 2021](https://arxiv.org/abs/2106.00170) 的自适应共形推理与动态鲁棒管，依据在线残差动态调整安全裕度分位数，在分布漂移下仍保持理论覆盖保证。
- **状态相关边际退化单价 $c^{\text{deg}}$**：摒弃固定老化单价假设，将 XJTU 分箱斜率、电芯温度应力与内阻比实时折算为边际折寿价（CNY/kWh）：
  $$c^{\text{deg}}_{z,t} = V_{\text{loss}}\cdot k_{\text{mid}}\cdot s_{\text{crate}}\cdot m_{\text{soc}}(\text{SOC})\cdot \exp\!\big(0.032(T_{\text{cell}}-25)_+ + 0.022(12-T_{\text{cell}})_+\big)\cdot \frac{\hat{R}_0}{R_{0,\text{nom}}}$$
  高 SOC、高温、老龄高内阻电池自动抬高柔性报价，引导上层调度器在最小化总成本时自发把重负荷和 V2G 任务分配给健康温和的电池。

### 2.3 衡量指标与实测效果

状态翻译质量由执行期零违约率、边界保守度经济留存与对折寿估值变化的弹性响应共同衡量：
- **折寿估值弹性验证（Case B 106 天未见四季 $V_{\text{loss}}$ 扫描）**：未接入状态翻译的 `KF-Rolling` 无论折寿单价从 `800` 涨到 `3200 CNY/pt`，累计 SOH 衰减始终僵化在 `1.069 pt`；而接入动态边界与 $c^{\text{deg}}$ 的 `Safe-RL` 在 $V_{\text{loss}}$ 升至 `2.0× (3200 CNY/pt)` 时主动压低高折寿吞吐，**将累计 SOH 衰减降至 `1.061 pt`（低于基线），同时日均总成本仍比基线低 `1,964 CNY/d`**。
- **动态压力零缺口验证**：在实测 PJM+UrbanEV 动态工况 `A6` 中，动态共形翻译护盾将离网欠充缺口从无护盾基准的 **`5.55 kWh` 直接清零至 `0.00 kWh`**。
- **理论支撑**：[Kempton & Tomić, J. Power Sources 2005](https://doi.org/10.1016/j.jpowsour.2004.12.025)、[Gibbs & Candès, NeurIPS 2021](https://arxiv.org/abs/2106.00170)、[Sagaria et al., Applied Energy 2025](https://doi.org/10.1016/j.apenergy.2024.124546)。

---

## 第三块：大规模多区耦合调度入网（10–20 ZEA 33 节点全网三大家族求解器）

### 3.1 本质问题与全网耦合架构

拿到柔性边界与边际单价后，问题进入**大规模随机动态多区耦合优化**：10 个（可扩展至 4–20 个）空间异质零排放区 ZEA 接入 20 kV 强化 IEEE 33 节点配电网；每个 ZEA 同时管辖数百辆 EV 的双向充放枢纽与本地边缘计算服务器集群（处理即时关键 FDL、可延迟积压 BDL、可跨区迁移 IDL 三类异质任务及应急雾计算 VFC），两者共享同一台配电变压器上限 $U^{\text{tot}}_z$。

所有全网级算法均严格运行在同一解耦物理环境 [`AnnualCoupledZEAEnv`](../src/v2g/annual/annual_coupled_env.py) 上，且统一配备中尺度日前风险感知包络（[`day_ahead_cvar_envelope.py`](../src/v2g/annual/day_ahead_cvar_envelope.py)）：每日开盘前仅使用严格早于当日的历史残差池，按 [Rockafellar & Uryasev 2000](https://doi.org/10.21314/JOR.2000.038) 最小化期望成本与 $\text{CVaR}_{0.90}$ 尾部风险，支持标量卡尔曼滤波 mini-batch 协同 PSO 离线寻优（$Z=10$ 仅耗时 `0.10 s`），经 LinDistFlow 筛查后发布 24 小时参考轨迹与双向备用走廊。

此外，为保证训练全过程透明可控，我们开发了通用实时训练监控器 [`training_progress.py`](../src/v2g/annual/training_progress.py) 并全面接入全部 RL、MARL、进化算法与多日闭环评测流程：交互终端下单行原地刷新进度条，后台日志模式下分段实时 flush，同步展示**完成百分比、已用时间、预计剩余时间（ETA）、实时单日成本、Actor/Critic/Value 损失变化以及进化算法最优/均值适应度与步长 $\sigma$**。

### 3.2 三大全网算法家族的实现原理与改进动机

#### 家族一：数学规划与经典控制（[`rolling_benchmarks.py`](../src/v2g/annual/rolling_benchmarks.py) & [`network_family_solvers.py`](../src/v2g/annual/network_family_solvers.py)）
- **全网电压联立 `Net-MPC`（新增全网耦合改进版，[`NetworkCoupledMPCPolicy`](../src/v2g/annual/network_family_solvers.py)）**：
  - 早期按区解耦的 `G-MPC`（改编自 [Gupta et al., IEEE TSG 2025](https://doi.org/10.1109/TSG.2024.3508139)）把 10 个 ZEA 拆成 10 个独立 LP 分别求解，仅靠上一拍最低电压的标量影子价间接感知电网，跨母线联调能力有限且 Python 到 HiGHS 往返调用 10 次导致每拍耗时 `10.36 ms`。
  - 改进后的 **`Net-MPC`** 把全部 $Z=10$ 区 × 未来 $H=3$ 步的决策变量连同全网松弛变量联立进**单一稀疏 HiGHS 线性规划**（243 个变量，[Huangfu & Hall 2018](https://doi.org/10.1007/s12532-017-0130-5)），并在每个预测步直接写入 IEEE 33 节点辐射状精确电压平方灵敏度矩阵，显式约束全网关键监测母线电压不跌破红线。实测表明 `Net-MPC` 不仅在全部三条轨道上均优于解耦 `G-MPC`，而且单次稀疏求解将每拍在线耗时从 `10.36 ms` **缩短 41.6% 至 `6.05 ms`**。
- **其余主流外部数学规划与滤波基线**：情景随机规划期望追索 **`SSD`**（改编自 [Puech et al., IEEE ISGT Europe 2024](https://arxiv.org/abs/2402.13224)）、自适应鲁棒盒式对冲 **`ARO`**（改编自 [Ren et al., IEEE TTE 2025](https://doi.org/10.1109/TTE.2024.3406144)），以及线性卡尔曼滤波固定增益滚动基线 **`KF-Rolling`**（[Ge et al., Applied Energy 2026](https://doi.org/10.1016/j.apenergy.2026.128600)）。

#### 家族二：进化与启发式算法（全网 10-ZEA 拓扑感知物理结构策略，[`network_family_solvers.py`](../src/v2g/annual/network_family_solvers.py)）
- 传统单站进化基准仅在 20 辆车单节点上搜索。为了在 10-ZEA IEEE 33 节点全网上真正检验进化算法族的实力，我们在 [`NetworkEAPolicy`](../src/v2g/annual/network_family_solvers.py) 中构建了 **18 维拓扑感知非线性因果全网策略**：显式编码卡尔曼信念融合权重、峰谷电价削峰倍率、V2G 净套利对标 $c^{\text{deg}}$ 门槛、高温主动限流阈值、BDL/IDL/VFC 边缘算力协同分配，以及两项关键全网拓扑项——按 IEEE 33 节点电气深度加权的末端优先避峰系数与基于馈线图邻接矩阵的邻区拥挤度迁移卸载增益。
- 严格仅在训练集 `ANNUAL_TRAIN_DAYS` 内的分层四季代表日上做全网闭环适应度评估（均值 + 尾部 CVaR，零测试泄露），分别实现并运行了三种经典全网进化求解器：
  - **`Network-PSO`**（惯性衰减粒子群，[Kennedy & Eberhart 1995](https://doi.org/10.1109/ICNN.1995.488968)）；
  - **`Network-DE`**（`DE/current-to-best/1/bin` 差分进化，[Storn & Price 1997](https://doi.org/10.1023/A:1008202821328)）；
  - **`Network-CMA-ES`**（全协方差矩阵自适应进化策略，[Hansen & Ostermeier 2001](https://doi.org/10.1162/106365601750190398)）。

#### 家族三：强化学习与图多智能体（[`rolling_rl_agents.py`](../src/v2g/annual/rolling_rl_agents.py) & [`network_family_solvers.py`](../src/v2g/annual/network_family_solvers.py)）
所有 5 种全网神经网络策略均在 RTX 5070 Ti GPU 上训练、输入严格因果观测并在同一 10-ZEA 33 节点环境上评测：
- **`GNN-MAPPO`（本文分布式拓扑感知主扩展，CTDE）**：基于 [MAPPO（Yu et al., NeurIPS 2022）](https://arxiv.org/abs/2103.01955)，按 IEEE 33 节点树状最短跳数构造归一化邻接矩阵 $\mathbf{A}_{\text{feeder}}$；全部 ZEA 参数共享同一个 2 层图神经网络策略（`GNNDecentralizedActor`），读取本区 18 维局部观测并沿馈线邻域执行两跳消息传递；训练期采用置换不变图池化 `CTDEGraphCritic`（热启动后立即冻结 `RunningObsNormalizer` 并预训练 Critic 120 步消除初期 GAE 抖动），部署期完全去中心化，天然支持 $Z\in\{4..20\}$ 零样本跨规模迁移。
- **`Safe-RL`（集中式 16 分位 CVaR-SAC，论文主方法）**：在最大熵 [SAC（Haarnoja et al., ICML 2018）](https://arxiv.org/abs/1801.01290) 基础上引入 [QR-DQN（Dabney et al., AAAI 2018）](https://arxiv.org/abs/1710.10044) 的双 16 分位 Critic，Actor 直接优化期望与最差 25% 低尾 CVaR 的风险加权回报，并配合跨年随机 SOH 训练与因果信念暖启动。
- **`Network-PPO`（新增全网集中式在策略 PPO 对照）**：基于 [Schulman et al. 2017](https://arxiv.org/abs/1707.06347)，输入 112 维全局扁平观测输出 40 维连续动作，与 `GNN-MAPPO` 采用完全同口径的冻结标准化器、Critic 预训练与裁剪目标，专门用于**剥离验证馈线图结构与参数共享的净收益**。
- **`Network-TD3`（新增全网集中式离策略 TD3 对照）**：基于 [Fujimoto et al., ICML 2018](https://arxiv.org/abs/1802.09477)，采用双标量 Q 网络、目标策略平滑噪声与延迟策略更新，用于同口径对标 16 分位分布式 `CVaR-SAC`。
- **`Vanilla-SAC`（无安全护盾纯 RL 对照）**：关闭日前包络与硬安全护盾从零探索，检验硬安全层必要性。

### 3.3 10-ZEA IEEE 33 节点全网三大家族 13 方法实测总结果

以下全部指标均来自同一 10-ZEA 20 kV 强化 IEEE 33 节点全网实跑落盘文件 `results/energy_paper/network_families_benchmark.json`（由 [`scripts/run_network_family_benchmarks.py`](../scripts/run_network_family_benchmarks.py) 与 Case C 汇总生成），同时透明汇报 **全年 365 天连续闭环（365d）**、**106 天严格未见四季泛化集（106d）** 与 **37 天原生实测 UrbanEV 留出集（37d）** 三条轨道：

**一、进化与启发式家族（18 维物理结构化拓扑策略 + 全网闭环进化）**
- **Network-PSO**：365d 日均 **`157,645.3 CNY/d`**（年总成本 `57,540.5 kCNY`），$\text{CVaR}_{0.90} = 188,789.4$；106d 未见 `155,536.6 CNY/d`；37d 原生实测 `134,058.5 CNY/d`；馈线越限 `0.00%`；单步 `1.73 ms`；离线进化耗时 `78.0 s`。
- **Network-DE**：365d 日均 **`157,765.5 CNY/d`**，$\text{CVaR}_{0.90} = 188,987.9$；106d 未见 `155,669.7 CNY/d`；37d 实测 `134,172.5 CNY/d`；越限 `0.00%`；单步 `1.68 ms`；离线进化 `74.9 s`。
- **Network-CMA-ES**：365d 日均 **`158,248.3 CNY/d`**，$\text{CVaR}_{0.90} = 189,547.1$；106d 未见 `156,148.2 CNY/d`；37d 实测 `134,652.1 CNY/d`；越限 `0.00%`；单步 `1.72 ms`；离线进化 `70.5 s`。

**二、强化学习家族（端到端深度神经网络策略，无需手工控制律，RTX 5070 Ti GPU 训练）**
- **GNN-MAPPO（分布式图 MARL，端到端神经网络第一名）**：365d 日均 **`163,838.2 CNY/d`**（年总成本 `59,800.9 kCNY`，较 `KF-Rolling` 降本 **13.8%**，$p = 1.43\times 10^{-61}$，EV 缺口降 **73.2%**，BDL 积压降 **90.7%**），$\text{CVaR}_{0.90} = 195,743.4$（降 **16.6%**）；106d 未见 **`161,572.8 CNY/d`**；37d 实测 **`139,032.0 CNY/d`**；越限 **`0.00%`**；单步 `2.49–2.66 ms`。
- **Network-PPO（全网集中式扁平 PPO）**：365d 日均 `167,645.4 CNY/d`，$\text{CVaR}_{0.90} = 199,690.0$；106d 未见 `165,667.7 CNY/d`；37d 实测 `145,671.0 CNY/d`；越限 `0.00%`；单步 `2.26 ms`；GPU 训练 `27.9 s`。
- **Vanilla-SAC（无安全层纯 RL）**：365d 日均 `173,795.8 CNY/d`，$\text{CVaR}_{0.90} = 220,480.8$；106d 未见 `170,456.1 CNY/d`；37d 实测 `146,748.3 CNY/d`；存在馈线越限（`0.03%`）；单步 `1.86 ms`。
- **Safe-RL（集中式 16 分位 CVaR-SAC）**：365d 日均 `177,308.0 CNY/d`（年总成本 `64,717.4 kCNY`，较 `KF-Rolling` 降本 **6.7%**，$p = 1.44\times 10^{-57}$），$\text{CVaR}_{0.90} = 214,663.9$（降 **8.5%**）；106d 未见 `174,954.1 CNY/d`；37d 实测 `151,835.1 CNY/d`；越限 **`0.00%`**；单步 `2.04–2.29 ms`。
- **Network-TD3（全网集中式确定性 TD3）**：365d 日均 `186,137.6 CNY/d`，$\text{CVaR}_{0.90} = 219,948.5$；106d 未见 `183,663.4 CNY/d`；37d 实测 `163,410.7 CNY/d`；越限 `0.00%`；单步 `2.17 ms`；GPU 训练 `37.9 s`。

**三、数学规划与经典控制家族（显式优化与状态滤波）**
- **SSD（情景随机规划期望追索）**：365d 日均 `165,931.2 CNY/d`，$\text{CVaR}_{0.90} = 201,192.0$；106d 未见 `163,475.4 CNY/d`；37d 实测 `140,900.2 CNY/d`；越限 `0.00%`；单步 `1.36 ms`。
- **ARO（自适应鲁棒盒式对冲）**：365d 日均 `165,958.3 CNY/d`，$\text{CVaR}_{0.90} = 198,396.9$；106d 未见 `163,315.9 CNY/d`；37d 实测 `140,100.5 CNY/d`；越限 `0.00%`；单步 `1.41 ms`。
- **Net-MPC（新增全网 33 节点电压灵敏度联立 HiGHS LP，H=3）**：365d 日均 **`166,109.7 CNY/d`**，$\text{CVaR}_{0.90} = 199,609.8$；106d 未见 `163,820.7 CNY/d`；37d 实测 `141,548.5 CNY/d`；越限 `0.00%`；单步 **`6.05 ms`**。
- **G-MPC（按区解耦多步 HiGHS LP，H=3）**：365d 日均 `166,222.2 CNY/d`，$\text{CVaR}_{0.90} = 199,767.9$；106d 未见 `163,904.3 CNY/d`；37d 实测 `141,639.7 CNY/d`；越限 `0.00%`；单步 `10.36 ms`。
- **KF-Rolling（线性卡尔曼滤波滚动控制基线）**：365d 日均 `190,013.2 CNY/d`（年总成本 `69,354.8 kCNY`），$\text{CVaR}_{0.90} = 234,715.0$；106d 未见 `185,528.3 CNY/d`；37d 实测 `155,718.6 CNY/d`；越限 `0.00%`；单步 `1.45–1.81 ms`。

### 3.4 三大家族同台后的四点深度规律

1. **图拓扑先验对多区 RL 具有决定性价值**：同为在策略 PPO 框架，给全网集中式 `Network-PPO`（`167,645.4 CNY/d`）加上 IEEE 33 节点馈线邻接消息传递与参数共享升级为 `GNN-MAPPO`（`163,838.2 CNY/d`），日均成本直降 **`3,807 CNY/d`**（年省 `1,390 kCNY`），并一举反超 `Net-MPC`、`G-MPC`、`SSD`、`ARO` 全部数学规划方法；同时 `GNN-MAPPO` 支持零样本跨规模迁移至 $Z=20$（单步 `4.57 ms`，比 `G-MPC` `19.92 ms` 快 **4.4×**），并在 30% 通信丢包下仅漂移 **`+0.23%`**。
2. **分布风险建模远胜标量确定性控制**：同为 112 维扁平离策略连续控制，16 分位分布式 `CVaR-SAC`（`177,308.0 CNY/d`）显著优于标量确定性 `Network-TD3`（`186,137.6 CNY/d`），降低日均成本 `8,830 CNY/d`。
3. **全网联立 LP 全面优于按区解耦 LP**：将 33 节点电压灵敏度矩阵直接写入单一稀疏矩阵的 `Net-MPC`，相对按区拆解 10 次调用的 `G-MPC`，在成本、尾部风险和在线计算时延（`6.05 ms` 对比 `10.36 ms`，提速 **41.6%**）上实现三项同步占优。
4. **物理结构化进化策略揭示高上限，端到端 GNN-MAPPO 胜在通用免设计**：`Network-PSO / DE / CMA-ES` 将领域机理写成 18 维解析结构控制律后做全网黑箱进化，在三条轨道上均拿下全场最低成本（`157.6–158.2 kCNY/d`，较 `KF-Rolling` 降本 **17.0%**，且在 106 天未见集与 37 天实测集零过拟合）；但这类方法强依赖专家手工构造控制公式，而 `GNN-MAPPO` 无需预设公式即可直接从局部图观测端到端学出接近上限的去中心化策略，两者在工程选型上高度互补。

*(注：仓库 [`src/v2g/algorithms/`](../src/v2g/algorithms/) 下亦完整保留单站 20 车高频调频与多目标组件库，含 `Oracle-MILP`、`Rolling-MILP`、`ADMM`、`SOCP-OPF`、`NSGA-II/III`、`QR-DQN`、`HRL` 与 `OPD`，可供底层算法原语复用。)*

---

## 第四块：闭环反馈与电池/电网硬安全保护

### 4.1 本质定位与快慢双轨闭环

调度器输出指令后并未结束，而是进入快慢两条反馈保护链路：
- **快尺度物理硬安全层（实时无条件拦截）**：神经网络在分布外极端工况或量测干扰下无法保证 100% 物理不越界，任何控制器的原始输出在施加到物理电池和 33 节点配电网之前，必须经过两级硬安全投影拉回安全域。
- **慢尺度跨日健康回写（365 天连续演进绝不重置）**：每拍实发充放电流与热负荷按真实 XJTU 循环老化与 Stanford 日历老化扣减 SOH 并抬升欧姆内阻 $R_0$，次日凌晨回传给第一块电池孪生与第二块日前健康包络，在全生命周期尺度上倒逼系统自我节制、保护电池。

核心源码位于 [`src/v2g/edge_service/safety_shield_and_filter.py`](../src/v2g/edge_service/safety_shield_and_filter.py)（Stage 1 解析包络与电池热护盾 `project_zea_setpoints_to_envelope`、Stage 2 馈线缓解 LP `solve_feeder_relief_allocation_lp`、区域卡尔曼信念滤波器 `ZEAKalmanBeliefFilter`）、[`src/v2g/annual/annual_coupled_env.py`](../src/v2g/annual/annual_coupled_env.py)（两级护盾联动、LinDistFlow 实时校核、精确 AC 潮流审计与 365 天跨日健康状态推进），以及 [`src/v2g/problem/safety.py`](../src/v2g/problem/safety.py)。

### 4.2 核心机制与工程实战改进

- **Stage 1 解析护盾（亚毫秒闭式投影）**：将每区 4 维原始设定点依次裁剪至 **日前备用走廊 $\cap$ 电池孪生电–热–SOC 安全区间 $[\underline{P}^{\text{twin}}, \bar{P}^{\text{twin}}]$** 及边缘算力/迁移/VFC 允许区间，并强制校核区域共享配变上限 $P^{\text{ch}} + g_z(S) + \kappa^{\text{vfc}} x^{\text{vfc}} + P^{\text{bg}} \le U^{\text{tot}}_z$，超限时按比例回退高凸功耗算力与充电增量。
- **Stage 2 精确电压灵敏度 HiGHS 缓解 LP（彻底根治末端电压塌陷）**：
  - 早期无加权缓解 LP 对全部 10 个 ZEA 按 1:1 权重削减总功率，求解器倾向削减馈线首端廉价区域，对末端脆弱母线（16、32 号）抬压几乎无效，导致全年仍残留 **3.69%–19.12%** 电压越限。
  - 改进版本（[`annual_coupled_env.py`](../src/v2g/annual/annual_coupled_env.py#L421-L449)）在 LinDistFlow 检出最弱母线 $n^* = \arg\min_n V_n < 0.94\,\text{p.u.}$ 时，直接提取辐射状精确线性电压灵敏度向量：
    $$\frac{\partial (V_{n^*}^2)}{\partial P_z} = \frac{2}{S_{\text{base}}}\,\mathbf{r}_{\text{path}(n^*)}^\top \mathbf{M}_{\text{sub}}[:, b_z]$$
    以其加权后交由 HiGHS 精准靶向调压；前 3 轮在日前下调备用内温和微调，极端尖峰触发第 4–8 轮紧急可行性截断下探至物理 V2G 支撑与 FDL 保底线，将全年 8,760 小时 LinDistFlow 越限率彻底归零至 **`0.00%`**。
- **全年 8,760 小时精确非线性 AC 潮流审计**：在 [`src/v2g/grid/ac.py`](../src/v2g/grid/ac.py) 实现完整前推回代交流潮流，于 Case D 对全年 365 天 × 24 小时逐拍审计，诚实暴露线性潮流忽略网损项带来的真实物理电压偏差。

### 4.3 消融与审计实测证据

- **拆掉两级硬安全层（Case B `Abl-5` 对比 `Safe-RL`）**：全年馈线越限率由 **`0.00%` 骤升至 `13.39%`**，同时高额越限与失配罚金导致全年总成本反增 **`+1,311 kCNY/yr`**（`66,028.7` 对比 `64,717.4 kCNY/yr`），证实硬安全层同时守护安全与经济。
- **ICT 量测噪声抗扰（Case B 噪声倍率 `0.5×` 至 `2.0×`）**：2 倍量测噪声下 `Belief + Safe-RL` 日均成本几乎无漂移（`172,581 → 172,544 CNY/d`），$\text{CVaR}_{0.90}$ 稳定压低在 `210.4 kCNY/d`（较 `KF-Rolling` 低 `23.9 kCNY/d`）。
- **8,760 小时精确 AC 潮流审计（Case D）**：LinDistFlow 与精确非线性 AC 潮流的全年最大母线电压偏差仅 **`2.16–2.20 milli-p.u.`**（`Safe-RL`: `0.00216 p.u.`，`GNN-MAPPO`: `0.00220 p.u.`）；因优化策略紧贴 `0.940 p.u.` 运行，该 `0.002 p.u.` 网损误差会使部分高峰时段 AC 电压微落于 `0.9378–0.940 p.u.`。实际工程部署只需在 LinDistFlow 安全层预留 **`0.0025 p.u.`** 收紧裕度（设定下限 `0.9425 p.u.`），即可在几乎零成本代价下实现 100% 精确 AC 可行。

**理论与论文支撑**：[Baran & Wu, IEEE TPD 1989](https://doi.org/10.1109/61.25627)、[Farivar & Low, IEEE TPS 2013](https://doi.org/10.1109/TPWRS.2013.2255317)、[Altman, Constrained MDPs 1999](https://doi.org/10.1201/9781315140223)、[Kalman, J. Basic Eng. 1960](https://doi.org/10.1115/1.3662552)。

---

## 五、参考文献超链接索引

### 5.1 电池数字孪生、老化机理与数据来源
1. Wang, F., et al. (2024). *Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis*. Nature Communications, 15, 4332. [https://doi.org/10.1038/s41467-024-48779-z](https://doi.org/10.1038/s41467-024-48779-z)
2. Gu, A., & Dao, T. (2023). *Mamba: Linear-time sequence modeling with selective state spaces*. arXiv:2312.00752. [https://arxiv.org/abs/2312.00752](https://arxiv.org/abs/2312.00752)
3. Lam, V. N., et al. (2025). *A decade of insights: Delving into calendar aging trends and implications*. Joule, 9(1). [https://doi.org/10.1016/j.joule.2024.11.013](https://doi.org/10.1016/j.joule.2024.11.013)
4. Safitri, M., Adji, T. B., & Cahyadi, A. I. (2025). *Enhanced early prediction of Li-ion battery degradation using multicycle features and an ensemble deep learning model*. Results in Engineering, 25, 104235. [https://doi.org/10.1016/j.rineng.2025.104235](https://doi.org/10.1016/j.rineng.2025.104235)
5. Schmalstieg, J., et al. (2014). *A holistic aging model for Li(NiMnCo)O2 based 18650 lithium-ion batteries*. Journal of Power Sources, 257, 325–334. [https://doi.org/10.1016/j.jpowsour.2014.02.012](https://doi.org/10.1016/j.jpowsour.2014.02.012)
6. Plett, G. L. (2004). *Extended Kalman filtering for battery management systems of LiPB-based HEV battery packs: Part 2 & Part 3*. Journal of Power Sources, 134(2), 262–292. [Part 2](https://doi.org/10.1016/j.jpowsour.2004.02.032) / [Part 3](https://doi.org/10.1016/j.jpowsour.2004.02.033)
7. Bernardi, D., Pawlikowski, E., & Newman, J. (1985). *A general energy balance for battery systems*. Journal of the Electrochemical Society, 132(1), 5–12. [https://doi.org/10.1149/1.2113792](https://doi.org/10.1149/1.2113792)
8. Lin, X., et al. (2014). *A lumped-parameter electro-thermal model for cylindrical batteries*. Journal of Power Sources, 257, 1–11. [https://doi.org/10.1016/j.jpowsour.2014.01.097](https://doi.org/10.1016/j.jpowsour.2014.01.097)
9. Yang, X.-G., et al. (2018). *A look into the voltage plateau signal for detection and quantification of lithium plating in lithium-ion cells*. Journal of Power Sources, 395, 251–261. [https://doi.org/10.1016/j.jpowsour.2018.05.073](https://doi.org/10.1016/j.jpowsour.2018.05.073)
10. Waldmann, T., Hogg, B.-I., & Wohlfahrt-Mehrens, M. (2018). *Li plating as unwanted side reaction in commercial Li-ion cells -- A review*. Journal of Power Sources, 384, 107–124. [https://doi.org/10.1016/j.jpowsour.2018.02.063](https://doi.org/10.1016/j.jpowsour.2018.02.063)

### 5.2 电池柔性建模、共形不确定性与 V2G 经济性
11. Kempton, W., & Tomić, J. (2005). *Vehicle-to-grid power fundamentals: Calculating capacity and net revenue*. Journal of Power Sources, 144(1), 268–279. [https://doi.org/10.1016/j.jpowsour.2004.12.025](https://doi.org/10.1016/j.jpowsour.2004.12.025)
12. Gibbs, I., & Candès, E. (2021). *Adaptive conformal inference under distribution shift*. NeurIPS 2021, 34, 1660–1672. [https://arxiv.org/abs/2106.00170](https://arxiv.org/abs/2106.00170)
13. Sagaria, S., van der Kam, M., & Boström, T. (2025). *Vehicle-to-grid impact on battery degradation and estimation of V2G economic compensation*. Applied Energy, 377, 124546. [https://doi.org/10.1016/j.apenergy.2024.124546](https://doi.org/10.1016/j.apenergy.2024.124546)

### 5.3 风险优化、数学规划、进化启发式与安全强化学习
14. Rockafellar, R. T., & Uryasev, S. (2000). *Optimization of conditional value-at-risk*. Journal of Risk, 2(3), 21–41. [https://doi.org/10.21314/JOR.2000.038](https://doi.org/10.21314/JOR.2000.038)
15. Haarnoja, T., et al. (2018). *Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor*. ICML 2018. [https://arxiv.org/abs/1801.01290](https://arxiv.org/abs/1801.01290)
16. Dabney, W., et al. (2018). *Distributional reinforcement learning with quantile regression*. AAAI 2018. [https://arxiv.org/abs/1710.10044](https://arxiv.org/abs/1710.10044)
17. Yu, C., et al. (2022). *The surprising effectiveness of PPO in cooperative multi-agent games*. NeurIPS 2022. [https://arxiv.org/abs/2103.01955](https://arxiv.org/abs/2103.01955)
18. Schulman, J., et al. (2017). *Proximal policy optimization algorithms*. arXiv:1707.06347. [https://arxiv.org/abs/1707.06347](https://arxiv.org/abs/1707.06347)
19. Fujimoto, S., van Hoof, H., & Meger, D. (2018). *Addressing function approximation error in actor-critic methods (TD3)*. ICML 2018. [https://arxiv.org/abs/1802.09477](https://arxiv.org/abs/1802.09477)
20. Kennedy, J., & Eberhart, R. (1995). *Particle swarm optimization*. Proceedings of ICNN 1995. [https://doi.org/10.1109/ICNN.1995.488968](https://doi.org/10.1109/ICNN.1995.488968)
21. Storn, R., & Price, K. (1997). *Differential evolution -- A simple and efficient heuristic for global optimization over continuous spaces*. Journal of Global Optimization, 11, 341–359. [https://doi.org/10.1023/A:1008202821328](https://doi.org/10.1023/A:1008202821328)
22. Hansen, N., & Ostermeier, A. (2001). *Completely derandomized self-adaptation in evolution strategies (CMA-ES)*. Evolutionary Computation, 9(2), 159–195. [https://doi.org/10.1162/106365601750190398](https://doi.org/10.1162/106365601750190398)
23. Ge, X., et al. (2026). *Risk-aware day-ahead baseline scheduling and real-time rolling correction for coupled EV charging and edge-service operation under distribution-network constraints*. Applied Energy, 426, 128600. [https://doi.org/10.1016/j.apenergy.2026.128600](https://doi.org/10.1016/j.apenergy.2026.128600)
24. Gupta, R. K., et al. (2025). *Grid-aware scheduling and control of electric vehicle charging stations for dispatching active distribution networks. Part-I*. IEEE Transactions on Smart Grid, 16, 1575–1589. [https://doi.org/10.1109/TSG.2024.3508139](https://doi.org/10.1109/TSG.2024.3508139)
25. Ren, Y., et al. (2025). *Two-stage adaptive robust charging scheduling of electric vehicle station based on hybrid demand response*. IEEE Transactions on Transportation Electrification, 11(1), 1442–1454. [https://doi.org/10.1109/TTE.2024.3406144](https://doi.org/10.1109/TTE.2024.3406144)
26. Puech, A., et al. (2024). *Controlling large electric vehicle charging stations via user behavior modeling and stochastic programming*. IEEE PES ISGT Europe 2024. [https://arxiv.org/abs/2402.13224](https://arxiv.org/abs/2402.13224)
27. Huangfu, Q., & Hall, J. A. J. (2018). *Parallelizing the dual revised simplex method (HiGHS)*. Mathematical Programming Computation, 10, 119–142. [https://doi.org/10.1007/s12532-017-0130-5](https://doi.org/10.1007/s12532-017-0130-5)

### 5.4 配电网潮流、滤波、约束决策与城市数据集
28. Baran, M. E., & Wu, F. F. (1989). *Network reconfiguration in distribution systems for loss reduction and load balancing*. IEEE Transactions on Power Delivery, 4(2), 1401–1407. [https://doi.org/10.1109/61.25627](https://doi.org/10.1109/61.25627)
29. Farivar, M., & Low, S. H. (2013). *Branch flow model: Relaxations and convexification -- Part I*. IEEE Transactions on Power Systems, 28(3), 2554–2564. [https://doi.org/10.1109/TPWRS.2013.2255317](https://doi.org/10.1109/TPWRS.2013.2255317)
30. Altman, E. (1999). *Constrained Markov Decision Processes*. Chapman and Hall/CRC. [https://doi.org/10.1201/9781315140223](https://doi.org/10.1201/9781315140223)
31. Kalman, R. E. (1960). *A new approach to linear filtering and prediction problems*. Journal of Basic Engineering, 82(1), 35–45. [https://doi.org/10.1115/1.3662552](https://doi.org/10.1115/1.3662552)
32. Zimmerman, R. D., Murillo-Sánchez, C. E., & Thomas, R. J. (2011). *MATPOWER: Steady-state operations, planning, and analysis tools for power systems research and education*. IEEE Transactions on Power Systems, 26(1), 12–19. [https://doi.org/10.1109/TPWRS.2010.2051168](https://doi.org/10.1109/TPWRS.2010.2051168)
33. Li, H., et al. (2025). *UrbanEV: An open benchmark dataset for urban electric vehicle charging demand prediction*. Scientific Data. [https://doi.org/10.1038/s41597-025-04874-4](https://doi.org/10.1038/s41597-025-04874-4)
