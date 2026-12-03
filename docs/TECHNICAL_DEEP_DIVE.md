# 技术深度拆解：从电池数字孪生到全年车–算–网闭环调度

> 本文按系统闭环的四个核心阶段——**① 电池数字孪生 → ② 算出电池柔性 → ③ 调度电池入网 → ④ 闭环反馈保护电池**——逐层说明仓库中每一块实现了什么算法、代码里如何落地、相对传统基线做了哪些改进以及原因、背后的理论与公开论文依据、所用公开数据来源，以及实测对比各类基线的定量提升。  
> 文中所有指标均直接源自仓库已落盘的实测结果文件（[`data/`](../data/) 与 `results/`），所有代码模块、数据来源与参考文献均可直接点击跳转。

```mermaid
flowchart LR
    S1[1. 电池数字孪生<br/>2RC-ECM + Dual-EKF / PINN / PG-Mamba<br/>XJTU循环 + Stanford日历老化] -->|SOC, T_cell, R_0, SOH| S2[2. 算出电池柔性 / 状态翻译<br/>后向可达集 + 热/电压降额<br/>ACI共形护盾 + 边际折寿单价 c_deg]
    S2 -->|凸功率边界与边际单价| S3[3. 大规模多区调度入网<br/>日前CVaR-PSO包络 + 实时CVaR-SAC/GNN-MAPPO<br/>对标 G-MPC / MILP / EA / RL 全谱系]
    S3 -->|原始调度设定点| S4[4. 反馈保护电池与电网<br/>Stage-1包络与热护盾 + Stage-2电压灵敏度LP<br/>AC潮流审计 + 365天SOH/R_0跨日回写]
    S4 -->|实发电流与温升 -> 更新次日SOH与内阻| S1
```

---

## 零、公开数据来源与各模块使用边界总表

本仓库严格区分公开实测数据与衍生外推数据，所有公开数据集及其官方超链接、样本规模与对应代码模块如下（本地列级溯源详见 [`data/README.md`](../data/README.md) 与 [`data/annual_365d_manifest.json`](../data/annual_365d_manifest.json)）：

### 0.1 电池多实验室全量数据集（387 颗电芯、310,705 条循环样本 + 232 颗十年日历电芯）

最初由 [`initial_materials/13W/`](../initial_materials/13W/) 中 [Wang et al., Nature Communications 2024](https://doi.org/10.1038/s41467-024-48779-z) 论文引入的四合一跨实验室锂电池循环数据集（本地存放于 `data/nature2024/data/`，统一 16 维充电健康特征由 [PINN4SOH 官方仓库](https://github.com/wang-fujin/PINN4SOH) / [Zenodo 11046967](https://doi.org/10.5281/zenodo.11046967) 整理），加上 Stanford 十年日历老化数据集，共同支撑第一块电池数字孪生：

| 子数据集 | 官方数据超链接 | 化学体系与规格 | 实测规模（本地已核验） | 仓库具体使用位置与作用 |
|---|---|---|---|---|
| **HUST（华中科技大学）** | [Mendeley Data nsc7hnsg4s/2](https://data.mendeley.com/datasets/nsc7hnsg4s/2) | 磷酸铁锂 LiFePO4，1.1 Ah，30 °C，77 种多阶段放电协议 | **77 颗电芯 / 144,366 条循环** | 全量 387 芯 PINN4SOH（[`train_pinn_full.py`](../scripts/train/train_pinn_full.py)）、多循环序列 PG-Mamba / Mamba / Transformer / CNN-1D（[`train_mamba_soh.py`](../scripts/train/train_mamba_soh.py)、[`train_pg_mamba.py`](../scripts/train/train_pg_mamba.py)）、跨化学体系迁移源域（[`train_transfer.py`](../scripts/train/train_transfer.py)） |
| **MIT（MIT–Stanford）** | [MATR.io 官方数据门户](https://data.matr.io/1/projects/5c48dd2bc625d700019f3204) | 磷酸铁锂 LiFePO4，1.1 Ah，30 °C，多步快充协议（3 个批次） | **125 颗电芯 / 85,577 条循环** | 同上，参与全部 387 芯 SOH 训练/测试与跨化学体系迁移源域；同时也是 `13W` 中第 4 篇文献（[Safitri et al., Results in Engineering 2025](https://doi.org/10.1016/j.rineng.2025.104235)）早期寿命预测所用核心基准数据集 |
| **TJU（同济大学）** | [Zenodo 6405084](https://zenodo.org/record/6405084) | 高镍三元 NCA / NCM / NCM+NCA，2.5–3.5 Ah，25/35/45 °C（3 个子集） | **130 颗电芯 / 57,465 条循环** | 参与全量 387 芯 PINN4SOH 与 PG-Mamba 训练/评测；并在 [`train_transfer.py`](../scripts/train/train_transfer.py) 中作为**整库留出的未见目标域**验证跨化学体系 Zero-shot、CORAL 与 1/3/5 芯 Few-shot 域适应 |
| **XJTU（西安交通大学）** | [Zenodo 10963339](https://doi.org/10.5281/zenodo.10963339) | 三元 LiNi0.5Co0.2Mn0.3O2，2.0 Ah，6 批次（2C / 3C / R2.5 等） | **55 颗电芯 / 23,297 条循环**（其中 24 芯同温 2C/3C/R2.5 用于斜率拟合） | 全量 55 芯参与 387 芯 PINN4SOH、PG-Mamba 与迁移源域；另外 24 芯同型号 NMC 专门用于标定乘用车 NMC 循环退化基准斜率 $k_{\text{mid}}$（[`fit_aging.py`](../scripts/fit_aging.py) → [`data/aging_fit.json`](../data/aging_fit.json)） |
| **Stanford 十年日历老化** | [OSF ju325](https://osf.io/ju325/) / [官方 GitHub](https://github.com/viveklam/Joule-Decade-Calendar-Aging) | LCO（58 芯）/ LFP（80 芯）/ NCA（50 芯）/ NMC（12 芯）多温多 SOC 静置 | **232 份电芯汇总 JSON** | 分化学体系拟合 Arrhenius 日历老化模型（[`fit_calendar_aging.py`](../scripts/fit_calendar_aging.py) → [`data/calendar_aging_fit.json`](../data/calendar_aging_fit.json)），全年 365 天仿真默认调用 NMC 参数并支持一键切换 LFP/NCA/LCO |

> **为什么循环退化斜率 $k_{\text{mid}}$ 只用 XJTU 24 芯拟合，而没有把 HUST / MIT / TJU 混在一起求平均？**  
> 因为 HUST 和 MIT 均为磷酸铁锂（LFP，1.1 Ah，循环寿命数千次），TJU 混含高镍 NCA 与 45 °C 加速子集，物理退化机理与斜率量级迥异，绝不能跨化学体系强行合并平均。仓库的严谨做法是：**SOH 深度学习观测器（PINN4SOH、PG-Mamba、跨化学体系迁移）吃进全部 4 个数据集共 387 芯 / 310,705 条循环**，按各自额定容量独立归一化验证泛化能力；而 **NMC 乘用车仿真环境的物理循环斜率 $k_{\text{mid}}$** 则严格选用同为 NMC 体系的 XJTU 24 芯标定，与 Stanford NMC 日历老化参数保持化学体系一致。

### 0.2 电力、交通、调频与气象公开数据集

| 数据模块 | 公开来源与官方超链接 | 覆盖范围与用途 | 本地映射文件与脚本 |
|---|---|---|---|
| **城市 EV 实测充电与电价** | [UrbanEV 深圳 275 站数据集 Dryad](https://doi.org/10.5061/dryad.np5hqc04z)（[Scientific Data 2025](https://doi.org/10.1038/s41597-025-04874-4)） | 2022-09-01 至 2023-02-28 共 181 天（4,344 小时 × 275 站）真实充电负荷、时长与分时电价，聚为 10 个 ZEA（对应 `13W` 第 3 篇 [Ge et al. 2026](https://doi.org/10.1016/j.apenergy.2026.128600) 城市测试基准） | [`data/annual_365d_zea.npz`](../data/annual_365d_zea.npz)、[`scripts/build_annual_365d_data.py`](../scripts/build_annual_365d_data.py) |
| **全年 8,760 小时气象数据** | [Open-Meteo 历史气象归档 API](https://open-meteo.com/)（[Zenodo 7970649](https://doi.org/10.5281/zenodo.7970649)） | 深圳 2022-09-01 至 2023-08-31 全年逐时气温（4.7–36.9 °C）与短波辐射 GHI，用于电池热模型、季节温敏负荷与屋顶光伏 | [`scripts/build_annual_365d_data.py`](../scripts/build_annual_365d_data.py) |
| **全年电网季节负荷形态** | [Open Power System Data (OPSD) 2020-10-06](https://doi.org/10.25832/time_series/2020-10-06) | 30 分钟级实测系统负荷与日前电价，用于公开单日/30 日算例以及第 181–364 天春夏透明季节外推（`is_native_urbanev_day=False`） | [`data/day_public.csv`](../data/day_public.csv)、[`data/annual_365d_manifest.json`](../data/annual_365d_manifest.json) |
| **高频二次调频与实时电价** | PJM RegD 2s/4s 实测调频信号与 PJM 2022-07 实时电价（开源自 IndFlex / PJM 历史公开记录） | 21,600 步 4 秒级高频调频轨迹与 96 步真实驱动日，用于 AGC 调频跟踪、混合储能对比与 B5 动态孪生 `A6` 压力测试 | [`data/pjm_regd_4s.csv`](../data/pjm_regd_4s.csv)、[`data/real_public_case_v5.csv`](../data/real_public_case_v5.csv)、[`scripts/run/run_real_public.py`](../scripts/run/run_real_public.py) |
| **标准配电网拓扑** | [MATPOWER case33bw 算例](https://github.com/MATPOWER/matpower/blob/master/data/case33bw.m)（[Zimmerman et al. 2011](https://doi.org/10.1109/TPWRS.2010.2051168)） | 33 节点辐射状配电网支路阻抗与负荷基准，按 20 kV 城网折算用于 LinDistFlow 与精确 AC 潮流审计 | [`src/v2g/grid/distflow.py`](../src/v2g/grid/distflow.py) |

---

## 第一块：电池数字孪生（电–热–老化物理建模与状态/SOH 估计）

### 1.1 这一块的本质定位

电池数字孪生解决的是物理状态观测与退化预测两类问题：
- **快尺度（秒至分钟）**：车辆端只能回传含噪的端电压、电流与环境温度，系统必须实时反推出不可直接测量的内部荷电状态 SOC、极化电压、电芯核心温度 $T_{\text{cell}}$ 以及随老化上升的真实欧姆内阻 $R_0$。
- **慢尺度（多循环至全年 365 天）**：依据历史充放电健康特征 HI 与长期吞吐/静置工况，精准预测当前真实健康度 SOH，并连续推演循环老化、日历老化与低温析锂的联合衰减。

核心源码位于 [`src/v2g/battery/`](../src/v2g/battery/)：
- [`twin.py`](../src/v2g/battery/twin.py)：一阶与二阶 RC 等效电路（1RC/2RC-ECM）、电芯集中参数热模型、隐式析锂延迟池、EKF 与 Dual-EKF 状态及内阻联合估计器。
- [`calendar_aging.py`](../src/v2g/battery/calendar_aging.py)：基于 [Stanford Joule 2025](https://doi.org/10.1016/j.joule.2024.11.013) 数据集标定的分化学体系 Arrhenius 日历老化模型。
- [`pinn.py`](../src/v2g/battery/pinn.py)：物理信息神经网络 PINN4SOH 单循环 SOH 估计器。
- [`mamba_soh.py`](../src/v2g/battery/mamba_soh.py)：多循环序列选择性状态空间模型 Mamba 及其改进版物理引导有限差分 Mamba（PG-Mamba），并同步实现了 Transformer、CNN-1D 与 MLP-Seq 对照模型。
- [`soh.py`](../src/v2g/battery/soh.py)：离线与在线 SOH 观测器封装与误差注入接口。

---

### 1.2 具体实现了什么算法、怎么落地的

#### 1. 电–热–析锂动态本体与 Dual-EKF 在线参数跟踪（[`twin.py`](../src/v2g/battery/twin.py)）
- **2RC 等效电路与老化耦合内阻**：常规 V2G 研究常把电池简化为固定充放电效率的能量水箱，忽略极化压降与老化引发的内阻飙升。我们在 [`twin.py`](../src/v2g/battery/twin.py) 中构建了含欧姆内阻 $R_0(h, T)$ 与快慢双 RC 极化支路的等效电路模型：
  $$R_0(h, T_{\text{cell}}) = R_{0,\text{nom}}\big(1 + 2.2(1-h)\big)\exp\!\big(0.015\max(20 - T_{\text{cell}}, 0)\big)$$
  端电压满足 $V_t = \text{OCV}(\text{SOC}) + I R_0 + V_{\text{rc1}} + V_{\text{rc2}} + V_{\text{hyst}}$。当电池老化或处于冬季低温时内阻显著抬升，相同充电功率下会更早触及端电压安全红线。
- **集中参数焦耳热模型**：遵循 [Bernardi et al. 1985](https://doi.org/10.1149/1.2113792) 与 [Lin et al. 2014](https://doi.org/10.1016/j.jpowsour.2014.01.097) 产热方程，利用焦耳热 $I^2 R_0$ 与环境对流散热实时递推电芯温度 $T_{\text{cell}}$。
- **隐式析锂延迟老化池**：参考 [Yang et al. 2018](https://doi.org/10.1016/j.jpowsour.2018.05.073) 与 [Waldmann et al. 2018](https://doi.org/10.1016/j.jpowsour.2018.02.063)，低温大倍率充电会在负极诱发析锂，所导致的容量损失不仅在充电当下发生，还会在随后的静置阶段持续释放。代码通过带衰减时间常数的隐状态延迟池刻画该非即时损伤。
- **双扩展卡尔曼滤波（Dual-EKF）**：依据 [Plett 2004 Part 2](https://doi.org/10.1016/j.jpowsour.2004.02.032) 与 [Part 3](https://doi.org/10.1016/j.jpowsour.2004.02.033)，用状态滤波器估计快变向量 $[\text{SOC}, V_{\text{rc}}]$，用参数滤波器慢速跟踪漂移内阻 $\hat{R}_0$，避免系统继续按出厂铭牌内阻误判老龄电池的安全边界。

#### 2. 循环老化与十年日历老化双机制标定（[`aging_fit.json`](../data/aging_fit.json) & [`calendar_aging.py`](../src/v2g/battery/calendar_aging.py)）
- **循环老化**：基于 [XJTU 24 颗实测 NMC 2Ah 电芯](https://zenodo.org/records/10963339)（2C / 3C / R2.5 工况）逐芯线性回归拟合得到容量衰减斜率中位数 $0.04171\,\text{pt/cycle}$（中位 $R^2=0.832$），换算为车载电池包基准退化斜率 $k_{\text{mid}} = 4.1708\times 10^{-4}\,\text{SOH pt/kWh}$，并叠加高/中/低 SOC 分箱因子（SOC 高于 78% 时施加 $1.65\times$ 应力系数）、温度指数应力与内阻比；面向城市约 0.35C 的温和日常充放工况，进一步引入倍率折算系数，防止直接套用 3C 加速试验斜率高估折寿成本。
- **日历老化**：许多调度文献忽略静置日历老化或仅赋粗略常数。我们基于 [Stanford Joule 2025 OSF ju325](https://osf.io/ju325/) 实测数据，按 LCO / LFP / NCA / NMC 分化学体系拟合了半经验 Arrhenius 幂律模型：
  $$L_{\text{cal}}(\text{SOC}, T, t) = A_{25}\exp\!\left(-\frac{E_a}{R}\left(\frac{1}{T_K}-\frac{1}{298.15}\right)\right)\left(\frac{\text{SOC}}{100}\right)^\beta t^\alpha$$
  其中 **NMC 体系拟合 $R^2 = 0.9848$**（RMSE 为 `1.0655%`，$E_a = 21.35\,\text{kJ/mol}$，$\alpha=0.5084$），**LFP 体系 $R^2 = 0.9622$**。在线运行中直接解析计算瞬时时间导数 $\partial L_{\text{cal}}/\partial t$，在 365 天仿真中真实还原深圳夏季 35 °C 以上高温停放导致的日历衰减高峰。

#### 3. 跨 387 颗电芯的 PINN 与物理引导有限差分 Mamba（[`pinn.py`](../src/v2g/battery/pinn.py) & [`mamba_soh.py`](../src/v2g/battery/mamba_soh.py)）
- **PINN4SOH（单循环特征）**：复现 [Wang et al., Nature Communications 2024](https://doi.org/10.1038/s41467-024-48779-z) 的双网络结构，由主网络 $\mathcal{F}(x, t)$ 预测 SOH、由物理动力学网络 $\mathcal{G}(x, t, \hat{u}, \partial_x\hat{u}, \partial_t\hat{u})$ 约束退化偏微分残差，抑制黑箱 MLP 在未见电芯上的外推震荡。
- **为什么将纯 Mamba 改进为 PG-Mamba**：
  1. 单循环特征缺乏历史退化记忆。将输入拓展为连续 16 个循环的 HI 序列后，线性复杂度 $O(L)$ 的选择性状态空间模型 [Mamba（Gu & Dao 2023）](https://arxiv.org/abs/2312.00752) 在长程容量轨迹建模上显著优于 CNN-1D、MLP-Seq 与 Transformer。
  2. 但实测表明，直接给离散多循环 Mamba 叠加传统二阶自动微分 PINN-PDE 损失（`PINN-Mamba`），训练耗时暴增 **5.1 倍**（`472.7s` 对比 `92.4s`），而 MAPE 并无改善（`1.314%` 对比 `1.313%`）；同时纯数据驱动的 `Mamba-Pure` 在测试集上有 **41.39%** 的相邻预测步出现非物理容量反弹（单调性违背）。
  3. 因此我们提出 **PG-Mamba（物理引导时序有限差分 Mamba）**：舍弃对离散循环索引失配的二阶自动微分，改用一阶有限差分单调性惩罚 $\max(0, \widehat{\text{SOH}}_k - \widehat{\text{SOH}}_{k-1} - \delta_{\text{reg}})$（保留微小容差 $\delta_{\text{reg}}$ 以兼容真实静置再生回弹）与二阶曲率平滑项，在保持与纯 Mamba 几乎相同训练速度的前提下，同时刷新全部四个实验室数据集的预测精度。

---

### 1.3 理论基础、文献支撑与实测提升

| 对比任务 | 对比基线 | 改进方案 | 仓库实测效果（来自 `data/*.json` 与 `results/`） | 理论与论文链接 |
|---|---|---|---|---|
| **单循环 SOH 预测（XJTU 24 芯）** | 线性回归（MAPE `16.85%`）、纯 MLP（MAPE `1.113%`） | **PINN4SOH** | MAPE 降至 **`1.042%`**（较线性降 93.8%，较 MLP 相对降 6.4%） | [Wang et al., Nature Commun. 2024](https://doi.org/10.1038/s41467-024-48779-z) |
| **跨 4 实验室 387 芯多循环 SOH**（HUST 77 + MIT 125 + TJU 130 + XJTU 55，共 310,705 循环） | 单循环 PINN（`1.941%`）<br/>CNN-1D（`1.715%`）<br/>MLP-Seq（`1.458%`）<br/>Transformer（`1.425%`）<br/>Mamba-Pure（`1.313%`，单调违背 `41.39%`）<br/>二阶微分 PINN-Mamba（`1.314%`，`472.7s`） | **PG-Mamba**（一阶有限差分物理引导 Mamba） | 总体 MAPE 降至 **`1.224%`**，四个数据集全部最优（MIT `0.420%`、XJTU `1.278%`、TJU `1.522%`、HUST `1.683%`）；单调性违背降至 **`37.37%`**；训练耗时仅 **`92.8s`**（比二阶 PINN-Mamba 快 **5.1×**） | [Gu & Dao, arXiv 2023](https://arxiv.org/abs/2312.00752)；[Wang et al., Nature Commun. 2024](https://doi.org/10.1038/s41467-024-48779-z) |
| **跨化学体系迁移与域适应（B4）**（源域 HUST+MIT+XJTU 257 芯 → 整库留出 TJU 130 芯） | Zero-shot 迁移（`11.55%`）、CORAL 无监督域适应（`16.27%`） | **Few-shot 微调（[`train_transfer.py`](../scripts/train/train_transfer.py)）** | 仅用 3 颗目标域电芯微调即把未见 NCA/NCM 体系 MAPE 从 `11.55%` 压降至 **`3.69%`**，5 颗电芯进一步压降至 **`2.65%`** | [Wang et al., Nature Commun. 2024](https://doi.org/10.1038/s41467-024-48779-z)；[TJU Zenodo 6405084](https://zenodo.org/record/6405084) |
| **日历老化标定** | 忽略日历退化或静置常数 | **Stanford Arrhenius 分化学体系模型** | NMC 拟合 **`R² = 0.9848`**，LFP **`R² = 0.9622`**；全年 365 天实测显示深圳高温下日历衰减占总 SOH 衰减的 **54%–58%**（`2.03–2.06 pt` 对比循环 `1.45–1.77 pt`） | [Lam et al., Joule 2025](https://doi.org/10.1016/j.joule.2024.11.013)；[Schmalstieg et al., J. Power Sources 2014](https://doi.org/10.1016/j.jpowsour.2014.02.012) |
| **动态电热 + 析锂 + 延迟观测闭环** | 静态库仑计数 + 出厂铭牌内阻 | **2RC-ECM + 析锂延迟池 + Dual-EKF** | 在实测 PJM+UrbanEV 全动态压力工况 `A6` 下，传统无护盾 Rolling-MILP 产生 `5.55 kWh` 缺口与 `-940.14` 综合代价，耦合 Dual-EKF 与动态护盾后恢复至 **`0.00 kWh` 缺口**、综合代价压降 **60.5%**（`-371.46`） | [Plett, J. Power Sources 2004](https://doi.org/10.1016/j.jpowsour.2004.02.033)；[Lin et al., J. Power Sources 2014](https://doi.org/10.1016/j.jpowsour.2014.01.097)；[Yang et al. 2018](https://doi.org/10.1016/j.jpowsour.2018.05.073)；[Waldmann et al. 2018](https://doi.org/10.1016/j.jpowsour.2018.02.063) |

---

## 第二块：状态翻译与电池柔性核算（高维电化学状态到凸边界与边际单价）

### 2.1 这一块的本质定位

配电网优化器（无论是 LP/MILP、MPC 还是 Safe-RL）无法直接处理负极过电位、双 RC 极化电压或 SEI 膜增厚速率等电化学内部变量。电网侧调度器只识别两类低维接口：
1. **安全可调功率区间 $[P^{\min}_t, P^{\max}_t]$（kW）**：当前时刻在不伤电池且不误车主出行的前提下，最多允许充多少、放多少；
2. **边际退化单价 $c^{\text{deg}}_t$（CNY/kWh）**：多充或多放 1 度电所对应的电池寿命折损价值。

因此，算出电池柔性的数学本质是**高维非线性电化学/热/出行约束向低维凸集合与凸成本价格的降维映射**。

核心源码位于：
- [`src/v2g/flexibility/flex.py`](../src/v2g/flexibility/flex.py)：单车多步后向可达集、高温热降额、基于内阻与截止电压的电压降额、自适应共形推理 ACI 抗提前离网护盾、状态相关边际退化定价。
- [`src/v2g/flexibility/agg.py`](../src/v2g/flexibility/agg.py)：多车区间聚合（Minkowski 叠加）与按边际价格排序分解（Merit-order Allocation）。
- [`src/v2g/annual/annual_coupled_env.py`](../src/v2g/annual/annual_coupled_env.py) 中的 `compute_battery_flexibility_and_price()`：面向 10–20 个大规模 ZEA 聚合车队的区域级电–热–SOH 柔性包络与边际折寿价实时翻译接口。

---

### 2.2 核心算法实现与三项关键改进

#### 1. 后向可达集反推保出行刚性下界（[`flex.py`](../src/v2g/flexibility/flex.py)）
若某辆 EV 距离计划离网仅剩 75 分钟、电量缺口 11.4 kWh、充电桩上限 11 kW，则即使当前处于高电价峰段，本时段至少必须充电 +4 kW，严禁参与反向 V2G 放电。系统通过多步后向可达性递推（综合剩余停留步数、变换效率 $\eta_{\text{ch}}$ 与功率爬坡约束 $\Delta P_{\max}$），严格反解当前步可行功率区间 $[P^{\text{lo}}_{\text{trip}}, P^{\text{hi}}_{\text{trip}}]$。

#### 2. 电–热–电压三重物理降额（替代传统固定铭牌边界）
- **传统基线的缺陷**：直接采用充电桩铭牌 $[-P_{\max}, +P_{\max}]$ 与静态 SOC 窗口 $[0.2, 0.9]$，在深圳盛夏 37 °C 热浪或寒冬老龄电池高内阻场景下，调度指令极易触发热失控风险或端电压越界。
- **改进实现**：将第一块电池孪生输出的状态 $(h, T_{\text{cell}}, \hat{R}_0)$ 显式映射进物理边界：
  - **高温热降额**：电芯温度高于 $37.5^\circ\text{C}$ 时线性收紧功率上限（最低收缩至 55%）；
  - **低温高内阻防过压降额**：电芯温度低于 $11^\circ\text{C}$ 或老电池内阻 $\hat{R}_0$ 升高时，按截止电压 $V_{\max}/V_{\min}$ 与 $I\hat{R}_0$ 压降反解安全电流，阻断低温析锂与过压；
  - **跨年 SOH 同步缩放**：可用能量随 365 天真实 SOH 衰减实时收紧，杜绝按新电池容量过度放电。

#### 3. 自适应共形推理 ACI 抗提前离网护盾（[`flex.py`](../src/v2g/flexibility/flex.py)）
现实中车主经常比申报时刻提前拔枪离站。若后向可达集盲信申报时刻，提前离站必然导致严重欠充缺口。我们在 [`flex.py`](../src/v2g/flexibility/flex.py) 中引入 [Gibbs & Candès, NeurIPS 2021](https://arxiv.org/abs/2106.00170) 的 **自适应共形推理（ACI）** 与动态鲁棒管，依据在线预测残差自适应更新安全分位数，提前抬升临近离网窗口的充电下界，在分布漂移下依然提供统计覆盖保证。

#### 4. 状态相关边际退化单价 $c^{\text{deg}}$（让优化器通过价格信号自主保护电池）
传统做法常把电池退化设成恒定常数甚至忽略不计。我们将 XJTU 分箱斜率、温度应力与内阻比实时折算为状态相关边际退化单价（CNY/kWh）：
$$c^{\text{deg}}_{z,t} = V_{\text{loss}}\cdot k_{\text{mid}}\cdot s_{\text{crate}}\cdot m_{\text{soc}}(\text{SOC})\cdot \exp\!\big(0.032(T_{\text{cell}}-25)_+ + 0.022(12-T_{\text{cell}})_+\big)\cdot \frac{\hat{R}_0}{R_{0,\text{nom}}}$$
高 SOC、高温、老龄高内阻电池会自动报出更高的边际退化价格，从而让上层调度器在最小化总成本的过程中自动把峰谷套利和 V2G 放电任务交给中低 SOC、温升低、健康度好的车辆承担。

---

### 2.3 如何衡量状态翻译的质量与实测效果

状态翻译的好坏通过三个闭环指标检验：执行期物理不违约率、边界不过度保守的经济留存率、以及对老化估值变化的弹性响应能力。

- **老化价格响应验证（Case B 106 天未见四季 $V_{\text{loss}}$ 敏感度扫描）**：未接入状态翻译的 `KF-Rolling` 无论折寿单价设为 `800` 还是 `3200 CNY/pt`，累计 SOH 衰减始终僵化在 `1.069 pt`；而接入动态边界与 $c^{\text{deg}}$ 的 `Safe-RL` 在 $V_{\text{loss}}$ 翻倍至 `2.0× (3200 CNY/pt)` 时，自动抑制高折寿吞吐，**将累计 SOH 衰减压低至 `1.061 pt`（低于基线），同时日均总成本仍比基线低 `1,964 CNY/d`**。
- **动态提前离网与延迟压力测试（`results/dynamic_twin/report.json` 工况 `A6`）**：启用动态共形翻译护盾的 `CausalAGC+DynShield` 将离网欠充缺口从无护盾基准的 **`5.55 kWh` 直接清零至 `0.00 kWh`**。
- **理论与论文支撑**：[Kempton & Tomić, J. Power Sources 2005](https://doi.org/10.1016/j.jpowsour.2004.12.025)、[Gibbs & Candès, NeurIPS 2021](https://arxiv.org/abs/2106.00170)、[Sagaria et al., Applied Energy 2025](https://doi.org/10.1016/j.apenergy.2024.124546)。

---

## 第三块：大规模多区耦合调度入网（车–算–网三尺度协同优化与全谱系求解器）

### 3.1 这一块的本质定位

拿到电池柔性边界和边际单价后，问题进入**大规模随机动态耦合优化阶段**：
- **物理对象**：10 个（可扩展至 4–20 个）空间异质零排放区域聚合商 ZEA 接入 20 kV 强化 IEEE 33 节点配电网；每个 ZEA 同时管辖数百辆 EV 的双向充放枢纽与本地边缘计算服务器集群（处理即时关键 FDL、可延迟积压 BDL、可跨区迁移 IDL 三类异质任务及应急雾计算 VFC），两者共享同一台配电变压器上限 $U^{\text{tot}}_z$。
- **核心难题**：边缘算力功耗关于利用率呈凸二次增长、BDL 队列与 EV 未满足需求跨时段滚存、33 节点电压沿辐射状馈线全局耦合；同时实时观测含 ICT 量测噪声与丢包风险，且多步数学规划求解耗时随区域规模 $Z$ 快速膨胀。

仓库完整覆盖了五大优化方法家族，分成两层实现：
1. **全年三尺度主框架（*Energy* 论文核心，[`src/v2g/annual/`](../src/v2g/annual/)）**：
   - 中尺度日前层：风险感知 CVaR + 卡尔曼滤波 mini-batch 协同 PSO（[`day_ahead_cvar_envelope.py`](../src/v2g/annual/day_ahead_cvar_envelope.py)）
   - 快尺度实时主方法：集中式 16 分位分布式 **CVaR-SAC**（Safe-RL）与分布式拓扑感知 **GNN-MAPPO**（[`rolling_rl_agents.py`](../src/v2g/annual/rolling_rl_agents.py)）
   - 快尺度五大外部主流基准：`KF-Rolling`、`SSD`（随机规划追索）、`ARO`（自适应鲁棒优化）、`G-MPC`（多步 HiGHS 线性 MPC）与 `Vanilla-SAC`（无安全层纯 RL）（[`rolling_benchmarks.py`](../src/v2g/annual/rolling_benchmarks.py)）
2. **底层单站与多区算法实验库（[`src/v2g/algorithms/`](../src/v2g/algorithms/)）**：
   - 数学规划家族（[`solvers.py`](../src/v2g/algorithms/solvers.py)、[`mpc.py`](../src/v2g/algorithms/mpc.py)、[`stochastic.py`](../src/v2g/algorithms/stochastic.py)、[`distributed.py`](../src/v2g/algorithms/distributed.py)）：`Std-MILP`、`Rolling-MILP`、`Oracle-MILP`（全知理论上限）、`DP-MPC`、`TwoStage-Stoch`、`ADMM` 分布式优化与 `SOCP-OPF` 二阶锥潮流；
   - 进化与启发式算法家族（[`heuristics.py`](../src/v2g/algorithms/heuristics.py)、[`cem.py`](../src/v2g/algorithms/cem.py)）：`GA`、`DE`、`PSO`、`SA`、`CMA-ES`、`CEM`、`Memetic-PSODE` 与 `NSGA-II / NSGA-III` 多目标优化；
   - 深度强化学习家族（[`sac.py`](../src/v2g/algorithms/sac.py)、[`policy.py`](../src/v2g/algorithms/policy.py)）：`SAC`、`PPO`、`TD3`、`DDPG`、`QR-DQN`、`HRL` 分层 RL 与 `OPD` 特权蒸馏。

---

### 3.2 核心架构与两类 RL 控制器的设计动机及改进

#### 1. 为何采用日前 CVaR 包络与实时滚动残差 RL 的双层分解
直接让无约束 RL（`Vanilla-SAC`）在 40 维连续动作空间里从零摸索，既难以把握 24 小时跨时段峰谷套利，又会频繁触发 33 节点配电网电压越限。
- **中尺度日前层（[`day_ahead_cvar_envelope.py`](../src/v2g/annual/day_ahead_cvar_envelope.py)）**：每日开盘前仅使用严格早于当日的历史残差池构造同步场景，依据 [Rockafellar & Uryasev 2000](https://doi.org/10.21314/JOR.2000.038) 显式优化期望运行成本与 **$\text{CVaR}_{0.90}$ 尾部风险**，通过 LinDistFlow 筛查后发布 24 小时参考曲线 $(P^{\text{ref}}, S^{\text{ref}})$ 与双向弹性备用走廊 $(R^{\text{up}}, R^{\text{down}})$；支持标量卡尔曼滤波 mini-batch 协同 PSO 离线寻优（$Z=10$ 仅耗时 `0.10 s`）。
- **快尺度实时层**：控制器不再盲猜绝对功率，而是在已发布的日前包络走廊内输出归一化残差动作 $\tilde{\mathbf{a}}\in[-1,1]^{Z\times 4}$，大幅压缩搜索维度并继承日前层的跨期经济规划能力。

#### 2. 集中式 CVaR-SAC（Safe-RL）相比标准 SAC 的三项改造（[`rolling_rl_agents.py`](../src/v2g/annual/rolling_rl_agents.py)）
在标准最大熵 [SAC（Haarnoja et al., ICML 2018）](https://arxiv.org/abs/1801.01290) 基础上针对高风险电力调度做出三点改进：
1. **16 分位分布式 Critic 与低尾 CVaR 目标**：借鉴 [QR-DQN（Dabney et al., AAAI 2018）](https://arxiv.org/abs/1710.10044)，双 `QuantileCritic` 以非对称分位 Huber 损失学习完整回报分布，Actor 直接优化 $(1-w)\mathbb{E}[Q] + w\cdot \text{CVaR}_{0.25}(Q)$，专门抑制极端热浪与尖峰电价日的尾部违约成本；
2. **因果信念特征与全年宽 SOH 随机化训练**：输入卡尔曼滤波平滑后的 4 维信念偏差、电池内部状态 $(\text{SOC}, \text{SOH}, T_{\text{cell}}, c^{\text{deg}})$ 与日/年周期编码，训练回合随机抽取四季日期及 $[0.905, 0.985]$ 全年 SOH 区间，防止跨季与年末性能退化；
3. **纯因果信念热启动与衰减锚定**：训练初期利用严格零未来泄露的因果信念锚定动作做行为预热并线性衰减退出，彻底消除非平稳电价环境下的多随机种子训练发散。

#### 3. 为什么分布式拓扑感知 GNN-MAPPO 显著超越扁平集中式 Safe-RL
这是本项目最关键的结构性发现：
- **扁平集中式 MLP 的瓶颈**：集中式 `Safe-RL` 将 10 个 ZEA 拼接成 112 维扁平向量一次性输出 40 维动作，网络缺乏配电网拓扑先验，无法分辨馈线首端与末端脆弱母线，且动作空间维度随区域数 $Z$ 线性膨胀导致策略欠拟合。
- **GNN-MAPPO 的拓扑归纳偏置与 CTDE 范式**：基于 [MAPPO（Yu et al., NeurIPS 2022）](https://arxiv.org/abs/2103.01955)，按 IEEE 33 节点树状最短跳数构造归一化邻接矩阵 $\mathbf{A}_{\text{feeder}}\in\mathbb{R}^{Z\times Z}$；所有 ZEA 共享同一个 2 层图神经网络策略（`GNNDecentralizedActor`），读取本区 18 维局部观测并沿馈线邻域执行两跳消息传递；训练期使用置换不变图池化值函数（`CTDEGraphCritic`）计算 GAE 优势，执行期完全去中心化。
- **稳定收敛工程关键点**：热启动采集完成后立即冻结观测标准化器 `RunningObsNormalizer`，并先对 `CTDEGraphCritic` 执行 120 步监督预训练，再进入裁剪 PPO 精细更新，避免初期价值估计噪声破坏策略。
- **带来的三大红利**：① 参数共享极大提高样本利用率，策略成本全面反超集中式 MLP；② 仅在 $Z=10$ 上训练一次即可**零样本直接迁移**至 $Z\in\{4, 6, 8, 15, 20\}$；③ 在广域网丢包 30% 场景下，各区直读本地传感器且仅依赖邻区轻量消息，鲁棒性远超依赖全局中心遥测的集中式控制器。

---

### 3.3 实测对比全谱系基线：定量提升汇总

#### A. 全年 365 天 10-ZEA 三轨道主实验（`results/energy_paper/case_{a,c,d}.json`）

| 调度方法 | 范式分类 | 全年 365d 日均成本 (CNY/d) | 全年总成本 (kCNY/yr) | 尾部风险 $\text{CVaR}_{0.90}$ (CNY/d) | 106d 严格未见四季 (CNY/d) | 37d 原生实测 UrbanEV (CNY/d) | 馈线越限率 (%) | 在线耗时 (ms/slot, $Z=10$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`KF-Rolling`** | 线性卡尔曼滚动基线 | 190,013.2 | 69,354.8 | 234,715.0 | 185,528.3 | 155,718.6 | 0.00% | 1.81 |
| **`Vanilla-SAC`** | 无安全层纯 RL | 173,795.8 | 63,435.5 | 220,480.8 | 170,456.1 | 146,748.3 | 0.03% | 1.86 |
| **`G-MPC`** | 多步 HiGHS 线性 MPC | 166,222.2 | 60,671.1 | 199,767.9 | 163,904.3 | 141,639.7 | 0.00% | 10.24 |
| **`ARO`** | 自适应鲁棒盒式对冲 | 165,958.3 | 60,574.8 | 198,396.9 | 163,315.9 | 140,100.5 | 0.00% | 1.41 |
| **`SSD`** | 情景随机规划追索 | 165,931.2 | 60,564.9 | 201,192.0 | 163,475.4 | 140,900.2 | 0.00% | 1.36 |
| **`Safe-RL` (CVaR-SAC)** | **本文集中式安全 RL** | 177,308.0 | 64,717.4 | 214,663.9 | 174,954.1 | 151,835.1 | **0.00%** | **2.29** |
| **`GNN-MAPPO`** | **本文分布式图 MARL** | **163,838.2** | **59,800.9** | **195,743.4** | **161,572.8** | **139,032.0** | **0.00%** | **2.66** |

关键定量结论：
- **对比线性滚动基线 `KF-Rolling`**：`GNN-MAPPO` 全年总成本下降 **13.8%**（节省 **`9,553.9 kCNY/yr`**，365 天配对 Wilcoxon $p = 1.43\times 10^{-61}$），$\text{CVaR}_{0.90}$ 下降 **16.6%**，EV 未满足需求下降 **73.2%**（`5,099` 对比 `19,062 kWh/d`），BDL 算力积压下降 **90.7%**（`115.5` 对比 `1,243.4 unit`）；集中式 `Safe-RL` 全年总成本下降 **6.7%**（节省 **`4,637.4 kCNY/yr`**，$p = 1.44\times 10^{-57}$），$\text{CVaR}_{0.90}$ 下降 **8.5%**。
- **对比五大外部主流基准**：`GNN-MAPPO` 在全年 365 天、106 天未见四季以及 37 天实测 UrbanEV 三条评估轨道上**全部位列第一**，平均成本与尾部风险均击败最强外部基准 `SSD`、`ARO` 与 `G-MPC`。
- **在线计算效率与跨规模扩展（Case D）**：在 $Z=10$ 时，`Safe-RL`（`2.29 ms/slot`）与 `GNN-MAPPO`（`2.66 ms/slot`）较 `G-MPC`（`10.24 ms/slot`）**提速 3.8×–4.5×**；零样本扩展至 $Z=20$ 时，`GNN-MAPPO` 仅需 **`4.57 ms/slot`**，较 `G-MPC`（`19.92 ms/slot`）**快 4.4×**。
- **云–边丢包鲁棒性（Case D，0% 至 30% 丢包）**：丢包率升至 30% 时，`GNN-MAPPO` 日均成本漂移仅 **`+0.23%`**（`164.22 → 164.61 kCNY/d`），持续领先集中式 `Safe-RL` 超过 **`10.5 kCNY/d`**。

#### B. 底层单站多算法族横向对比（`results/{solvers,heuristics,rl}/report.json`，20 EV / 96 步）
以单日净成本的负值 `reward_mean` 衡量（越接近 0 越优）：
- **规则与数学规划**：`Rule (-447.39)` < `TwoStage-Stoch (-392.66)` < `DP-MPC (-378.26)` < `Std-MILP (-303.00)` < `Rolling-MILP (-290.73)` < `Oracle-MILP 全知理论上限 (-228.01)`；
- **进化与启发式算法**：`CEM (-388.97)` < `SA (-358.84)` < `GA (-286.87)` < `Memetic-PSODE (-279.53)` < `PSO (-277.24)` < `DE (-271.10)` < **`CMA-ES (-267.24)`**；
- **深度强化学习家族**：`PPO (-375.12)` / `HRL (-374.73)` / `SAC-Full (-374.11)` < `ShieldedWarmSAC (-355.58)` < `TD3 (-332.16)` < `DDPG (-313.08)` < **`QR-DQN (-289.22)`**。

**理论与论文支撑**：[Rockafellar & Uryasev 2000](https://doi.org/10.21314/JOR.2000.038)、[Haarnoja et al., ICML 2018](https://arxiv.org/abs/1801.01290)、[Dabney et al., AAAI 2018](https://arxiv.org/abs/1710.10044)、[Yu et al., NeurIPS 2022](https://arxiv.org/abs/2103.01955)、[Ge et al., Applied Energy 2026](https://doi.org/10.1016/j.apenergy.2026.128600)、[Gupta et al., IEEE TSG 2025](https://doi.org/10.1109/TSG.2024.3508139)、[Ren et al., IEEE TTE 2025](https://doi.org/10.1109/TTE.2024.3406144)、[Puech et al., IEEE ISGT Europe 2024](https://arxiv.org/abs/2402.13224)、[Huangfu & Hall, MPC 2018](https://doi.org/10.1007/s12532-017-0130-5)。

---

## 第四块：闭环反馈与电池/电网硬安全保护

### 4.1 这一块的本质定位

调度器输出设定点之后，系统并未结束，而是进入**快慢双轨闭环反馈保护阶段**：
1. **快尺度物理硬安全层（实时拦截）**：神经网络在分布外极端工况或量测干扰下无法提供零越限保证。任何控制器的原始输出在施加到真实电池与 33 节点配电网之前，必须无条件经过两级硬安全层投影，将其拉回电池热/SOC 与配电网电压/热稳安全域内。
2. **慢尺度跨日健康回写（365 天连续演进不重置）**：每拍实际执行的充放电流与热负荷，通过真实的 XJTU 循环老化与 Stanford 日历老化公式扣减 SOH 并抬升内阻 $R_0$；次日凌晨将更新后的真实退化状态回传给第一块电池孪生与第二块日前健康包络，形成全生命周期自我约束闭环。

核心源码位于：
- [`src/v2g/edge_service/safety_shield_and_filter.py`](../src/v2g/edge_service/safety_shield_and_filter.py)：Stage 1 解析包络与电池热护盾投影 `project_zea_setpoints_to_envelope`、Stage 2 馈线缓解线性规划 `solve_feeder_relief_allocation_lp` 以及区域卡尔曼信念滤波器 `ZEAKalmanBeliefFilter`。
- [`src/v2g/annual/annual_coupled_env.py`](../src/v2g/annual/annual_coupled_env.py)：两级硬安全层联动、LinDistFlow 实时校核、精确前推回代 AC 潮流审计（[`src/v2g/grid/ac.py`](../src/v2g/grid/ac.py)）、单一真值账本结算与 365 天跨日 SOH/内阻演进。
- [`src/v2g/problem/safety.py`](../src/v2g/problem/safety.py)：单站多车动态共形安全护盾与配电网投影原语。

---

### 4.2 核心机制与工程实战改进

#### 1. Stage 1 解析护盾（亚毫秒级闭式投影）
`project_zea_setpoints_to_envelope` 对每个 ZEA 的 4 维设定点执行零求解器开销的闭式安全投影：
1. 将 EV 充放电功率裁剪至 **日前备用走廊 $\cap$ 电池孪生电–热–SOC 安全边界 $[\underline{P}^{\text{twin}}, \bar{P}^{\text{twin}}]$**；
2. 将边缘算力、IDL 迁移与 VFC 辅助各自裁剪至日前允许范围；
3. 核验区域共享配变红线 $P^{\text{ch}} + g_z(S) + \kappa^{\text{vfc}} x^{\text{vfc}} + P^{\text{bg}} \le U^{\text{tot}}_z$，若超限则按优先级比例回退高凸功耗算力与充电增量，严守配变不过载。

#### 2. Stage 2 精确电压灵敏度 HiGHS 缓解 LP（彻底根治末端电压塌陷）
- **早期版本的缺陷**：最初的 Stage 2 缓解 LP 对全部 10 个 ZEA 采用 1:1 统一功率削减权重，导致求解器优先削减馈线首端廉价区域，而首端减负荷几乎无法抬升馈线末端（16、32 号母线）的低电压，造成全年仍有 **3.69%–19.12%** 的电压越限残留。
- **改进实现（[`annual_coupled_env.py`](../src/v2g/annual/annual_coupled_env.py#L421-L449)）**：
  1. 当 LinDistFlow 检测到最薄弱母线 $n^* = \arg\min_n V_n < 0.94\,\text{p.u.}$ 时，直接从辐射状路径电阻矩阵提取**精确线性电压灵敏度**：
     $$\frac{\partial (V_{n^*}^2)}{\partial P_z} = \frac{2}{S_{\text{base}}}\,\mathbf{r}_{\text{path}(n^*)}^\top \mathbf{M}_{\text{sub}}[:, b_z]$$
  2. 以该精确灵敏度对各区削减能力与边际成本加权后输入 HiGHS 求解器（`solve_feeder_relief_allocation_lp`），实现以最小经济代价精准抬升最弱母线电压；
  3. 采用两梯队策略：前 3 轮仅在日前下调备用内温和微调；若极端尖峰叠加仍不足，第 4–8 轮触发紧急可行性截断，下探至物理 V2G 支撑与 FDL 保底线，将全年 8,760 小时 LinDistFlow 越限率彻底归零至 **`0.00%`**。

#### 3. 全年 8,760 小时精确非线性 AC 潮流审计（[`src/v2g/grid/ac.py`](../src/v2g/grid/ac.py)）
在实时 LinDistFlow 校核之外，我们在 Case D 对全年 365 天 × 24 小时逐拍运行完整的前推回代非线性交流潮流（Forward–Backward Sweep AC Power Flow），诚实量化线性化潮流忽略网损项带来的真实物理电压偏差。

---

### 4.3 消融与审计实测结果

| 验证实验（数据来源：`results/energy_paper/case_{b,d}.json`） | 对照设置 | 实测结果与工程结论 |
|---|---|---|
| **移除两级硬安全层（Case B `Abl-5` 对比 `Safe-RL`）** | 关闭 Stage 1/2 护盾 对比 启用完整护盾 | 拆掉护盾后，全年馈线越限率由 **`0.00%` 骤升至 `13.39%`**，且高额越限与失配罚金使全年总成本反增 **`+1,311 kCNY/yr`**（`66,028.7` 对比 `64,717.4 kCNY/yr`），证明硬安全层兼顾安全与经济双赢。 |
| **ICT 量测噪声抗扰（Case B 噪声倍率 `0.5×` 至 `2.0×`）** | `No-Filter` 对比 `KF-Rolling` 对比 `Belief + Safe-RL` | 噪声放大至 2 倍时，`Belief + Safe-RL` 日均成本维持平稳（`172,581 → 172,544 CNY/d`），$\text{CVaR}_{0.90}$ 稳定压低在 `210.4 kCNY/d`（较 `KF-Rolling` 低 `23.9 kCNY/d`）。 |
| **全年 8,760 小时精确 AC 潮流审计（Case D）** | 全年逐拍非线性 AC 复核 | LinDistFlow 与精确 AC 潮流的最大母线电压差仅 **`2.16–2.20 milli-p.u.`**（`Safe-RL`: `0.00216 p.u.`，`GNN-MAPPO`: `0.00220 p.u.`）；由于优化策略紧贴 `0.940 p.u.` 运行，该 `0.002 p.u.` 线性网损误差会导致部分高峰时段 AC 电压落在 `0.9378–0.940 p.u.`。工程部署中仅需在 LinDistFlow 安全层预留 **`0.0025 p.u.`** 电压收紧裕度（设定下限 `0.9425 p.u.`），即可在几乎零成本代价下达成 100% 精确 AC 可行。 |

**理论与论文支撑**：[Baran & Wu, IEEE TPD 1989](https://doi.org/10.1109/61.25627)、[Farivar & Low, IEEE TPS 2013](https://doi.org/10.1109/TPWRS.2013.2255317)、[Altman, Constrained MDPs 1999](https://doi.org/10.1201/9781315140223)、[Kalman, J. Basic Eng. 1960](https://doi.org/10.1115/1.3662552)。

---

## 五、全链路总览与参考文献超链接索引

### 5.1 四阶段闭环对照总表

| 闭环阶段 | 数学本质 | 核心算法与关键改进 | 已验证关键指标 |
|---|---|---|---|
| **① 电池数字孪生** | 物理动力学建模与状态/SOH 估计 | 2RC-ECM + 析锂延迟 + Dual-EKF；XJTU 循环 + Stanford Arrhenius 日历；**PG-Mamba（一阶差分物理引导）** | 387 芯 SOH MAPE **`1.224%`**，训练快 **5.1×**；NMC 日历拟合 **`R² = 0.9848`** |
| **② 算出电池柔性** | 高维电化学状态到凸边界与边际单价映射 | 后向可达集 + 高/低温与内阻降额 + **ACI 动态共形护盾** + 状态相关折寿单价 $c^{\text{deg}}$ | 真实压力工况缺口 **`5.55 → 0.00 kWh`**；$2\times V_{\text{loss}}$ 下同步降成本与降 SOH 衰减 |
| **③ 调度电池入网** | 大规模随机多区耦合动态优化 | 日前 CVaR-PSO 健康包络 + 实时 **16 分位 CVaR-SAC** 与 **拓扑感知 GNN-MAPPO**（+ 全谱系基准库） | 全年 365 天成本降 **13.8%**（$p=1.43\times 10^{-61}$），三轨道全部第一，比 G-MPC 快 **4.2×**，30% 丢包漂移仅 **0.23%** |
| **④ 反馈保护电池** | 实时硬安全投影与慢尺度寿命闭环 | Stage 1 解析包络/热护盾 + **Stage 2 精确电压灵敏度 HiGHS 缓解 LP** + 8760h AC 审计 + 365 天跨日 SOH 回写 | LinDistFlow 越限率 **`13.39% → 0.00%`**；8760h 精确 AC 电压误差仅 **`2.16–2.20 milli-p.u.`** |

### 5.2 核心参考文献超链接索引

**一、电池数字孪生与老化机理**
1. Wang, F., et al. (2024). *Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis*. Nature Communications, 15, 4332. [https://doi.org/10.1038/s41467-024-48779-z](https://doi.org/10.1038/s41467-024-48779-z)
2. Gu, A., & Dao, T. (2023). *Mamba: Linear-time sequence modeling with selective state spaces*. arXiv:2312.00752. [https://arxiv.org/abs/2312.00752](https://arxiv.org/abs/2312.00752)
3. Lam, V. N., et al. (2025). *A decade of insights: Delving into calendar aging trends and implications*. Joule, 9(1). [https://doi.org/10.1016/j.joule.2024.11.013](https://doi.org/10.1016/j.joule.2024.11.013)
4. Schmalstieg, J., et al. (2014). *A holistic aging model for Li(NiMnCo)O2 based 18650 lithium-ion batteries*. Journal of Power Sources, 257, 325–334. [https://doi.org/10.1016/j.jpowsour.2014.02.012](https://doi.org/10.1016/j.jpowsour.2014.02.012)
5. Plett, G. L. (2004). *Extended Kalman filtering for battery management systems of LiPB-based HEV battery packs: Part 2 & Part 3*. Journal of Power Sources, 134(2), 262–292. [Part 2 DOI](https://doi.org/10.1016/j.jpowsour.2004.02.032) / [Part 3 DOI](https://doi.org/10.1016/j.jpowsour.2004.02.033)
6. Lin, X., et al. (2014). *A lumped-parameter electro-thermal model for cylindrical batteries*. Journal of Power Sources, 257, 1–11. [https://doi.org/10.1016/j.jpowsour.2014.01.097](https://doi.org/10.1016/j.jpowsour.2014.01.097)
7. Yang, X.-G., et al. (2018). *A look into the voltage plateau signal for detection and quantification of lithium plating in lithium-ion cells*. Journal of Power Sources, 395, 251–261. [https://doi.org/10.1016/j.jpowsour.2018.05.073](https://doi.org/10.1016/j.jpowsour.2018.05.073)
8. Waldmann, T., Hogg, B.-I., & Wohlfahrt-Mehrens, M. (2018). *Li plating as unwanted side reaction in commercial Li-ion cells -- A review*. Journal of Power Sources, 384, 107–124. [https://doi.org/10.1016/j.jpowsour.2018.02.063](https://doi.org/10.1016/j.jpowsour.2018.02.063)

**二、电池柔性建模、共形不确定性与 V2G 经济性**
9. Kempton, W., & Tomić, J. (2005). *Vehicle-to-grid power fundamentals: Calculating capacity and net revenue*. Journal of Power Sources, 144(1), 268–279. [https://doi.org/10.1016/j.jpowsour.2004.12.025](https://doi.org/10.1016/j.jpowsour.2004.12.025)
10. Gibbs, I., & Candès, E. (2021). *Adaptive conformal inference under distribution shift*. NeurIPS 2021, 34, 1660–1672. [https://arxiv.org/abs/2106.00170](https://arxiv.org/abs/2106.00170)
11. Sagaria, S., van der Kam, M., & Boström, T. (2025). *Vehicle-to-grid impact on battery degradation and estimation of V2G economic compensation*. Applied Energy, 377, 124546. [https://doi.org/10.1016/j.apenergy.2024.124546](https://doi.org/10.1016/j.apenergy.2024.124546)

**三、风险优化、安全强化学习、多智能体与外部调度基准**
12. Rockafellar, R. T., & Uryasev, S. (2000). *Optimization of conditional value-at-risk*. Journal of Risk, 2(3), 21–41. [https://doi.org/10.21314/JOR.2000.038](https://doi.org/10.21314/JOR.2000.038)
13. Haarnoja, T., et al. (2018). *Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor*. ICML 2018. [https://arxiv.org/abs/1801.01290](https://arxiv.org/abs/1801.01290)
14. Dabney, W., et al. (2018). *Distributional reinforcement learning with quantile regression*. AAAI 2018. [https://arxiv.org/abs/1710.10044](https://arxiv.org/abs/1710.10044)
15. Yu, C., et al. (2022). *The surprising effectiveness of PPO in cooperative multi-agent games*. NeurIPS 2022. [https://arxiv.org/abs/2103.01955](https://arxiv.org/abs/2103.01955)
16. Ge, X., et al. (2026). *Risk-aware day-ahead baseline scheduling and real-time rolling correction for coupled EV charging and edge-service operation under distribution-network constraints*. Applied Energy, 426, 128600. [https://doi.org/10.1016/j.apenergy.2026.128600](https://doi.org/10.1016/j.apenergy.2026.128600)
17. Gupta, R. K., et al. (2025). *Grid-aware scheduling and control of electric vehicle charging stations for dispatching active distribution networks. Part-I*. IEEE Transactions on Smart Grid, 16, 1575–1589. [https://doi.org/10.1109/TSG.2024.3508139](https://doi.org/10.1109/TSG.2024.3508139)
18. Ren, Y., et al. (2025). *Two-stage adaptive robust charging scheduling of electric vehicle station based on hybrid demand response*. IEEE Transactions on Transportation Electrification, 11(1), 1442–1454. [https://doi.org/10.1109/TTE.2024.3406144](https://doi.org/10.1109/TTE.2024.3406144)
19. Puech, A., et al. (2024). *Controlling large electric vehicle charging stations via user behavior modeling and stochastic programming*. IEEE PES ISGT Europe 2024. [https://arxiv.org/abs/2402.13224](https://arxiv.org/abs/2402.13224)
20. Huangfu, Q., & Hall, J. A. J. (2018). *Parallelizing the dual revised simplex method (HiGHS)*. Mathematical Programming Computation, 10, 119–142. [https://doi.org/10.1007/s12532-017-0130-5](https://doi.org/10.1007/s12532-017-0130-5)

**四、配电网潮流、滤波与约束决策基础**
21. Baran, M. E., & Wu, F. F. (1989). *Network reconfiguration in distribution systems for loss reduction and load balancing*. IEEE Transactions on Power Delivery, 4(2), 1401–1407. [https://doi.org/10.1109/61.25627](https://doi.org/10.1109/61.25627)
22. Farivar, M., & Low, S. H. (2013). *Branch flow model: Relaxations and convexification -- Part I*. IEEE Transactions on Power Systems, 28(3), 2554–2564. [https://doi.org/10.1109/TPWRS.2013.2255317](https://doi.org/10.1109/TPWRS.2013.2255317)
23. Altman, E. (1999). *Constrained Markov Decision Processes*. Chapman and Hall/CRC. [https://doi.org/10.1201/9781315140223](https://doi.org/10.1201/9781315140223)
24. Kalman, R. E. (1960). *A new approach to linear filtering and prediction problems*. Journal of Basic Engineering, 82(1), 35–45. [https://doi.org/10.1115/1.3662552](https://doi.org/10.1115/1.3662552)
25. Zimmerman, R. D., Murillo-Sánchez, C. E., & Thomas, R. J. (2011). *MATPOWER: Steady-state operations, planning, and analysis tools for power systems research and education*. IEEE Transactions on Power Systems, 26(1), 12–19. [https://doi.org/10.1109/TPWRS.2010.2051168](https://doi.org/10.1109/TPWRS.2010.2051168)
26. Li, H., et al. (2025). *UrbanEV: An open benchmark dataset for urban electric vehicle charging demand prediction*. Scientific Data. [https://doi.org/10.1038/s41597-025-04874-4](https://doi.org/10.1038/s41597-025-04874-4)
