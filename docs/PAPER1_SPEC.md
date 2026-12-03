# 第一篇（*Energy*）唯一技术规范：问题定义、数学模型、算法与实验协议

本文档为第一篇论文的唯一权威技术规范，完整覆盖：**物理系统与数学建模 → 三时间尺度算法求解 → 单时段数值走查 → 365 天数据溯源 → Case A–D 实验假设与代码映射**。

---

## 1. 严格问题定义与物理耦合方程

### 1.1 系统对象与时间尺度
- **配电网**：20 kV 强化城市辐射状 IEEE 33 节点馈线（$\mathcal{N}=\{0,1,\dots,32\}$，0 号节点为平衡母线，支路集 $\mathcal{E}$，主干热稳 $9.0\,\text{MVA}$、支线 $4.8\,\text{MVA}$，电压可行域 $[0.94, 1.06]\,\text{p.u.}$）。
- **区域聚合商（ZEA）**：$Z=10$ 个 ZEA（$z=1,\dots,10$）通过固定映射矩阵 $\mathbf{M}\in\{0,1\}^{33\times 10}$ 接入节点 $\{1,2,5,8,14,16,22,24,30,32\}$（可扩展至 $Z\in\{4,6,8,10,15,20\}$）。每个 ZEA 共享配变接入上限 $U^{\text{tot}}_z$，同时管辖：
  1. **EV/V2G 枢纽**：充电上限 $\bar{P}^{\text{ch}}_z$（kW）、V2G 放电上限 $\bar{P}^{\text{v2g}}_z=0.35\bar{P}^{\text{ch}}_z$（kW），等效服务 $N^{\text{ev}}_z$ 辆单包 $E_{\text{nom}}=60\,\text{kWh}$ 的电动汽车（$\eta_{\text{ch}}=\eta_{\text{dis}}=0.94$）。
  2. **边缘计算单元**：本地算力上限 $\bar{S}_z$（unit/h）、跨区迁移上限 $\bar{B}^{\max}_z=0.2\bar{S}_z$、辅助雾计算上限 $\bar{x}^{\text{vfc}}_z=0.1\bar{S}_z$。
- **时间跨度**：连续全年 $d\in\{1,\dots,365\}$ 天，每日 $T=24$ 个小时时段（$t=0,\dots,23,\;\Delta t=1\,\text{h}$），**电池 SOH 跨日持续演进不重置**。

### 1.2 外生输入与实时决策变量
- **外生输入**（每区每时段）：
  $$\boldsymbol{\chi}_{z,d,t}=\big[E^{\text{arr}}_{z,d,t},\; A^{\text{F}}_{z,d,t},\; A^{\text{B}}_{z,d,t},\; A^{\text{I}}_{z,d,t},\; P^{\text{bg}}_{z,d,t},\; T^{\text{amb}}_{d,t},\; \lambda^{\text{buy}}_{d,t},\; \lambda^{\text{sell}}_{d,t}\big]^\top$$
  分别为 EV 新到达充电能量（kWh）、三类边缘算力到达量（即时不可延后 FDL、可延迟积压 BDL、可跨区迁移 IDL，unit/h）、区域背景负荷（kW）、环境气温（$^\circ\text{C}$）与分时购售电价（CNY/kWh）。
- **实时控制变量**（每区每时段 4 维）：
  $$\mathbf{u}^{\text{set}}_{z,d,t}=\big[P^{\text{set,ch}}_{z,d,t},\; S^{\text{set}}_{z,d,t},\; x^{\text{set,mig}}_{z,d,t},\; x^{\text{set,vfc}}_{z,d,t}\big]^\top$$
  分别为 EV 净充放电功率（$>0$ 充、$<0$ 放）、本地算力执行速率、迁出 IDL 算力量与调用辅助算力量。

### 1.3 四组联立物理约束与状态转移
1. **凸算力功耗与共享馈线接入耦合**：
   $$g_z(S)=p^{\text{idle}}_z + c_{1,z}S + c_{2,z}\left(\frac{S}{\bar{S}_z}\right)^2\bar{S}_z, \qquad \rho^{\text{sv}}_z(S)=\frac{\partial g_z}{\partial S}=c_{1,z}+2c_{2,z}\frac{S}{\bar{S}_z}$$
   $$P^{\text{inj}}_{z,d,t}=P^{\text{set,ch}}_{z,d,t}+g_z\!\left(S^{\text{set}}_{z,d,t}\right)+\kappa^{\text{vfc}}_z x^{\text{set,vfc}}_{z,d,t}+P^{\text{bg}}_{z,d,t}\le U^{\text{tot}}_{z,d,t}$$
2. **三类边缘任务严格优先级队列**：令总本地算力 $C^{\text{cap}}=S^{\text{set}}+x^{\text{set,vfc}}$：
   - FDL 优先：$x^{\text{F}}=\min(C^{\text{cap}}, A^{\text{F}}),\;\;\epsilon^{\text{F}}=A^{\text{F}}-x^{\text{F}}$；
   - IDL 迁移与本地执行：$x^{\text{mig,eff}}=\min(x^{\text{set,mig}}, A^{\text{I}}),\;\;x^{\text{I,loc}}=\min(C^{\text{cap}}-x^{\text{F}}, A^{\text{I}}-x^{\text{mig,eff}}),\;\;\epsilon^{\text{I}}=(A^{\text{I}}-x^{\text{mig,eff}})-x^{\text{I,loc}}$；
   - BDL 积压递推：$x^{\text{B}}=\min(C^{\text{cap}}-x^{\text{F}}-x^{\text{I,loc}}, Q^{\text{B}}+A^{\text{B}}),\;\;Q^{\text{B}}_{t+1}=Q^{\text{B}}_t+A^{\text{B}}_t-x^{\text{B}}_t$。
3. **电池电–热动态与 365 天循环+日历老化闭环**：
   令 $P^+=\max(P^{\text{set,ch}},0),\; P^-=\max(-P^{\text{set,ch}},0)$，直流侧吞吐 $E^{\text{dc,abs}}=\eta_{\text{ch}}P^+ + P^-/\eta_{\text{dis}}$。
   - 内阻与热平衡：
     $$R_{0,z}=R_{0,\text{nom}}\big(1+2.2(1-h_{z,d})\big)\exp\!\big(0.015\max(20-T^{\text{cell}}_{z,t},0)\big)$$
     电芯温度 $T^{\text{cell}}_{z,t+1}$ 由环境气温 $T^{\text{amb}}_{d,t}$ 与焦耳热 $I^2 R_0$ 共同驱动；当 $T^{\text{cell}}>37.5^\circ\text{C}$ 或 $<11^\circ\text{C}$ 时，物理充放电区间 $[\underline{P}^{\text{twin}}_{z,t}, \bar{P}^{\text{twin}}_{z,t}]$ 自动降额收缩。
   - 循环老化（XJTU 24 电芯拟合 $k_{\text{mid}}=4.1708\times 10^{-4}\,\text{pt/kWh}$）+ 日历老化（Stanford Joule Arrhenius NMC 模型）：
     $$D^{\text{cyc}}_{z,d,t}=k_{\text{eff}}(\text{SOC},T^{\text{cell}},R_0)\frac{E^{\text{dc,abs}}_{z,d,t}}{2.5 N^{\text{ev}}_z}, \qquad D^{\text{cal}}_{z,d,t}=r_{\text{cal}}(\text{SOC},T^{\text{cell}},\text{age}_d)$$
   - 跨日健康回写（365 天连续）：
     $$h_{z,d+1}=h_{z,d}-\frac{1}{100}\sum_{t=0}^{23}\big(D^{\text{cyc}}_{z,d,t}+D^{\text{cal}}_{z,d,t}\big)$$
4. **配电网潮流约束**：可控净注入 $p^{\text{ctrl}}_{z,t}=P^{\text{set,ch}}_{z,t}+g_z(S^{\text{set}}_{z,t})+\kappa^{\text{vfc}}_z x^{\text{set,vfc}}_{z,t}$ 经 $\mathbf{M}$ 叠加到 33 节点，实时经 LinDistFlow 校验 $V_n\in[0.94,1.06]\,\text{p.u.}$ 与支路负载率 $\le 1.00$，离线经精确前推回代 AC 潮流逐拍审计。

### 1.4 统一单步真值目标（无塑形账本）
$$
c^{\text{RT}}_{z,d,t}=\underbrace{\lambda^{\text{buy}}(P^++g_z+\kappa x^{\text{vfc}})-\lambda^{\text{sell}}P^-}_{\text{净电费}}
+\underbrace{C^{\text{deg}}_{z,d,t}}_{\text{循环+日历折寿}}
+\underbrace{c^{\text{dev,ch}}|P^{\text{set,ch}}-P^{\text{ref,ch}}|+c^{\text{dev,sv}}|S^{\text{set}}-S^{\text{ref}}|}_{\text{跟踪偏差}}
+\underbrace{c^{\text{B}}Q^{\text{B}}_{t+1}+c^{\text{I}}x^{\text{mig,eff}}+c^{\text{aux}}x^{\text{vfc}}}_{\text{积压/迁移/辅助}}
+\underbrace{c^{\text{F}}\epsilon^{\text{F}}+c^{\text{I,miss}}\epsilon^{\text{I}}+c^{\text{ev}}E^{\text{unserved}}+c^{\text{net}}\zeta^{\text{net}}}_{\text{丢弃/缺口/越限罚金}}
$$

---

## 2. 三时间尺度求解架构与算法

### 2.1 中尺度日前层：风险感知健康基线包络
基于严格因果的历史残差场景 $\boldsymbol{\chi}_{z,d,t}(\omega)=\hat{\boldsymbol{\chi}}_{z,d,t}+\boldsymbol{\varepsilon}^{d(\omega)}_{z,t}$，优化日前基线包络包 $\mathbf{u}^{\text{DA}}_{z,d,t}=[P^{\text{ref,ch}}, S^{\text{ref}}, \underline{U}^{\text{ch}}, U^{\text{ch}}, U^{\text{sv}}, U^{\text{tot}}, R^{\text{down,ch}}, R^{\text{up,ch}}, R^{\text{down,sv}}, R^{\text{up,sv}}, \bar{B}^{\text{mig}}]^\top$：
$$\min_{\mathbf{u}^{\text{DA}}_d,\beta,\xi_\omega}\;\sum_{\omega\in\Omega_d}\pi_\omega\big(C^{\text{DA}}(\mathbf{u}^{\text{DA}}_d)+Q^{\text{RT}}(\mathbf{u}^{\text{DA}}_d,\omega)\big)+\lambda_{\text{risk}}\!\left(\beta+\frac{1}{1-\alpha}\sum_{\omega\in\Omega_d}\pi_\omega\xi_\omega\right)$$
受健康/热降额边界、共享接入上调裕度约束与 LinDistFlow 可行性筛查约束；支持 Kalman 滤波 mini-batch 协同 PSO 离线寻优与快速分位数包络合成。

### 2.2 快尺度实时层：信念增强安全强化学习（Constrained POMDP）
实时阶段无法观测真实未实现需求与隐藏 SOH，仅能获取含噪 5 维聚合量测 $\mathbf{y}_{z,t}$，经区域 Kalman + Dual-EKF 更新信念状态 $\hat{\mathbf{x}}_{z,t}$，在此基础上提供两种互补 RL 范式：
1. **主方法 — 集中式分布式分位数 `CVaR-SAC`（`Safe-RL`）**：
   - 输入全局信念偏差、日前包络锚点、电池状态（SOC/SOH/$T^{\text{cell}}$/$c^{\text{deg}}$）、电价与日/年周期正余弦编码；输出归一化残差动作 $\tilde{\mathbf{a}}\in[-1,1]^{Z\times 4}$。
   - 双 16 分位 Distributional Critic，Actor 直接最大化最坏 25% 下尾分位 CVaR 回报；采用因果信念暖启动 + 冻结观测归一化确保多随机种子稳定低方差收敛。
2. **扩展范式 — 分布式拓扑感知 `GNN-MAPPO`（CTDE）**：
   - 各 ZEA 共享参数化 2 层图神经网络 Actor，仅读本区 18 维局部观测并沿 IEEE 33 节点馈线邻接矩阵做邻域消息传递，输出本区 4 维残差；训练期用集中式图池化 Critic 预训练 + PPO 裁剪微调，部署期完全去中心化且支持 $Z\in\{4..20\}$ 零样本跨规模迁移。
3. **两级硬安全层（无条件执行）**：
   - **Stage 1（解析投影）**：`project_zea_setpoints_to_envelope` 将原始设定点严格投影至日前备用走廊 $\cap$ 电池物理热/SOC 边界 $\cap$ 区域共享接入上限 $U^{\text{tot}}_z$；
   - **Stage 2（馈线筛查 + HiGHS 缓解 LP）**：若 LinDistFlow 检出 $V_{\min}<0.94\,\text{p.u.}$ 或支路过载，先在下调备用内以 HiGHS LP 最小成本削减，极端峰荷触发紧急可行性截断下探至物理 V2G/FDL 保底线，确保 **0.00% 馈线越限**。

### 2.3 单时段数值走查（ZEA 6，盛夏 8 月 19:00 晚高峰）
ZEA 6（16 号母线，$\bar{P}^{\text{ch}}=2030\,\text{kW},\;\bar{S}=14500\,\text{unit/h},\;U^{\text{tot}}=2248\,\text{kW}$）在 $T^{\text{amb}}\approx 33^\circ\text{C}$、峰电价 $1.35\,\text{CNY/kWh}$ 时：① 电池 $\text{SOH}=0.945$、电芯温升至 $\sim 38.8^\circ\text{C}$ 触发热降额，可用充电上限收缩至 $\sim 1850\,\text{kW}$ 且 $c^{\text{deg}}$ 抬升；② `Safe-RL` 读取高电价、高 $c^{\text{deg}}$ 与算力激增信号，优先启用低成本 IDL 迁移削峰、适度缓释 BDL 队列以保 FDL 零丢弃，并在低压力区调用受控 V2G 放电；③ 经 Stage 1/2 投影满足 $P^{\text{inj}}\le U^{\text{tot}}$ 且全网电压 $\ge 0.940\,\text{p.u.}$；④ 同一组实发设定点同时结算电费、循环+日历 SOH 退化并更新次步队列。

---

## 3. 数据溯源规范与防泄漏切分

| 数据项 | 来源与性质 | 跨度与说明 |
|---|---|---|
| IEEE 33 节点拓扑 | MATPOWER `case33bw`（`public`） | 按 20 kV 强化城网折算（$z_{\text{scale}}=0.32$），主干 9.0 / 支线 4.8 MVA |
| EV 充电需求与电价 | 深圳 `UrbanEV` 275 站（`public` + 季节扩展 `derived`） | 第 0–180 天为 100% 原生实测；第 181–364 天按工作日匹配+OPSD 季节系数+温度敏感性扩展，经 `is_native_urbanev_day` 严格标记 |
| 全年气象气温/辐照 | Open-Meteo Archive 深圳（`public`） | 2022-09-01 至 2023-08-31 完整 8,760 小时实测（$4.7\text{--}36.9^\circ\text{C}$） |
| 电池老化参数 | XJTU 24 电芯 + Stanford Joule（`public`） | 循环 $k_{\text{mid}}$ 与 Arrhenius $(A_{\text{cal}}, E_a)$ 来自公开拟合；$V_{\text{loss}}$ 做敏感性扫描 |

- **严格防泄漏划分**：全年 365 天分层取 **259 天训练**、留出 **106 天严格未见测试**（含原生 181 天窗口内最后 **37 天 `144..180`** 独立测试轨道），并执行完整 **365 天连续滚雪球闭环评测**。

---

## 4. 四组实验协议（Case A–D）与代码映射

| 实验 | 检验的核心科学假设 | 对照方法与变量设置 | 核心脚本与底层模块 |
|---|---|---|---|
| **Case A** | 连续 365 天四季闭环下，`Safe-RL` 与 `GNN-MAPPO` 显著降低全年总成本、$\text{CVaR}_{0.90}$ 与缺口并守住 0% 越限 | `KF-Rolling` vs 3 种子 `Safe-RL` vs 3 种子 `GNN-MAPPO`；12 个月演化 + 四季典型日 + 10-ZEA 热力图 + 365 天 Wilcoxon 检验 | [run_energy_case_a.py](../scripts/run_energy_case_a.py)<br>[annual_coupled_env.py](../src/v2g/annual/annual_coupled_env.py) |
| **Case B** | 剥离耦合包络、日前 CVaR、健康孪生、RL 滚动或硬安全层中任意一块均导致显著退化；结论对 $\alpha, V_{\text{loss}}, \sigma_{\text{obs}}$ 稳健 | 7 组全年消融（`Abl-1..5` + `Safe-RL` + `GNN-MAPPO`）+ 3 组敏感性扫描（$\alpha\in[0.80,0.95]$，$V_{\text{loss}}\in[0.5\times,2.0\times]$，$\sigma_{\text{obs}}\in[0.5\times,2.0\times]$） | [run_energy_case_b.py](../scripts/run_energy_case_b.py)<br>[day_ahead_cvar_envelope.py](../src/v2g/annual/day_ahead_cvar_envelope.py) |
| **Case C** | 跨五大主流调度范式与三条数据轨道（365 天 / 106 天未见 / 37 天原生实测），本文双 RL 范式全面领先 | 7 种方法同台：`SSD`、`ARO`、`KF-Rolling`、`G-MPC`（多步 HiGHS LP）、`Vanilla-SAC`、`Safe-RL`、`GNN-MAPPO` + 夏峰日轨迹与收敛曲线 | [run_energy_case_c.py](../scripts/run_energy_case_c.py)<br>[rolling_benchmarks.py](../src/v2g/annual/rolling_benchmarks.py)<br>[rolling_rl_agents.py](../src/v2g/annual/rolling_rl_agents.py) |
| **Case D** | RL 在线推理远快于多步优化器；通信丢包 10%–30% 下分布式 `GNN-MAPPO` 韧性占优；全年精确 AC 潮流复核误差可控且无越限 | $Z\in\{4,6,8,10,15,20\}$ 离线 PSO 与在线毫秒时延；丢包 `0%–30%`；全年 8,760 h 前推回代 AC 潮流审计 | [run_energy_case_d.py](../scripts/run_energy_case_d.py)<br>[distflow.py](../src/v2g/grid/distflow.py) & [ac.py](../src/v2g/grid/ac.py) |

---

## 5. 已验证核心实测结论汇总（来源于 `results/energy_paper/case_{a,b,c,d}.json`）

- **模块边界已解耦**：纯安全投影、HiGHS 馈线缓解 LP 与区域 Kalman 信念滤波器已抽离至 [src/v2g/edge_service/safety_shield_and_filter.py](../src/v2g/edge_service/safety_shield_and_filter.py)，[annual_coupled_env.py](../src/v2g/annual/annual_coupled_env.py) 与所有基线/求解器零耦合。
- **全年 365 天总表现（Case A）**：`GNN-MAPPO` 全年总成本 **`59,800.9 kCNY/yr`**（日均 `163,838.2 CNY/d`，$\text{CVaR}_{0.90}=195,743.4$），较线性滤波基线 `KF-Rolling`（`69,354.8 kCNY/yr`）降低 **13.8%**（$p=1.43\times 10^{-61}$）、尾部风险降 **16.6%**、EV 未满足需求降 **73.2%**、BDL 积压降 **90.7%**；集中式 `Safe-RL`（`64,717.4 kCNY/yr`）较 `KF-Rolling` 降 **6.7%**（$p=1.44\times 10^{-57}$）；全部受保护方法 8,760 小时 LinDistFlow 越限率严格为 **`0.00%`**。
- **硬安全层与消融归因（Case B）**：拆掉两级硬安全投影（`Abl-5`）导致全年馈线越限率飙升至 **`13.39%`**；当电池折寿估值翻倍至 $2.0\times$（`3200 CNY/pt`）时，健康感知 RL 自动抑制高折寿吞吐，在更低总成本下同步实现更低 SOH 衰减（`1.061` vs `1.069 pt`）。
- **五大主流范式三轨全面领跑（Case C）**：`GNN-MAPPO` 在 **全年 365 天（`163,838 CNY/d`）**、**106 天未见四季（`161,573 CNY/d`）** 和 **181 天原生实测 UrbanEV 37 天留出集（`139,032 CNY/d`）** 三条轨道上均排名第一，全面优于 `SSD`、`ARO`、`G-MPC`、`KF-Rolling`、`Vanilla-SAC` 与扁平集中式 `Safe-RL`。
- **工程扩展性、丢包与 AC 潮流审计（Case D）**：$Z=10$ 时在线耗时仅 **`2.29–2.66 ms/slot`**（比 `G-MPC` `10.24 ms/slot` 快 **4.2×**），$Z=20$ 时 `4.57 ms/slot`（vs `G-MPC` `19.92 ms/slot`）；`0%–30%` 丢包下 `GNN-MAPPO` 成本漂移仅 `+0.23%` 且稳定领先集中式 `10.5 kCNY/d`；全年 8,760 小时精确前推回代 AC 潮流审计最大电压偏差仅 **`2.16–2.20 milli-p.u.`**（揭示出实网部署设置 `0.0025 p.u.` 电压安全缓冲的工程价值）。
