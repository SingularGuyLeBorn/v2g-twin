# V4 前沿架构升级报告（`Imp-20 ~ Imp-25` + 多种子严谨评估 + SwanLab 纯净看板）

本报告记录 V4 六大前沿模块的全量实测数据（[results/v4_frontier/report.json](file:///E:/papers/v2g-twin/results/v4_frontier/report.json)、[results/v4_guided_rl/report.json](file:///E:/papers/v2g-twin/results/v4_guided_rl/report.json)、[results/v4_multiseed/report.json](file:///E:/papers/v2g-twin/results/v4_multiseed/report.json)）、已回写的 V3 `d=96, L=2` 默认权重（[data/mamba_soh_387.pt](file:///E:/papers/v2g-twin/data/mamba_soh_387.pt)）与干净版 SwanLab 看板项目 `v2g-twin-clean`。

---

## 一、V3 最优权重正式回写与多种子稳定性复测

- **权重正式导出**：通过 [run_v3_hpo_mamba.py](file:///E:/papers/v2g-twin/scripts/run_v3_hpo_mamba.py)（`--refit-only --device cuda`）将 HPO 最优配置 `d_model=96, n_layers=2`（`157,729` 参数）正式写入 [mamba_soh_387.pt](file:///E:/papers/v2g-twin/data/mamba_soh_387.pt) 与 [pg_mamba_soh_387.pt](file:///E:/papers/v2g-twin/data/pg_mamba_soh_387.pt)，78 颗盲测电芯 MAPE **`1.1274%`**；
- **3 种子初始化均值验证**（[run_v4_multiseed.py](file:///E:/papers/v2g-twin/scripts/run_v4_multiseed.py)）：在独立初始化种子 `seed ∈ {0, 1, 2}` 下，该最优构型测试误差为 `1.2005% / 1.4605% / 1.1982%`，三初始化种子均值 **`1.2864% ± 0.1231%`**；
- **历史曲线干净同步**（[replay_swanlab_curves.py](file:///E:/papers/v2g-twin/scripts/replay_swanlab_curves.py)）：去除旧项目非单调 `step` 干扰后，全部 7 大 RL 家族（21 条序列 × 55 单调步）与 EA/NSGA-III 序列已推送至纯净 SwanLab 项目 **`v2g-twin-clean`**（`ygrewbnb`、`9p6g3dkw`、`bl9acag1`）。

---

## 二、`Imp-20`：Offline-to-Online Guided-TD3（融合 MILP 稳定性与 RL 高收益上限）

- 代码模块：`train_guided_td3_iql`（[v2g/rl_algos.py](file:///E:/papers/v2g-twin/v2g/rl_algos.py)），实验脚本：[run_v4_guided_rl.py](file:///E:/papers/v2g-twin/scripts/run_v4_guided_rl.py)。
- 在严格 `Train(0,1,2) / Val(100,101) / Test(0..4) / Unseen(10..14)` 下经多超参 HPO 与平台期逃逸微调（HPO 最优 `hidden=192, lr=2.63e-4, lam_bc=2.12, bc_decay=0.992, expl_std=0.141`）：
  - **完全未见盲测集 `Unseen(10..14)`（15 次评估汇总）**：**`-249.483 ± 15.452` 元/日**（**`0.0000 kWh` 缺口**）——相比 V3 无引导 `TD3`（`-265.093 ± 77.629`），**收益再涨 `+15.61 元/日`**，且**未见泛化标准差直降 `5 倍`**；
  - **常规测试集 `Test(0..4)`（3 训练种子 × 5 测试种子）**：`3` 个训练种子各自均值分别为 `-256.642 / -270.864 / -263.490`，汇总均值 **`-263.665 ± 44.172`**，`CVaR₀.₂ = -340.771`，**`0.0000 kWh` 缺口**。

---

## 三、`Imp-21 ~ Imp-25`：物理精确性、非平稳在线自适应与电力-交通博弈（[run_v4_frontier.py](file:///E:/papers/v2g-twin/scripts/run_v4_frontier.py)）

1. **`Imp-21` 分支潮流二阶锥最优潮流（`Case33.solve_socp_multi` + `SOCPRollingMILPPolicy`）**：
   - 重载三站协同单步校验与精确前推回代 AC 潮流偏差为 **`0.000000 p.u.`**（线性 `LinDistFlow` 偏差 `0.00294 p.u.`），二阶锥旋转松弛紧度 `cone_gap_max = 1.64 × 10⁻¹⁰`，精确捕获 `62.846 kW` 支路网损；
   - 5 种子闭环中，`SOCP-Rolling-MILP` 因真实计入 `46.456 kW` 馈线有功损耗与无功调压约束，日收益 `-362.055 ± 56.558`（对比理想无损线性 `Rolling-MILP -318.910 ± 43.629`），精准揭示网损忽略偏差。
2. **`Imp-22` 持续测试时自适应（`ContinualTTAMambaObserver` + `AdaptiveConformalCalibrator`）**：
   - 基于 *Nature 2024* 387 电芯真实跨工况/化学漂移切分（`307` 颗 `MIT/HUST/XJTU 2C-3C/TJU NCA` 源电芯 → 流式测试 `20` 颗 `XJTU RW/Sim_satellite + TJU NCM/NCM_NCA` 漂移电芯，共 `505` 个序列步）：
   - 静态 `Mamba + Split Conformal` 漂移 MAE 飙至 **`7.9231` SOH 百分点**、经验覆盖率崩塌至 **`1.58%`**；
   - 启用 **`Continual-TTA + ACI`** 后，漂移 MAE **骤降 5.6 倍至 `1.4108` 百分点**，动态区间覆盖率精准恢复至 **`89.70%`**（目标 `90%`），平均区间半宽甚至更窄（`2.93` vs `3.29` 百分点），源域保持 `2.2043%`。
3. **`Imp-23` 异步 Gossip-ADMM 与拓扑重构感知 `GNN-MAPPO`**：
   - `AsyncGossipADMMPolicy` 在 `15% 丢包 / 1 步延迟`（投递率 `84.76%`）与 `35% 丢包 / 2 步延迟`（投递率 `65.19%`）下 5 种子均值为 `-373.684 ± 46.239` 与 `-373.688 ± 46.253`，相对零丢包同步 ADMM（`-373.516 ± 45.188`）退化不足 `0.2 元/日`；
   - 跨 **3 训练种子 × 5 评估种子 = 15 次**统计下（[results/v4_multiseed/report.json](file:///E:/papers/v2g-twin/results/v4_multiseed/report.json)）：`CTDE-MAPPO` 均值 `-408.674 ± 40.235`，`GNN-MAPPO` 在常态拓扑下 `-443.172 ± 41.891`，切换联络开关重构拓扑（`11-12 开、22-12 合`）后更优至 **`-417.826 ± 29.023`**。
4. **`Imp-24` Stackelberg 主从博弈动态零售定价 + 随机提前拔枪违约（5 种子）**：
   - 面对 `12%` 车主提前离站拔枪扰动，Leader 聚合商均衡动态电价将目标函数由固定电价 `-372.365` 提升至 **`-325.896 元/日`**（净提升 **`+46.469 元/日`**）。
5. **`Imp-25` 日前–实时（DA + RT）两级电力市场结算**：
   - 在 `seed 5..9` 未见实测日上验证 Conformal 风险对冲系数 `kappa ∈ {0.0, 0.8, 1.5}`：`Rolling-MILP` 全风险档位领跑四类策略（`-383.578` 到 `-405.326`），随 `kappa` 增大，`Rolling-MILP` 实时不平衡罚金由 `48.367` 压降至 **`21.397 元`**、备用扣款由 `33.283` 降至 **`24.889 元`**、`Rule` 实时罚金由 `34.220` 压降至 **`5.229 元`**、标准差由 `15.030` 压至 `11.414`，量化给出收益-风险对冲帕累托界。
