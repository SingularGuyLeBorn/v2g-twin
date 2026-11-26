# V2 深度收口计划（彻底消除“中等规模/未做项”）

目标：在既有 B/T/G/D 架构基础上，将**理论最优上界、奖励塑形、大预算进化计算、充分收敛多训练种子 DRL、30 天长周期与统计显著性检验、以及 `paper/` 论文稿同步**全部做到位并验证通过。

| 阶段 | 状态 | 具体交付与实测验收结论 |
|---|---|---|
| **1. 测试清理 + 奖励工程** | **已完成** | 修复 `test_aging_calibration.py` 文件句柄 `ResourceWarning`；`v2g/env.py` 新增可选 PBRS 势能奖励塑形 + 负荷平滑 + 热预警（默认关闭，`ledger["reward"]` 保持无塑形真值）。 |
| **2. 理论全局上界 Oracle MILP** | **已完成** | 修正 `lo_eff` 约束后的 `OracleMILPPolicy` 取得 5 种子 **`-228.01 ± 27.58 元/日`** 上界，量化各在线与启发式算法的 Optimality Gap。 |
| **3. 大预算进化与多目标** | **已完成** | 新增全协方差 `CMA-ES` 与 `NSGA-II` 多目标 Pareto；满预算（`pop=24, iters=30`）5 种子对照中 `CMA-ES` 达 **`-267.24 ± 21.52 元/日`**（Gap `17.2%`），`DE` 达 `-271.10`。 |
| **4. DRL 充分收敛（500 回合 × 3 训练种子）** | **已完成** | 加入 `RunningObsNorm` 与 PBRS 在 RTX 5070 Ti 完成 7 算法 500 ep × 3 train seeds × 5 test seeds（SwanLab `fslyou4e`）；`QR-DQN` 达 **`-289.22`**, `DDPG -313.08`, `TD3 -332.16`, `Imp-6 -355.58`。 |
| **5. 30 天长周期 + 显著性检验** | **已完成** | `scripts/run_long_horizon.py` 完成场景 30 天、公开 30 天及 `B2+B3+T3` 全耦合 30 天对照，`Rolling-MILP` 对 `DP-MPC` 均通过 `p < 1e-8` 配对 t/Wilcoxon 与 5000 次 Bootstrap 检验。 |
| **6. 论文稿 `paper/` 全量同步** | **已完成** | 修复全文 `\num{...}` 排版断裂，同步 `PG-Mamba`/日历老化/交通层/四大家族/30 天统计检验正文与 13 张图表及 `references.bib`，通过 `paper/check_structure.py`。 |
| **7. 全量验收与提交** | **已完成** | 全量 `unittest discover -s tests`、`scripts/reproduce.py`、`run_staged_merge.py` 全部通过并更新文档推送 GitHub。 |
