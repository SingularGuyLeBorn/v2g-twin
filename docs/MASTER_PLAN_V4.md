# V4 前沿升级执行计划（`Imp-20 ~ Imp-25` + V3 权重回写 + 多种子严谨验证 + SwanLab 曲线补推）

> **核心原则**：不设硬编码训练截断上限（`PlateauEscapeMonitor`）、不采用单组拍脑袋超参（`AdaptiveHPO`）、对所有神经网络初始化及多智能体策略实行跨随机种子均值统计，并保留全部物理与账本边界严格一致。

---

## 一、历史审计与直接修复项

1. **V3 最优 `PG-Mamba` 权重正式导出回写**：
   - 修改 [run_v3_hpo_mamba.py](file:///E:/papers/v2g-twin/scripts/run_v3_hpo_mamba.py) 新增 `--refit-only`，直接将 HPO 胜出构型 `d_model=96, n_layers=2` 导出至 [mamba_soh_387.pt](file:///E:/papers/v2g-twin/data/mamba_soh_387.pt) 与 [pg_mamba_soh_387.pt](file:///E:/papers/v2g-twin/data/pg_mamba_soh_387.pt)（78 颗盲测电芯 MAPE `1.1274%`）。
2. **SwanLab 折线恢复与单调日志规范**：
   - 新建 [replay_swanlab_curves.py](file:///E:/papers/v2g-twin/scripts/replay_swanlab_curves.py) 从本地 `.swanlab` 提取全部历史 `curve_*` 序列按严格单调递增 `step` 补推上云（修复 [run_v3_hpo_rl.py](file:///E:/papers/v2g-twin/scripts/run_v3_hpo_rl.py) 的 step 回退）。

---

## 二、6 项 V4 前沿技术突破（`Imp-20 ~ Imp-25`）

| 编号 | 模块与位置 | 核心技术内容 | 实验验证与指标 |
|---|---|---|---|
| **Imp-20** | [v2g/rl_algos.py](file:///E:/papers/v2g-twin/v2g/rl_algos.py) (`train_guided_td3_iql`) | MILP 示范轨迹 + TD3+BC 保守离线预热 + 50/50 混合回放 + 衰减 BC 锚定与平台期逃逸微调 | [run_v4_guided_rl.py](file:///E:/papers/v2g-twin/scripts/run_v4_guided_rl.py)（HPO + 3 训练种子 × 5 测试/5 盲测） |
| **Imp-21** | [v2g/grid.py](file:///E:/papers/v2g-twin/v2g/grid.py), [v2g/solvers.py](file:///E:/papers/v2g-twin/v2g/solvers.py) (`solve_socp_multi`, `SOCPRollingMILPPolicy`) | 向量化全网损 DistFlow 二阶锥松弛（$v_i\ell_e=P_e^2+Q_e^2$）与无功/支路热极限联合调度 | [run_v4_frontier.py](file:///E:/papers/v2g-twin/scripts/run_v4_frontier.py) 对比 AC 前推回代与 5 种子闭环 |
| **Imp-22** | [v2g/soh.py](file:///E:/papers/v2g-twin/v2g/soh.py), [v2g/mamba_soh.py](file:///E:/papers/v2g-twin/v2g/mamba_soh.py) (`AdaptiveConformalCalibrator`, `ContinualTTAMambaObserver`) | 滑动残差窗口 + ACI 动态 $\alpha_t$ 更新 + 末层 L2-SP 防遗忘在线微调 | *Nature 2024* `XJTU RW/Sim_satellite` & `TJU NCM/NCM_NCA` 漂移流实测 |
| **Imp-23** | [v2g/distributed.py](file:///E:/papers/v2g-twin/v2g/distributed.py), [v2g/rl_algos.py](file:///E:/papers/v2g-twin/v2g/rl_algos.py) (`AsyncGossipADMMPolicy`, `train_gnn_mappo`) | 带随机丢包与陈旧延迟的双随机 Gossip-ADMM + 开关重构拓扑感知双层 GNN-MAPPO | 丢包/延迟鲁棒性与正常/重构拓扑跨 3 训练种子评估 |
| **Imp-24** | [v2g/traffic.py](file:///E:/papers/v2g-twin/v2g/traffic.py) (`solve_stackelberg_pricing`, `apply_early_unplug_shocks`) | 聚合商动态零售折扣（Leader）× 车群出行/改派/提前拔枪违约响应（Follower）主从博弈 | 5 种子均衡目标收益、排队延时与车主节省对比 |
| **Imp-25** | [v2g/market.py](file:///E:/papers/v2g-twin/v2g/market.py) (`TwoStageElectricityMarket`) | 日前容量/备用 Conformal 风险对冲申报（Stage 1）+ 实时非对称偏差罚款清算（Stage 2） | 四类调度器在 `kappa ∈ {0.0, 0.8, 1.5}` 的收益-违约帕累托对比 |

---

## 三、全栈多种子与验证要求

- 通过 [run_v4_multiseed.py](file:///E:/papers/v2g-twin/scripts/run_v4_multiseed.py) 补齐 `Imp-23b GNN-MAPPO/CTDE-MAPPO`（3 训练种子 × 5 评估种子 = 15 次）与 `PG-Mamba`（`d=96, L=2` 3 初始化种子）均值与标准差；
- 运行全套 `python -W error -m unittest discover -s tests -v`（零警告零报错）、`scripts/reproduce.py`、`paper/check_structure.py`，并写完 [V4_FRONTIER_UPGRADE.md](file:///E:/papers/v2g-twin/docs/V4_FRONTIER_UPGRADE.md) 后提交推送 GitHub。
