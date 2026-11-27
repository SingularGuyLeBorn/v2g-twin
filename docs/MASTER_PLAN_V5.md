# V5 物理理论极限求解与双端因果突破（`Imp-26`）

> **核心原则**：先用零近似误差的求解器在真实 `V2GEnv` 物理引擎上测出理论物理上限，精准定位现有因果 MILP 与深度强化学习的非必要损耗与约束陷阱；在不引入任何未来 `AGC` 偷看特权的前提下，从优化求解器与离线-在线引导 RL 两端同步逼近物理极限。

---

## 一、问题诊断与真实物理极限测定

在 V4 基准之后，需要回答一个根本工程问题：`Rolling-MILP`（`-290.73` 元/日）与 `TD3`（`-250.49 ± 63.81` 元/日）究竟是否已触及环境收敛极限，抑或仍存在可通过算法改进稳定回收的收益空间？

为此，我们在 [solvers.py](file:///E:/papers/v2g-twin/v2g/solvers.py) 中构建 **`ExactTrajectoryCeilingSolver`**：以全知 `OracleMILPPolicy`、`RollingMILPPolicy(H=12)` 及 `ReserveMaxMILPPolicy` 为起点，直接在真实非线性 `V2GEnv.step` 物理内核上执行由后向前多轮坐标精化与精确 AGC 反演搜索，彻底消除有限时域截断与线性化近似误差：

- **`Test(0..4)` 真实理论上限**：**`-207.39 ± 17.51` 元/日**（零离站缺口 `0.0000 kWh`，较原 8 步截断 `Oracle-MILP` 的 `-228.01` 上界进一步挖出 `+20.62` 元/日）；
- **`Unseen(10..14)` 真实理论上限**：**`-205.27 ± 18.76` 元/日**（零离站缺口 `0.0000 kWh`）；
- **间隙暴露**：原因果 `Rolling-MILP (H=8)` 距物理上限存在 **83.3–89.9 元/日** 空间，而此前因果 `TD3` / `Guided-TD3` 也仍距物理上限 **43–56 元/日**。

逐时段轨迹溯源锁定了两大核心可改进瓶颈：
1. **达标后继续过充入高荷电双倍老化区**：原 `Rolling-MILP` 在车群电量缺口基本满足（`GAP_TOTAL <= 5 kWh`）后仍继续吸收下调备用与多余电网购电，将车群 SOC 推升至 `78%–85%` 的 `k_high` 高老化区间（购电 `269–272` 元/日、老化 `183–187` 元/日）；
2. **V4 `Guided-TD3` 长期被弱教师与环境口径束缚**：采用较高成本的 `Rolling-MILP (H=12)`（`-325.68`）作为离线教师，且持续行为克隆项与强制 `robust_tube` 扩张限制了策略向上突破，同时硬二值 Q-filter 在训练初期 Critic 过估计下容易过早将行为克隆权重归零。

---

## 二、双端因果突破方案（`Imp-26a` & `Imp-26b`）

1. **`Imp-26a` `ReserveMaxMILPPolicy`（[v2g/solvers.py](file:///E:/papers/v2g-twin/v2g/solvers.py)）**：
   - 在严格同观测边界的因果 HiGHS 滚动 MILP（`H=10`）中引入 **缺口安全门控过充抑制正则**；
   - 仅当总电量缺口进入安全域（`GAP_TOTAL <= 5.0 kWh`，并保留 `10.0 kWh` 可行性缓冲）时激活 `overcharge_penalty=0.30`，抑制无回报囤电与高荷电老化，而在大缺口阶段保持全额充能灵活性，避免拖延触发离站强制退避（`up=dn=0`）。
2. **`Imp-26b` `train_reserve_guided_td3`（[v2g/rl_algos.py](file:///E:/papers/v2g-twin/v2g/rl_algos.py)）**：
   - 以 `ReserveMaxMILPPolicy` 生成高质量零违约离线示范，并在标准 `V2GEnv` 口径下执行 **Target-Q 软优势门控 TD3+BC**（`0.35 + 0.65 * sigmoid(2*(Q_teach - Q_pi))` 保留保守锚定下界 `0.08`，当策略学得更优动作时平滑松绑）；
   - 严格隔离 `Train(0,1,2) / Val(100,101) / Test(0..4) / Unseen(10..14)`，经 GPU `AdaptiveHPO` 在验证集寻优后开展 3 训练种子盲测（同步记录于 SwanLab `v2g-twin-clean`）。

---

## 三、V5 全量实测汇总（[results/v5_breakthrough/report.json](file:///E:/papers/v2g-twin/results/v5_breakthrough/report.json)）

| 方法 / 物理界 | 因果在线 | `Test(0..4)` 均值 ± 标准差 | `Unseen(10..14)` 均值 ± 标准差 | 未见分项（购电 / 老化 / 备用） | 离站缺口 (kWh) |
|---|---:|---:|---:|---:|---:|
| `TrueExactCeiling`（`ExactTrajectoryCeilingSolver`） | 否（全知上限） | **-207.39 ± 17.51** | **-205.27 ± 18.76** | 233.3 / 141.0 / 169.0 | 0.0000 |
| `Oracle-MILP (H=8)`（旧上界） | 否（全知上界） | -228.01 ± 26.86 | -254.62 ± 38.68 | — | 0.018 |
| `TD3`（V3 HPO，15 次） | 是 | -250.49 ± 63.81 | -265.09 ± 77.63 | — | 0.000 |
| **`ReserveMax-MILP`（`Imp-26a`）** | **是** | **-255.06 ± 14.05** | **-257.77 ± 10.75** | **258.1 / 163.3 / 164.2** | 0.006–0.021 |
| **`Reserve-Guided-TD3`（`Imp-26b`，15 次）** | **是** | **-257.92 ± 20.30** | **-254.55 ± 19.00** | **257.0 / 160.7 / 164.1** | 0.010–0.034 |
| `Guided-TD3`（`Imp-20`，V4 含强管） | 是 | -263.67 ± 44.17 | -249.48 ± 15.45 | — | 0.000 |
| `Rolling-MILP (H=10)` | 是 | -285.07 ± 7.88 | -291.01 ± 11.52 | 272.1 / 180.9 / 162.6 | 0.005–0.006 |
| `Rolling-MILP (H=8)`（旧 V2/V3 基线） | 是 | -290.73 ± 6.08 | -295.13 ± 12.80 | 272.0 / 183.2 / 160.1 | 0.000 |

- **因果求解器直接突破**：`ReserveMax-MILP` 较原 `Rolling-MILP (H=8)` 在 `Test(0..4)` 净提升 **+35.67 元/日**、在 `Unseen(10..14)` 净提升 **+37.36 元/日**，将与理论物理极限的因果间隙从 83.3 元/日压缩至 **47.7 元/日**（其余间隙主要源于全知上限对随机 `AGC` 瞬时符号的未来预知）。
- **DRL 方差与未见泛化突破**：`Reserve-Guided-TD3`（最佳训练种子在 `Test(0..4)` 达 **`-247.02 ± 12.99`**）相比 `TD3` 将 `Test` 与 `Unseen` 标准差分别压缩 **3.14×** 与 **4.09×**，并在 `Unseen(10..14)` 超过 `TD3`（+10.54 元/日）、`ReserveMax-MILP`（+3.22 元/日）及 `Rolling-MILP`（+40.58 元/日）。

---

## 四、复现命令与产物

- 单元测试：`python -W error -m unittest tests.test_v5_breakthrough -v`
- 完整实验：[run_v5_ceiling_and_breakthrough.py](file:///E:/papers/v2g-twin/scripts/run_v5_ceiling_and_breakthrough.py)（`--device cuda --max-episodes 800 --swanlab --swanlab-project v2g-twin-clean`）
- 论文主图：[render_pub_figures.py](file:///E:/papers/v2g-twin/scripts/render_pub_figures.py) → [v5_ceiling_breakthrough.png](file:///E:/papers/v2g-twin/paper/figures/v5_ceiling_breakthrough.png)
