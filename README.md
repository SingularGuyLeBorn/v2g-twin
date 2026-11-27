# v2g-twin

电池数字孪生与配电网 V2G 调度的可复现实验工程。CPU、离线、NumPy 运行；
torch 只用于 PINN 和 SAC 训练。

```
电池 ECM/EKF + PINN4SOH 观测 + 集总热模型 + 分档损伤
→ 离站可达健康柔性包络 → 聚合/安全层 → IEEE 33 节点
→ 规则 / MPC / 两阶段随机规划 / SAC → 备用激活、结算与跨日 SOH
```

## 快速开始

要求：Python 3.8+、numpy、matplotlib。运行端不需要 torch，也不需要联网。

```bash
python -m unittest discover -s tests
python -m v2g --policy rule --seed 0 --out results
python -m v2g --public --zones 6,18,30 --thermal --out results/public_case
python scripts/run_pinn_soh.py --out results/pinn_soh
```

训练端（可选）：

```bash
pip install -r requirements-train.txt
python scripts/train_pinn.py --epochs 150 --alpha 0.01 --beta 0.01
python scripts/run_attribution.py --episodes 60 --out results/attribution
```

一键复现：`python scripts/reproduce.py`（测试 + 默认闭环 + PINN，约 1 分钟）；
`python scripts/reproduce.py --all`（再加归因、风险、随机规划、30 天、公开算例、
AGC，约 15–25 分钟）。

## 证据（seed 0 或 5 seeds，20 辆车）

### 默认闭环与多种子

| 策略 | 奖励均值 ± std | 老化成本均值 | 离站缺口 | 执行耗时 |
|---|---:|---:|---:|---:|
| rule | -447.39 ± 34.56 | 236.00 | 0 kWh | 2.02 s |
| CEM（4 代 × 6 候选） | -402.68 ± 31.90 | 227.15 | 0.012 kWh | 2.12 s |
| MPC | -378.26（5 seeds） | 189.32 | 0.069 kWh | 2.21 s |
| SAC（60 回合，health） | -407.83 ± 23.27 | 217.57 | 0.033 kWh | 2.36 s |

MPC/SAC 数字来自 `results/attribution/`，规则/CEM 来自 `results/seeds/`。
CEM 是线性策略的黑盒优化，不是 DRL；SAC 训练 60 回合是算力约束，不声称收敛。

### 2×2 归因（健康包络/恒效率盒 × MPC/SAC）

| 方案 | 奖励均值 | CVaR₀.₂ | 老化成本 | 缺口 |
|---|---:|---:|---:|---:|
| MPC + 健康包络 + 分档价 | **-378.26** | -405.93 | 189.32 | 0.069 kWh |
| MPC + 恒效率盒 + 线性价 | -432.02 | -494.93 | 221.60 | 0.140 kWh |
| MPC + 健康包络 + 线性价 | -438.34 | -471.39 | 220.71 | 0 kWh |
| SAC + 健康包络 | -407.83 | -441.92 | 217.57 | 0.033 kWh |
| SAC + 恒效率盒 | -400.60 | -441.63 | 211.74 | 0 kWh |

结论：健康包络对 MPC 有明确收益；把分档损伤价换成单一线性价会抹掉大部分收益；
小 SAC 没有稳定利用包络。详见 `docs/evidence.md` 与论文稿。

### 30 天跨日 SOH

| 场景 | 方案 | 奖励合计 | SOH 损失 | 缺口 |
|---|---|---:|---:|---:|
| 场景日 ×30 | MPC 健康 | **-9864** | 0.239 点 | 0.437 kWh |
| 场景日 ×30 | MPC 恒效率盒 | -12859 | 0.328 点 | 0 kWh |
| 场景日 ×30 | rule 健康 | -14141 | 0.373 点 | 0 kWh |
| 公开 30 天（OPSD/Open-Meteo/ST-EVCDP） | MPC 健康 | **-5440** | 0.210 点 | 0.138 kWh |
| 公开 30 天 | MPC 恒效率盒 | -6566 | 0.230 点 | 0 kWh |
| 公开 30 天 | rule 健康 | -7243 | 0.257 点 | 0.009 kWh |

### 风险与随机规划

| 方案 | 奖励均值 | CVaR₀.₂ | 老化成本 |
|---|---:|---:|---:|
| 随机规划，风险中性 | **-359.31** | **-396.16** | 170.39 |
| 确定性 MPC | -364.03 | -426.53 | 185.42 |
| 随机规划，CVaR 权重 0.6 | -364.21 | -402.62 | 172.04 |
| SAC 拉格朗日（老化预算 200） | **-401.30** | **-435.28** | 211.63 |

SAC CVaR 权重 1.0 没有改善尾部（-444.16，风险中性 -441.92）；
拉格朗日约束把乘子推到 0.677，老化成本降到 211.6，缺口 0。

### 公开数据、多节点、热模型、秒级边界

- 公开算例（OPSD 负荷/电价 + Open-Meteo 气象 + ST-EVCDP 到达）：
  rule -256.13、MPC -214.33（缺口 1.15 kWh）、SAC -246.14。
- 6/18/30 三节点放置：最小电压从 0.9477 升到 0.9520 p.u.，越限 0；
  这是放置检查，不是三区独立控制。
- 集总热模型：场景日峰值 34.97 °C，老化成本 256.2 → 274.0 元；
  40–45 °C 限功率已实现但未触发。
- 4 s AGC 合成信号：归一化 RMS 跟踪误差 0.388（rule）/0.378（MPC），
  饱和比例 0.312/0.294。15 min 备用申报不能当成秒级调频。
- 12 个运行点 AC 复核：LinDistFlow 与 AC 最大电压差 0.0012 p.u.

### V2 深化升级（387 电芯 + 交通流耦合 + 四大家族全收敛 benchmark）

在原有 24 电芯 baseline 之外，仓库已完成完整 B/T/G/D 深化扩展（详见 [docs/MASTER_PLAN_V2.md](docs/MASTER_PLAN_V2.md)、[docs/BATTERY_LAYERS.md](docs/BATTERY_LAYERS.md)、[docs/TRAFFIC_LAYERS.md](docs/TRAFFIC_LAYERS.md)、[docs/OPTIMIZATION_AND_RL.md](docs/OPTIMIZATION_AND_RL.md) 与 [docs/STAGED_MERGE.md](docs/STAGED_MERGE.md)）：

- **电池层 `B2–B4`**：387 电芯（XJTU/MIT/HUST/TJU）`PG-Mamba` 序列 SOH 观测 **1.2235% MAPE**；130 颗留出 TJU 电芯 5-shot 跨化学迁移 **11.55% → 2.65% MAPE**；Stanford Joule Decade 状态依赖 Arrhenius 日历老化拟合 **`R² = 0.962–0.985`**（细分亚组 `0.92–0.99`）。
- **交通耦合层 `T0–T3`**：双人群价格弹性到达与延迟启充、Wardrop 多站排队均衡与 CTM 路段拥堵耦合，使高电价参与度降至 85%、参考 MPC 日奖励由 `-309.89` 变为 `-428.95 元/日`。
- **四大家族 5 种子总榜（含理论最优上界 `Oracle-MILP -228.01 元/日`）**：
  - 求解器族：开源 HiGHS **`Rolling-MILP (Imp-4)` `-290.73 ± 6.08`**（0 缺口，最优稳定在线策略）显著优于 `Std-MILP`（`-303.00`）、`DP-MPC`（`-378.27`）、`TwoStage-Stoch`（`-392.66`）与 `Rule`（`-447.39`）；
  - 启发式/进化族（满预算 `24×30`）：**`CMA-ES` `-267.24 ± 21.52`**（17.2% Gap）、`DE`（`-271.10`）、`PSO`（`-277.24`）、`Memetic-PSODE`（`-279.53`）、`GA`（`-286.87`），并配备 `NSGA-II` 多目标 Pareto 前沿；
  - DRL 族（GPU 500 回合 × 3 训练种子 × 5 测试种子 = 15 次评测）：离散 27 模板 **`QR-DQN` `-289.22 ± 51.55`** 领跑，`DDPG`（`-313.08`）、`TD3`（`-332.16`）、`ShieldedWarmSAC (Imp-6)`（`-355.58`，缺口仅 0.009 kWh）、`SAC-Full`（`-374.11`）、`HRL`（`-374.73`）、`PPO`（`-375.12`）；
  - 30 天统计检验：`Rolling-MILP` 在场景 30 天（`+41.86 元/日, p=1.86e-9`）、公开 30 天（`+93.06 元/日, p=5.59e-9`）及全耦合 `B2+B3+T3` 30 天（`+116.93 元/日, p=3.73e-9`）均显著优于 `DP-MPC`。

### V3 深度突破：反平台期逃逸 + 严格三集 HPO + Imp-8 ~ Imp-19（详见 [docs/V3_DEEP_UPGRADE.md](docs/V3_DEEP_UPGRADE.md)）

- **方法论底座（`v2g/tuning.py`）**：彻底取消固定 `epoch / episode` 上限，改为验证集驱动的「一阶停滞 → 退火/重加热逃逸探测 → 确认饱和再停训」引擎，并执行严格 `Train / Val(100,101) / Test` 三集隔离的多超参拉丁超立方 + 局部精搜（HPO）。
- **突破效果**：
  - `PG-Mamba` 突破第 26 epoch 平台期并于第 48 epoch 达优，387 电芯盲测 MAPE 再降至 **`1.1274%`**（单调违约 `35.26%`）；
  - HPO + 逃逸深训解锁 DRL 潜力：`TD3` 跃升至 **`-250.49 元/日`**（`Unseen: -265.09`），`GRU-IQN (Imp-17b)` 达 **`-271.00 元/日`**（HPO 方差仅 `±6.96`），`ShieldedWarmSAC (Imp-6)` 达 **`-281.71 元/日`**（`Unseen: -271.88 ± 16.36`），`SAC-Full` 提升 `+79.5` 至 `-294.65`；`NSGA-III` 生成 21 点三维 Pareto 前沿；
  - 物理与系统边界突破：`RobustTubeFlex (Imp-13)` 将 30 天场景/公开残余缺口全面清零（**`0.0000 kWh`**）；快响应混合储能（`Imp-15`）将 4 s AGC `nRMSE` 从 `0.4296` 压至 **`0.0253`**（饱和 `0.31%`）；并完成在线 HI 提取（`Imp-8`）、Conformal 区间（`Imp-9`）、双节点核心-表面电热老化（`Imp-10`）、Volt-VAR（`Imp-11`）、在途改派与内生电价（`Imp-12`）、场景树 `DRO-MILP`（`Imp-14`）、ADMM/CTDE-MAPPO 与 `20→200` 规模化压测（`Imp-18`）及深圳同源校准算例（`Imp-19`）。

## 数据与许可

- 公开：MATPOWER `case33bw`；Open-Meteo 气温/GHI；OPSD IE 负荷与日前电价；
  ST-EVCDP/UrbanEV 占用/时长/电量/价格；XJTU 24 颗电芯（PINN4SOH 预处理 CSV）。
- 场景：3 MVA 支路额定、基准负荷倍率（公开形状缩放）、售电价、备用价、AGC、
  车队停留/目标能量、低/高 SOC 分档系数、热模型参数。
- 每列来源：`data/sources.csv`；`v2g/data_check.py` 在环境启动前强制校验。
- 许可与引用：`DATA_LICENSE.md`。

## 目录

```
data/          节点/支路、日曲线、公开 30 天曲线、车队、电池老化/PINN 权重、会话
v2g/
  contracts.py  B/T/G 跨层数据契约
  model.py      数据契约、参数、单位约定
  twin.py       ECM、EKF、集总热模型、损伤与边际老化价
  pinn.py       PINN4SOH F 网络 NumPy 推理
  mamba_soh.py  387 电芯序列 SOH 观测与 PG-Mamba（Imp-1/2）
  calendar_aging.py Stanford Joule Decade Arrhenius 日历老化模型（B3）
  traffic.py    双人群价格弹性 + Wardrop + CTM 交通耦合（T0–T3 / Imp-7）
  soh.py        SOH 观测器（真值偏差/噪声 与 PINN/Mamba 会话）
  flex.py       离站可达柔性包络
  agg.py        聚合、缺口优先分摊、边际价
  safety.py     功率—备用联合投影
  grid.py       LinDistFlow、多节点注入、并网区间
  grid_ac.py    AC 前推回代复核
  env.py        24 h 环境、多节点、公开数据、热/跨日、PBRS 可选塑形、账本
  policy.py     规则、CEM
  mpc.py        滚动时域 MPC
  stochastic.py 两阶段随机规划近似
  solvers.py    开源 HiGHS MILP 族（Std / Imp-4 Rolling / Oracle）
  heuristics.py 启发式与进化算法族（CEM/PSO/GA/DE/SA/CMA-ES/Imp-5/NSGA-II）
  sac.py        分位数 critic、CVaR、拉格朗日 SAC（训练端 torch）
  rl_algos.py   7 种深度 RL 算法族与 Imp-6（SAC/PPO/TD3/DDPG/QR-DQN/HRL）
  agc.py        4 s 合成 AGC 与跟踪误差
  experiments.py 单日/多日/敏感性/归因编排
  data_check.py 模式、范围与溯源门禁
scripts/       训练、标定、归因、风险、随机、30 天、公开、AGC、复现脚本
paper/         Energy 格式英文稿、图、参考文献
tests/         103 个 unittest
docs/          架构、假设、PINN、证据与审查记录
```

## 换电脑部署

- 安装方法：[portable/START_HERE.md](portable/START_HERE.md)
- Windows：`portable\setup_windows.bat`；训练环境：`portable\setup_windows_train.bat`
- Linux：`bash portable/setup_linux.sh`；训练环境：`bash portable/setup_linux_train.sh`
- 重新打包：`python scripts/package_portable.py --output D:/v2g-twin-portable.zip`
- 包内带 XJTU、ST-EVCDP 占用和 OPSD/Open-Meteo 离线原始数据；不搬旧 `.venv`。

## GitHub / CI

- `.github/workflows/ci.yml`：core 任务不装 torch，train 任务装 CPU torch 跑 SAC/PINN 测试。
- `requirements.txt` 是运行端；`requirements-train.txt`/`environment.yml` 是训练端。
- remote 需要用户账号：
  ```bash
  git remote add origin <your-github-repo-url>
  git push -u origin main
  ```

## 边界

已验证：全量 `tests/` 单元与集成测试；96 步闭环、独立账本、零越限；
387 电芯 `PG-Mamba` 跨数据集与 5-shot TJU 跨化学迁移；Stanford 日历老化 Arrhenius 拟合；
`T0–T3` 弹性交通与 CTM 耦合；四大家族 19 种策略（含 `Oracle-MILP`、满预算 `CMA-ES`/`NSGA-II`、
500 回合 × 3 训练种子 GPU DRL）；30 天场景/公开/全耦合配对 t/Wilcoxon/Bootstrap 检验；
随机规划、热模型、4 s AGC 边界与 12 个运行点 AC 复核。

未验证：在线部分周期 HI 提取、0.14C V2G 实测寿命、整包/成组 PINN、三区独立协调控制、
秒级调频与真实市场结算。所有限制在 `paper/sections/discussion.tex` 与 `docs/assumptions.md` 中列明。


## 本机环境（2026-11-26）

- 仓库根：`E:\papers\v2g-twin`（本文件所在目录，git 仓库）。
- 虚拟环境：仓库内 `.venv`，用 `uv` 建在 **E 盘**，Python 3.10.11。
  - 运行端：numpy 1.24.4、matplotlib 3.7.5
  - 训练端：torch 2.11.0+cu128（GPU，对应 RTX 5070 Ti / sm_120；
    依赖见 `requirements-gpu.txt`；CPU 训练仍用 `requirements-train.txt`）
  - uv 缓存在 `E:\uv-cache`，不在 C 盘。
- 验证：`python -m unittest discover -s tests`（103 个测试通过）。
- Nature 全量数据：`data/nature2024/`（387 颗电芯 / 310,705 个循环），
  因体积较大不进 git，但已放在项目内。
- 新增脚本：`scripts/train_pinn_full.py`。在原 24 电芯脚本基础上支持四套数据、
  按数据集额定容量归一化、按电芯分层留出、自动使用 CUDA GPU；
  输出 `data/pinn_soh_F_387.npz` 与 `results/pinn_full/report.json`，
  **不覆盖** baseline 原有的 `data/pinn_soh_F.npz`。

```bash
.venv/Scripts/python.exe -m unittest discover -s tests
.venv/Scripts/python.exe -m v2g --policy rule --seed 0 --out results/verify
.venv/Scripts/python.exe scripts/train_pinn_full.py --epochs 15
```

## 阶梯化全栈扩展与 7 项改进（B / T / G / D）

在保持原有 baseline 接口与 103 项测试 100% 向后兼容的基础上，已完成四大家族方法与 7 项针对性改进：

- **统一契约**：[contracts.py](v2g/contracts.py) · [CONTRACTS.md](docs/CONTRACTS.md)
- **电池侧（B0–B4 + Imp-1/2/3）**：[BATTERY_LAYERS.md](docs/BATTERY_LAYERS.md)
  - **Imp-1 (`PG-Mamba`)**：[mamba_soh.py](v2g/mamba_soh.py) / [train_b2_pg_mamba.py](scripts/train_b2_pg_mamba.py) — 387 电芯留出 MAPE **1.224%**（优于 Transformer 1.425% / MLP-Seq 1.458% / CNN-1D 1.715% / B1 1.941%），训练提速 **5.09×**
  - **Imp-2（跨化学体系迁移）**：[train_b4_transfer.py](scripts/train_b4_transfer.py) — 3–5 颗少样本物理仿射校准将未见 TJU 体系误差压至 **3.69% / 2.65%**
  - **Imp-3（状态依赖日历老化）**：[calendar_aging.py](v2g/calendar_aging.py) — 细分型号/温区 $R^2$ **0.92–0.99** 并接入 `V2GEnv(..., calendar_aging=True)`
- **交通侧（T0–T3 + Imp-7）**：[traffic.py](v2g/traffic.py) · [TRAFFIC_LAYERS.md](docs/TRAFFIC_LAYERS.md)
  - **Imp-7（双人群耦合）**：区分刚性通勤车延迟启充与弹性社会车出行/站位迁移，串联 T2 Wardrop 均衡与 T3 CTM 路网
- **调度求解器 / 启发式 / DRL（G 层 + Imp-4/5/6）**：[OPTIMIZATION_AND_RL.md](docs/OPTIMIZATION_AND_RL.md)
  - **Imp-4 (`Rolling-MILP`)**：[solvers.py](v2g/solvers.py) / [run_solvers.py](scripts/run_solvers.py) — HiGHS 分段健康滚动 MILP，5 种子均值 **-290.73**（零缺口，超越 DP-MPC -378.27）
  - **Imp-5 (`Memetic-PSODE`)**：[heuristics.py](v2g/heuristics.py) / [run_heuristics.py](scripts/run_heuristics.py) — 物理先验+混合进化精修，5 种子均值 **-336.87**（优于 DE/PSO/GA/CEM/SA）
  - **Imp-6 (`ShieldedWarmSAC`)**：[rl_algos.py](v2g/rl_algos.py) / [run_g3_rl.py](scripts/run_g3_rl.py) — 平滑护盾+专家预热+域随机化拉格朗日 SAC，5 种子均值 **-273.92**（老化最低 158.15、零缺口）
- **阶梯合并与挖掘（D 层）**：[run_staged_merge.py](scripts/run_staged_merge.py) · [STAGED_MERGE.md](docs/STAGED_MERGE.md) — `S0→S5` 合并、2×2 交互归因、经济-寿命 Pareto 前沿与电价/热应力敏感性

## V3 & V4 前沿升级（2026-11-27）

- **方法学与 V3（`Imp-8 ~ Imp-19`，[MASTER_PLAN_V3.md](docs/MASTER_PLAN_V3.md) · [V3_DEEP_UPGRADE.md](docs/V3_DEEP_UPGRADE.md)）**：
  - 引入反平台期自适应收敛 `PlateauEscapeMonitor` 与严格 `Train/Val/Test` 三集多超参寻优 `AdaptiveHPO`（[v2g/tuning.py](v2g/tuning.py)）；
  - 并将 HPO 最优 `PG-Mamba (d=96, L=2)` 权重回写导出为默认 [data/mamba_soh_387.pt](data/mamba_soh_387.pt)（78 盲测电芯 MAPE **`1.1274%`**，3 种子初始化均值 **`1.2864% ± 0.1231%`**）；
  - 完成两节点电热孪生、在线 HI、Split Conformal、`RobustTubeFlex`（30 天零缺口）、Volt-VAR、4 s 混合储能 BESS AGC（NRMSE `0.4296 → 0.0253`）、20→200 车扩展及深圳对齐算例。
- **前沿六项扩展 V4（`Imp-20 ~ Imp-25`，[MASTER_PLAN_V4.md](docs/MASTER_PLAN_V4.md) · [V4_FRONTIER_UPGRADE.md](docs/V4_FRONTIER_UPGRADE.md)）**：
  - **`Imp-20` Guided-TD3**：MILP 离线示范预热 + 在线逃逸微调，未见测试 `Unseen(10..14)` 达 **`-249.483 ± 15.452`**（0 缺口，方差较 V3 `TD3` 压缩 5 倍）；
  - **`Imp-21` DistFlow SOCP-OPF**：`Case33.solve_socp_multi` + `SOCPRollingMILPPolicy` 实现 AC 潮流 `0.000000 p.u.` 一致性与精确网损调度；
  - **`Imp-22` Continual TTA + ACI**：*Nature* 跨工况/体系漂移流 OOD MAE 从 `7.9231` 压降至 **`1.4108`** SOH 百分点，覆盖率从 `1.58%` 恢复至 **`89.70%`**；
  - **`Imp-23` 异步 Gossip-ADMM & 开关重构感知 GNN-MAPPO**：35% 丢包+2 步延迟仅损耗 `0.17 元/日`；`GNN-MAPPO` 15 次多种子在重构拓扑上达 `-417.826 ± 29.023`；
  - **`Imp-24` Stackelberg 动态零售博弈**（`+46.469 元/日`）与 **`Imp-25` DA+RT 两级市场清算**（`Rolling-MILP` 实时违约罚金降半）。
- **物理极限求解与双端突破 V5 / V5.1（`Imp-26 ~ Imp-27`，[MASTER_PLAN_V5.md](docs/MASTER_PLAN_V5.md)）**：
  - **`ExactTrajectoryCeilingSolver`（全知物理上限）**：直接基于 `V2GEnv.step` 物理引擎执行多轮精确轨迹精化，测得真实零缺口理论物理上限 `Test(0..4)` = **`-207.39 ± 17.51`**、`Unseen(10..14)` = **`-205.27 ± 18.76`**；
  - **`Imp-26a` & `Imp-27a` `ReserveMax-MILP+DynShield`**：缺口安全门控过充抑制 + 离站前 3 步时变 Conformal 护盾，消除静态安全管的 `-301.20` 过度保守亏损，将 `Test / Unseen` 稳定推升至 **`-256.81 ± 15.70 / -257.67 ± 10.95`** 并保持 **`0.0000 kWh`** 严格零缺口；
  - **`Imp-27b` `CausalAGC-ReserveMax+DynShield`**：结合纯因果在线 AR(4) `AGC` 外推与防逆流反演补偿，在 **`0.0000 kWh`** 缺口下拿下因果最佳双集成绩 **`Test = -249.06 ± 22.70` / `Unseen = -251.13 ± 18.72`**（较 `Rolling-MILP` 提升 **+41.7 ~ +44.0 元/日**，将与理论上限的因果间隙减半至 **41.7 元/日**，方差仅为 `TD3` 的 **1/2.8 ~ 1/4.1**）；
  - **`Imp-26b` `Reserve-Guided-TD3`**：强示范 + 软优势门控 TD3+BC 多种子在 `Test(0..4)` 达 **`-257.92 ± 20.30`**（最佳种子 `-247.02 ± 12.99`），在 `Unseen(10..14)` 达 **`-254.55 ± 19.00`**；
  - **`Imp-28` 真实多源开源数据流验证**（[run_v5_imp28_real_public.py](scripts/run_v5_imp28_real_public.py) · [real_public_case_v5.csv](data/real_public_case_v5.csv)）：接入真实 2 s PJM `RegD`、PJM Real-Time 电价与深圳 `UrbanEV` 站级电价/负荷；在强负自相关 PJM `RegD` 下，`Rolling-MILP` 产生 `0.115–0.238 kWh` 缺口，而 `CausalAGC-ReserveMax+DynShield` 严守 **`0.0000 kWh`** 并在 PJM RT 净提 **+33.35 元/日**（`-155.89` vs `-189.24`），真实 4 s PJM `RegD` 下 EV+BESS 将跟踪误差由 `0.5457` 压降至 **`0.0660`**；
  - **`Imp-29` (`B5`) 大而全动态电化学–电热–潜伏退化–延迟孪生**（[run_v5_imp29_dynamic_battery_twin.py](scripts/run_v5_imp29_dynamic_battery_twin.py) · [test_b5_dynamic_twin.py](tests/test_b5_dynamic_twin.py)）：升级为 2RC 扩散极化 + 单状态 OCV 迟滞 + 老化/核温耦合内阻 $R_0(h, T_c)$ + 潜伏析锂剥离延迟池（静置期暴露提升 `62.5×`）+ BMS 量测/执行延迟（`obs_delay=1, act_delay=1`）+ **`Dual-EKF`**（3 年老化低温下 SOC MAE 由 `0.0285` 降至 **`0.0042`**，`R0` 误差由 `48.1%` 降至 **`13.5%`**）；在真实 PJM+UrbanEV+双延迟全耦合工况下 `CausalAGC+DynShield` 保持 **`0.0000 kWh`** 零缺口（`-371.46` vs MILP `-940.14`），30 天累计收益 **`-16,180.9`** 且 SOH 衰减最低（**`0.6965%`**）；
  - **`Imp-30` 电芯个体间随机退化动力学方差 + ACI**（[run_v5_imp30_cell_heterogeneity.py](scripts/run_v5_imp30_cell_heterogeneity.py)）：为每辆车独立注入对数正态 `k_aging_mult`、`latent_mult`、`r_cell_mult`、`ea_temp_mult` 与微步过程噪声 `aging_noise_cv`（均对调度侧隐蔽）；盲测下 `Dual-EKF+ACI` 自动将最弱 25% 高阻电芯的吞吐量压降 **`4.81%–9.54%`**，并在 40% 离散 + PJM/UrbanEV 压力工况净胜 `Rolling-MILP` **`+399.84 元/日`**（`-358.10` vs `-757.94`）；
  - **`Imp-31` 无限制墙钟耗时剖析 + Anytime Incumbent + 移位热启动退避**（[run_v5_imp31_wallclock_anytime.py](scripts/run_v5_imp31_wallclock_anytime.py)）：为 MILP/DRO/SOCP 加入可选 `time_limit_s`、HiGHS Incumbent 提取及 `WallClockTimedPolicy` 移位热启动兜底。不加人为限时时，日常 `CausalAGC (H=10)` 平均单步仅 **`0.75 ms`**（`200 EV` 仍为 `0.99 ms`），`SOCP-OPF` 峰值 `41.11 ms`；在重型 `DRO-MILP` 上强加 `10 ms` 预算时，移位热启动退避维持 `0.0000 kWh` 缺口且收益优于哑中点与静态规则退避（`-427.58` vs `-433.00 / -472.19`）。
  - **`Imp-32` 斜坡带宽约束入网申报 + 4 s PJM 绩效得分经济清算闭环**（[run_v5_imp32_agc_score_and_ramp_bid.py](scripts/run_v5_imp32_agc_score_and_ramp_bid.py)）：实测 PJM `RegD` 4 s 绩效清算下，不限斜坡盲报 `86.02 kW` 导致绩效跌至 **`0.3492`** 并触发 **`-34.95 元/日`**备用倒扣；启用 60 s 斜坡带宽限额申报后守住 **`0.9090`** 绩效（0 倒扣、`+9.20 元/日`），配 `75 kW / 25 kWh` 站内混储后绩效达 **`0.9934`** 且净备用收益跃升至 **`+147.41 元/日`**（总成本 `278.24 元/日`、严格零缺口）。
  - **`Imp-33` 大模型风格在线策略蒸馏 OPD（特权慢老师 → 0.15 ms 边缘因果学生）**（[run_v5_imp33_opd_distillation.py](scripts/run_v5_imp33_opd_distillation.py)）：以零延迟状态 + 24 场景 `DRO-MILP (2.53 ms)` 慢老师在学生闭环访问的延迟异质在轨状态上在线监督，蒸馏纯 NumPy 26 维因果边缘学生。`OPD` 取得 `Seen = -565.75 (0.0000 kWh)`、`Unseen = -565.30 (0.2126 kWh)`，全面优于纯离线 BC（`-696.07 / -621.73`）与稀疏 TD3（`-1446.06 / -1396.24`），推理提速 **`16.7×`** 且在 **`0.5 ms`** 硬限时下实现 **`0` 超时**。
- **验证与 SwanLab 看板**：全套单元测试 `-W error` 全通过；纯净无干扰 SwanLab 曲线项目见 `v2g-twin-clean`。
