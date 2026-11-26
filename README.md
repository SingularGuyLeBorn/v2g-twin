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
  model.py      数据契约、参数、单位约定
  twin.py       ECM、EKF、集总热模型、损伤与边际老化价
  pinn.py       PINN4SOH F 网络 NumPy 推理
  soh.py        SOH 观测器（真值偏差/噪声 与 PINN 会话）
  flex.py       离站可达柔性包络
  agg.py        聚合、缺口优先分摊、边际价
  safety.py     功率—备用联合投影
  grid.py       LinDistFlow、多节点注入、并网区间
  grid_ac.py    AC 前推回代复核
  env.py        24 h 环境、多节点、公开数据、热/跨日、账本
  policy.py     规则、CEM
  mpc.py        滚动时域 MPC
  stochastic.py 两阶段随机规划近似
  sac.py        分位数 critic、CVaR、拉格朗日 SAC（训练端 torch）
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

已验证：103 个测试；96 步闭环、独立账本、零越限；5 seeds 规则/CEM/MPC/SAC；
PINN 留出电芯 MAPE 1.042%；会话观测器闭环；2×2 归因；30 天与公开 30 天；
随机规划、CVaR/拉格朗日；公开数据、多节点放置、热模型、4 s AGC 边界；
12 个运行点 AC 复核。

未验证：在线 HI 提取、0.14C V2G 实测寿命、整包/成组 PINN、三区独立控制、
秒级调频、真实市场结算、跨化学体系迁移。所有限制在论文
`paper/sections/discussion.tex` 与 `docs/assumptions.md` 中列明。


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
