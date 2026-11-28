# B 层：电池数字孪生全阶梯方案（B0 – B4 与 /2/3）

本模块对应电池健康状态（SOH）观测与多时间尺度退化建模，所有接口遵循 [CONTRACTS.md](file:///e:/papers/v2g-twin/docs/CONTRACTS.md)。

## 1. 阶梯演进总览

| 层级 | 核心模型 / 数据 | 解决的问题 | 关键代码 |
|---|---|---|---|
| **B0** | 单循环 PINN（17→60→60→32→32→1，sine） | 24 颗 XJTU 电芯 SOH 估计 | [src/v2g/battery/pinn.py](file:///e:/papers/v2g-twin/v2g/pinn.py)、[scripts/train/train_pinn.py](file:///e:/papers/v2g-twin/scripts/train/train_pinn.py) |
| **B1** | 387 颗全量 PINN（HUST/MIT/TJU/XJTU） | 按额定容量归一化 + 按电芯分层留出；暴露 TJU 跨体系迁移瓶颈 | [scripts/train/train_pinn_full.py](file:///e:/papers/v2g-twin/scripts/train/train_pinn_full.py) |
| **B2** | 多循环 HI 序列 Mamba + Transformer/CNN/MLP 对照 | 从单点快照升级到连续 $L$ 圈退化轨迹建模 | [src/v2g/battery/mamba_soh.py](file:///e:/papers/v2g-twin/v2g/mamba_soh.py)、[scripts/train/train_mamba_soh.py](file:///e:/papers/v2g-twin/scripts/train/train_mamba_soh.py) |
| **** | **PG-Mamba（时序差分物理引导 Mamba）** | 用有限差分单调与局部斜率一致性取代高开销二阶 autograd | [scripts/train/train_pg_mamba.py](file:///e:/papers/v2g-twin/scripts/train/train_pg_mamba.py) |
| **B3 / ** | 分化学体系/型号/温区 Arrhenius 日历老化模型 | 补齐年尺度日历老化并替代 `v2g` 常数占位项 `a_b=1e-5` | [src/v2g/battery/calendar_aging.py](file:///e:/papers/v2g-twin/v2g/calendar_aging.py)、[scripts/fit_calendar_aging.py](file:///e:/papers/v2g-twin/scripts/fit_calendar_aging.py) |
| **B4 / ** | CORAL UDA + 少样本物理仿射校准 | 攻克未见过的 TJU 跨化学体系留出高误差问题 | [scripts/train/train_transfer.py](file:///e:/papers/v2g-twin/scripts/train/train_transfer.py) |

---

## 2. B2 与 （PG-Mamba）实测结果（387 颗电芯，78 颗分层留出）

| 模型 | 窗口长度 $L$ | 留出测试 MAPE | 单调违约率 MVR | 训练耗时 |
|---|---:|---:|---:|---:|
| B1 单循环 PINN（参考） | 1 | 1.941% | — | — |
| CNN-1D | 16 | 1.715% | — | 5.37 s |
| MLP-Seq | 16 | 1.458% | — | 2.83 s |
| Transformer | 16 | 1.425% | — | 19.71 s |
| Mamba-Pure | 16 | 1.313% | 41.39% | 92.67 s |
| PINN-Mamba（二阶求导） | 16 | 1.314% | — | 472.71 s |
| **PG-Mamba ** | 16 | **1.224%** | **37.37%** | **92.79 s** |

- **序列长度消融（PINN-Mamba）**：$L=4$ (`1.373%`) $\to L=8$ (`1.353%`) $\to L=16$ (`1.314%`)，证明利用多循环退化轨迹确实持续降低预测误差。
- ** 机制收益**：用全轨迹有限差分单调损失替代穿过 16 步循环图的二阶 `autograd`，训练提速 **5.09×**（472.7 s $\to$ 92.8 s），留出 MAPE 从 `1.313%` 降至 **`1.224%`**，同时降低非物理反弹违约率（MVR）。
- 导出权重 [pg_mamba_soh_387.pt](file:///e:/papers/v2g-twin/data/pg_mamba_soh_387.pt) 与多循环会话表 [mamba_seq_sessions.npz](file:///e:/papers/v2g-twin/data/mamba_seq_sessions.npz)，可通过 `MambaSohObserver` 直接接入 `V2GEnv`。

---

## 3. B3 与 （状态依赖日历老化）

- 按 `Cell_chemistry | Cell_type | temp_band` 细分后（见 [calendar_aging_fit.json](file:///e:/papers/v2g-twin/data/calendar_aging_fit.json)），原混杂型号的 LCO/NCA 从 $R^2 \approx 0.67$ 提升至 **0.92–0.99**（例如 `LCO|Tenergy 302030|norm<60C` $R^2 = 0.9512$、`NCA|Panasonic NCR18650GA|norm<60C` $R^2 = 0.9860$、`NMC|Sony-Murata US18650VTC6` $R^2 = 0.9906\sim 0.9941$）。
- 通过 `V2GEnv(..., calendar_aging=True, chemistry="NMC")` 在每步按当前 `SOC` 与电池温度动态调用 `CalendarAgingModel.rate_pct_per_hour`，经由 `twin.damage_step` 单一公式记账。

---

## 4. B4 与 （跨化学体系迁移：130 颗 TJU 电芯全留出）

| 方法 | 目标域校准电芯数 | 未见 TJU 测试电芯数 | MAPE |
|---|---:|---:|---:|
| Zero-shot B1 PINN（当前 seed 0） | 0 | 130 | 11.55% |
| Unsupervised CORAL UDA（仅特征无标签） | 0 | 130 | 16.27% |
| **Few-shot Physics-Affine Adapter (1 cell)** | 1 | 129 | 12.80% |
| **Few-shot Physics-Affine Adapter (3 cells)** | 3 | 127 | **3.69%** |
| **Few-shot Physics-Affine Adapter (5 cells)** | 5 | 125 | **2.65%** |

结论：纯无监督特征分布对齐（CORAL）在缺少目标循环衰减锚点时难以校正跨体系斜率漂移；引入 **3–5 颗目标电芯的少样本物理仿射校准** 即可将未见过的 TJU 体系误差压缩至 **2.65%**。
