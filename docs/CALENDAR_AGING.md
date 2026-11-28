# B3：日历老化数据与拟合

## 数据来源

| 项 | 值 |
|---|---|
| 数据集 | Stanford Joule Decade Calendar Aging Dataset |
| OSF | <https://osf.io/ju325/> |
| 配套代码 | <https://github.com/viveklam/Joule-Decade-Calendar-Aging> |
| 论文 | *A decade of insights: Delving into calendar aging trends and implications*, Joule (2024) |
| 本地路径 | `data/calendar_aging/`（9.1 MB，已入库） |

规模：**232 颗电芯**（映射表 259 颗，汇总 JSON 覆盖 232 颗）× 12 个检查点，
SOC 50%/100% × 温度 24/45/60/85 °C × 化学体系 LFP/LCO/NCA/NMC，日历跨度最长 2152 天。

## 为什么本地 13W 资料不够

13W 文献里只有概念性提及（Cai et al. 高温 calendar aging、Arrhenius 模型、
Xu et al. 日历/循环老化分离），**没有日历老化原始数据**，所以补了这套公开数据。

## 拟合方法

模型（SOH 百分点损失）：

```
L(t,T,SOC) = A25 * exp(-Ea/R * (1/T_K - 1/298.15)) * (SOC/100)^beta * t^alpha
```

- `t`：存储天数；`T_K`：绝对温度；`R=8.314 J/(mol·K)`
- `A25` 是 25 °C、SOC=100% 时的系数，避免 A 与 Ea 强相关撞界
- **按化学体系分开拟合**（阶梯化：先分后合）

脚本：`scripts/fit_calendar_aging.py`
输出：`data/calendar_aging_fit.json`、`results/calendar_aging/report.json`

## 结果

| 化学体系 | 电芯数 | R² | RMSE (百分点) |
|---|---:|---:|---:|
| LFP | 80 | **0.962** | 2.14 |
| NMC | 12 | **0.985** | 1.07 |
| LCO | 58 | 0.675 | 5.66 |
| NCA | 50 | 0.673 | 4.64 |
| 不分组（对照） | 200 | 0.765 | 5.24 |

**关键**：baseline 的 XJTU 电芯是 NCM（≈NMC），对应的 NMC 组拟合最好（R² 0.985），
但只有 12 颗电芯，参数稳定性有限。LFP/NMC 可用，LCO/NCA 需要进一步分组（如按温度段）。

## 接入方式（合并阶段做，当前未改 baseline）

1. 用拟合参数替换 `src/v2g/core/model.py` 中 `AgingParams` 的占位日历项 `a_low/a_mid/a_high`。
2. 每步日历损失百分点：`dL/dt / 96`（一步 15 min = 1/96 天），
   其中 `dL/dt = A25·exp(-Ea/R·(1/T−1/T_ref))·(SOC/100)^β·α·t^(α−1)`。
3. V2G 场景下 SOC 是时变的，应对当步 SOC 积分而不是用固定存储 SOC。
4. 与循环老化项 `k_b·|ΔE_b|` 相加，得到总损伤与边际老化代价。

## 限制

- 数据来自实验室静置存储，不是 V2G 部分循环；外推到 0.14C 双向充放是假设。
- 化学体系内不同型号/批次仍有差异，LCO/NCA 的 R² 偏低。
- 温度范围 24–85 °C，覆盖了热应力场景，但 45 °C 样本偏少。
