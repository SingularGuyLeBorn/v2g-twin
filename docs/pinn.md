# PINN4SOH 训练与验证

## 数据与划分

- 数据：XJTU 24 颗电芯的预处理 CSV（16 个 HI + capacity），来自
  PINN4SOH 仓库；原始文件在 git 外 `C:/WorkFiles/zysx/data_raw/xjtu`。
- 按电芯划分：18 颗训练、6 颗测试（每 4 颗取 1 颗），训练 7,379 行。
- 标签：`SOH = capacity / 2.0 Ah`。
- 归一化：16 个 HI 用训练集均值/标准差；循环序号除以全数据最大循环数。
- 恒流段峰度/熵出现 inf 时，用该列有限值中位数替换。

## 网络与损失

- F：17→60→60→32→32→1，隐藏层 sine，7,781 参数；
- G：35→60→60→1，隐藏层 sine，5,881 参数；
- 损失：数据 MSE + 0.01 × PDE 残差 + 0.01 × 单调惩罚（`relu(du/dt)^2`）；
- 150 epoch，batch 256，Adam 1e-3，梯度裁剪 1.0，torch 2.4.1+cpu。

## 结果（6 颗留出电芯）

| 方法 | MAPE |
|---|---:|
| PINN（F） | **1.0418%** |
| MLP（同结构、仅数据损失） | 1.1130% |
| 线性回归 | 16.8473% |

PINN 单颗电芯 MAPE：0.512%–1.752%。训练末 loss 6.78e-5。
权重与报告：`data/pinn_soh_F.npz`、`data/pinn_soh_report.json`。

## 推理

`src/v2g/battery/pinn.py` 的 `PinnSoh.predict(features, cycle)` 只用 NumPy，权重与
训练时 F 的输出在 1e-6 内一致（`tests/test_pinn.py`）。运行端不需要 torch。

## 闭环接入

`data/pinn_sessions.csv` 从 6 颗留出电芯抽 24 个充电会话（循环进度
10%/35%/60%/85%），每行是一次合格充电会话的 16 维 HI、循环序号和真实
SOH。用导出的 F 网络对该表推理，会话 MAPE 为 1.0685%。这张表是公开
数据回放，不是在线 HI 提取。

`src/v2g/battery/soh.py` 的 `PinnSohObserver` 在到站时读取会话特征给出初始 SOH；
日内不再读真值，按控制侧估计的 SOC 与吞吐调用 `damage_step` 推进估计。
`V2GEnv(soh_sessions=...)` 负责把会话分配给车辆。

seed 0、20 辆车、规则策略：

| 观测器 | 初始 MAE | 初始最大误差 | 期末 MAE | 奖励 | 离站缺口 |
|---|---:|---:|---:|---:|---:|
| PINN 会话 | 0.8503 百分点 | 5.36 百分点 | 0.8502 百分点 | -431.69 | 0 |
| 完全可观 | 0 | 0 | 0 | -431.78 | 0 |

会话之间有差异：最差一颗初始误差 5.36 个百分点，均值被多数 1% 左右的
会话拉低。单日奖励差 0.09 元，说明当前规则的目标能量随 `h_est` 缩放，
单日 SOH 误差被目标吸收；这不等于跨日/多月寿命结论。输出在
`results/pinn_soh/`，由 `scripts/run/run_pinn_soh.py` 生成。

## 复现

```
.venv/Scripts/python.exe scripts/train/train_pinn.py --epochs 150 --alpha 0.01 --beta 0.01
.venv/Scripts/python.exe scripts/run/run_pinn_soh.py --out results/pinn_soh
```

训练端依赖见 `requirements-train.txt`。

## 限制

- XJTU 是 2 Ah 实验室 NCM 电芯，HI 来自完整充电片段；V2G 部分循环/双向
  充放的在线 HI 提取还没实现。闭环里用的是离线会话回放。
- 未做整包/成组验证，也没有跨化学体系迁移。
- 测试集只有 6 颗电芯，MAPE 不等于整包精度。
- 单日闭环的结果主要说明链路可运行、误差量级可量化；寿命收益需要
  跨日/多月实验才能判断。
