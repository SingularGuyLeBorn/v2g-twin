# SwanLab 实验跟踪

## 环境

- 包：`swanlab==0.10.6`，装在仓库内 `.venv`（E 盘）。
- 本机配置文件已存在（`%USERPROFILE%\.swanlab`）；若换机器，用以下命令重新登录：

```bash
.venv/Scripts/python.exe -m swanlab login
```

API Key 从 <https://swanlab.cn> 账号设置里获取。登录一次即可，凭据存在用户目录，不进仓库。

## 与训练脚本集成

`scripts/train/train_pinn_full.py` 增加了两个开关：

| 开关 | 作用 |
|---|---|
| `--swanlab` | 启用 SwanLab 记录（默认关闭，不影响离线复现） |
| `--swanlab-project v2g-twin` | 项目名，默认 `v2g-twin` |

跑法：

```bash
# 分层留出（309 训 / 78 测），GPU，同时上报 SwanLab
.venv/Scripts/python.exe scripts/train/train_pinn_full.py --epochs 15 --device cuda --swanlab

# 跨化学体系留出（用 HUST+MIT+XJTU 训，TJU 全测）
.venv/Scripts/python.exe scripts/train/train_pinn_full.py --epochs 15 --device cuda \
  --holdout-dataset "TJU data" --swanlab
```

实验名格式：`pinn387_<留出方式>_s<seed>_e<epochs>`，例如
`pinn387_stratified_s0_e15`、`pinn387_TJUdata_s0_e15`。

## 上报内容

- **config**：epochs、batch、lr、alpha、beta、seed、device、holdout
- **曲线**：每轮 `train_loss`
- **汇总指标**：`pinn_mape`、`mlp_mape`、`linear_mape`、`runtime_s`
- **分数据集**：`mape_hust_data`、`mape_mit_data`、`mape_tju_data`、`mape_xjtu_data`

已有的两轮结果（未走 SwanLab，原始 JSON 在 `results/pinn_full/`）：

| 实验 | PINN MAPE | MLP | 线性 |
|---|---:|---:|---:|
| 分层留出 78 颗 | 1.941% | 2.024% | 39.08% |
| TJU 全留出（跨体系） | 40.34% | 34.10% | 304.95% |

## 注意

- 没登录时不要加 `--swanlab`，脚本会直接报认证错误；去掉开关即可纯本地跑。
- SwanLab 只记录指标和超参，不上传原始电池数据；`data/nature2024/` 仍由 `.gitignore` 排除。
- 同一实验名重复运行会产生多个 run，便于比较不同 epoch/seed。
