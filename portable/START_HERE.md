# 换电脑部署说明

这个包是“源码 + 已生成数据 + 离线原始数据 + 环境安装脚本”，不包含旧电脑的
`.venv`。虚拟环境必须在新电脑上重建；`.git` 和旧的 `results_rule/results_cem`
也不打包。

## 包内内容

- `v2g/`、`scripts/`、`tests/`、`docs/`、`paper/`：全部源码、测试、论文稿和图。
- `data/`：默认场景、PINN 权重、SOH 会话、公开单日与 30 天曲线。
- `data_raw/xjtu/`：PINN/老化训练需要的 24 颗 XJTU 预处理 CSV。
- `data_raw/ST-EVCDP/datasets/occupancy.csv`：重建公开车队到达形状需要的数据。
- `data_raw/public/`：OPSD 30 min CSV 与 Open-Meteo JSON。
- `initial_materials/`：最初提供的 `13W` 材料（PDF、抽取的 Markdown、日志）、
  `13W.zip` 原件，以及根目录思路、说明和截图。
- `results/`：本次实验输出（仅方便查看，不是运行依赖）。
- `requirements.txt` / `requirements-train.txt`：根目录依赖。
- `portable/`：Windows/Linux 安装脚本与锁版本。
- `PACKAGE_INFO.txt`、`MANIFEST.sha256`：版本信息与文件校验。

## Windows（推荐）

1. 安装 Python 3.8 或 3.10，并勾选 Add Python to PATH。
2. 解压到例如 `D:\Projects\v2g-twin`。
3. 双击运行：

```bat
portable\setup_windows.bat
```

脚本会创建 `.venv`、安装 numpy/matplotlib，并运行完整测试。

4. 跑默认闭环：

```bat
portable\run_windows.bat
```

5. 需要 PINN/SAC 训练时再运行：

```bat
portable\setup_windows_train.bat
```

训练脚本额外安装 CPU torch 2.4.1，并验证 SAC/PINN 测试。

## Linux

```bash
cd v2g-twin
bash portable/setup_linux.sh
. .venv/bin/activate
python -m v2g --policy rule --seed 0 --out results
```

训练环境：

```bash
bash portable/setup_linux_train.sh
```

## 网络要求

- 第一次安装依赖需要联网。
- 安装完成后，默认闭环、PINN 权重推理、已有实验重跑都可离线。
- 如果新电脑不能联网，需要在旧电脑的同一 Python 版本/平台上下载 wheel，
  再用 `pip install --no-index --find-links <wheel目录> ...` 安装。

## 常用命令

```bash
python -m unittest discover -s tests
python -m v2g --public --zones 6,18,30 --thermal --out results/public_case
python scripts/run/run_pinn_soh.py
python scripts/run/run_attribution.py --episodes 60
python scripts/run/run_multiday.py --days 30
python scripts/run/run_multiday.py --days 30 --public-days
python scripts/reproduce.py --all
```

## 从原始数据重建公开曲线

包内已经带有所需原始数据，可以离线重建：

```bash
python scripts/build_public_case.py
```

默认从仓库上一级的 `data_raw/` 读取；如果移动了 `data_raw`，用
`--raw-root <新路径>` 指定。

## 校验包

Windows PowerShell：

```powershell
Get-FileHash .\MANIFEST.sha256
```

Linux：

```bash
sha256sum -c MANIFEST.sha256
```

## 数据来源

- MATPOWER case33bw
- Open-Meteo Historical Weather API（CC BY 4.0）
- Open Power System Data time series 2020-10-06
- ST-EVCDP / UrbanEV（IntelligentSystemsLab，MIT）
- XJTU battery dataset as preprocessed by PINN4SOH

详细许可见 `DATA_LICENSE.md`，逐列来源见 `data/README.md` 与
`data/sources.csv`。
