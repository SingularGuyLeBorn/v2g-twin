# GitHub 仓库与 CI 说明

## 仓库信息

| 项 | 值 |
|---|---|
| 远端地址 | <https://github.com/SingularGuyLeBorn/v2g-twin> |
| 可见性 | **Public** |
| 本地路径 | `E:\papers\v2g-twin` |
| 默认分支 | `master` |
| 账号 | `SingularGuyLeBorn`（gh CLI keyring 已登录） |

## 常用维护命令

```bash
# 查看状态与历史
git status
git log --oneline -5

# 推送更新
git add -A
git commit -m "描述"
git push origin master

# 打开仓库网页与检查可见性
gh repo view SingularGuyLeBorn/v2g-twin --web
gh repo view SingularGuyLeBorn/v2g-twin --json visibility,url
```

## 入库清单与忽略项

- **入库**：`v2g/` 核心源码、`scripts/` 实验与出图脚本、`tests/` 145 项测试、`paper/` 论文源码与 300 DPI 图表、`docs/` 文档、`data/` 公开小数据集与导出模型权重、`.github/workflows/ci.yml`。
- **不入库（见 `.gitignore`）**：`.venv/`、`results*/`、`swanlog/`、`data/nature2024/`（92 MB 原始电芯归档）、`data_raw/public_v5/`。

## CI（`.github/workflows/ci.yml`）

- `core`：仅安装基础运行依赖，执行核心环境与物理契约测试；
- `train`：补充 `scipy` 与 CPU `torch`，运行包含 PINN、PG-Mamba、SAC 与 DRL/MILP 在内的全部 `tests/` 测试。
