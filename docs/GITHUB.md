# GitHub 项目

## 仓库信息

| 项 | 值 |
|---|---|
| 远端 | <https://github.com/SingularGuyLeBorn/v2g-twin> |
| 可见性 | **Private**（论文未投稿期间保持私有） |
| 本地路径 | `E:\papers\v2g-twin` |
| 默认分支 | `master` |
| 账号 | `SingularGuyLeBorn`（gh CLI 已登录，keyring 凭据） |

## 常用操作

```bash
# 查看状态
git status
git log --oneline -5

# 提交并推送
git add -A
git commit -m "描述"
git push

# 从远端同步
git pull

# 用 gh 打开仓库网页
gh repo view --web
```

初次创建仓库并推送用过的命令（已执行，勿重复）：

```bash
gh repo create v2g-twin --private --source=. --remote=origin --push
```

## 版本库里有什么 / 没有什么

入库：源码（`v2g/`、`scripts/`、`tests/`）、数据说明与预处理结果（`data/` 小文件）、
论文稿（`paper/`）、文档（`docs/`）、依赖文件、CI 配置。

不入库（见 `.gitignore`）：

- `.venv/` — 虚拟环境，在 E 盘本地重建
- `results*/` — 实验输出，由脚本重新生成
- `data/nature2024/` — Nature 全量原始数据（92 MB），本地保留

需要换机器时，按 `README.md` 的「本机环境」一节重建环境，并把 Nature zip 解压到
`data/nature2024/`。

## CI

`.github/workflows/ci.yml` 分两个任务：

- `core`：只装 numpy/matplotlib，跑 103 个测试（不需要 torch）
- `train`：装 CPU torch，跑 PINN/SAC 相关测试

目前 CI 从未在 GitHub 上实际触发过（本地已验证通过）。推送后可在
`gh run list` 查看；若首次 CI 失败，优先检查 numpy 版本与测试数据路径。

## 投稿前后的建议

- 投稿前：保持 private；确认 `paper/` 里作者信息仍是占位符，投稿时替换。
- 接收后：再改 public，并保留 commit 历史作为可复现证据。
- 每次大实验前打 tag，例如 `git tag v1-pinn387 && git push --tags`。
