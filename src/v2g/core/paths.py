"""仓库根目录、数据目录与大型忽略数据集的统一路径定位。

支持 Git worktree 隔离开发：
- 仓库内已跟踪的小型标定文件与预训练权重优先从当前工作树 data/ 读取；
- 被 .gitignore 忽略的大型原始数据集（如 nature2024/ 387 颗电芯数据）
  依次查找：当前工作树 data/ -> 环境变量 V2G_DATA_ROOT -> 同级主仓 v2g-twin/data/。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


def repo_root() -> Path:
    """向上逐级查找包含 data/sources.csv 的目录作为当前仓库根目录。"""
    for parent in Path(__file__).resolve().parents:
        if (parent / "data" / "sources.csv").is_file():
            return parent
    raise FileNotFoundError("无法定位仓库根目录（未找到标志文件 data/sources.csv）")


REPO_ROOT: Path = repo_root()
DATA_DIR: Path = REPO_ROOT / "data"
RESULTS_DIR: Path = REPO_ROOT / "results"


def _candidate_data_roots() -> list[Path]:
    """按优先级返回可用的数据根目录候选列表。"""
    roots: list[Path] = [DATA_DIR]
    env_root = os.environ.get("V2G_DATA_ROOT", "").strip()
    if env_root:
        roots.append(Path(env_root))
    # Git worktree 场景下自动回退至同级主仓库的 data/ 目录（只读大型原始数据）
    sibling_main_data = REPO_ROOT.parent / "v2g-twin" / "data"
    if sibling_main_data != DATA_DIR:
        roots.append(sibling_main_data)
    return roots


def resolve_data_file(relative_path: str | Path, must_exist: bool = True) -> Path:
    """按优先级定位数据文件或子目录。

    参数:
        relative_path: 相对于 data/ 的路径，或绝对路径。
        must_exist: 若为 True 且所有候选目录均不存在该路径，则抛出 FileNotFoundError。
    """
    rel = Path(relative_path)
    if rel.is_absolute():
        if must_exist and not rel.exists():
            raise FileNotFoundError(f"指定数据路径不存在: {rel}")
        return rel

    candidates = [root / rel for root in _candidate_data_roots()]
    for path in candidates:
        if path.exists():
            return path

    if must_exist:
        tried = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(f"未找到数据路径 {rel}，已依次检查: {tried}")
    return candidates[0]


def resolve_nature2024_dir() -> Optional[Path]:
    """定位 387 颗多实验室电芯预处理数据目录 data/nature2024/data（若不存在返回 None）。"""
    path = resolve_data_file(Path("nature2024") / "data", must_exist=False)
    return path if path.is_dir() else None
