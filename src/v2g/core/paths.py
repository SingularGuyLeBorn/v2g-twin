"""仓库根目录与数据目录定位（src 布局下与模块深度无关）。"""

from pathlib import Path


def repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "data" / "sources.csv").is_file():
            return parent
    raise FileNotFoundError("无法定位仓库根目录（缺少 data/sources.csv）")


DATA_DIR = repo_root() / "data"
