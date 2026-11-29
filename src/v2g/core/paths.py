"""仓库根目录与数据目录定位（src 布局下与模块深度无关）。"""

from pathlib import Path


def repo_root() -> Path:
    """向上逐级查找包含 ``data/sources.csv`` 的目录，即仓库根。

    src 布局下模块层级会变（``src/v2g/core/``），写死 ``parent.parent``
    会在移动文件时悄悄指错目录；以标志性文件定位与深度无关。
    """
    for parent in Path(__file__).resolve().parents:
        if (parent / "data" / "sources.csv").is_file():
            return parent
    raise FileNotFoundError("无法定位仓库根目录（缺少 data/sources.csv）")


DATA_DIR = repo_root() / "data"
