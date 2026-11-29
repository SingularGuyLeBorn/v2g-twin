"""生成可迁移部署包（源码 + 数据 + 环境脚本）。

运行：
- python scripts/package_portable.py
- python scripts/package_portable.py --output D:/v2g-twin-portable.zip
- python scripts/package_portable.py --no-results

包内不含 .venv、.git、旧 results_rule/results_cem。新电脑必须按
portable/START_HERE.md 重建虚拟环境。
"""

import argparse
import datetime as dt
import hashlib
import io
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RAW = REPO.parent / "data_raw"


def parse_args():
    """解析输出路径与打包选项。"""
    parser = argparse.ArgumentParser(description="打包 v2g-twin 可迁移部署包")
    parser.add_argument("--output", default=str(REPO.parent / "v2g-twin-portable.zip"))
    parser.add_argument("--no-results", action="store_true")
    return parser.parse_args()


def run_git_archive() -> bytes:
    """用 git archive 导出干净源码树。"""
    return subprocess.run(
        ["git", "archive", "--format=tar", "HEAD"],
        cwd=REPO, check=True, stdout=subprocess.PIPE,
    ).stdout


def copy_file(src: Path, dst: Path):
    """复制单文件并记录。"""
    if not src.exists():
        raise FileNotFoundError("缺少离线数据: %s" % src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def copy_tree(src: Path, dst: Path):
    """递归复制目录（按排除规则过滤）。"""
    if not src.exists():
        raise FileNotFoundError("缺少离线数据: %s" % src)
    shutil.copytree(src, dst, dirs_exist_ok=True)


def stage_initial_materials(stage: Path):
    """把用户最初提供的 13W 材料和根目录文档一起打包。"""
    source = REPO.parent
    dest = stage / "initial_materials"
    copy_tree(source / "13W", dest / "13W")
    copy_file(source / "13W.zip", dest / "13W.zip")
    for name in (
        "PINN新玩法！再次登上 Nature。。.md",
        "大致思路.txt",
        "电池数字孪生_V2G_技术说明.md",
        "电池数字孪生_V2G_技术说明.html",
        "论文方案_物理信息电池数字孪生驱动的电动汽车参与电网调控.html",
        "22243c6ef7c02cb5a34ad05b7755d72c.png",
        "6334e382d5fa86839218d6e185453020.png",
        "b34dd0f9d7dce4c8bc5d9572c6cdd1cd.png",
        "e6e811206b6539f6629f8d3c471aff66.png",
    ):
        copy_file(source / name, dest / name)


def stage_raw_data(stage: Path):
    """把可再分发的原始数据切片加入打包区。"""
    raw_stage = stage / "data_raw"
    copy_tree(RAW / "xjtu", raw_stage / "xjtu")
    copy_file(
        RAW / "ST-EVCDP" / "datasets" / "occupancy.csv",
        raw_stage / "ST-EVCDP" / "datasets" / "occupancy.csv",
    )
    copy_file(RAW / "ST-EVCDP" / "LICENSE",
              raw_stage / "ST-EVCDP" / "LICENSE")
    copy_file(RAW / "ST-EVCDP" / "README.md",
              raw_stage / "ST-EVCDP" / "README.md")
    for name in (
        "opsd_30min.csv",
        "opsd_readme.md",
        "openmeteo_dublin_201506.json",
        "openmeteo_dublin_20150615.json",
    ):
        copy_file(RAW / "public" / name, raw_stage / "public" / name)


def sha256_file(path: Path) -> str:
    """计算文件 SHA-256。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(stage: Path):
    """生成 MANIFEST.sha256 校验清单。"""
    files = sorted(p for p in stage.rglob("*") if p.is_file())
    lines = []
    for path in files:
        rel = path.relative_to(stage).as_posix()
        if rel == "MANIFEST.sha256":
            continue
        lines.append("%s  %s" % (sha256_file(path), rel))
    (stage / "MANIFEST.sha256").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def zip_stage(stage: Path, output: Path):
    """压缩打包区为最终 zip。"""
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError("输出文件已存在，请先移走: %s" % output)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6) as zf:
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                arc = Path("v2g-twin") / path.relative_to(stage)
                zf.write(path, arc.as_posix())
    with zipfile.ZipFile(output) as zf:
        bad = zf.testzip()
        if bad:
            raise RuntimeError("ZIP 校验失败: %s" % bad)


def main():
    args = parse_args()
    output = Path(args.output).resolve()
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, check=True,
        stdout=subprocess.PIPE, text=True,
    ).stdout.strip()

    with tempfile.TemporaryDirectory(prefix=".v2g-portable-", dir=str(REPO.parent)) as tmp:
        stage = Path(tmp) / "v2g-twin"
        stage.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(run_git_archive()), mode="r:") as tar:
            tar.extractall(stage)
        stage_raw_data(stage)
        stage_initial_materials(stage)
        if not args.no_results:
            copy_tree(REPO / "results", stage / "results")

        info = [
            "v2g-twin portable package",
            "commit: %s" % commit,
            "created_utc: %s" % dt.datetime.now(dt.timezone.utc).isoformat(),
            "python_target: 3.8 / 3.10",
            "runtime: numpy==1.24.4 matplotlib==3.7.5",
            "training: torch==2.4.1+cpu",
            "setup: portable/START_HERE.md",
            "initial_materials: 13W/ and 13W.zip, root notes and screenshots",
            "note: .venv and .git are intentionally excluded",
        ]
        (stage / "PACKAGE_INFO.txt").write_text(
            "\n".join(info) + "\n", encoding="utf-8"
        )
        write_manifest(stage)
        zip_stage(stage, output)

    print("package:", output)
    print("size_mb:", round(output.stat().st_size / 1024 / 1024, 2))
    print("sha256:", sha256_file(output))
    print("unzip and read: v2g-twin/portable/START_HERE.md")


if __name__ == "__main__":
    main()
