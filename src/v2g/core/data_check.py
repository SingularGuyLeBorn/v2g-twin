"""数据模式、范围与溯源门禁。

环境启动前必须先过这一层：缺列、行数不对、数值越界、列没有在
``data/sources.csv`` 登记，都会直接报错，不允许静默使用。
"""

import csv
import math
from pathlib import Path
from .paths import DATA_DIR

# 三个核心数据文件的精确列模式（顺序敏感）：33 节点负荷、32 条支路、96 步日曲线。
REQUIRED_COLUMNS = {
    "bus.csv": ["bus", "p_kw", "q_kvar"],
    "branch.csv": ["from_bus", "to_bus", "r_pu", "x_pu", "rate_mva"],
    "day.csv": [
        "step", "hour", "load_mult", "pv_kw", "temp_c",
        "price_buy", "price_sell", "reserve_price", "agc",
    ],
}

# 行数硬约束：IEEE 33 节点 = 33 母线 + 32 支路；日曲线 = 96 个 15 分钟步。
ROW_COUNTS = {"bus.csv": 33, "branch.csv": 32, "day.csv": 96}

# 数据列的合法溯源状态：public = 来自公开数据集（需在 source 注明出处）；
# scenario = 场景假设值（必须在 transform 里写清假设依据，防止冒充实测）。
STATUSES = {"public", "scenario"}

# 每列的物理合理区间：越界即拒绝启动，把脏数据挡在仿真之外。
RANGES = {
    "bus.csv": {
        "p_kw": (0.0, 1.0e6),
        "q_kvar": (0.0, 1.0e6),
    },
    "branch.csv": {
        "r_pu": (0.0, 10.0),
        "x_pu": (0.0, 10.0),
        "rate_mva": (1.0e-6, 100.0),
    },
    "day.csv": {
        "step": (0.0, 95.0),
        "hour": (0.0, 23.75),
        "load_mult": (0.4, 0.6),
        "pv_kw": (0.0, 80.0),
        "temp_c": (-20.0, 60.0),
        "price_buy": (0.01, 5.0),
        "price_sell": (0.0, 5.0),
        "reserve_price": (0.0, 2.0),
        "agc": (-1.0, 1.0),
    },
}


class DataError(ValueError):
    """数据不满足模式、范围或溯源要求。"""


def _resolve(data_dir) -> Path:
    """解析数据目录；None 时回退到仓库内置的 ``data/``。"""
    if data_dir is None:
        return DATA_DIR
    return Path(data_dir)


def _read_csv(path: Path):
    """读 CSV 并返回 (表头, 行列表)；文件不存在直接报 DataError。"""
    if not path.exists():
        raise DataError("数据文件不存在: %s" % path)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        rows = [row for row in reader]
    return header, rows


def _read_provenance(base: Path):
    """读取并校验 ``sources.csv`` 溯源登记表。

    每一列数据都必须登记来源（source）与加工方式（transform），
    重复登记、缺字段、非法状态都会被拒绝。返回 {(文件, 列): 登记行}。
    """
    header, rows = _read_csv(base / "sources.csv")
    expected = ["file", "column", "status", "source", "transform"]
    if header != expected:
        raise DataError("sources.csv 列必须是 %s，实际是 %s" % (expected, header))

    provenance = {}
    for line_no, row in enumerate(rows, start=2):
        key = (row["file"].strip(), row["column"].strip())
        if key in provenance:
            raise DataError("sources.csv 第 %d 行重复登记: %s:%s" % (line_no, key[0], key[1]))
        status = row["status"].strip()
        if status not in STATUSES:
            raise DataError(
                "sources.csv 第 %d 行状态必须是 public/scenario，实际是 %s"
                % (line_no, status)
            )
        if not row["source"].strip() or not row["transform"].strip():
            raise DataError("sources.csv 第 %d 行缺少 source 或 transform" % line_no)
        provenance[key] = row
    return provenance


def _check_number(file_name, column, line_no, value, lo, hi):
    """校验单个单元格：必须是有限数字且落在 [lo, hi] 内。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise DataError("%s 第 %d 行 %s 不是数字: %r" % (file_name, line_no, column, value))
    if not math.isfinite(number):
        raise DataError("%s 第 %d 行 %s 不是有限数" % (file_name, line_no, column))
    if not (lo <= number <= hi):
        raise DataError(
            "%s 第 %d 行 %s=%s 越界，允许范围 [%s, %s]"
            % (file_name, line_no, column, number, lo, hi)
        )


def validate_data(data_dir=None):
    """校验三个数据文件和 sources.csv；返回统计摘要。"""
    base = _resolve(data_dir)
    provenance = _read_provenance(base)
    used = set()

    for file_name, columns in REQUIRED_COLUMNS.items():
        header, rows = _read_csv(base / file_name)
        if header != columns:
            raise DataError(
                "%s 列不匹配：要求 %s，实际 %s" % (file_name, columns, header)
            )
        if len(rows) != ROW_COUNTS[file_name]:
            raise DataError(
                "%s 行数必须是 %d，实际 %d"
                % (file_name, ROW_COUNTS[file_name], len(rows))
            )
        for column in columns:
            key = (file_name, column)
            if key not in provenance:
                raise DataError("未登记来源: %s:%s" % (file_name, column))
            used.add(key)

        if file_name == "day.csv":
            for expected_step, row in enumerate(rows):
                try:
                    step = int(row["step"])
                except ValueError:
                    raise DataError("day.csv 第 %d 行 step 不是整数" % (expected_step + 2))
                if step != expected_step:
                    raise DataError(
                        "day.csv step 必须按序为 0..95，第 %d 行实际 %d"
                        % (expected_step + 2, step)
                    )
                hour = float(row["hour"])
                if abs(hour - step * 0.25) > 1e-9:
                    raise DataError(
                        "day.csv 第 %d 行 hour=%s 与 step=%d 不满足 hour=step/4"
                        % (expected_step + 2, hour, step)
                    )

    extra = set(provenance) - used
    if extra:
        raise DataError("sources.csv 登记了不存在的数据列: %s" % sorted(extra))

    for file_name, ranges in RANGES.items():
        _, rows = _read_csv(base / file_name)
        for column, (lo, hi) in ranges.items():
            for line_no, row in enumerate(rows, start=2):
                _check_number(file_name, column, line_no, row[column], lo, hi)

    header, bus_rows = _read_csv(base / "bus.csv")
    bus_ids = [int(row["bus"]) for row in bus_rows]
    if bus_ids != list(range(1, 34)):
        raise DataError("bus.csv 的 bus 必须是 1..33 且按顺序")

    _, branch_rows = _read_csv(base / "branch.csv")
    for line_no, row in enumerate(branch_rows, start=2):
        for column in ("from_bus", "to_bus"):
            bus_id = int(row[column])
            if not (1 <= bus_id <= 33):
                raise DataError(
                    "%s 第 %d 行 %s=%d 越界" % ("branch.csv", line_no, column, bus_id)
                )

    status_counts = {"public": 0, "scenario": 0}
    for row in provenance.values():
        status_counts[row["status"]] += 1

    return {
        "files": len(REQUIRED_COLUMNS),
        "columns": len(used),
        "status_counts": status_counts,
    }
