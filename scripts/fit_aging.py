"""用公开 XJTU 电芯数据标定循环老化斜率。

原始 CSV 来自 PINN4SOH 仓库的 XJTU 预处理数据，放在 git 外的
``C:/WorkFiles/zysx/data_raw/xjtu``。本脚本只依赖 NumPy，输出：

- data/battery_aging_xjtu.csv：每颗电芯每循环的容量/SOH 精简表
- data/aging_fit.json：每循环斜率、R²、整包 k 值与适用条件

运行：python scripts/fit_aging.py
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

NOMINAL_CAPACITY_AH = 2.0
PACK_ENERGY_KWH = 50.0
FORMATION_CYCLES = 5


def read_capacity(path):
    """读取单颗电芯的容量衰减序列。"""
    caps = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            caps.append(float(row["capacity"]))
    return np.array(caps, dtype=float)


def fit_cell(caps):
    """对单芯拟合每循环损伤率。"""
    soh = 100.0 * caps / NOMINAL_CAPACITY_AH
    loss = soh[0] - soh
    cycles = np.arange(len(caps), dtype=float)
    mask = cycles >= FORMATION_CYCLES
    x = cycles[mask]
    y = loss[mask]
    slope, intercept = np.polyfit(x, y, 1)
    pred = intercept + slope * x
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return soh, loss, float(slope), float(r2)


def main():
    """拟合 XJTU 24 芯并导出 aging_fit.json。"""
    parser = argparse.ArgumentParser(description="XJTU 循环老化标定")
    parser.add_argument(
        "--raw-dir",
        default=str(Path(__file__).resolve().parent.parent.parent / "data_raw" / "xjtu"),
    )
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "data"))
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    files = sorted(raw_dir.glob("*_battery-*.csv"))
    if not files:
        raise SystemExit("未找到原始 CSV，请检查 %s" % raw_dir)

    processed = []
    per_cell = []
    for path in files:
        caps = read_capacity(path)
        if len(caps) <= FORMATION_CYCLES + 10:
            continue
        soh, loss, slope, r2 = fit_cell(caps)
        cell = path.stem
        protocol = cell.split("_battery")[0]
        for k in range(len(caps)):
            processed.append({
                "cell": cell,
                "protocol": protocol,
                "cycle": k,
                "capacity_ah": round(float(caps[k]), 6),
                "soh_pct": round(float(soh[k]), 6),
                "loss_pct": round(float(loss[k]), 6),
            })
        per_cell.append({
            "cell": cell,
            "protocol": protocol,
            "cycles": len(caps),
            "slope_points_per_cycle": round(slope, 8),
            "r2": round(r2, 6),
        })

    if not per_cell:
        raise SystemExit("没有足够的电芯数据")

    slopes = np.array([c["slope_points_per_cycle"] for c in per_cell])
    r2s = np.array([c["r2"] for c in per_cell])
    median_slope = float(np.median(slopes))
    k_mid = median_slope / (2.0 * PACK_ENERGY_KWH)
    k_low = 0.8 * k_mid
    k_high = 1.6 * k_mid

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "battery_aging_xjtu.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(processed[0].keys()))
        writer.writeheader()
        writer.writerows(processed)

    fit = {
        "dataset": "XJTU LiNi0.5Co0.2Mn0.3O2 2 Ah cells (PINN4SOH preprocessed CSV)",
        "source": "https://github.com/wang-fujin/PINN4SOH/tree/main/data/XJTU%20data",
        "original_dataset": "Zenodo 10963339 (XJTU battery dataset)",
        "conditions": {
            "temperature_c": "room temperature",
            "protocols": sorted({c["protocol"] for c in per_cell}),
            "cells": len(per_cell),
            "cycles_used_for_fit": "cycle >= %d" % FORMATION_CYCLES,
        },
        "nominal_capacity_ah": NOMINAL_CAPACITY_AH,
        "pack_energy_kwh": PACK_ENERGY_KWH,
        "fit": {
            "unit": "SOH percentage points per full cycle",
            "slope_median": round(median_slope, 8),
            "slope_iqr": [round(float(v), 8) for v in np.percentile(slopes, [25, 75])],
            "r2_median": round(float(np.median(r2s)), 6),
            "r2_min": round(float(np.min(r2s)), 6),
        },
        "aging_params": {
            "k_mid_pct_per_kwh": round(k_mid, 10),
            "k_low_pct_per_kwh": round(k_low, 10),
            "k_high_pct_per_kwh": round(k_high, 10),
            "note": "low/high = 0.8/1.6 x mid; SOC-bin scaling is an assumption",
        },
        "limitations": [
            "2C/3C/R2.5 accelerated full cycles at room temperature",
            "not an interpolation to 0.14C V2G partial cycles; applying this rate is conservative",
            "calendar aging a_b is not identified from cycling data and remains a placeholder",
            "cell-level slope converted to a 50 kWh pack via k = slope / (2 * E_pack)",
        ],
        "per_cell": per_cell,
    }
    json_path = out_dir / "aging_fit.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(fit, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "cells": len(per_cell),
        "rows": len(processed),
        "slope_median": fit["fit"]["slope_median"],
        "r2_median": fit["fit"]["r2_median"],
        "k_mid_pct_per_kwh": fit["aging_params"]["k_mid_pct_per_kwh"],
        "csv": str(csv_path),
        "json": str(json_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
