"""B3：用 Stanford Joule 十年日历老化数据拟合 Arrhenius + 幂律日历老化模型。

数据：
- data/calendar_aging/Joule_cell_id.csv（电芯 → SOC / 温度 / 化学体系）
- data/calendar_aging/sum/joule_declass_sum/C*_sum.json（容量 + 日历天数）

模型（SOH 百分点损失，按化学体系分开拟合）：
    L(t,T,SOC) = A25 * exp(-Ea/R * (1/T_K - 1/298.15)) * (SOC/100)^beta * t^alpha
A25 是 25 degC、SOC=100% 时的系数，避免 A 与 Ea 强相关撞界。

输出：
- data/calendar_aging_fit.json（每组参数 + 误差 + 换算公式）
- results/calendar_aging/report.json

注意：只产出参数与报告，不修改 baseline 的 AgingParams；合并阶段再接入 twin。
"""

import csv
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

REPO_ROOT = Path(__file__).resolve().parent.parent
MAP_CSV = REPO_ROOT / "data" / "calendar_aging" / "Joule_cell_id.csv"
SUM_DIR = REPO_ROOT / "data" / "calendar_aging" / "sum" / "joule_declass_sum"
R_GAS = 8.314
T_REF = 298.15


def load_data():
    """读取 Stanford 日历老化数据集。"""
    meta = {}
    with open(MAP_CSV, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            meta[row["Cell_id"]] = {
                "soc": float(row["SOC"]),
                "temp_c": float(row["Temperature"]),
                "chem": row["Cell_chemistry"],
                "cell_type": row["Cell_type"].strip(),
                "comment": row.get("Comment", ""),
            }

    rows = []
    for name in sorted(os.listdir(SUM_DIR)):
        if not name.endswith("_sum.json"):
            continue
        cell_id = name.replace("_sum.json", "")
        if cell_id not in meta:
            continue
        with open(SUM_DIR / name, encoding="utf-8") as f:
            d = json.load(f)
        s = json.loads(d["summary_data"]) if isinstance(d["summary_data"], str) else d["summary_data"]
        days_map = s.get("Calendar_DateTime(days)", {})
        cap_map = s.get("RPT0.2C_0_D_capacity")
        if not cap_map:
            continue
        days, caps = [], []
        for k in sorted(days_map, key=lambda x: int(x)):
            t = float(days_map[k])
            q = float(cap_map.get(k, "nan"))
            if math.isfinite(q) and q > 0:
                days.append(t)
                caps.append(q)
        if len(days) < 4:
            continue
        q0 = caps[0]
        loss = np.array([100.0 * (q0 - q) / q0 for q in caps])
        if np.any(loss < -0.5) or loss[-1] <= 0:
            continue
        rows.append({
            "cell": cell_id,
            "soc": meta[cell_id]["soc"],
            "temp_c": meta[cell_id]["temp_c"],
            "chem": meta[cell_id]["chem"],
            "cell_type": meta[cell_id]["cell_type"],
            "temp_band": "hot>=60C" if meta[cell_id]["temp_c"] >= 60 else "norm<60C",
            "days": np.array(days),
            "loss_pct": loss,
        })
    return rows


def model(p, t, temp_c, soc):
    """Arrhenius + 幂律日历老化正模型。"""
    A25, Ea, alpha, beta = p
    tk = temp_c + 273.15
    return (A25 * np.exp(-Ea / R_GAS * (1.0 / tk - 1.0 / T_REF))
            * (soc / 100.0) ** beta
            * np.maximum(t, 1e-6) ** alpha)


def fit_group(rows):
    """对一组电芯做非线性最小二乘拟合。"""
    t = np.concatenate([r["days"] for r in rows])
    temp = np.concatenate([np.full(len(r["days"]), r["temp_c"]) for r in rows])
    soc = np.concatenate([np.full(len(r["days"]), r["soc"]) for r in rows])
    y = np.concatenate([r["loss_pct"] for r in rows])

    def residual(p):
        """拟合残差（对数空间）。"""
        return model(p, t, temp, soc) - y

    p0 = [0.5, 2.0e4, 0.5, 0.5]
    lo = [1e-6, 1.0e3, 0.05, 0.0]
    hi = [1e3, 2.0e5, 1.5, 5.0]
    res = least_squares(residual, p0, bounds=(lo, hi), max_nfev=20000)
    pred = model(res.x, t, temp, soc)
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    r2 = float(1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
    mape = float(np.mean(np.abs(pred - y) / np.maximum(np.abs(y), 0.1)) * 100.0)
    return {
        "cells": len(rows),
        "points": int(len(y)),
        "params": {
            "A25": float(res.x[0]),
            "Ea_j_per_mol": float(res.x[1]),
            "alpha": float(res.x[2]),
            "beta": float(res.x[3]),
        },
        "fit": {
            "rmse_pct": round(rmse, 4),
            "r2": round(r2, 4),
            "mape_pct": round(mape, 3),
        },
    }


def main():
    """按化学体系分组拟合并导出 calendar_aging_fit.json。"""
    rows = load_data()
    print("usable cells:", len(rows), "points:", sum(len(r["days"]) for r in rows))
    if not rows:
        raise SystemExit("no usable data")

    by_chem = {}
    for r in rows:
        by_chem.setdefault(r["chem"], []).append(r)

    fits = {}
    for chem in sorted(by_chem):
        fits[chem] = fit_group(by_chem[chem])
        print(chem, "cells=%d points=%d r2=%.4f rmse=%.3f" % (
            fits[chem]["cells"], fits[chem]["points"],
            fits[chem]["fit"]["r2"], fits[chem]["fit"]["rmse_pct"]))

    # 按型号与温区进一步细分（解决 LCO/NCA 内部型号混杂导致的 R² 偏低）
    by_sub = {}
    for r in rows:
        key = f"{r['chem']}|{r['cell_type']}|{r['temp_band']}"
        by_sub.setdefault(key, []).append(r)

    sub_fits = {}
    for key in sorted(by_sub):
        if len(by_sub[key]) < 4:
            continue
        sub_fits[key] = fit_group(by_sub[key])
        print("sub", key, "cells=%d r2=%.4f rmse=%.3f" % (
            sub_fits[key]["cells"], sub_fits[key]["fit"]["r2"],
            sub_fits[key]["fit"]["rmse_pct"]))

    # 另外给一个不分化学体系的总拟合作为对照。
    overall = fit_group(rows)
    print("overall", "r2=%.4f rmse=%.3f" % (
        overall["fit"]["r2"], overall["fit"]["rmse_pct"]))

    fit = {
        "dataset": "Stanford Joule Decade Calendar Aging (OSF ju325)",
        "source": "https://osf.io/ju325/ ; https://github.com/viveklam/Joule-Decade-Calendar-Aging",
        "model": "L = A25 * exp(-Ea/R*(1/T_K - 1/298.15)) * (SOC/100)^beta * t^alpha",
        "units": {"L": "SOH percentage points", "t": "days", "T": "degC"},
        "strategy": "按化学体系及型号/温区细分拟合（阶梯化：先分后合）",
        "by_chemistry": fits,
        "by_subgroup": sub_fits,
        "overall": overall,
        "conversion": {
            "rate_per_day_pct": "dL/dt = A25 * exp(...) * (SOC/100)^beta * alpha * t^(alpha-1)",
            "per_15min_step_pct": "rate_per_day_pct / 96",
            "note": "接入 env 时用当前日龄 t 与当步 SOC；baseline 的 a_b 是常数，这里改为状态依赖。",
        },
        "notes": [
            "拟合的是容量保持率损失（百分点），不是剩余容量本身。",
            "t 是存储天数；V2G 日均 SOC 应替代固定存储 SOC，需做分时段积分。",
            "本步只产出参数，不修改 v2g/model.py 的 AgingParams；合并阶段再接入。",
        ],
    }

    out = REPO_ROOT / "data" / "calendar_aging_fit.json"
    out.write_text(json.dumps(fit, ensure_ascii=False, indent=2), encoding="utf-8")
    out2 = REPO_ROOT / "results" / "calendar_aging" / "report.json"
    out2.parent.mkdir(parents=True, exist_ok=True)
    out2.write_text(json.dumps(fit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written:", out.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
