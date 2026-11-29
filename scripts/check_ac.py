"""LinDistFlow 与 AC 前推回代的电压对比。

运行：python scripts/check_ac.py
输出：results/ac_check.csv、results/ac_check.json
"""

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from v2g.grid import load_case33  # noqa: E402
from v2g.grid.ac import solve_ac  # noqa: E402


def main():
    """对若干工况点做 LinDistFlow vs AC 前推回代误差校验。"""
    parser = argparse.ArgumentParser(description="AC 潮流复核")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    case = load_case33()
    rows = []
    for load_mult in (0.4, 0.5, 0.6):
        for p_zone in (0.0, 100.0):
            for pv in (0.0, 50.0):
                ac = solve_ac(case, p_zone_kw=p_zone, load_mult=load_mult, pv_kw=pv)
                lin = case.solve(p_zone_kw=p_zone, load_mult=load_mult, pv_kw=pv)
                rows.append({
                    "load_mult": load_mult,
                    "p_zone_kw": p_zone,
                    "pv_kw": pv,
                    "lin_v_min": round(float(lin.v_min), 6),
                    "ac_v_min": round(float(ac.v_pu.min()), 6),
                    "max_voltage_error": round(ac.max_voltage_error, 6),
                    "iterations": ac.iterations,
                    "converged": ac.converged,
                })

    with open(out / "ac_check.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "scenarios": len(rows),
        "max_voltage_error": max(r["max_voltage_error"] for r in rows),
        "all_converged": all(r["converged"] for r in rows),
        "rows": rows,
    }
    with open(out / "ac_check.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: summary[k] for k in
                      ["scenarios", "max_voltage_error", "all_converged"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
