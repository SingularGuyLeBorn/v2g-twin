"""一键复现：快速路径（默认）或全部实验。

运行：
- python scripts/reproduce.py
- python scripts/reproduce.py --all

快速路径只跑测试、默认闭环和 PINN 闭环；全部实验会再跑归因、风险、
随机规划、30 天、公开算例和 AGC 跟踪（约 15-25 分钟，CPU）。
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def run(label, args):
    """执行一条复现命令并打印耗时。"""
    print("\n===", label, "===")
    t0 = time.perf_counter()
    subprocess.run([PY] + args, cwd=REPO_ROOT, check=True)
    print("=== %s done in %.1f s ===" % (label, time.perf_counter() - t0))


def main():
    """一键复现入口：快速路径或 --all 全量实验。"""
    parser = argparse.ArgumentParser(description="v2g-twin 一键复现")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    run("tests", ["-m", "unittest", "discover", "-s", "tests"])
    run("rule day", ["-m", "v2g", "--policy", "rule", "--out", "results"])
    run("PINN closed loop", ["scripts/run/run_pinn_soh.py", "--out", "results/pinn_soh"])
    if not args.all:
        print("\nquick path finished; add --all for every experiment")
        return

    run("seeds", ["scripts/run/run_seeds.py", "--out", "results/seeds"])
    run("attribution", ["scripts/run/run_attribution.py", "--episodes", "60",
                        "--out", "results/attribution"])
    run("risk", ["scripts/run/run_risk.py", "--episodes", "60",
                "--out", "results/risk"])
    run("stochastic", ["scripts/run/run_stochastic.py", "--out", "results/stochastic"])
    run("multiday", ["scripts/run/run_multiday.py", "--days", "30",
                    "--out", "results/multiday"])
    run("seasonal", ["scripts/run/run_multiday.py", "--days", "30", "--public-days",
                    "--out", "results/seasonal"])
    run("public case", ["scripts/run/run_public_case.py", "--episodes", "60",
                       "--out", "results/public_case"])
    run("agc", ["scripts/run/run_agc_tracking.py", "--out", "results/agc"])
    run("thermal stress", ["scripts/run/run_thermal_stress.py",
                          "--out", "results/thermal_stress"])
    run("zones", ["scripts/run/run_zones.py", "--out", "results/zones"])


if __name__ == "__main__":
    main()
