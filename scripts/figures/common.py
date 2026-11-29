"""出版级图表共享样式、路径与读取工具（300 DPI，零图例/标签遮挡）。"""

import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from swanlab.proto.swanlab.record.v1.record_pb2 import Record  # noqa: E402
from swanlab.sdk.internal.core_python.store import DataStoreReader  # noqa: E402
from v2g.problem.agc import track_day, track_day_hybrid_bess  # noqa: E402
from v2g.core.contracts import TrafficRequest  # noqa: E402
from v2g.problem.env import V2GEnv, load_day  # noqa: E402
from v2g.experiments import run_episode  # noqa: E402
from v2g.algorithms.heuristics import (  # noqa: E402
    train_cma_es,
    train_de,
    train_de_adaptive,
    train_ga,
    train_memetic_health_psode,
    train_pso,
    train_sa,
    train_sa_cma_es_adaptive,
)
from v2g.battery.mamba_soh import MambaSohObserver, load_seq_sessions  # noqa: E402
from v2g.algorithms.policy import RuleBasedPolicy  # noqa: E402
from v2g.algorithms.solvers import CausalAGCReserveMaxMILPPolicy, RollingMILPPolicy  # noqa: E402
from v2g.traffic import generate_traffic_fleet  # noqa: E402

FIG_DIR = REPO_ROOT / "paper" / "figures"
RES_DIR = REPO_ROOT / "results"

C_TEAL = "#0f766e"
C_NAVY = "#1d4ed8"
C_SLATE = "#64748b"
C_SLATE_LT = "#cbd5e1"
C_AMBER = "#d97706"
C_CORAL = "#be123c"


def _apply_pub_style():
    """应用出版级 matplotlib 样式（字体、线宽、配色、DPI）。"""
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.labelcolor": "#1e293b",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#cbd5e1",
        "legend.fontsize": 7.6,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    })


def _panel_tag(ax, letter: str, x: float = -0.11, y: float = 1.07):
    """在子图左上角放置 (a)/(b)/(c) 面板标签。"""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=12, fontweight="bold",
            color="#0f172a", va="bottom", ha="left")


def _clean_grid(ax, axis: str = "y"):
    """轻量网格线：只保留指定轴、低透明度。"""
    ax.set_axisbelow(True)
    ax.grid(axis=axis, alpha=0.85)


def _read_swan_curves(glob_pattern: str, prefix: str):
    """从 swanlab 本地日志二进制中抽取训练曲线（按 step 对齐）。"""
    series = {}
    for p in sorted((REPO_ROOT / "swanlog").glob(glob_pattern)):
        rdr = DataStoreReader()
        rdr.open(str(p))
        for raw in rdr:
            rec = Record()
            rec.ParseFromString(raw)
            if rec.HasField("scalar"):
                sc = rec.scalar
                if sc.key.startswith(prefix):
                    series.setdefault(sc.key, []).append((int(sc.step), float(sc.value.number)))
    for k in series:
        series[k].sort(key=lambda t: t[0])
    return series



__all__ = [
    "REPO_ROOT", "FIG_DIR", "RES_DIR",
    "C_TEAL", "C_NAVY", "C_SLATE", "C_SLATE_LT", "C_AMBER", "C_CORAL",
    "_apply_pub_style", "_panel_tag", "_clean_grid", "_read_swan_curves",
    "csv", "json", "replace", "plt", "np",
    "track_day", "track_day_hybrid_bess", "TrafficRequest", "V2GEnv", "load_day",
    "run_episode", "train_cma_es", "train_de", "train_de_adaptive", "train_ga",
    "train_memetic_health_psode", "train_pso", "train_sa", "train_sa_cma_es_adaptive",
    "MambaSohObserver", "load_seq_sessions", "RuleBasedPolicy",
    "CausalAGCReserveMaxMILPPolicy", "RollingMILPPolicy", "generate_traffic_fleet",
]
