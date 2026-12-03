"""P1 电池实测标定文件、会话表与 387 芯多实验室数据集校验加载门禁。

严格校验文件字段与维度，并在加载会话表时将外部可观测特征（16 维 HI、循环序号）
与仅限离线评测用的实验室安时积分真值标签（label_soh_lab_ah）清晰分离。
"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ...core.paths import resolve_data_file, resolve_nature2024_dir
from .battery_spec import BatteryAgingSpec
from .cycle_and_calendar_aging import CalendarAgingLaw

# 会话 CSV 中不属于 16 维健康特征（HI）的元数据列
SESSION_METADATA_COLUMNS: frozenset[str] = frozenset({"cell", "cycle", "true_soh", "pred_soh"})

# Nature Communications 2024 (PINN4SOH) 四实验室子目录标准名
NATURE2024_LAB_FOLDERS: Dict[str, str] = {
    "HUST": "HUST data",
    "MIT": "MIT data",
    "TJU": "TJU data",
    "XJTU": "XJTU data",
}


def load_xjtu_cycle_aging_fit(
    path: Optional[str | Path] = None,
    base_spec: Optional[BatteryAgingSpec] = None,
) -> Tuple[BatteryAgingSpec, Dict[str, Any]]:
    """读取并校验 XJTU 24 芯 NMC 实测循环退化拟合文件 data/aging_fit.json。

    返回:
        (calibrated_aging_spec, raw_metadata_dict)
    """
    resolved = Path(path) if path is not None else resolve_data_file("aging_fit.json")
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if "aging_params" not in raw:
        raise ValueError(f"aging_fit.json 缺少 aging_params 字段: {resolved}")
    ap = raw["aging_params"]
    for key in ("k_low_pct_per_kwh", "k_mid_pct_per_kwh", "k_high_pct_per_kwh"):
        if key not in ap or float(ap[key]) <= 0.0:
            raise ValueError(f"aging_fit.json 字段 {key} 缺失或非正: {resolved}")

    spec = replace(
        base_spec or BatteryAgingSpec(),
        k_low=float(ap["k_low_pct_per_kwh"]),
        k_mid=float(ap["k_mid_pct_per_kwh"]),
        k_high=float(ap["k_high_pct_per_kwh"]),
    )
    return spec, raw


def load_stanford_calendar_aging_fit(
    chemistry: str = "NMC",
    age_days: float = 365.0,
    subgroup: Optional[str] = None,
    path: Optional[str | Path] = None,
) -> Tuple[CalendarAgingLaw, Dict[str, Any]]:
    """读取并校验 Stanford Joule 多化学体系日历老化拟合文件 data/calendar_aging_fit.json。"""
    resolved = Path(path) if path is not None else resolve_data_file("calendar_aging_fit.json")
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    for key in ("by_chemistry", "overall"):
        if key not in raw:
            raise ValueError(f"calendar_aging_fit.json 缺少 {key} 字段: {resolved}")
    law = CalendarAgingLaw(
        chemistry=chemistry,
        age_days=age_days,
        fit_path=resolved,
        subgroup=subgroup,
    )
    return law, raw


def load_pinn_soh_sessions(path: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    """读取并校验单循环 16 维 HI 会话表 data/pinn_sessions.csv。

    每条记录同时包含：
    - 可观测输入: cell, cycle, features (16 维 float 列表), feature_names；
    - 离线评测专用标签: label_soh_lab_ah（来自实验室完整放电安时积分，专用于离线评测对比）。
    """
    resolved = Path(path) if path is not None else resolve_data_file("pinn_sessions.csv")
    sessions: List[Dict[str, Any]] = []
    with open(resolved, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        feature_names = [k for k in fieldnames if k not in SESSION_METADATA_COLUMNS]
        if len(feature_names) != 16:
            raise ValueError(f"会话表必须恰好包含 16 列 HI 特征，当前为 {len(feature_names)} 列: {resolved}")
        for row in reader:
            soh_val = float(row["true_soh"])
            feats = [float(row[name]) for name in feature_names]
            if not np.all(np.isfinite(feats)) or not np.isfinite(soh_val):
                raise ValueError(f"会话表存在 NaN/Inf 数值: cell={row.get('cell')}, cycle={row.get('cycle')}")
            sessions.append({
                "cell": str(row["cell"]),
                "cycle": float(row["cycle"]),
                "features": feats,
                "feature_names": feature_names,
                "label_soh_lab_ah": soh_val,
            })
    if not sessions:
        raise ValueError(f"会话表为空: {resolved}")
    return sessions


def load_sequence_soh_sessions(path: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    """读取并校验多循环 HI 序列会话压缩包 data/mamba_seq_sessions.npz。"""
    resolved = Path(path) if path is not None else resolve_data_file("mamba_seq_sessions.npz")
    with np.load(resolved, allow_pickle=False) as d:
        for req in ("seq_features", "seq_cycles", "true_soh", "cells"):
            if req not in d.files:
                raise ValueError(f"mamba_seq_sessions.npz 缺少键 {req}: {resolved}")
        seq_features = np.asarray(d["seq_features"], dtype=np.float64)
        seq_cycles = np.asarray(d["seq_cycles"], dtype=np.float64)
        true_soh = np.asarray(d["true_soh"], dtype=np.float64)
        cells = d["cells"]

    if seq_features.ndim != 3 or seq_features.shape[2] != 16:
        raise ValueError(f"seq_features 形状必须为 (N, L, 16)，当前为 {seq_features.shape}")
    n_samples = int(true_soh.shape[0])
    if n_samples == 0:
        raise ValueError(f"序列会话为空: {resolved}")

    sessions: List[Dict[str, Any]] = []
    for i in range(n_samples):
        sf = seq_features[i].copy()
        sc = seq_cycles[i].copy()
        sessions.append({
            "cell": str(cells[i]),
            "cycle": float(sc[-1]),
            "features": sf[-1].tolist(),
            "seq_features": sf,
            "seq_cycles": sc,
            "label_soh_lab_ah": float(true_soh[i]),
        })
    return sessions


def inspect_nature2024_387_inventory(
    root_dir: Optional[str | Path] = None,
    require_available: bool = False,
) -> Dict[str, Any]:
    """清点 387 颗多实验室预处理电芯 CSV（HUST / MIT / TJU / XJTU）可用性与规模。

    在 Git worktree 中若未复制被 .gitignore 忽略的 data/nature2024/，
    自动通过 resolve_nature2024_dir() 只读定位同级主仓目录。
    """
    base = Path(root_dir) if root_dir is not None else resolve_nature2024_dir()
    if base is None or not base.is_dir():
        if require_available:
            raise FileNotFoundError("未找到 387 芯多实验室目录 data/nature2024/data（可设置环境变量 V2G_DATA_ROOT）")
        return {
            "available": False,
            "root_dir": None,
            "total_csv_files": 0,
            "by_lab": {},
        }

    by_lab: Dict[str, Dict[str, Any]] = {}
    total_files = 0
    for lab_key, folder_name in NATURE2024_LAB_FOLDERS.items():
        lab_dir = base / folder_name
        if lab_dir.is_dir():
            csv_files = sorted(lab_dir.rglob("*.csv"))
            by_lab[lab_key] = {
                "folder": str(lab_dir),
                "csv_count": len(csv_files),
                "sample_file": csv_files[0].name if csv_files else None,
            }
            total_files += len(csv_files)
        else:
            by_lab[lab_key] = {
                "folder": str(lab_dir),
                "csv_count": 0,
                "sample_file": None,
            }

    return {
        "available": total_files > 0,
        "root_dir": str(base),
        "total_csv_files": total_files,
        "by_lab": by_lab,
    }


# ----------------------------------------------------------------------
# 387 芯多实验室电芯序列读取（离线训练/评测数据门禁）
# ----------------------------------------------------------------------
# 16 维充电末段健康特征 HI 列名（Nature Communications 2024 / PINN4SOH 预处理表）
HI_FEATURE_NAMES: Tuple[str, ...] = (
    "voltage mean", "voltage std", "voltage kurtosis", "voltage skewness",
    "CC Q", "CC charge time", "voltage slope", "voltage entropy",
    "current mean", "current std", "current kurtosis", "current skewness",
    "CV Q", "CV charge time", "current slope", "current entropy",
)

# 各实验室电芯额定容量（Ah），用于把安时积分容量归一化为 SOH [实测拟合: 数据集说明]
NATURE2024_NOMINAL_AH: Dict[str, float] = {
    "HUST data": 1.1,
    "MIT data": 1.1,
    "TJU data": 3.0,
    "XJTU data": 2.0,
}


def load_nature2024_cells(
    max_cells_per_lab: Optional[int] = None,
    min_cycles: int = 20,
) -> Dict[str, Dict[str, Any]]:
    """读取 387 芯 HI 序列与容量标签。

    返回 {cell_name: {"hi": (n,16), "soh_lab_ah": (n,), "lab": 实验室目录名}}。
    soh_lab_ah 是实验室完整放电安时积分 / 额定容量，专用于离线训练监督与评测对比。
    """
    base = resolve_nature2024_dir()
    if base is None:
        raise FileNotFoundError("未找到 data/nature2024/data（可设置环境变量 V2G_DATA_ROOT）")
    cells: Dict[str, Dict[str, Any]] = {}
    per_lab_count: Dict[str, int] = {}
    for csv_path in sorted(base.rglob("*.csv")):
        lab = csv_path.relative_to(base).parts[0]
        if lab not in NATURE2024_NOMINAL_AH:
            continue
        if max_cells_per_lab is not None and per_lab_count.get(lab, 0) >= max_cells_per_lab:
            continue
        rows, caps = [], []
        with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                try:
                    rows.append([float(row[k]) for k in HI_FEATURE_NAMES])
                    caps.append(float(row["capacity"]))
                except (ValueError, KeyError):
                    continue
        if len(caps) < min_cycles:
            continue
        x = np.asarray(rows, dtype=np.float64)
        for j in range(x.shape[1]):  # 异常数值统一用该列有限值中位数填充
            col = x[:, j]
            finite = np.isfinite(col)
            col[~finite] = float(np.median(col[finite])) if finite.any() else 0.0
        name = str(csv_path.relative_to(base).with_suffix("")).replace("\\", "/")
        cells[name] = {
            "hi": x,
            "soh_lab_ah": np.asarray(caps, dtype=np.float64) / NATURE2024_NOMINAL_AH[lab],
            "lab": lab,
        }
        per_lab_count[lab] = per_lab_count.get(lab, 0) + 1
    if not cells:
        raise ValueError("387 芯目录存在但未读到任何有效电芯")
    return cells


def split_cells_stratified(
    cells: Dict[str, Dict[str, Any]],
    holdout_lab: Optional[str] = None,
) -> Tuple[List[str], List[str], List[str]]:
    """按电芯分层划分 (train, val, test)，防止同电芯循环泄漏。

    holdout_lab 为 None 时：每个实验室内按字典序每隔 5 个样本取 1 个为 test，
    余下再每 5 个取 1 个为 val；
    holdout_lab 不为 None：该实验室全部电芯为 test（留一实验室零样本迁移），其余分 train/val。
    """
    by_lab: Dict[str, List[str]] = {}
    for name, c in cells.items():
        by_lab.setdefault(c["lab"], []).append(name)
    train, val, test = [], [], []
    for lab in sorted(by_lab):
        names = sorted(by_lab[lab])
        if holdout_lab is not None and lab == holdout_lab:
            test += names
            continue
        rest = []
        for i, n in enumerate(names):
            if holdout_lab is None and i % 5 == 0:
                test.append(n)
            else:
                rest.append(n)
        for i, n in enumerate(rest):
            (val if i % 5 == 0 else train).append(n)
    return sorted(train), sorted(val), sorted(test)
