"""P1 实车局部充电多模态特征提取与车联网传感故障统计模块（无 OCV 表依赖）。

参照 Liu et al., Nature Communications 2025（10.1038/s41467-025-56485-7）：
从 10 秒采样的 GB/T 32960 实车充电遥测报文中清洗异常帧，提取三类模态特征：
1. 2D 串联电芯压差纹理图 (1, n_cells, grid_len)：保留模组木桶效应与单体不一致性；
2. 1D 局部压窗序列 (2, grid_len)：[局部累积安时 Q(V), 探针均温 T(V)]；
3. 15 维标量点特征向量：对齐 Fig 3(f) 定义（里程、温度、Q/dV 统计与电流极值）。
全过程不依赖车企保密 OCV 查表或车载 BMS 漂移 SOC，直接以固定压窗安时积分输出可观测健康代理。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


POINT_15_NAMES: Tuple[str, ...] = (
    "mileage",
    "ave_Tem",
    "mean_Q",
    "median_Q",
    "std_Q",
    "delta_Q",
    "mean_dV",
    "median_dV",
    "std_dV",
    "delta_dV",
    "mean_current",
    "max_current",
    "cha_end_v",
    "t_min",
    "t_min_mean",
)


@dataclass
class FieldChargingSegment:
    """单次实车局部充电提取的多模态健康特征与物理容量标签样本。"""

    segment_id: str
    odometer_km: float
    map_2d: np.ndarray        # (1, n_cells, grid_len), float32
    seq_1d: np.ndarray        # (2, grid_len): [Q_partial(V), T_mean(V)], float32
    point_15: np.ndarray      # (15,), float32
    cell_spread_v: float      # 95% 分位单体极差 max(V_cell) - min(V_cell) (V)
    q_full_ah: float          # 无 OCV 完整目标电压窗安时积分容量 (Ah)
    soc_start: float          # 车载 BMS 上报起始 SOC（仅作对比审计，不参与标签计算）
    soc_end: float            # 车载 BMS 上报结束 SOC


def _parse_tilde_vector(raw: Any, expected_len: Optional[int], lo: float, hi: float) -> Optional[np.ndarray]:
    """安全解析国标 '~' 分隔数值串，自动过滤诸如 '\\24\\"' 的脏报文。"""
    try:
        vals = [float(tok.strip('\\" \t')) for tok in str(raw).split("~")]
    except ValueError:
        return None
    if expected_len is not None and len(vals) != expected_len:
        return None
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float32)
    if np.any(~np.isfinite(arr)) or np.any(arr < lo) or np.any(arr > hi):
        return None
    return arr


def extract_segments_from_dataframe(
    df: pd.DataFrame,
    *,
    file_tag: str = "ev_0",
    v_lo: float = 3.85,
    v_mid: float = 3.98,
    v_hi: float = 4.05,
    n_cells: int = 96,
    grid_len: int = 64,
    max_dt_s: float = 60.0,
    min_seg_frames: int = 35,
    q_bounds_ah: Tuple[float, float] = (20.0, 45.0),
) -> List[FieldChargingSegment]:
    """从单个实车遥测 DataFrame 中切分并构建严格无标签泄漏的局充多模态样本。

    观测模态严格截断在前半段局部充电窗 [v_lo, v_mid]，目标容量则在全窗 [v_lo, v_hi] 积分。
    """
    if df.empty:
        return []

    v_grid = np.linspace(float(v_lo), float(v_mid), int(grid_len), dtype=np.float64)
    valid = (
        (df["chargestatus"] == 1)
        & (df["totalcurrent"] > -500.0)
        & (df["totalcurrent"] < -1.0)
        & (df["minvoltagebattery"] > 2.8)
        & (df["maxvoltagebattery"] < 4.4)
    )
    dt_all = df["terminaltime"].diff().fillna(10.0)
    new_seg = (~valid) | (~valid.shift(fill_value=False)) | (dt_all <= 0.0) | (dt_all > max_dt_s)
    seg_ids = new_seg.cumsum()

    segments: List[FieldChargingSegment] = []
    for gid, g in df[valid].groupby(seg_ids[valid]):
        if len(g) < min_seg_frames:
            continue
        v_avg = 0.5 * (g["minvoltagebattery"].values + g["maxvoltagebattery"].values)
        if not (v_avg.min() <= v_lo and v_avg.max() >= v_hi):
            continue

        idx_lo = int(np.argmax(v_avg >= v_lo))
        idx_mid = int(np.argmax(v_avg >= v_mid))
        idx_hi = int(np.argmax(v_avg >= v_hi))
        if not (idx_mid > idx_lo + 8 and idx_hi > idx_mid + 4):
            continue

        dt = np.diff(g["terminaltime"].values)
        i_mid = -0.5 * (g["totalcurrent"].values[:-1] + g["totalcurrent"].values[1:])
        q_cum = np.concatenate([[0.0], np.cumsum(i_mid * dt) / 3600.0])
        q_full = float(q_cum[idx_hi] - q_cum[idx_lo])
        if q_full < q_bounds_ah[0] or q_full > q_bounds_ah[1]:
            continue

        # 严格只截取前半段局部充电观测 [v_lo, v_mid] 构建输入特征
        g_part = g.iloc[idx_lo : idx_mid + 1]
        v_p = v_avg[idx_lo : idx_mid + 1]
        q_p = q_cum[idx_lo : idx_mid + 1] - q_cum[idx_lo]
        i_p = -g_part["totalcurrent"].values
        t_p = 0.5 * (g_part["mintemperaturevalue"].values + g_part["maxtemperaturevalue"].values)

        v_mono = np.maximum.accumulate(v_p) + np.linspace(0.0, 1e-6, len(v_p))
        q_1d = np.interp(v_grid, v_mono, q_p).astype(np.float32)
        t_1d = np.interp(v_grid, v_mono, t_p).astype(np.float32)

        # 解析 96 节单体电压构建 2D 压差图与木桶效应极差指标
        rows_cells: List[np.ndarray] = []
        valid_cell_mask: List[bool] = []
        for s in g_part["batteryvoltage"].values:
            arr = _parse_tilde_vector(s, n_cells, 2.5, 4.5)
            if arr is not None:
                rows_cells.append(arr)
                valid_cell_mask.append(True)
            else:
                valid_cell_mask.append(False)
        if len(rows_cells) < 8:
            continue

        cell_mat = np.stack(rows_cells, axis=0)  # (T_ok, n_cells)
        v_mono_cell = v_mono[np.asarray(valid_cell_mask, dtype=bool)]
        cell_dev = cell_mat - np.median(cell_mat, axis=1, keepdims=True)
        map_2d = np.vstack(
            [np.interp(v_grid, v_mono_cell, cell_dev[:, c]) for c in range(n_cells)]
        ).astype(np.float32)[None, :, :]
        spread_series = cell_mat.max(axis=1) - cell_mat.min(axis=1)
        cell_spread_v = float(np.percentile(spread_series, 95))

        # 解析 32 路探针温度构建 Fig 3(f) 对齐的 15 维点特征
        probe_mins: List[float] = []
        for s in g_part["probetemperatures"].values:
            arr_t = _parse_tilde_vector(s, None, -40.0, 85.0)
            if arr_t is not None:
                probe_mins.append(float(arr_t.min()))
        t_min_val = float(min(probe_mins)) if probe_mins else float(g_part["mintemperaturevalue"].min())
        t_min_mean = float(np.mean(probe_mins)) if probe_mins else float(g_part["mintemperaturevalue"].mean())

        dv = np.diff(v_mono)
        pts = np.array([
            float(g_part["totalodometer"].iloc[0]),
            float(t_p.mean()),
            float(q_1d.mean()),
            float(np.median(q_1d)),
            float(q_1d.std()),
            float(q_1d[-1] - q_1d[0]),
            float(dv.mean()) if len(dv) > 0 else 0.0,
            float(np.median(dv)) if len(dv) > 0 else 0.0,
            float(dv.std()) if len(dv) > 0 else 0.0,
            float(v_p[-1] - v_p[0]),
            float(i_p.mean()),
            float(i_p.max()),
            float(v_p[-1]),
            t_min_val,
            t_min_mean,
        ], dtype=np.float32)

        soc_vals = np.clip(g["soc"].values.astype(np.float64), 0.0, 100.0)
        segments.append(
            FieldChargingSegment(
                segment_id=f"{file_tag}_seg{int(gid)}",
                odometer_km=float(g_part["totalodometer"].iloc[0]),
                map_2d=map_2d,
                seq_1d=np.stack([q_1d, t_1d], axis=0).astype(np.float32),
                point_15=pts,
                cell_spread_v=cell_spread_v,
                q_full_ah=q_full,
                soc_start=float(soc_vals[idx_lo]),
                soc_end=float(soc_vals[idx_hi]),
            )
        )
    return segments


def extract_field_charging_segments(
    csv_dir: str | Path,
    *,
    v_lo: float = 3.85,
    v_mid: float = 3.98,
    v_hi: float = 4.05,
    n_cells: int = 96,
    grid_len: int = 64,
) -> List[FieldChargingSegment]:
    """扫描目录下全部实车分卷 CSV，提取有序多模态局充样本列表。"""
    base = Path(csv_dir)
    usecols = [
        "terminaltime", "soc", "totalodometer", "chargestatus", "totalvoltage",
        "totalcurrent", "minvoltagebattery", "maxvoltagebattery",
        "mintemperaturevalue", "maxtemperaturevalue", "batteryvoltage", "probetemperatures",
    ]
    all_segments: List[FieldChargingSegment] = []
    for csv_path in sorted(base.glob("*.csv")):
        df = pd.read_csv(csv_path, usecols=usecols)
        all_segments.extend(
            extract_segments_from_dataframe(
                df,
                file_tag=csv_path.stem,
                v_lo=v_lo,
                v_mid=v_mid,
                v_hi=v_hi,
                n_cells=n_cells,
                grid_len=grid_len,
            )
        )
    all_segments.sort(key=lambda s: s.odometer_km)
    return all_segments


def summarize_field_telemetry_faults(csv_dir: str | Path) -> Dict[str, Any]:
    """实测统计实车报文通信黑洞、跳码脏帧、单体极差与局充起止 SOC 特征。"""
    base = Path(csv_dir)
    usecols = [
        "terminaltime", "soc", "chargestatus", "totalvoltage",
        "totalcurrent", "minvoltagebattery", "maxvoltagebattery",
    ]
    total_rows = 0
    chg_rows = 0
    sentinel_i_rows = 0
    zero_v_rows = 0
    invalid_soc_rows = 0
    chg_blackout_gaps = 0
    chg_spreads: List[np.ndarray] = []
    partial_soc_spans: List[Tuple[float, float]] = []

    for csv_path in sorted(base.glob("*.csv")):
        df = pd.read_csv(csv_path, usecols=usecols)
        n = len(df)
        total_rows += n
        sentinel_i_rows += int((df["totalcurrent"] <= -500.0).sum())
        zero_v_rows += int((df["totalvoltage"] <= 0.1).sum())
        invalid_soc_rows += int((df["soc"] > 100.0).sum())

        chg_mask = (
            (df["chargestatus"] == 1)
            & (df["totalcurrent"] > -500.0)
            & (df["totalcurrent"] < -1.0)
            & (df["minvoltagebattery"] > 2.8)
            & (df["maxvoltagebattery"] < 4.4)
        )
        chg_rows += int(chg_mask.sum())
        dt = df["terminaltime"].diff().fillna(10.0)
        chg_blackout_gaps += int((chg_mask & ((dt > 60.0) | (dt <= 0.0))).sum())
        spread = (df.loc[chg_mask, "maxvoltagebattery"] - df.loc[chg_mask, "minvoltagebattery"]).values
        if len(spread) > 0:
            chg_spreads.append(spread.astype(np.float64))

        seg_id = ((~chg_mask) | (~chg_mask.shift(fill_value=False)) | (dt > 60.0) | (dt <= 0.0)).cumsum()
        for _, g in df[chg_mask].groupby(seg_id[chg_mask]):
            if len(g) >= 20:
                s0 = float(np.clip(g["soc"].iloc[0], 0.0, 100.0))
                s1 = float(np.clip(g["soc"].iloc[-1], 0.0, 100.0))
                if s1 - s0 >= 10.0:
                    partial_soc_spans.append((s0, s1))

    all_sp = np.concatenate(chg_spreads) if chg_spreads else np.zeros(1, dtype=np.float64)
    spans_arr = np.asarray(partial_soc_spans, dtype=np.float64) if partial_soc_spans else np.zeros((1, 2))
    return {
        "total_frames": int(total_rows),
        "charging_valid_frames": int(chg_rows),
        "sentinel_current_rate": float(sentinel_i_rows / max(1, total_rows)),
        "zero_voltage_rate": float(zero_v_rows / max(1, total_rows)),
        "invalid_soc_rate": float(invalid_soc_rows / max(1, total_rows)),
        "charging_blackout_gap_rate": float(chg_blackout_gaps / max(1, chg_rows)),
        "cell_spread_v_mean": float(np.mean(all_sp)),
        "cell_spread_v_p50": float(np.percentile(all_sp, 50)),
        "cell_spread_v_p95": float(np.percentile(all_sp, 95)),
        "partial_charge_count": int(len(partial_soc_spans)),
        "partial_soc_start_mean": float(np.mean(spans_arr[:, 0])),
        "partial_soc_end_mean": float(np.mean(spans_arr[:, 1])),
        "partial_dsoc_mean": float(np.mean(spans_arr[:, 1] - spans_arr[:, 0])),
    }
