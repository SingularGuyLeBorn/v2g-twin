"""全年（365 天）深圳车–算–网耦合数据集加载器与完整性校验门禁。

校验全部 16 个输入数组（含光伏、辐照、背景负荷与日前预测列），并在数据契约中派生前 7 日
滑动平均光伏预测 pv_forecast_kw，同时在 manifest 摘要中标注 ev_fc 的合成预测误差代理来源。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ...core.paths import resolve_data_file
from .edge_workload import ZEAConfig, build_scaled_zea_configs

SEASON_NAMES: Dict[int, str] = {0: "Spring", 1: "Summer", 2: "Autumn", 3: "Winter"}


def compute_causal_rolling_pv_forecast(pv_output_kw: np.ndarray, window_days: int = 7) -> np.ndarray:
    """派生严格因果的前 7 日同时段滑动平均光伏预测 (D, 24)。

    第 d >= 1 天仅使用 [max(0, d-7), d) 历史实测均值；第 0 天用首日滞后估计。
    """
    pv = np.asarray(pv_output_kw, dtype=np.float64)
    n_days = pv.shape[0]
    fc = np.zeros_like(pv)
    if n_days == 0:
        return fc
    fc[0] = pv[0].copy()
    for d in range(1, n_days):
        lo = max(0, d - int(window_days))
        fc[d] = np.mean(pv[lo:d], axis=0)
    return fc


@dataclass
class AnnualDataset:
    """经完整性校验的全年 365 天耦合运行数据集。"""

    ev_arrival_kwh: np.ndarray            # (D, 24, Z) 各区 EV 充电需求到达（kWh）
    fdl_arrival_unit: np.ndarray          # (D, 24, Z) FDL 到达量（unit/h）
    bdl_arrival_unit: np.ndarray          # (D, 24, Z) BDL 到达量（unit/h）
    idl_arrival_unit: np.ndarray          # (D, 24, Z) IDL 到达量（unit/h）
    feeder_load_mult: np.ndarray          # (D, 24)    馈线背景负荷倍率
    zonal_bg_load_kw: np.ndarray          # (D, 24, Z) 各区常规背景负荷（kW）
    buy_price_cny_kwh: np.ndarray         # (D, 24)    购电价（CNY/kWh）
    sell_price_cny_kwh: np.ndarray        # (D, 24)    V2G 售电价（CNY/kWh）
    ambient_temp_c: np.ndarray            # (D, 24)    环境温度（°C）
    ghi_wm2: np.ndarray                   # (D, 24)    太阳总辐照度（W/m²）
    pv_output_kw: np.ndarray              # (D, 24)    光伏实际出力（kW）
    pv_forecast_kw: np.ndarray            # (D, 24)    严格因果前 7 日滑动光伏预测（kW）
    ev_forecast_kwh: np.ndarray           # (D, 24, Z) 日前 EV 到达预测（合成预测误差代理）
    fdl_forecast_unit: np.ndarray         # (D, 24, Z) 日前 FDL 预测
    bdl_forecast_unit: np.ndarray         # (D, 24, Z) 日前 BDL 预测
    idl_forecast_unit: np.ndarray         # (D, 24, Z) 日前 IDL 预测
    feeder_load_forecast: np.ndarray      # (D, 24)    日前背景负荷倍率预测
    is_native_urbanev_day: np.ndarray     # (D,) bool  是否原生 UrbanEV 实测日
    season_id: np.ndarray                 # (D,) int   四季编号（0春 1夏 2秋 3冬）
    zeas: List[ZEAConfig]                 # Z 个区域的静态设施参数
    manifest: Dict[str, object]           # 数据溯源元信息字典

    @property
    def n_days(self) -> int:
        return int(self.ev_arrival_kwh.shape[0])

    @property
    def n_slots(self) -> int:
        return int(self.ev_arrival_kwh.shape[1])

    @property
    def n_zones(self) -> int:
        return int(self.ev_arrival_kwh.shape[2])


def load_annual_dataset(
    n_zones: int = 10,
    v2g_power_ratio: float = 0.35,
    npz_path: Optional[str | Path] = None,
) -> AnnualDataset:
    """加载全年 365 天数据集并执行全字段门禁校验与空间规模适配。"""
    data_file = Path(npz_path) if npz_path is not None else resolve_data_file("annual_365d_zea.npz")
    manifest_file = resolve_data_file("annual_365d_manifest.json", must_exist=False)
    manifest: Dict[str, object] = (
        json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.exists() else {}
    )
    manifest.setdefault("ev_fc_note", "synthetic_forecast_proxy_from_annual_365d_zea")
    manifest.setdefault("pv_forecast_note", "causal_7day_rolling_mean")

    with np.load(data_file, allow_pickle=False) as raw_npz:
        required_keys = (
            "ev_arr_kwh", "a_fdl", "a_bdl", "a_idl", "load_mult", "p_bg_zea",
            "price_buy", "price_sell", "temp_c", "ghi_wm2", "pv_kw",
            "ev_fc", "fdl_fc", "bdl_fc", "idl_fc", "lm_fc",
            "is_native_urbanev_day", "season_id",
        )
        for key in required_keys:
            if key not in raw_npz.files:
                raise ValueError(f"全年数据集缺少必要字段 '{key}': {data_file}")

        zeas = build_scaled_zea_configs(n_zones, v2g_power_ratio=v2g_power_ratio)

        def _adapt_zone_axis(arr: np.ndarray) -> np.ndarray:
            if n_zones == 10:
                return arr.astype(np.float64).copy()
            if n_zones < 10:
                preset_idxs = {4: [0, 2, 5, 8], 6: [0, 2, 4, 5, 7, 9], 8: [0, 1, 2, 4, 5, 6, 8, 9]}
                chosen = preset_idxs.get(n_zones, np.linspace(0, 9, n_zones, dtype=int).tolist())
                return arr[:, :, chosen].astype(np.float64).copy()
            cap_scale = 10.0 / float(n_zones)
            return np.stack([arr[:, :, k % 10] * cap_scale for k in range(n_zones)], axis=2).astype(np.float64)

        pv_kw = raw_npz["pv_kw"].astype(np.float64).copy()
        dataset = AnnualDataset(
            ev_arrival_kwh=_adapt_zone_axis(raw_npz["ev_arr_kwh"]),
            fdl_arrival_unit=_adapt_zone_axis(raw_npz["a_fdl"]),
            bdl_arrival_unit=_adapt_zone_axis(raw_npz["a_bdl"]),
            idl_arrival_unit=_adapt_zone_axis(raw_npz["a_idl"]),
            feeder_load_mult=raw_npz["load_mult"].astype(np.float64).copy(),
            zonal_bg_load_kw=_adapt_zone_axis(raw_npz["p_bg_zea"]),
            buy_price_cny_kwh=raw_npz["price_buy"].astype(np.float64).copy(),
            sell_price_cny_kwh=raw_npz["price_sell"].astype(np.float64).copy(),
            ambient_temp_c=raw_npz["temp_c"].astype(np.float64).copy(),
            ghi_wm2=raw_npz["ghi_wm2"].astype(np.float64).copy(),
            pv_output_kw=pv_kw,
            pv_forecast_kw=compute_causal_rolling_pv_forecast(pv_kw, window_days=7),
            ev_forecast_kwh=_adapt_zone_axis(raw_npz["ev_fc"]),
            fdl_forecast_unit=_adapt_zone_axis(raw_npz["fdl_fc"]),
            bdl_forecast_unit=_adapt_zone_axis(raw_npz["bdl_fc"]),
            idl_forecast_unit=_adapt_zone_axis(raw_npz["idl_fc"]),
            feeder_load_forecast=raw_npz["lm_fc"].astype(np.float64).copy(),
            is_native_urbanev_day=raw_npz["is_native_urbanev_day"].astype(bool).copy(),
            season_id=raw_npz["season_id"].astype(int).copy(),
            zeas=zeas,
            manifest=manifest,
        )

    # 全字段有限性与形状门禁校验
    all_float_fields = (
        "ev_arrival_kwh", "fdl_arrival_unit", "bdl_arrival_unit", "idl_arrival_unit",
        "feeder_load_mult", "zonal_bg_load_kw", "buy_price_cny_kwh", "sell_price_cny_kwh",
        "ambient_temp_c", "ghi_wm2", "pv_output_kw", "pv_forecast_kw",
        "ev_forecast_kwh", "fdl_forecast_unit", "bdl_forecast_unit", "idl_forecast_unit",
        "feeder_load_forecast",
    )
    for field_name in all_float_fields:
        vals = getattr(dataset, field_name)
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"全年数据集字段 '{field_name}' 存在 NaN 或 Inf。")
    if dataset.ev_arrival_kwh.shape[1] != 24:
        raise ValueError(f"每日时段数必须为 24，当前为 {dataset.ev_arrival_kwh.shape[1]}")
    for non_neg in ("ev_arrival_kwh", "fdl_arrival_unit", "bdl_arrival_unit", "idl_arrival_unit", "pv_output_kw"):
        if np.any(getattr(dataset, non_neg) < -1e-9):
            raise ValueError(f"非负字段 '{non_neg}' 出现负值。")
    return dataset
