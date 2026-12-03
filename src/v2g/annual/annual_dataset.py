"""全年（365 天）深圳车–算–网耦合数据集加载器与跨规模适配器。

负责读取 `data/annual_365d_zea.npz` 与 `data/annual_365d_manifest.json`，
校验数值合法性，并支持按区域数 Z ∈ {4, 6, 8, 10, 15, 20} 自动匹配各区数据维度。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..core.paths import DATA_DIR
from ..edge_service.zea_workload import ZEAConfig, build_scaled_zea_configs

# 四季编号到英文名称映射（用于实验分季汇总与图表标注）
SEASON_NAMES = {0: "Spring", 1: "Summer", 2: "Autumn", 3: "Winter"}


@dataclass
class AnnualDataset:
    """经完整性校验的全年 365 天耦合运行数据集。"""

    ev_arrival_kwh: np.ndarray            # (D, 24, Z) 各区每小时新到达 EV 充电需求（kWh）
    fdl_arrival_unit: np.ndarray          # (D, 24, Z) 固定即时边缘任务 FDL 到达量（unit/h）
    bdl_arrival_unit: np.ndarray          # (D, 24, Z) 可延迟批处理任务 BDL 到达量（unit/h）
    idl_arrival_unit: np.ndarray          # (D, 24, Z) 可迁移交互任务 IDL 到达量（unit/h）
    feeder_load_mult: np.ndarray          # (D, 24)    馈线常规背景负荷倍率
    zonal_bg_load_kw: np.ndarray          # (D, 24, Z) 各区共享配变内的常规背景负荷（kW）
    buy_price_cny_kwh: np.ndarray         # (D, 24)    购电电价（CNY/kWh）
    sell_price_cny_kwh: np.ndarray        # (D, 24)    V2G 售电电价（CNY/kWh）
    ambient_temp_c: np.ndarray            # (D, 24)    深圳逐小时环境气温（°C）
    ghi_wm2: np.ndarray                   # (D, 24)    逐小时太阳总辐照度（W/m^2）
    pv_output_kw: np.ndarray              # (D, 24)    馈线分布式光伏出力（kW）
    ev_forecast_kwh: np.ndarray           # (D, 24, Z) 日前 EV 充电需求预测（严格因果）
    fdl_forecast_unit: np.ndarray         # (D, 24, Z) 日前 FDL 到达量预测
    bdl_forecast_unit: np.ndarray         # (D, 24, Z) 日前 BDL 到达量预测
    idl_forecast_unit: np.ndarray         # (D, 24, Z) 日前 IDL 到达量预测
    feeder_load_forecast: np.ndarray      # (D, 24)    日前背景负荷倍率预测
    is_native_urbanev_day: np.ndarray     # (D,) bool  是否属于原生 181 天 UrbanEV 实测窗口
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
    npz_path: Optional[Path] = None,
) -> AnnualDataset:
    """加载全年 365 天数据集，并根据目标区域数 Z 自动做空间切片或等比例扩展。"""
    data_file = npz_path or (DATA_DIR / "annual_365d_zea.npz")
    manifest_file = DATA_DIR / "annual_365d_manifest.json"
    if not data_file.exists():
        raise FileNotFoundError(
            f"缺少全年数据集文件 {data_file}，请先执行 `python scripts/build_annual_365d_data.py`。"
        )

    raw_npz = np.load(data_file)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.exists() else {}
    zeas = build_scaled_zea_configs(n_zones, v2g_power_ratio=v2g_power_ratio)

    def _adapt_zone_axis(arr: np.ndarray) -> np.ndarray:
        """将原始 10 区张量 (D, 24, 10) 适配到指定区域数 Z。"""
        if n_zones == 10:
            return arr.astype(float).copy()
        if n_zones < 10:
            preset_idxs = {4: [0, 2, 5, 8], 6: [0, 2, 4, 5, 7, 9], 8: [0, 1, 2, 4, 5, 6, 8, 9]}
            chosen = preset_idxs.get(n_zones, np.linspace(0, 9, n_zones, dtype=int).tolist())
            return arr[:, :, chosen].astype(float).copy()
        # Z > 10 时按 10/Z 等比例缩放单区需求，保证总负荷与馈线容量匹配
        cap_scale = 10.0 / float(n_zones)
        tiled = [arr[:, :, k % 10] * cap_scale for k in range(n_zones)]
        return np.stack(tiled, axis=2).astype(float)

    dataset = AnnualDataset(
        ev_arrival_kwh=_adapt_zone_axis(raw_npz["ev_arr_kwh"]),
        fdl_arrival_unit=_adapt_zone_axis(raw_npz["a_fdl"]),
        bdl_arrival_unit=_adapt_zone_axis(raw_npz["a_bdl"]),
        idl_arrival_unit=_adapt_zone_axis(raw_npz["a_idl"]),
        feeder_load_mult=raw_npz["load_mult"].astype(float).copy(),
        zonal_bg_load_kw=_adapt_zone_axis(raw_npz["p_bg_zea"]),
        buy_price_cny_kwh=raw_npz["price_buy"].astype(float).copy(),
        sell_price_cny_kwh=raw_npz["price_sell"].astype(float).copy(),
        ambient_temp_c=raw_npz["temp_c"].astype(float).copy(),
        ghi_wm2=raw_npz["ghi_wm2"].astype(float).copy(),
        pv_output_kw=raw_npz["pv_kw"].astype(float).copy(),
        ev_forecast_kwh=_adapt_zone_axis(raw_npz["ev_fc"]),
        fdl_forecast_unit=_adapt_zone_axis(raw_npz["fdl_fc"]),
        bdl_forecast_unit=_adapt_zone_axis(raw_npz["bdl_fc"]),
        idl_forecast_unit=_adapt_zone_axis(raw_npz["idl_fc"]),
        feeder_load_forecast=raw_npz["lm_fc"].astype(float).copy(),
        is_native_urbanev_day=raw_npz["is_native_urbanev_day"].astype(bool).copy(),
        season_id=raw_npz["season_id"].astype(int).copy(),
        zeas=zeas,
        manifest=manifest,
    )

    # 强制校验所有核心输入列不含 NaN 或 Inf
    for field_name in (
        "ev_arrival_kwh",
        "fdl_arrival_unit",
        "bdl_arrival_unit",
        "idl_arrival_unit",
        "feeder_load_mult",
        "buy_price_cny_kwh",
        "ambient_temp_c",
    ):
        values = getattr(dataset, field_name)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"全年数据集字段 '{field_name}' 存在非有限数值（NaN/Inf）。")
    return dataset
