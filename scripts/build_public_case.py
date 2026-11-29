"""从公开数据生成白天的公共算例：OPSD 负荷/电价、Open-Meteo 气象、ST-EVCDP 到达。

原始数据不在仓库内。下载方式：
- OPSD 30 min: https://data.open-power-system-data.org/time_series/2020-10-06/time_series_30min_singleindex.csv
- Open-Meteo: 见 data_raw/public/openmeteo_dublin_20150615.json
- ST-EVCDP: git clone https://gitcode.com/gh_mirrors/st/ST-EVCDP
路径默认在仓库上一级的 data_raw/；可用 --raw-root 指定。

生成：data/day_public.csv、data/fleet_public.csv。
运行：python scripts/build_public_case.py
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW = REPO_ROOT.parent / "data_raw"
DATE = "2015-06-15"
EUR_CNY = 7.0


def parse_args():
    """解析数据源与输出目录参数。"""
    parser = argparse.ArgumentParser(description="生成公开数据算例")
    parser.add_argument("--raw-root", default=str(DEFAULT_RAW))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "data"))
    return parser.parse_args()


def load_opsd(raw_root):
    """读取 Open Power System Data 时间序列。"""
    path = Path(raw_root) / "public" / "opsd_30min.csv"
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = [r for r in reader if r["cet_cest_timestamp"].startswith(DATE)]
    if len(rows) != 48:
        raise ValueError("OPSD 当天应有 48 个 30 min 点，实际 %d" % len(rows))

    def values(name):
        """提取指定列的数值数组。"""
        out = []
        for r in rows:
            v = r[name]
            out.append(float(v) if v not in ("", None) else np.nan)
        arr = np.array(out, dtype=float)
        if np.isnan(arr).any():
            idx = np.arange(len(arr))
            good = ~np.isnan(arr)
            arr = np.interp(idx, idx[good], arr[good])
        return arr

    load = values("IE_sem_load_actual_entsoe_transparency")
    price = values("IE_sem_price_day_ahead")
    return load, price


def load_weather(raw_root):
    """读取 Open-Meteo 天气 JSON。"""
    path = Path(raw_root) / "public" / "openmeteo_dublin_20150615.json"
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    temp = np.array(data["hourly"]["temperature_2m"], dtype=float)
    ghi = np.array(data["hourly"]["shortwave_radiation"], dtype=float)
    return np.repeat(temp, 4), np.repeat(ghi, 4)


def load_arrival_weights(raw_root):
    """ST-EVCDP 2022-06-20 的 15 min 到达增量，限制在 08:00-16:00。"""
    path = Path(raw_root) / "ST-EVCDP" / "datasets" / "occupancy.csv"
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = []
        for i, row in enumerate(reader):
            if 288 <= i < 576:
                rows.append([float(x) for x in row[1:]])
    occ = np.sum(np.array(rows), axis=1)  # 288 个 5 min 点
    inc = np.maximum(0.0, np.diff(occ, prepend=occ[0]))
    inc15 = inc.reshape(96, 3).sum(axis=1)
    weights = np.zeros(96)
    weights[32:65] = inc15[32:65]
    if weights.sum() <= 0.0:
        weights[32:65] = 1.0
    return weights / weights.sum()


def build_day(load, price, temp, ghi, out_dir):
    """合成公开日曲线 day_public.csv。"""
    load15 = np.repeat(load, 2)
    price15 = np.repeat(price, 2)
    lo, hi = float(load15.min()), float(load15.max())
    load_mult = 0.4 + 0.2 * (load15 - lo) / max(hi - lo, 1e-9)
    price_buy = np.clip(price15 * EUR_CNY / 1000.0, 0.01, 5.0)
    pv_kw = 80.0 * np.maximum(0.0, ghi) / 1000.0 * 0.85
    agc = 0.6 * np.sin(2.0 * np.pi * np.arange(96) / 24.0)
    path = Path(out_dir) / "day_public.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "step", "hour", "load_mult", "pv_kw", "temp_c",
            "price_buy", "price_sell", "reserve_price", "agc",
        ])
        for k in range(96):
            writer.writerow([
                k, round(k * 0.25, 2), round(float(load_mult[k]), 6),
                round(float(pv_kw[k]), 6), round(float(temp[k]), 4),
                round(float(price_buy[k]), 6),
                round(float(0.8 * price_buy[k]), 6), 0.2,
                round(float(agc[k]), 6),
            ])
    return path


def build_days_30d(raw_root, out_dir):
    """30 天公开日曲线：OPSD IE 负荷/电价 + Open-Meteo Dublin 气象。"""
    import datetime as dt

    opsd = Path(raw_root) / "public" / "opsd_30min.csv"
    with open(opsd, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = [r for r in reader if r["cet_cest_timestamp"][:7] == "2015-06"]
    by_day = {}
    for r in rows:
        day = r["cet_cest_timestamp"][:10]
        by_day.setdefault(day, []).append(r)
    days = sorted(by_day)
    if len(days) != 30:
        raise ValueError("OPSD 六月应有 30 天，实际 %d" % len(days))

    weather = json.load(open(
        Path(raw_root) / "public" / "openmeteo_dublin_201506.json",
        encoding="utf-8",
    ))
    temp_h = np.array(weather["hourly"]["temperature_2m"], dtype=float)
    ghi_h = np.array(weather["hourly"]["shortwave_radiation"], dtype=float)

    def values(day_rows, name):
        """提取 30 天矩阵的某日列。"""
        arr = np.array([
            float(r[name]) if r[name] not in ("", None) else np.nan
            for r in day_rows
        ])
        if np.isnan(arr).any():
            idx = np.arange(len(arr))
            good = ~np.isnan(arr)
            arr = np.interp(idx, idx[good], arr[good])
        return arr

    loads = []
    prices = []
    for day in days:
        loads.append(values(by_day[day], "IE_sem_load_actual_entsoe_transparency"))
        prices.append(values(by_day[day], "IE_sem_price_day_ahead"))
    all_load = np.concatenate(loads)
    lo, hi = float(all_load.min()), float(all_load.max())

    path = Path(out_dir) / "days_public_30d.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "day", "step", "hour", "load_mult", "pv_kw", "temp_c",
            "price_buy", "price_sell", "reserve_price", "agc",
        ])
        for d, day in enumerate(days):
            load15 = np.repeat(loads[d], 2)
            price15 = np.repeat(prices[d], 2)
            load_mult = 0.4 + 0.2 * (load15 - lo) / max(hi - lo, 1e-9)
            price_buy = np.clip(price15 * EUR_CNY / 1000.0, 0.01, 5.0)
            temp = np.repeat(temp_h[d * 24:(d + 1) * 24], 4)
            ghi = np.repeat(ghi_h[d * 24:(d + 1) * 24], 4)
            pv_kw = 80.0 * np.maximum(0.0, ghi) / 1000.0 * 0.85
            agc = 0.6 * np.sin(2.0 * np.pi * np.arange(96) / 24.0)
            for k in range(96):
                writer.writerow([
                    d, k, round(k * 0.25, 2),
                    round(float(load_mult[k]), 6),
                    round(float(pv_kw[k]), 6),
                    round(float(temp[k]), 4),
                    round(float(price_buy[k]), 6),
                    round(float(0.8 * price_buy[k]), 6), 0.2,
                    round(float(agc[k]), 6),
                ])
    return path


def build_fleet(weights, seed, out_dir):
    """生成公开车队 fleet_public.csv。"""
    rng = np.random.RandomState(seed)
    arrivals = rng.choice(96, size=20, replace=True, p=weights)
    arrivals = np.sort(arrivals)
    path = Path(out_dir) / "fleet_public.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "index", "bus", "arr_step", "dep_step", "e_nom_kwh", "h0",
            "z0", "target", "p_max_kw", "ramp_kw_per_step",
        ])
        for i, arr in enumerate(arrivals):
            dep = min(95, int(arr) + 32)
            if dep <= arr:
                dep = min(95, int(arr) + 8)
            z0 = round(float(rng.uniform(0.45, 0.55)), 6)
            target = round(float(rng.uniform(0.72, 0.78)), 6)
            writer.writerow([
                i, 18, int(arr), dep, 50.0, 0.95, z0, target, 7.0, 4.0,
            ])
    return path


def main():
    """构建全部公开数据文件并登记 sources.csv。"""
    args = parse_args()
    raw = Path(args.raw_root)
    out = Path(args.out_dir)
    load, price = load_opsd(raw)
    temp, ghi = load_weather(raw)
    weights = load_arrival_weights(raw)
    day_path = build_day(load, price, temp, ghi, out)
    fleet_path = build_fleet(weights, seed=0, out_dir=out)
    days_path = build_days_30d(raw, out)
    print("wrote", day_path)
    print("wrote", fleet_path)
    print("wrote", days_path)


if __name__ == "__main__":
    main()
