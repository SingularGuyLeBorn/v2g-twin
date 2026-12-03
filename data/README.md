# 数据说明

本目录把“公开实测”和“场景假设”分开写清楚。替换数据时保持列名和行数不变。

## 列级溯源

`sources.csv` 为每一列登记 `status`（只允许 `public` 或 `scenario`）、`source` 和
`transform`。`v2g/data_check.py` 在环境启动前强制校验；缺列、越界、未登记来源
都会直接报错，不允许静默运行。

## 一句话结论

- **公开输入**：`bus.csv`、`branch.csv`（MATPOWER）；`temp_c`（Open-Meteo 再分析气温）；
  `pv_kw` 的辐照来源是 Open-Meteo 的 GHI。
- **场景/推导**：`pv_kw` 出力（80 kWp、PR 0.85 由公开 GHI 推算）、`rate_mva`（3 MVA 假设）、
  `load_mult`、`price_buy`、`price_sell`、`reserve_price`、`agc`、车队参数、老化参数。
- 任何场景列都不能在论文或报告里写成“实测”。
- 电池老化标定的数据、拟合和限制见 `battery_README.md`。

## bus.csv 与 branch.csv

来源：MATPOWER `case33bw`（公开测试算例）。

- 基准电压 12.66 kV，基准容量 10 MVA。
- 原始支路 `r/x` 以欧姆给出；本仓库按 `r_pu = r_ohm / (12.66^2 / 10)` 转成标幺值。
- `rate_mva = 3.0` 是场景假设；原始算例的支路额定容量为 0，不能当作真实载流量。

## day.csv

96 行，对应 24 h、15 min 一步。

### pv_kw 与 temp_c：公开实测

来源：Open-Meteo Historical Weather API（无需密钥），
纬度 22.54、经度 114.06、时区 Asia/Shanghai、日期 2024-11-01。

- 原始变量：`shortwave_radiation`（W/m²，逐小时）与 `temperature_2m`（°C，逐小时）。
- PV 换算：`pv_kw = 80 kWp × max(0, GHI/1000) × 0.85`，其中 0.85 是场景性能比。
- 逐小时值重复 4 次，得到 96 个 15 min 点；没有做插值，避免制造分辨率。

### load_mult：场景假设

`load_mult` 是加在 IEEE 33 节点基准负荷上的日倍率，取 0.4–0.6，呈双峰形状。
它不是实测负荷；标准 33 节点算例本身没有日负荷曲线。

### price_buy / price_sell：场景假设

`price_buy` 是分时电价场景：谷段 0.35、平段 0.55–0.75、峰段 1.05 元/kWh。
量级参考国内工商业分时电价，但不绑定某个省份的正式结算规则。
`price_sell = 0.8 × price_buy` 是 V2G 反送场景，不是固定上网电价。

### reserve_price / agc：场景假设

备用容量价格取 0.2 元/kW/h；AGC 信号取 `0.6 sin(2π·step/24)`，仅用于验证
“申报—激活—结算”链路，不代表任何真实调频信号。

## 车队

20 辆私家车，50 kWh，7 kW 双向桩，08:00–10:00 到站，停 8 h，离站目标 0.75。
这是工作地充电场景假设，不是实测出行数据。公开替代方向是 UrbanEV
（Scientific Data 2025）的区域级充电需求数据；本最小闭环未下载该数据集。

## day_public.csv、days_public_30d.csv、fleet_public.csv

公开算例由 `scripts/build_public_case.py` 生成：

- `day_public.csv`：OPSD IE SEM 2015-06-15 负荷与日前电价；负荷按全局
  min–max 缩放到 0.4–0.6，电价 `EUR/MWh × 7.0 / 1000` 后截断到
  `[0.01, 5]`；气温/GHI 来自 Open-Meteo Dublin 2015-06-15。售电价、
  备用价、AGC 仍是场景。
- `days_public_30d.csv`：同一来源的 2015-06-01 至 06-30 共 30 天，
  每天 96 行；用于跨日/季节实验。
- `fleet_public.csv`：20 辆车的到达时刻由 ST-EVCDP/UrbanEV 2022-06-20
  的占用增量（08:00–16:00）抽样；停留 8 h、50 kWh、目标 0.75 仍是场景。

`V2GEnv(public=True)` 读取 `day_public.csv` 与 `fleet_public.csv`；
`load_days()` 读取 30 天文件。公开文件不写入 `sources.csv`，避免与默认
环境的列登记混淆；来源和变换以本节和 `DATA_LICENSE.md` 为准。

## pinn_sessions.csv

6 颗留出 XJTU 电芯的 24 个充电会话，每个会话一行：`cell`、`cycle`、
`true_soh`、F 网络离线预测 `pred_soh` 和 16 维充电 HI。循环进度取
10%/35%/60%/85%。这张表是公开数据回放，用于闭环 SOH 观测器；
它不是在线的“合格充电会话 → HI”提取结果，也没有 V2G 部分循环。

## 老化参数

`v2g/model.py` 的 `AgingParams` 是示例值，必须用同化学体系电芯的静置、
浅循环与参考容量试验标定。公开数据方向是 XJTU、TJU、HUST、MIT 四套电池
数据集；本最小闭环不声称任何实测寿命结论。

---

## annual_365d_zea.npz 与 annual_365d_manifest.json（全年 365 天 10-ZEA 耦合数据集）

由 `scripts/build_annual_365d_data.py` 构建，完整列级溯源登记于 `data/annual_365d_manifest.json`：

- **时间范围**：`2022-09-01` 至 `2023-08-31`（365 天 × 24 小时 = 8,760 小时），覆盖深圳春/夏/秋/冬四季。
- **公开实测段（Days 0–180，`is_native_urbanev_day=True`）**：EV 充电需求与分时电价直接源自本地 `data_raw/public_v5/urbanev_volume.csv` 与 `urbanev_e_price.csv`（275 座深圳南山实测站点按容量聚为 10 个 ZEA）；气象气温与辐照来自 Open-Meteo Archive 深圳真实逐小时记录（缓存于 `data_raw/public_v5/openmeteo_shenzhen_365d.json`）。
- **季节扩展段（Days 181–364，`is_native_urbanev_day=False`）**：气象气温与辐照仍为 **100% 真实 Open-Meteo 深圳实测**（实测气温跨度 4.7–36.9 °C）；EV 与背景负荷基于工作日匹配的原生 `UrbanEV` 形态 + OPSD 全年季节系数 + 温度敏感性推导扩展，严禁表述为实测充电数据；实验按原生 181 天窗口（37 天留出）与全年 365 天双轨独立汇报。
