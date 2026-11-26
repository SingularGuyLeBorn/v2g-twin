# XJTU 电池老化标定

## 数据来源

- 原始来源：XJTU 电池数据集（Wang et al., *Nature Communications* 2024），
  Zenodo `10963339`。
- 本仓库使用 PINN4SOH 仓库中的 XJTU 预处理 CSV：
  `https://github.com/wang-fujin/PINN4SOH/tree/main/data/XJTU%20data`
- Zenodo 全量 zip 为 2.44 GB，实测下载约 20 KB/s（30+ 小时），因此本次改用
  同一 XJTU 数据集的公开预处理 CSV（24 颗，3.1 MB）；原始文件仍在 git 外。
- 原始 CSV 放在 git 外的 `C:/WorkFiles/zysx/data_raw/xjtu`，不随仓库分发；
  仓库只提交处理后的 `battery_aging_xjtu.csv` 和 `aging_fit.json`。
- 使用范围与许可请以 XJTU 数据集和 PINN4SOH 仓库的原始声明为准。

## 用了哪些电芯

2C、3C、R2.5 三种加速协议，各 8 颗，共 24 颗；2 Ah NCM 电芯，室温，
每颗 251–651 个满充放循环。

## 处理与拟合

- `SOH% = capacity / 2.0 Ah × 100`，`loss = 首循环 SOH − 当前 SOH`。
- 每颗电芯在 cycle ≥ 5 后做 `loss ~ cycle` 的一元线性拟合，取斜率。
- 24 颗取中位数：**0.0417 个百分点/循环**，IQR [0.0331, 0.0449]，
  R² 中位数 0.832。
- 换算到 50 kWh 整包：一个完整循环按 100 kWh 电池侧绝对吞吐计，
  `k_mid = 0.0417 / 100 = 4.17e-4 百分点/kWh`。
- `k_low = 0.8 × k_mid`、`k_high = 1.6 × k_mid` 是 SOC 分档假设，
  不是数据拟合结果。

## 重要限制

- 这是 **2C/3C 加速满循环、室温** 的循环老化率；V2G 场景约 0.14C，
  直接套用是保守上界，不是 0.14C 的插值。
- 日历老化 `a_b` 不能从纯循环数据辨识，仍是占位值。
- 电芯到整包按额定能量线性换算，未考虑成组不一致性、热管理和 DOD 差异。
- 数据集没有覆盖不同 SOC 窗口和温度的系统组合；这些分档仍是假设。

## 复现

```
python scripts/fit_aging.py
```

脚本默认读取 `C:/WorkFiles/zysx/data_raw/xjtu`，写出两个数据文件；
不需要联网，也不改变默认运行链路。
