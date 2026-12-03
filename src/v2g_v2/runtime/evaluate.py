"""公平评测统计模块：上尾 CVaR、分块自助 Wilcoxon 检验与同口径报表生成。"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
from scipy.stats import wilcoxon


def compute_upper_cvar(cost_series: Sequence[float], alpha: float = 0.90) -> float:
    """计算成本序列的上尾条件风险价值 CVaR_alpha（最差 1-alpha 分位均值）。"""
    arr = np.asarray(cost_series, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    sorted_vals = np.sort(arr)
    tail_count = max(1, int(np.ceil((1.0 - float(alpha)) * len(sorted_vals))))
    return float(np.mean(sorted_vals[-tail_count:]))


def compute_paired_wilcoxon_block_ci(
    cost_proposed: Sequence[float],
    cost_baseline: Sequence[float],
    block_len: int = 7,
    n_boot: int = 2000,
    seed: int = 0,
) -> Dict[str, float]:
    """分块自助法 95% CI + 配对 Wilcoxon 检验（以跨日滑动块保留时间序列相关性）。

    以 block_len=7 天为采样单元执行 moving-block bootstrap。
    """
    arr_prop = np.asarray(cost_proposed, dtype=np.float64)
    arr_base = np.asarray(cost_baseline, dtype=np.float64)
    diff = arr_base - arr_prop  # >0 表示 proposed 成本更低（降本）
    n = len(diff)
    if n == 0:
        return {"mean_cost_reduction": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_wilcoxon": 1.0}

    mean_saving = float(np.mean(diff))
    b = max(1, min(int(block_len), n))
    n_blocks = max(1, n - b + 1)
    rng = np.random.default_rng(int(seed))
    k_pick = max(1, int(np.ceil(float(n) / float(b))))

    boot_means = np.empty(int(n_boot), dtype=np.float64)
    for bi in range(int(n_boot)):
        starts = rng.integers(0, n_blocks, size=k_pick)
        samples = np.concatenate([diff[s : s + b] for s in starts])[:n]
        boot_means[bi] = float(np.mean(samples))

    ci_lo = float(np.percentile(boot_means, 2.5))
    ci_hi = float(np.percentile(boot_means, 97.5))
    try:
        if np.allclose(diff, 0.0):
            p_val = 1.0
        else:
            _, p_raw = wilcoxon(diff)
            p_val = float(p_raw)
    except Exception:
        p_val = 1.0

    return {
        "mean_cost_reduction": mean_saving,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "p_wilcoxon": p_val,
        "block_len": float(b),
    }


def verify_same_problem_spec(records: Sequence[Dict[str, Any]]) -> str:
    """公平性硬门禁：校验同表对比的所有记录具有完全一致的 ProblemSpec JSON。"""
    specs = {str(r["problem_spec_json"]) for r in records if "problem_spec_json" in r}
    if len(specs) > 1:
        raise ValueError("公平性门禁拦截：同一对比表中的所有记录须具有一致的 ProblemSpec。")
    return next(iter(specs), "")


def build_benchmark_rows(
    results_by_policy: Dict[str, Dict[str, Any]],
    baseline_key: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """按 embedded / projected 路线分组输出标准统计行，可选计算对基准的配对块自助检验。"""
    if results_by_policy:
        verify_same_problem_spec(list(results_by_policy.values()))

    base_daily = None
    if baseline_key and baseline_key in results_by_policy:
        base_daily = [r["cost"] for r in results_by_policy[baseline_key]["daily"]]

    rows: List[Dict[str, Any]] = []
    for name, res in results_by_policy.items():
        s = res["summary"]
        row: Dict[str, Any] = {
            "policy": name,
            "style": res.get("style", "unknown"),
            "uses_privileged_info": bool(res.get("uses_privileged_info", False)),
            "split": res.get("split", "unseen_test"),
            **s,
        }
        if base_daily is not None and len(base_daily) == len(res["daily"]) and name != baseline_key:
            prop_daily = [r["cost"] for r in res["daily"]]
            row["paired_vs_baseline"] = compute_paired_wilcoxon_block_ci(prop_daily, base_daily)
        rows.append(row)
    return rows
