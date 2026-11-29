"""安全层：把策略请求投影到功率—备用联合可行集。

约束：
- ``lo <= base <= hi``；
- ``0 <= up <= base - lo``（向上备用只能来自降功率空间）；
- ``0 <= dn <= hi - base``（向下备用只能来自增功率空间）。

目标是最小二乘距离。上/下备用只依赖 base，因此目标在 base 上分段二次；
候选点取区间端点、无约束最优点和两个分段点，枚举即得精确解。
"""


def project_action(base_kw, up_kw, dn_kw, lo_kw, hi_kw,
                   max_up_kw=None, max_dn_kw=None):
    """返回满足联合约束（及可选 4 s 斜坡带宽上限）且离请求最近的 ``(base, up, dn)``。"""
    lo = float(lo_kw)
    hi = float(hi_kw)
    if hi < lo - 1e-9:
        raise ValueError("控制区间上界小于下界")
    if hi < lo:
        hi = lo
    b0 = float(base_kw)
    u0 = max(0.0, float(up_kw))
    d0 = max(0.0, float(dn_kw))
    if max_up_kw is not None:
        u0 = min(u0, max(0.0, float(max_up_kw)))
    if max_dn_kw is not None:
        d0 = min(d0, max(0.0, float(max_dn_kw)))

    def evaluate(b):
        """给定 base=b，备用取其可行上限内的最大值，返回 (距离², b, u, d)。"""
        b = min(max(b, lo), hi)
        u = min(u0, max(0.0, b - lo))
        d = min(d0, max(0.0, hi - b))
        cost = (b - b0) ** 2 + (u - u0) ** 2 + (d - d0) ** 2
        return cost, b, u, d

    # 精确解必在以下候选点之一：区间端点、无约束投影点、
    # 备用饱和分段点（base = lo+u0 与 base = hi-d0）及其与 b0 的中点。
    candidates = (
        lo,
        hi,
        min(max(b0, lo), hi),
        min(max(lo + u0, lo), hi),
        min(max(hi - d0, lo), hi),
        0.5 * (b0 + lo + u0),
        0.5 * (b0 + hi - d0),
        (b0 + lo + u0 + hi - d0) / 3.0,
    )
    _, base, up, dn = min((evaluate(b) for b in candidates), key=lambda x: x[0])
    return float(base), float(up), float(dn)
