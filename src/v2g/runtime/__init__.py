"""V2G-Twin 运行时层（runtime）：唯一同时连接 problem 与 solvers 的闭环评测入口。"""

from .evaluate import (
    build_benchmark_rows,
    compute_paired_wilcoxon_block_ci,
    compute_upper_cvar,
    verify_same_problem_spec,
)
from .loop import (
    evaluate_annual_closed_loop,
    evaluate_single_station_closed_loop,
)

__all__ = [
    "compute_upper_cvar",
    "compute_paired_wilcoxon_block_ci",
    "verify_same_problem_spec",
    "build_benchmark_rows",
    "evaluate_annual_closed_loop",
    "evaluate_single_station_closed_loop",
]
