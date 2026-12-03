"""一键总控脚本：按序执行 Energy 论文 Case A -> Case B -> Case C -> Case D 并渲染全部 7 张 300 DPI 高清插图。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_energy_figures import render_all
from run_energy_case_a import run_case_a
from run_energy_case_b import run_case_b
from run_energy_case_c import run_case_c
from run_energy_case_d import run_case_d


def main():
    """串联运行四组完整实验并生成投稿级插图。"""
    t_start = time.perf_counter()
    print("=== [1/5] 执行 Case A（全年 365 天与四季闭环仿真） ===", flush=True)
    run_case_a(seeds=(0, 1, 2))
    print("=== [2/5] 执行 Case B（7 配置机制消融与 3 组敏感度扫描） ===", flush=True)
    run_case_b(seeds=(0, 1, 2))
    print("=== [3/5] 执行 Case C（三轨道外部主流基准综合对比） ===", flush=True)
    run_case_c(seeds=(0, 1, 2))
    print("=== [4/5] 执行 Case D（规模扩展、丢包韧性与 8760 小时精确 AC 审计） ===", flush=True)
    run_case_d()
    print("=== [5/5] 渲染 7 张 300 DPI 投稿级高清插图 ===", flush=True)
    render_all()
    print(f"=== 全部实验与插图渲染完成，总耗时 {time.perf_counter() - t_start:.1f} 秒 ===", flush=True)


if __name__ == "__main__":
    main()
