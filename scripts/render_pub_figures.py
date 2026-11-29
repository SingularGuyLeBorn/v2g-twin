"""出版级全套论文插图渲染入口（300 DPI，零图例/标签遮挡）。

运行：
  python scripts/render_pub_figures.py            # 全部图表
  python scripts/render_pub_figures.py --with-ea  # 同时重跑/刷新 EA 收敛曲线缓存
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.figures import (  # noqa: E402
    render_attribution,
    render_breakthrough,
    render_closed_loop,
    render_ea_convergence,
    render_frontier,
    render_guided_rl,
    render_heuristics,
    render_hpo_rl,
    render_mamba_seq,
    render_mechanisms,
    render_multiday_30d,
    render_pareto_and_stages,
    render_rl,
    render_socp_gnn,
    render_soh_tracking,
    render_solvers,
    render_traffic,
    render_transfer,
    render_training_curves,
)
from scripts.figures.common import RES_DIR, _apply_pub_style  # noqa: E402


def main():
    """渲染全套论文插图（--with-ea 时重跑 EA 曲线缓存）。"""
    p = argparse.ArgumentParser()
    p.add_argument("--with-ea", action="store_true", help="同时重跑/刷新 EA 收敛曲线缓存")
    args = p.parse_args()
    _apply_pub_style()
    render_closed_loop()
    render_soh_tracking()
    render_transfer()
    render_attribution()
    render_traffic()
    render_multiday_30d()
    render_socp_gnn()
    render_guided_rl()
    render_frontier()
    render_hpo_rl()
    render_training_curves()
    render_mechanisms()
    render_mamba_seq()
    render_solvers()
    render_rl()
    render_pareto_and_stages()
    render_breakthrough()
    render_heuristics(refit_heur=args.with_ea)
    if args.with_ea or (RES_DIR / "hpo_ea" / "curves_cache.json").exists():
        render_ea_convergence(refit_ea=args.with_ea)
    print("Publication-grade figures rendered cleanly.")


if __name__ == "__main__":
    main()
