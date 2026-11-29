"""出版级论文插图渲染子包。"""

from .dispatch_figures import (render_breakthrough, render_closed_loop,
                               render_pareto_and_stages, render_solvers)
from .evolution_figures import render_ea_convergence, render_heuristics
from .rl_figures import render_guided_rl, render_hpo_rl, render_rl
from .scenario_figures import render_attribution, render_multiday_30d, render_traffic
from .soh_figures import render_mamba_seq, render_soh_tracking, render_transfer
from .system_figures import render_frontier, render_mechanisms, render_socp_gnn
from .training_curves import render_training_curves
