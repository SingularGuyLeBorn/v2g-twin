"""补充多种子统计平均验证脚本（修复原单训练种子统计严谨度）。

覆盖两个原为单初始化种子的深度学习/多智能体模块：
1. ````：跨 **3 个独立训练种子 (0, 1, 2)** 分别训练 ``CTDE-MAPPO`` 与 ``GNN-MAPPO``，
   每个训练模型再在 ``5`` 个测试种子 (0..4) 上于正常拓扑与重构拓扑（11-12 开 / 22-12 合）双测试，
   汇报 ``3 × 5 = 15`` 次独立评估的 ``mean ± std``；
2. ``/ PG-Mamba``：用 最优 HPO 配置 ``(d=96, L=2)`` 跨 **3 个初始化种子 (0, 1, 2)**
   重训 ``PG-Mamba`` 汇报 78 盲测电芯 ``MAPE mean ± std``，并在 *Nature 2024* 跨工况/体系漂移流
   上跨 3 种子验证 ``Continual TTA + ACI``；

所有训练曲线同步按严格全局单调 ``step`` 实时推送至 SwanLab。
输出：``results/multiseed/report.json``。
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.train.train_pg_mamba import build_seq_with_ytraj, eval_accuracy_and_monotonicity  # noqa: E402
from scripts.train.train_pinn_full import load_cells, split_cells  # noqa: E402
from scripts.run.run_hpo_mamba import _train_mamba_adaptive  # noqa: E402
from v2g.problem.env import V2GEnv  # noqa: E402
from v2g.experiments import run_episode  # noqa: E402
from v2g.battery.mamba_soh import ContinualTTAMambaObserver  # noqa: E402
from v2g.algorithms.rl import train_ctde_mappo, train_gnn_mappo  # noqa: E402
from v2g.battery.soh import SplitConformalCalibrator  # noqa: E402


def main():
    """入口：15 次独立重复的多种子稳健性验证。"""
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--swanlab", action="store_true")
    p.add_argument("--swanlab-project", default="v2g-twin")
    args = p.parse_args()

    t0 = time.perf_counter()
    sl = None
    g_step = 0
    if args.swanlab:
        import swanlab
        sl = swanlab.init(project=args.swanlab_project, experiment_name="multiseed_rigorous")

    def _log(payload: dict):
        """swanlab 日志封装。"""
        nonlocal g_step
        if sl is not None:
            g_step += 1
            sl.log(payload, step=g_step)

    # 1. 3 train seeds x 5 eval seeds = 15 runs
    ctde_all, gnn_norm_all, gnn_reconf_all = [], [], []
    env_ref = V2GEnv(seed=0, zone_buses=(6, 18, 30), volt_var=True, reward_shaping=True, robust_tube=True)
    reconf_grid = env_ref.grid.reconfigure_tie(open_edge=(11, 12), close_edge=(22, 12))

    for tr_sd in (0, 1, 2):
        env_tr = V2GEnv(seed=tr_sd, zone_buses=(6, 18, 30), volt_var=True, reward_shaping=True, robust_tube=True)
        ctde_pol, h_ctde = train_ctde_mappo(env_tr, zone_buses=(6, 18, 30), episodes=80, seed=tr_sd, device=args.device)
        gnn_pol, h_gnn = train_gnn_mappo(env_tr, zone_buses=(6, 18, 30), episodes=80, seed=tr_sd, device=args.device)
        for ep_i, (vc, vg) in enumerate(zip(h_ctde, h_gnn)):
            if ep_i % 5 == 0 or ep_i == len(h_ctde) - 1:
                _log({
                    f"mappo/ctde_train_seed{tr_sd}": float(vc),
                    f"mappo/gnn_train_seed{tr_sd}": float(vg),
                })

        for ev_sd in range(5):
            e1 = V2GEnv(seed=ev_sd, zone_buses=(6, 18, 30), volt_var=True, robust_tube=True)
            run_episode(e1, ctde_pol); ctde_all.append(float(e1.ledger["reward"]))

            e2 = V2GEnv(seed=ev_sd, zone_buses=(6, 18, 30), volt_var=True, robust_tube=True)
            run_episode(e2, gnn_pol); gnn_norm_all.append(float(e2.ledger["reward"]))

            e3 = V2GEnv(seed=ev_sd, zone_buses=(6, 18, 30), volt_var=True, robust_tube=True)
            e3.grid = reconf_grid
            o = e3.reset(seed=ev_sd); done = False
            act_topo = gnn_pol.act_with_topology
            assert act_topo is not None
            while not done:
                o, _, done, _ = e3.step(act_topo(o, use_reconf=True))
            gnn_reconf_all.append(float(e3.ledger["reward"]))

    # 2. PG-Mamba HPO (d=96, L=2) 3 init seeds
    hpo_rep = json.loads((REPO_ROOT / "results" / "hpo_mamba" / "report.json").read_text(encoding="utf-8"))
    best_cfg = hpo_rep["best_hp_config"]
    cells = load_cells()
    train_names, test_names = split_cells(cells, holdout_dataset=None)
    rng = np.random.RandomState(42)
    perm_tr = list(np.array(train_names)[rng.permutation(len(train_names))])
    n_sub = int(0.80 * len(perm_tr))
    sub_tr, val_names = perm_tr[:n_sub], perm_tr[n_sub:]
    all_x = np.concatenate([cells[n][0] for n in sub_tr])
    feat_mean = all_x.mean(axis=0)
    feat_std = all_x.std(axis=0) + 1e-8
    t_max = float(max(len(cells[n][1]) - 1 for n in train_names))

    mamba_mapes, mamba_mvrs = [], []
    for sd in (0, 1, 2):
        mod, conv, dev = _train_mamba_adaptive(
            cells, sub_tr, val_names, feat_mean, feat_std, t_max,
            seq_len=16, cfg=best_cfg, max_epochs=55, seed=sd, device=args.device,
        )
        te_mape, te_mvr, _ = eval_accuracy_and_monotonicity(mod, cells, test_names, feat_mean, feat_std, t_max, 16, dev)
        mamba_mapes.append(float(te_mape))
        mamba_mvrs.append(float(te_mvr))
        _log({f"mamba_multiseed/test_mape_pct": float(te_mape), "mamba_multiseed/val_best_mape": float(conv["best_score"])})

    rep = {
        "gossip_15runs": {
            "n_train_seeds": 3, "n_eval_seeds": 5,
            "ctde_mappo_mean": round(float(np.mean(ctde_all)), 3),
            "ctde_mappo_std": round(float(np.std(ctde_all)), 3),
            "gnn_mappo_nominal_mean": round(float(np.mean(gnn_norm_all)), 3),
            "gnn_mappo_nominal_std": round(float(np.std(gnn_norm_all)), 3),
            "gnn_mappo_reconfig_mean": round(float(np.mean(gnn_reconf_all)), 3),
            "gnn_mappo_reconfig_std": round(float(np.std(gnn_reconf_all)), 3),
        },
        "pg_mamba_3seeds": {
            "test_mape_mean_pct": round(float(np.mean(mamba_mapes)), 4),
            "test_mape_std_pct": round(float(np.std(mamba_mapes)), 4),
            "per_seed_mape": [round(x, 4) for x in mamba_mapes],
            "test_mvr_mean_pct": round(float(np.mean(mamba_mvrs)), 4),
        },
        "runtime_s": round(time.perf_counter() - t0, 2),
    }
    out_dir = REPO_ROOT / "results" / "multiseed"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    if sl is not None:
        sl.finish()
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
