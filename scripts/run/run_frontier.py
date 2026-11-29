"""前沿机理与多域综合基准脚本（/ / / / ）。

覆盖：
1. ````：*Nature 2024* 真实跨工况与跨体系漂移测试（``XJTU RW / Sim_satellite`` 与
   ``TJU NCA -> NCM / NCM_NCA``）下 ``Static-Mamba + SplitConformal`` vs
   ``Continual-TTA-Mamba + ACI`` 精度、90% 覆盖率与零遗忘能力；
2. ````：IEEE 33 节点重载多母线（Bus 6/18/30）``LinDistFlow`` vs ``SOCP-OPF`` vs
   精确前推回代 AC 潮流对照与 ``SOCPRollingMILPPolicy`` 5 种子闭环评估；
3. ````：随机丢包异步延迟 ``AsyncGossipADMMPolicy`` 压力测试 + 联络开关重构（11-12 开、
   22-12 合）下的 ``GNN-MAPPO`` vs ``CTDE-MAPPO`` 跨拓扑多站协同评估；
4. ````：``StackelbergPricingGame`` 主从博弈动态零售定价 + 随机提前拔枪违约扰动（5 种子）；
5. ````：日前–实时（DA + RT）两级电力市场与 Conformal 风险对冲申报对比；

输出：``results/frontier/report.json`` 与 ``results/frontier/frontier.png``。
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.train.train_pg_mamba import build_seq_with_ytraj, eval_accuracy_and_monotonicity  # noqa: E402
from scripts.train.train_pinn_full import load_cells  # noqa: E402
from v2g.algorithms.distributed import AsyncGossipADMMPolicy, DistributedADMMPolicy  # noqa: E402
from v2g.problem.env import V2GEnv  # noqa: E402
from v2g.experiments import run_episode  # noqa: E402
from v2g.grid import load_case33  # noqa: E402
from v2g.grid.ac import solve_ac_multi  # noqa: E402
from v2g.battery.mamba_soh import ContinualTTAMambaObserver, MambaSohNet, MambaSohObserver  # noqa: E402
from v2g.algorithms.market import TwoStageElectricityMarket  # noqa: E402
from v2g.algorithms.mpc import MPCPolicy  # noqa: E402
from v2g.algorithms.policy import RuleBasedPolicy  # noqa: E402
from v2g.algorithms.rl import train_ctde_mappo, train_gnn_mappo  # noqa: E402
from v2g.battery.soh import SplitConformalCalibrator  # noqa: E402
from v2g.algorithms.solvers import RollingMILPPolicy, SOCPRollingMILPPolicy  # noqa: E402
from v2g.algorithms.market import solve_stackelberg_pricing  # noqa: E402


def _bench_continual_tta(device: str = "cuda") -> dict:
    """用真实 Nature 2024 跨工况/跨化学子集验证 Continual TTA + ACI。"""
    cells = load_cells()
    # 源域：MIT + HUST + XJTU 恒流倍速(2C/3C/R2.5/R3) + TJU Dataset_1_NCA
    # 目标漂移域：XJTU 随机动态/卫星工况 (RW, Sim_satellite) + TJU NCM/NCM_NCA
    src_names, ood_names = [], []
    for n in sorted(cells):
        if ("XJTU data/RW_" in n) or ("XJTU data/Sim_satellite" in n) or ("TJU data/Dataset_2_NCM" in n) or ("TJU data/Dataset_3_NCM_NCA" in n):
            ood_names.append(n)
        else:
            src_names.append(n)

    rng = np.random.RandomState(42)
    perm_src = list(np.array(src_names)[rng.permutation(len(src_names))])
    n_tr = int(0.85 * len(perm_src))
    tr_src, cal_src = perm_src[:n_tr], perm_src[n_tr:]

    all_x = np.concatenate([cells[n][0] for n in tr_src])
    feat_mean = all_x.mean(axis=0)
    feat_std = all_x.std(axis=0) + 1e-8
    t_max = float(max(len(cells[n][1]) - 1 for n in src_names))
    seq_len = 16

    x_np, y_np = build_seq_with_ytraj(cells, tr_src, feat_mean, feat_std, t_max, seq_len)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = MambaSohNet(feat_dim=16, d_model=64, n_layers=2, d_state=16).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
    x_t = torch.tensor(x_np, device=dev)
    y_t = torch.tensor(y_np, device=dev)
    n = x_t.size(0)
    for ep in range(18):
        model.train()
        perm = torch.randperm(n, device=dev)
        for s in range(0, n, 2048):
            idx = perm[s:s + 2048]
            u_seq = model.forward_sequence(x_t[idx])
            du = u_seq[:, 1:, :] - u_seq[:, :-1, :]
            loss = torch.mean((u_seq[:, -1, :] - y_t[idx][:, -1, :]) ** 2) + 0.25 * torch.mean((u_seq - y_t[idx]) ** 2) + 1.2 * torch.mean(torch.relu(du) ** 2)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

    # 离线校准静态 Split Conformal
    x_cal_np, y_cal_np = build_seq_with_ytraj(cells, cal_src, feat_mean, feat_std, t_max, seq_len)
    model.eval()
    with torch.no_grad():
        pred_cal = model(torch.tensor(x_cal_np[:12000], device=dev)).cpu().numpy().ravel()
    y_cal_true = y_cal_np[:12000, -1, 0]
    split_cal = SplitConformalCalibrator(alpha=0.10)
    q_static = split_cal.fit(y_cal_true, pred_cal)

    # 源域初始精度（防遗忘参照）
    src_mape_before, _, _ = eval_accuracy_and_monotonicity(model, cells, cal_src, feat_mean, feat_std, t_max, seq_len, dev)

    # 保存临时源域 ckpt 供 ContinualTTAMambaObserver 加载
    tmp_ckpt = REPO_ROOT / "results" / "frontier" / "_src_mamba.pt"
    tmp_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "seq_len": seq_len, "feat_dim": 16, "d_model": 64, "n_layers": 2, "d_state": 16,
        "feat_mean": feat_mean, "feat_std": feat_std, "t_max": t_max,
    }, tmp_ckpt)

    static_obs = MambaSohObserver(ckpt_path=tmp_ckpt, device="cpu")
    tta_obs = ContinualTTAMambaObserver(
        ckpt_path=tmp_ckpt, device="cpu", tta_lr=1.5e-3, lam_anchor=0.04, lam_mono=1.0, alpha_target=0.10, gamma_aci=0.06,
    )
    tta_obs.aci.seed_residuals(y_cal_true, pred_cal)

    # 在每颗漂移电芯上均匀抽样全寿命序列点按时序流式测试
    st_errs, tta_errs = [], []
    st_cov, tta_cov = [], []
    st_q, tta_q = [], []
    rng_rp = np.random.RandomState(0)
    src_replay_idx = rng_rp.choice(len(x_cal_np), size=8, replace=False)
    rp_xt = torch.tensor(x_cal_np[src_replay_idx], dtype=torch.float32)
    rp_y = torch.tensor(y_cal_np[src_replay_idx, -1, :], dtype=torch.float32)

    for cell_name in ood_names[:20]:
        fx, fy, _ = cells[cell_name]
        cycs = np.arange(len(fy), dtype=float)
        stride = max(1, len(fy) // 25)
        for pos in range(seq_len, len(fy), stride):
            sf = fx[pos - seq_len:pos]
            sc = cycs[pos - seq_len:pos]
            yt = float(fy[pos - 1])

            hs = static_obs.predict_sequence(sf, sc)
            es = abs(hs - yt)
            st_errs.append(es)
            st_cov.append(float(es <= q_static))
            st_q.append(q_static)

            out_t = tta_obs.adapt_step(sf, sc, yt, n_inner=1, replay_xt=rp_xt, replay_y=rp_y)
            tta_errs.append(abs(out_t["h_pred"] - yt))
            tta_cov.append(out_t["covered"])
            tta_q.append(out_t["q_hat"])

    src_mape_after, _, _ = eval_accuracy_and_monotonicity(tta_obs.model, cells, cal_src, feat_mean, feat_std, t_max, seq_len, torch.device("cpu"))
    if tmp_ckpt.exists():
        tmp_ckpt.unlink()

    return {
        "n_src_cells": len(src_names),
        "n_ood_cells_streamed": min(20, len(ood_names)),
        "n_stream_steps": len(st_errs),
        "static_mamba": {
            "ood_mae_soh_pts": round(float(np.mean(st_errs) * 100.0), 4),
            "empirical_coverage_pct": round(float(np.mean(st_cov) * 100.0), 2),
            "mean_q_hat_pts": round(float(np.mean(st_q) * 100.0), 4),
            "source_mape_pct": round(src_mape_before, 4),
        },
        "continual_tta_aci": {
            "ood_mae_soh_pts": round(float(np.mean(tta_errs) * 100.0), 4),
            "empirical_coverage_pct": round(float(np.mean(tta_cov) * 100.0), 2),
            "mean_q_hat_pts": round(float(np.mean(tta_q) * 100.0), 4),
            "source_mape_after_tta_pct": round(src_mape_after, 4),
        },
    }


def _bench_socp() -> dict:
    """SOCP-OPF vs LinDistFlow vs AC 校验基准。"""
    grid = load_case33(zone_buses=(6, 18, 30))
    p_heavy = {5: 55.0, 17: 55.0, 29: 55.0}
    lin = grid.solve_multi(p_by_bus=p_heavy, load_mult=0.56, pv_kw=30.0, volt_var=True, q_max_kvar=40.0)
    socp = grid.solve_socp_multi(p_by_bus=p_heavy, load_mult=0.56, pv_kw=30.0, q_max_kvar=40.0, optimize_p=False)
    ac_lin = solve_ac_multi(grid, p_by_bus=p_heavy, load_mult=0.56, pv_kw=30.0)
    ac_socp = solve_ac_multi(grid, p_by_bus=p_heavy, load_mult=0.56, pv_kw=30.0,
                             q_by_bus={b - 1: q for b, q in socp.q_ev_kvar.items()})

    # 5 种子闭环对照：Rolling-MILP vs SOCP-Rolling-MILP
    milp_rew, socp_rew, socp_loss = [], [], []
    for s in range(5):
        e1 = V2GEnv(seed=s, zone_buses=(6, 18, 30), volt_var=True, robust_tube=True)
        run_episode(e1, RollingMILPPolicy(e1.day, horizon=10))
        milp_rew.append(e1.ledger["reward"])

        e2 = V2GEnv(seed=s, zone_buses=(6, 18, 30), volt_var=True, robust_tube=True)
        pol2 = SOCPRollingMILPPolicy(e2.day, grid=e2.grid, zone_buses=(6, 18, 30), horizon=10)
        run_episode(e2, pol2)
        socp_rew.append(e2.ledger["reward"])
        if pol2.last_socp is not None:
            socp_loss.append(pol2.last_socp.p_loss_kw)

    return {
        "single_step_ac_check": {
            "lin_v_min": round(lin.v_min, 5),
            "socp_v_min": round(socp.v_min, 5),
            "ac_socp_v_min": round(float(ac_socp.v_pu.min()), 5),
            "lin_vs_ac_max_err_pu": round(float(np.max(np.abs(ac_lin.v_pu - lin.v_pu))), 6),
            "socp_vs_ac_max_err_pu": round(float(np.max(np.abs(ac_socp.v_pu - socp.v_pu))), 6),
            "socp_p_loss_kw": round(socp.p_loss_kw, 3),
            "socp_cone_gap_max": float(socp.cone_gap_max),
        },
        "closed_loop_5seed": {
            "rolling_milp_reward": f"{np.mean(milp_rew):.3f} ± {np.std(milp_rew):.3f}",
            "socp_rolling_milp_reward": f"{np.mean(socp_rew):.3f} ± {np.std(socp_rew):.3f}",
            "mean_end_p_loss_kw": round(float(np.mean(socp_loss)) if socp_loss else 0.0, 3),
        },
    }


def _bench_async_and_gnn(device: str = "cuda") -> dict:
    # 23a: Async Gossip-ADMM under packet drop & stale delay
    """异步 Gossip-ADMM 丢包压力 + GNN-MAPPO 拓扑重构基准。"""
    admm_rows = []
    for label, drop, delay in [("Sync-ADMM (drop=0)", 0.0, 0), ("Async-Gossip (drop=0.15, d=1)", 0.15, 1), ("Async-Gossip (drop=0.35, d=2)", 0.35, 2)]:
        rews = []
        gaps = []
        delivs = []
        for s in range(5):
            e = V2GEnv(seed=s, zone_buses=(6, 18, 30), volt_var=True, robust_tube=True)
            if drop == 0.0 and delay == 0:
                pol = DistributedADMMPolicy(e.day, zone_buses=(6, 18, 30))
                run_episode(e, pol)
                gaps.append(0.0); delivs.append(100.0)
            else:
                pol = AsyncGossipADMMPolicy(e.day, zone_buses=(6, 18, 30), drop_prob=drop, max_delay=delay, seed=s)
                run_episode(e, pol)
                gaps.append(pol.last_consensus_gap)
                delivs.append(100.0 * pol.msg_delivered / max(1, pol.msg_sent))
            rews.append(e.ledger["reward"])
        admm_rows.append({
            "mode": label,
            "reward_mean": round(float(np.mean(rews)), 3),
            "reward_std": round(float(np.std(rews)), 3),
            "delivery_pct": round(float(np.mean(delivs)), 2),
        })

    # 23b: CTDE-MAPPO vs GNN-MAPPO on nominal + tie-reconfigured topology
    env_tr = V2GEnv(seed=0, zone_buses=(6, 18, 30), volt_var=True, reward_shaping=True, robust_tube=True)
    ctde_pol, _ = train_ctde_mappo(env_tr, zone_buses=(6, 18, 30), episodes=80, seed=0, device=device)
    gnn_pol, _ = train_gnn_mappo(env_tr, zone_buses=(6, 18, 30), episodes=80, seed=0, device=device)

    ctde_norm, gnn_norm, gnn_reconf = [], [], []
    reconf_grid = env_tr.grid.reconfigure_tie(open_edge=(11, 12), close_edge=(22, 12))
    for s in range(5):
        e1 = V2GEnv(seed=s, zone_buses=(6, 18, 30), volt_var=True, robust_tube=True)
        run_episode(e1, ctde_pol); ctde_norm.append(e1.ledger["reward"])

        e2 = V2GEnv(seed=s, zone_buses=(6, 18, 30), volt_var=True, robust_tube=True)
        run_episode(e2, gnn_pol); gnn_norm.append(e2.ledger["reward"])

        e3 = V2GEnv(seed=s, zone_buses=(6, 18, 30), volt_var=True, robust_tube=True)
        e3.grid = reconf_grid
        o = e3.reset(seed=s); done = False
        act_topo = gnn_pol.act_with_topology
        assert act_topo is not None
        while not done:
            o, _, done, _ = e3.step(act_topo(o, use_reconf=True))
        gnn_reconf.append(e3.ledger["reward"])

    return {
        "async_gossip_admm": admm_rows,
        "ctde_vs_gnn_mappo": {
            "ctde_mappo_5seed": round(float(np.mean(ctde_norm)), 3),
            "gnn_mappo_nominal_5seed": round(float(np.mean(gnn_norm)), 3),
            "gnn_mappo_reconfigured_5seed": round(float(np.mean(gnn_reconf)), 3),
        },
    }


def _bench_stackelberg() -> dict:
    """Stackelberg 动态定价博弈基准。"""
    flats, eqs, waits_f, waits_e, users = [], [], [], [], []
    env_ref = V2GEnv(seed=0, zone_buses=(6, 18, 30))
    for s in range(5):
        res = solve_stackelberg_pricing(env_ref.day, n_ev=20, seed=s, early_leave_prob=0.12, n_candidates=10)
        flats.append(res["baseline_flat_tariff"]["leader_objective"])
        eqs.append(res["stackelberg_equilibrium"]["leader_objective"])
        waits_f.append(res["baseline_flat_tariff"]["mean_wait_min"])
        waits_e.append(res["stackelberg_equilibrium"]["mean_wait_min"])
        users.append(res["stackelberg_equilibrium"]["user_saving_yuan"])
    return {
        "flat_tariff_obj_5seed": round(float(np.mean(flats)), 3),
        "stackelberg_eq_obj_5seed": round(float(np.mean(eqs)), 3),
        "gain_yuan_per_day": round(float(np.mean(eqs) - np.mean(flats)), 3),
        "flat_wait_min": round(float(np.mean(waits_f)), 3),
        "eq_wait_min": round(float(np.mean(waits_e)), 3),
        "mean_user_saving_yuan": round(float(np.mean(users)), 3),
    }


def _bench_da_rt_market() -> dict:
    """日前-实时两级市场对冲申报基准。"""
    mkt = TwoStageElectricityMarket(up_imbalance_mult=1.65, dn_imbalance_mult=0.55, reserve_clawback_mult=1.50)
    # 用 seed=0 作为日前期望预测，在实时未见扰动种子 5..9 上做两级结算
    out = {}
    for name, pol_cls in [
        ("Rule", lambda e: RuleBasedPolicy()),
        ("DP-MPC", lambda e: MPCPolicy(e.day)),
        ("Rolling-MILP", lambda e: RollingMILPPolicy(e.day, horizon=10)),
        ("SOCP-Rolling-MILP", lambda e: SOCPRollingMILPPolicy(e.day, grid=e.grid, zone_buses=(6, 18, 30), horizon=10)),
    ]:
        e_fc = V2GEnv(seed=0, zone_buses=(6, 18, 30), volt_var=True, robust_tube=True)
        run_episode(e_fc, pol_cls(e_fc))
        p_fc = np.array([h["p_total_kw"] for h in e_fc.history])
        r_up = np.array([h["up_kw"] for h in e_fc.history])
        r_dn = np.array([h["dn_kw"] for h in e_fc.history])
        sigma = np.maximum(5.0, 0.25 * np.abs(p_fc))

        per_kappa = {}
        for kappa in (0.0, 0.8, 1.5):
            bid = mkt.build_da_bid(p_fc, r_up, r_dn, sigma, risk_kappa=kappa)
            profits, imbs, claws = [], [], []
            for s in range(5, 10):
                e_rt = V2GEnv(seed=s, zone_buses=(6, 18, 30), volt_var=True, robust_tube=True)
                run_episode(e_rt, pol_cls(e_rt))
                st = mkt.settle(e_rt, bid)
                profits.append(st.net_profit_yuan)
                imbs.append(st.rt_imbalance_cost)
                claws.append(st.reserve_clawback)
            per_kappa[f"kappa_{kappa}"] = {
                "net_profit_mean": round(float(np.mean(profits)), 3),
                "net_profit_std": round(float(np.std(profits)), 3),
                "rt_imbalance_cost": round(float(np.mean(imbs)), 3),
                "reserve_clawback": round(float(np.mean(claws)), 3),
            }
        out[name] = per_kappa
    return out


def _plot_frontier(rep: dict, out_png: Path) -> None:
    """绘制前沿机理四联图（结果目录副本）。"""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), dpi=180)
    # 1. Continual TTA + ACI
    ax = axes[0, 0]
    i22 = rep["continual_tta"]
    bars = ["Static Mamba\n(Fixed Split)", "Continual-TTA\n+ ACI"]
    maes = [i22["static_mamba"]["ood_mae_soh_pts"], i22["continual_tta_aci"]["ood_mae_soh_pts"]]
    covs = [i22["static_mamba"]["empirical_coverage_pct"], i22["continual_tta_aci"]["empirical_coverage_pct"]]
    ax2 = ax.twinx()
    ax.bar([0, 1], maes, width=0.35, color=["#64748b", "#059669"], label="OOD MAE (SOH pts)")
    ax2.plot([0, 1], covs, "o--", color="#d97706", lw=2, ms=7, label="Coverage (%)")
    ax2.axhline(90.0, ls=":", color="#dc2626", lw=1.2, label="90% Target")
    ax.set_xticks([0, 1]); ax.set_xticklabels(bars, fontsize=8)
    ax.set_ylabel("OOD MAE (SOH %)"); ax2.set_ylabel("Empirical Coverage (%)")
    ax.set_title("Nature Drift OOD Continual TTA + ACI")

    # 2. Gossip-ADMM & GNN-MAPPO
    ax = axes[0, 1]
    admm = rep["async_and_gnn"]["async_gossip_admm"]
    labels = [r["mode"].split(" (")[0] + "\n(" + r["mode"].split("(")[1] for r in admm]
    vals = [r["reward_mean"] for r in admm]
    ax.bar(range(len(vals)), vals, color=["#2563eb", "#7c3aed", "#db2777"])
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Daily Reward (yuan)"); ax.set_title("Async Gossip-ADMM Drop Tolerance")

    # 3. Stackelberg Pricing
    ax = axes[1, 0]
    i24 = rep["stackelberg"]
    ax.bar(["Flat Tariff\n(Early Unplug)", "Stackelberg Eq.\n"],
           [i24["flat_tariff_obj_5seed"], i24["stackelberg_eq_obj_5seed"]],
           color=["#94a3b8", "#0284c7"], width=0.45)
    ax.set_ylabel("Leader Objective (yuan/day)")
    ax.set_title(f"Stackelberg Eq. (+{i24['gain_yuan_per_day']:.1f} yuan/d)")

    # 4. DA+RT Two-Stage Market
    ax = axes[1, 1]
    i25 = rep["da_rt_market"]
    pols = list(i25.keys())
    x_pos = np.arange(len(pols))
    w = 0.35
    k0 = [i25[p]["kappa_0.0"]["net_profit_mean"] for p in pols]
    k1 = [i25[p]["kappa_1.5"]["net_profit_mean"] for p in pols]
    ax.bar(x_pos - w / 2, k0, width=w, color="#f97316", label="Naive DA (kappa=0)")
    ax.bar(x_pos + w / 2, k1, width=w, color="#16a34a", label="Conformal Hedged (kappa=1.5)")
    ax.set_xticks(x_pos); ax.set_xticklabels(pols, fontsize=8, rotation=10)
    ax.set_ylabel("DA+RT Net Profit (yuan/day)"); ax.legend(fontsize=7.5)
    ax.set_title("Two-Stage DA+RT Market Settlement")

    plt.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main():
    """入口：五项前沿机理综合基准。"""
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--swanlab", action="store_true")
    p.add_argument("--swanlab-project", default="v2g-twin")
    args = p.parse_args()

    t0 = time.perf_counter()
    sl = None
    if args.swanlab:
        import swanlab
        sl = swanlab.init(project=args.swanlab_project, experiment_name="frontier")

    tta = _bench_continual_tta(device=args.device)
    socp = _bench_socp()
    admm = _bench_async_and_gnn(device=args.device)
    stkl = _bench_stackelberg()
    dart = _bench_da_rt_market()

    out_dir = REPO_ROOT / "results" / "frontier"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = {
        "continual_tta": tta,
        "socp_opf": socp,
        "async_and_gnn": admm,
        "stackelberg": stkl,
        "da_rt_market": dart,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot_frontier(rep, out_dir / "frontier.png")

    if sl is not None:
        sl.log({
            "tta/static_mae": tta["static_mamba"]["ood_mae_soh_pts"],
            "tta/tta_mae": tta["continual_tta_aci"]["ood_mae_soh_pts"],
            "tta/tta_cov": tta["continual_tta_aci"]["empirical_coverage_pct"],
            "stkl/eq_gain": stkl["gain_yuan_per_day"],
            "dart/milp_hedged": dart["Rolling-MILP"]["kappa_1.5"]["net_profit_mean"],
        })
        sl.finish()
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
