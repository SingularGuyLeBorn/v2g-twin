"""免重训 SwanLab 曲线补推工具：从本地 .swanlab 与 results JSON 恢复完整训练曲线并按严格单调步上传。

解决早期脚本在同一 run 内先记录无 step 的 hpo 指标、再多次从 step=1 重新计步
导致非单调阶梯被网页端丢弃的问题：将所有曲线按递增 ``step`` 对齐聚合后一次性有序推送，
同时将 核心收敛图与机制图以 ``swanlab.Image`` 同步展示，不重新消耗任何 GPU 算力。
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import swanlab  # noqa: E402
from swanlab.proto.swanlab.record.v1.record_pb2 import Record  # noqa: E402
from swanlab.sdk.internal.core_python.store import DataStoreReader  # noqa: E402


def _extract_swanlab_curves(swan_files):
    """解析 swanlab 记录文件，抽取按 step 对齐的指标曲线。"""
    by_step = {}
    for fn in swan_files:
        p = Path(fn)
        if not p.exists():
            continue
        rdr = DataStoreReader()
        rdr.open(str(p))
        for raw in rdr:
            rec = Record()
            rec.ParseFromString(raw)
            if rec.HasField("scalar"):
                sc = rec.scalar
                if sc.key.startswith("__swanlab__") or not sc.key.startswith("curve_"):
                    continue
                st = max(1, int(sc.step))
                by_step.setdefault(st, {})[sc.key] = float(sc.value.number)
    return by_step


def main():
    """把历史训练曲线与论文图重放到干净的 swanlab 项目。"""
    p = argparse.ArgumentParser()
    p.add_argument("--project", default="v2g-twin-clean")
    args = p.parse_args()

    # 1. 重放全部 DRL 7 家族 × 3 训练种子完整曲线（严格单调 step，纯净项目无历史 0 分组）
    rl_files = sorted(REPO_ROOT.glob("swanlog/run-*-kv9dmcyk/run-*.swanlab")) + \
               sorted(REPO_ROOT.glob("swanlog/run-*-7kkbh8b0/run-*.swanlab"))
    curves_by_step = _extract_swanlab_curves(rl_files)

    run_rl = swanlab.init(
        project=args.project,
        experiment_name="DRL_All_7_Families_Curves",
        description="Full training curves for all 7 HPO+PlateauEscape DRL families (3 seeds each).",
    )
    for st in sorted(curves_by_step):
        run_rl.log(curves_by_step[st], step=st)

    for fig_name in ("hpo_rl.png", "convergence_ea.png", "mechanisms.png", "frontier.png"):
        fp = REPO_ROOT / "paper" / "figures" / fig_name
        if fp.exists():
            run_rl.log({f"Figures/{fig_name}": swanlab.Image(str(fp))})
    run_rl.finish()

    # 2. 推送 EA (SA-CMA-ES / DE-Adaptive / NSGA-III) 收敛与帕累托序列
    ea_rep_p = REPO_ROOT / "results" / "v3_hpo_ea" / "report.json"
    if ea_rep_p.exists():
        ea_rep = json.loads(ea_rep_p.read_text(encoding="utf-8"))
        run_ea = swanlab.init(
            project=args.project,
            experiment_name="EA_HPO_and_NSGA3_Pareto",
            description="SA-CMA-ES / DE HPO sensitivity and 21-point 3-objective NSGA-III Pareto front.",
        )
        cma_trials = ea_rep.get("SA-CMA-ES", {}).get("trials_summary", [])
        de_trials = ea_rep.get("DE-Adaptive", {}).get("trials_summary", [])
        for i in range(max(len(cma_trials), len(de_trials))):
            pl = {}
            if i < len(cma_trials):
                pl["EA_HPO/SA_CMA_ES"] = float(cma_trials[i]["val"])
            if i < len(de_trials):
                pl["EA_HPO/DE_Adaptive"] = float(de_trials[i]["val"])
            run_ea.log(pl, step=i + 1)

        pareto = ea_rep.get("NSGA-III", {}).get("pareto_3obj", [])
        for j, pt in enumerate(sorted(pareto, key=lambda x: x["net_op_cost"])):
            run_ea.log({
                "NSGA3_Pareto/net_op_cost": float(pt["net_op_cost"]),
                "NSGA3_Pareto/soh_loss_pct": float(pt["soh_loss_pct"]),
                "NSGA3_Pareto/v_dev_pu": float(pt["v_dev_pu"]),
            }, step=100 + j + 1)
        run_ea.finish()

    print(f"Replayed {len(curves_by_step)} monotonic RL curve steps cleanly to project={args.project}.")


if __name__ == "__main__":
    main()
