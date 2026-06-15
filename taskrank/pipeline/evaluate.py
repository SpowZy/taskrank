"""Evaluation pipeline: compare policies, run an A/B test, trace the Pareto
frontier, and write a report + plots.

CLI: ``taskrank-eval`` / ``python -m taskrank.pipeline.evaluate``.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from taskrank.config import ObjectiveWeights, load_config
from taskrank.data import simulate_marketplace, split_by_session
from taskrank.evaluation import ips_policy_value, simulate_policy, simulate_scores
from taskrank.experiments import power_analysis, run_ab_test
from taskrank.models import MarketplaceRanker
from taskrank.objectives import MultiObjectiveScorer, pareto_front
from taskrank.policy import standard_policies

# The objective weights directly trade off revenue against close rate; we trace
# that frontier (satisfaction is shown as colour, new-tasker uplift is the
# separate lever quantified in the policy comparison).
_PARETO_OBJECTIVES = ["revenue_per_session", "close_rate"]


def _weight_sweep(model, cfg, test_df, eta, k, step: float = 0.25) -> pd.DataFrame:
    """Sweep objective weights over a simplex and simulate each operating point."""
    comp = model.predict_components(test_df)        # predict once, reuse everywhere
    sess = test_df["session_id"].to_numpy()
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, step), 2)
    rows = []
    for wc in grid:
        for wr in grid:
            ws = round(1.0 - wc - wr, 2)
            if ws < -1e-9 or ws > 1.0 + 1e-9:
                continue
            scorer = MultiObjectiveScorer(ObjectiveWeights(float(wc), float(wr), float(ws)), cfg.objectives.normalize)
            score = scorer.score(comp, sess).score
            m = simulate_scores(test_df, score, f"{wc}/{wr}/{ws}", eta, k)
            rows.append({"w_close": wc, "w_revenue": wr, "w_satisfaction": ws, **m.as_dict()})
    sweep = pd.DataFrame(rows)
    sweep["pareto_optimal"] = pareto_front(sweep[_PARETO_OBJECTIVES].to_numpy())
    return sweep


def run_evaluation(
    config_path: str | None = None,
    model_dir: str = "artifacts",
    out_dir: str = "artifacts",
    make_plots: bool = True,
) -> dict:
    cfg = load_config(config_path)
    model = MarketplaceRanker.load(model_dir)

    df = simulate_marketplace(cfg.data, seed=cfg.seed)
    _, test_df = split_by_session(df, cfg.data.test_size, cfg.seed)
    eta, k = cfg.data.position_bias_eta, cfg.evaluation.top_k

    policies = standard_policies(model, cfg)
    rows = []
    for p in policies:
        m = simulate_policy(test_df, p, eta=eta, top_k=k)
        d = m.as_dict()
        d["ips_bookings@k"] = ips_policy_value(test_df, p.score(test_df), k=k)
        rows.append(d)
    table = pd.DataFrame(rows).set_index("name")

    # A/B on a dedicated, larger traffic sample (as in a real launch), not the
    # small offline test split: control = exploitative relevance-only,
    # treatment = the full multi-objective + uplift system.
    by_name = {p.name: p for p in policies}
    control = by_name["relevance_only"]
    treatment = by_name["multi_objective+uplift"]
    ab_df = simulate_marketplace(replace(cfg.data, n_sessions=cfg.ab_test.n_sessions), seed=cfg.seed + 1000)
    ab_rev = run_ab_test(ab_df, control, treatment, "revenue", cfg.ab_test.n_bootstrap, cfg.ab_test.alpha, cfg.ab_test.seed)
    ab_conv = run_ab_test(ab_df, control, treatment, "converted", cfg.ab_test.n_bootstrap, cfg.ab_test.alpha, cfg.ab_test.seed)
    n_needed = power_analysis(ab_rev.mean_control, ab_rev.std_control, mde_rel=0.02, alpha=cfg.ab_test.alpha)

    sweep = _weight_sweep(model, cfg, test_df, eta, k)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(Path(out_dir, "policy_comparison.csv"))
    sweep.round(4).to_csv(Path(out_dir, "weight_sweep.csv"), index=False)
    results = {
        "policies": rows,
        "ab_revenue": ab_rev.as_dict(),
        "ab_converted": ab_conv.as_dict(),
        "power_n_per_arm_2pct_mde": int(n_needed),
    }
    Path(out_dir, "evaluation.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    _write_report(out_dir, cfg, table, ab_rev, ab_conv, sweep, n_needed)

    if make_plots:
        try:
            _make_plots(out_dir, table, sweep)
        except Exception as exc:  # plotting is optional; never fail the pipeline on it
            print(f"[eval] plotting skipped: {exc}")

    print("\n[eval] policy comparison (held-out sessions):")
    print(table[["revenue_per_session", "close_rate", "avg_satisfaction",
                 "new_tasker_topk_share", "new_tasker_booking_share", "ips_bookings@k"]].round(4).to_string())
    print("\n[eval] A/B (relevance_only -> multi_objective+uplift):")
    print("  " + ab_rev.summary())
    print("  " + ab_conv.summary())
    print(f"  power: ~{n_needed:,} sessions/arm to detect a 2% revenue lift.")
    return results


def _write_report(out_dir, cfg, table, ab_rev, ab_conv, sweep, n_needed) -> None:
    base = table.loc["relevance_only"]
    upl = table.loc["multi_objective+uplift"]
    new_exposure_gain = upl["new_tasker_topk_share"] - base["new_tasker_topk_share"]
    rev_change = (upl["revenue_per_session"] - base["revenue_per_session"]) / base["revenue_per_session"]

    md = [
        "# TaskRank, evaluation report",
        "",
        "_Generated by `taskrank.pipeline.evaluate` on held-out sessions._",
        "",
        "## Policy comparison",
        "",
        table[["revenue_per_session", "close_rate", "avg_satisfaction",
               "bookings_per_session", "new_tasker_topk_share", "new_tasker_booking_share",
               "ips_bookings@k"]].round(4).to_markdown(),
        "",
        "## A/B test, relevance-only (control) vs. multi-objective + uplift (treatment)",
        "",
        f"- **Revenue/session**: {ab_rev.summary()}",
        f"- **Conversion (close) rate**: {ab_conv.summary()}",
        f"- **Experiment sizing**: ~{n_needed:,} sessions per arm to detect a 2% revenue lift "
        f"at alpha={cfg.ab_test.alpha}, power=0.80.",
        "",
        "## The cold-start trade-off",
        "",
        f"Moving from a purely exploitative *relevance-only* ranker to *multi-objective + uplift* "
        f"changes new-tasker top-{cfg.evaluation.top_k} exposure by **{new_exposure_gain:+.1%}** "
        f"(from {base['new_tasker_topk_share']:.1%} to {upl['new_tasker_topk_share']:.1%}) "
        f"for a revenue change of **{rev_change:+.1%}**. This is the explicit lever the role asks "
        f"for: trading a little short-term revenue to grow and retain marketplace supply.",
        "",
        "## Pareto frontier",
        "",
        f"`weight_sweep.csv` traces {len(sweep)} weightings of (close, revenue, satisfaction); "
        f"{int(sweep['pareto_optimal'].sum())} sit on the revenue/close-rate Pareto frontier "
        f"(satisfaction shown as colour in `policy_eval.png`).",
        "",
    ]
    Path(out_dir, "REPORT.md").write_text("\n".join(md), encoding="utf-8")


def _make_plots(out_dir, table, sweep) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    metrics = ["revenue_per_session", "close_rate", "avg_satisfaction", "new_tasker_booking_share"]
    norm = table[metrics].copy()
    for m in metrics:
        lo, hi = table[m].min(), table[m].max()
        norm[m] = (table[m] - lo) / (hi - lo + 1e-9)
    norm.plot(kind="bar", ax=axes[0])
    axes[0].set_title("Policy comparison (per-column min-max)")
    axes[0].set_ylabel("normalized value")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(fontsize=8, loc="lower right")

    x, y, c = sweep["close_rate"], sweep["revenue_per_session"], sweep["avg_satisfaction"]
    sc = axes[1].scatter(x, y, c=c, cmap="viridis", s=45)
    pf = sweep["pareto_optimal"].to_numpy()
    front = sweep[pf].sort_values("close_rate")
    axes[1].plot(front["close_rate"], front["revenue_per_session"], "r--", lw=1.0, alpha=0.7)
    axes[1].scatter(x[pf], y[pf], facecolors="none", edgecolors="red", s=140, linewidths=1.6, label="Pareto-optimal")
    fig.colorbar(sc, ax=axes[1], label="avg satisfaction")
    axes[1].set_xlabel("close rate")
    axes[1].set_ylabel("revenue / session")
    axes[1].set_title("Revenue vs. close-rate trade-off (weight sweep)")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(Path(out_dir, "policy_eval.png"), dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate TaskRank policies + run an A/B test.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--model-dir", default="artifacts")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    run_evaluation(args.config, args.model_dir, args.out, make_plots=not args.no_plots)


if __name__ == "__main__":
    main()
