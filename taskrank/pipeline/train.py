"""Training pipeline (CLI: ``taskrank-train`` / ``python -m taskrank.pipeline.train``)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from taskrank.config import load_config
from taskrank.data import simulate_marketplace, split_by_session
from taskrank.evaluation import ndcg_at_k
from taskrank.models import MarketplaceRanker


def run_training(config_path: str | None = None, out_dir: str = "artifacts") -> dict:
    cfg = load_config(config_path)

    df = simulate_marketplace(cfg.data, seed=cfg.seed)
    train_df, test_df = split_by_session(df, cfg.data.test_size, cfg.seed)
    fit_df, valid_df = split_by_session(train_df, 0.20, cfg.seed + 1)  # for early stopping

    model = MarketplaceRanker(cfg.model)
    model.fit(fit_df, valid_df)

    comp = model.predict_components(test_df)
    sid, rel = test_df["session_id"], test_df["relevance"]
    metrics = {
        "ndcg@5": ndcg_at_k(rel, comp.close_score, sid, 5),
        "ndcg@10": ndcg_at_k(rel, comp.close_score, sid, 10),
        "baseline_rating_ndcg@5": ndcg_at_k(rel, test_df["displayed_rating"], sid, 5),
        **model.train_metrics,
    }

    model.save(out_dir)
    Path(out_dir, "eval_ranking.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    lift = metrics["ndcg@5"] - metrics["baseline_rating_ndcg@5"]
    print("[train] held-out ranking quality")
    print(f"  NDCG@5  = {metrics['ndcg@5']:.4f}  (rating-sort baseline {metrics['baseline_rating_ndcg@5']:.4f}, +{lift:.4f})")
    print(f"  NDCG@10 = {metrics['ndcg@10']:.4f}")
    print(f"  best_iteration = {metrics['best_iteration']}  | model -> {out_dir}/model.joblib")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the TaskRank ranking model.")
    ap.add_argument("--config", default=None, help="path to a YAML config (defaults to built-ins)")
    ap.add_argument("--out", default="artifacts", help="artifact output directory")
    args = ap.parse_args()
    run_training(args.config, args.out)


if __name__ == "__main__":
    main()
