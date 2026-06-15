"""Offline ranking metrics.

* :func:`ndcg_at_k` / :func:`recall_at_k`, standard supervised ranking quality.
* :func:`ips_policy_value`, an *off-policy* (counterfactual) estimator. Logged
  bookings are biased by the position they were shown at; dividing by the
  logging examination propensity yields an unbiased estimate of how many
  bookings a *new* ranking would have earned in its top-k, without deploying it.
  This is the position-based IPS estimator from counterfactual LTR
  (Joachims, Swaminathan & Schnabel, 2017).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _dcg(gains: np.ndarray) -> float:
    discounts = 1.0 / np.log2(np.arange(2, gains.size + 2))
    return float(np.sum(gains * discounts))


def ndcg_at_k(y_true, y_score, session_ids, k: int = 5) -> float:
    """Mean NDCG@k over sessions, using exponential gain (2**rel - 1)."""
    frame = pd.DataFrame(
        {"s": np.asarray(session_ids), "t": np.asarray(y_true, dtype=float), "p": np.asarray(y_score, dtype=float)}
    )
    scores: list[float] = []
    for _, g in frame.groupby("s", sort=False):
        rel = g["t"].to_numpy()
        order = np.argsort(-g["p"].to_numpy(), kind="stable")
        dcg = _dcg(2.0 ** rel[order][:k] - 1.0)
        idcg = _dcg(2.0 ** np.sort(rel)[::-1][:k] - 1.0)
        if idcg > 0:
            scores.append(dcg / idcg)
    return float(np.mean(scores)) if scores else 0.0


def recall_at_k(y_true_binary, y_score, session_ids, k: int = 5) -> float:
    """Fraction of each session's relevant items captured in the top-k."""
    frame = pd.DataFrame(
        {"s": np.asarray(session_ids), "t": np.asarray(y_true_binary, dtype=float), "p": np.asarray(y_score, dtype=float)}
    )
    scores: list[float] = []
    for _, g in frame.groupby("s", sort=False):
        total = g["t"].sum()
        if total <= 0:
            continue
        order = np.argsort(-g["p"].to_numpy(), kind="stable")
        scores.append(float(g["t"].to_numpy()[order][:k].sum() / total))
    return float(np.mean(scores)) if scores else 0.0


def ips_policy_value(
    df: pd.DataFrame,
    new_scores: np.ndarray,
    k: int = 5,
    propensity_col: str = "examination_prob",
    booked_col: str = "logged_booked",
    session_col: str = "session_id",
    propensity_floor: float = 0.05,
) -> float:
    """Counterfactual estimate of bookings-in-top-k per session for a new policy."""
    tmp = pd.DataFrame(
        {
            "s": df[session_col].to_numpy(),
            "p": np.maximum(df[propensity_col].to_numpy(), propensity_floor),
            "b": df[booked_col].to_numpy(dtype=float),
            "score": np.asarray(new_scores, dtype=float),
        }
    )
    tmp["rank"] = tmp.groupby("s")["score"].rank(ascending=False, method="first") - 1
    topk = tmp[tmp["rank"] < k]
    n_sessions = tmp["s"].nunique()
    return float((topk["b"] / topk["p"]).sum() / max(n_sessions, 1))
