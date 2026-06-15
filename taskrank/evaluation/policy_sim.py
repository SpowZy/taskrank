"""Counterfactual policy simulation.

NDCG tells us whether the ranker orders candidates well, but the business cares
about *outcomes*. Here we replay each session under a policy's ordering and use
the simulator's latent ground truth to compute what would actually happen:

    examined(rank)      = 1 / (1 + rank) ** eta          # position bias
    P(book | shown)     = examined(rank) * true_book_prob

From that we derive revenue, close rate, satisfaction, and, critically, how
much exposure and how many bookings flow to *new* taskers. Expected values are
used for the headline metrics (low variance, reproducible);
:func:`sample_session_outcomes` draws stochastic outcomes for A/B simulation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class PolicyMetrics:
    name: str
    revenue_per_session: float
    close_rate: float
    avg_satisfaction: float
    bookings_per_session: float
    new_tasker_topk_share: float   # share of top-k slots given to new taskers
    new_tasker_booking_share: float

    def as_dict(self) -> dict:
        return asdict(self)


def _ranked_examination(df: pd.DataFrame, scores: np.ndarray, eta: float) -> np.ndarray:
    """Position-bias examination probability for each row under ``scores``."""
    s = pd.DataFrame({"sid": df["session_id"].to_numpy(), "score": np.asarray(scores, dtype=float)})
    rank = s.groupby("sid")["score"].rank(ascending=False, method="first").to_numpy() - 1.0
    return 1.0 / np.power(1.0 + rank, eta), rank


def simulate_scores(
    df: pd.DataFrame, scores: np.ndarray, name: str = "policy", eta: float = 1.0, top_k: int = 5
) -> PolicyMetrics:
    """Compute business metrics for an explicit score vector (reusable in sweeps)."""
    exam, rank = _ranked_examination(df, scores, eta)

    true_p = df["true_book_prob"].to_numpy()
    rev = df["revenue_if_booked"].to_numpy()
    sat = df["satisfaction_if_booked"].to_numpy()
    is_new = df["is_new"].to_numpy(dtype=float)
    sid = df["session_id"].to_numpy()

    exp_book = exam * true_p                      # expected bookings per impression
    work = pd.DataFrame(
        {"sid": sid, "exp_book": exp_book, "rev": exp_book * rev, "is_new": is_new,
         "in_topk": (rank < top_k).astype(float), "log1m": np.log1p(-np.clip(exp_book, 0, 0.999999))}
    )
    per_session = work.groupby("sid").agg(
        exp_book=("exp_book", "sum"),
        rev=("rev", "sum"),
        log1m=("log1m", "sum"),
    )
    n_sessions = len(per_session)
    bookings_per_session = float(per_session["exp_book"].mean())
    revenue_per_session = float(per_session["rev"].mean())
    close_rate = float((1.0 - np.exp(per_session["log1m"].to_numpy())).mean())

    total_book = exp_book.sum()
    avg_satisfaction = float((exp_book * sat).sum() / max(total_book, 1e-9))
    new_tasker_booking_share = float((exp_book * is_new).sum() / max(total_book, 1e-9))
    topk_mask = rank < top_k
    new_tasker_topk_share = float(is_new[topk_mask].sum() / max(topk_mask.sum(), 1))

    return PolicyMetrics(
        name=name,
        revenue_per_session=revenue_per_session,
        close_rate=close_rate,
        avg_satisfaction=avg_satisfaction,
        bookings_per_session=bookings_per_session,
        new_tasker_topk_share=new_tasker_topk_share,
        new_tasker_booking_share=new_tasker_booking_share,
    )


def simulate_policy(
    df: pd.DataFrame, policy, eta: float = 1.0, top_k: int = 5
) -> PolicyMetrics:
    """Convenience wrapper: score with a policy object, then simulate outcomes."""
    return simulate_scores(
        df, policy.score(df), getattr(policy, "name", "policy"), eta, top_k
    )


def sample_session_outcomes(
    df: pd.DataFrame, scores: np.ndarray, eta: float, rng: np.random.Generator
) -> pd.DataFrame:
    """Draw stochastic per-session outcomes (for A/B simulation)."""
    exam, _ = _ranked_examination(df, scores, eta)
    true_p = df["true_book_prob"].to_numpy()
    booked = (rng.random(len(df)) < (exam * true_p)).astype(float)
    work = pd.DataFrame(
        {"sid": df["session_id"].to_numpy(), "booked": booked, "rev": booked * df["revenue_if_booked"].to_numpy()}
    )
    out = work.groupby("sid").agg(revenue=("rev", "sum"), bookings=("booked", "sum"))
    out["converted"] = (out["bookings"] > 0).astype(float)
    return out.reset_index()
