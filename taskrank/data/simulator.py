"""Synthetic two-sided marketplace simulator.

We don't have TaskRabbit's data, so we *generate* a marketplace whose dynamics
mirror the real problem the role describes. The design goal is that the three
business objectives genuinely **trade off** against each other, and that the
"uplift inexperienced taskers" problem is real rather than decorative:

* **Close rate vs. revenue**, cheaper taskers convert better but earn the
  marketplace less commission per booking.
* **Close rate vs. satisfaction**, the highest-converting tasker is not always
  the one who delivers the best experience.
* **Cold start**, a new tasker's *displayed* rating is a noisy estimate of
  their true quality (few reviews). A purely exploitative ranker therefore
  under-ranks genuinely good newcomers, starving them of the bookings they need
  to build a track record. That is exactly the gap the uplift module addresses.

Every column prefixed with ``true_`` is latent ground truth used only by the
evaluator/simulator. The model is trained on observable columns
(:data:`FEATURE_COLUMNS`) only, it never sees the latent quality.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from taskrank.config import DataConfig

# --- Schema ----------------------------------------------------------------
NUMERIC_FEATURES: list[str] = [
    "past_tasks",
    "tenure_days",
    "is_new",
    "displayed_rating",
    "num_reviews",
    "price_per_hour",
    "est_hours",
    "response_time_hrs",
    "completion_rate",
    "distance_km",
    "category_match",
]
CATEGORICAL_COLUMNS: list[str] = ["category", "region"]
FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_COLUMNS
TARGET_RELEVANCE: str = "relevance"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def simulate_marketplace(cfg: DataConfig, seed: int = 42) -> pd.DataFrame:
    """Generate a marketplace impression log.

    Each row is a *candidate tasker shown within a search session*. A session is
    the learning-to-rank "query": one client searching one category in one
    region, with several candidate taskers competing for the booking.

    Returns a tidy :class:`pandas.DataFrame` sorted by ``session_id`` (so it can
    be fed straight to the ranker, which requires grouped queries).
    """
    rng = np.random.default_rng(seed)
    n_sessions = cfg.n_sessions
    n_cat = len(cfg.categories)
    n_reg = len(cfg.regions)

    # Variable number of candidates per session.
    counts = rng.integers(cfg.min_candidates, cfg.max_candidates + 1, size=n_sessions)
    total = int(counts.sum())
    session_id = np.repeat(np.arange(n_sessions), counts)

    # Session-level request context (shared by all candidates in the session).
    cat_idx_session = rng.integers(0, n_cat, size=n_sessions)
    reg_idx_session = rng.integers(0, n_reg, size=n_sessions)
    cat_idx = np.repeat(cat_idx_session, counts)
    reg_idx = np.repeat(reg_idx_session, counts)

    # --- Tasker attributes (per impression) --------------------------------
    is_new = rng.random(total) < cfg.new_tasker_fraction
    true_quality = rng.beta(2.0, 2.0, size=total)  # latent skill in (0, 1)

    past_new = np.minimum(rng.poisson(1.0, size=total), 5)
    past_exp = (rng.lognormal(mean=3.2, sigma=0.7, size=total)).astype(int) + 5
    past_tasks = np.where(is_new, past_new, past_exp)

    tenure_days = np.where(
        is_new,
        rng.integers(1, 60, size=total),
        rng.integers(60, 1500, size=total),
    )
    num_reviews = np.maximum(0, (past_tasks * rng.uniform(0.5, 0.9, size=total)).astype(int))

    # Displayed rating: a noisy observation of true quality. Crucially, the
    # noise is much larger for new taskers (the cold-start signal problem).
    rating_noise = np.where(is_new, cfg.rating_noise_new, cfg.rating_noise_exp)
    displayed_rating = np.clip(
        3.2 + 1.6 * true_quality + rng.normal(0.0, rating_noise, size=total), 1.0, 5.0
    )

    base_price = 18.0 + 7.0 * cat_idx  # category-driven price level
    price_per_hour = np.round(
        base_price * (0.8 + 0.5 * true_quality) * rng.lognormal(0.0, 0.15, size=total), 2
    )
    price_ratio = price_per_hour / base_price  # ~1.0, drives price sensitivity
    est_hours = np.round(rng.uniform(1.0, 6.0, size=total), 1)

    response_time_hrs = np.clip(
        rng.exponential(4.0, size=total) * (1.2 - 0.4 * true_quality), 0.1, 48.0
    )
    completion_rate = np.clip(
        0.78 + 0.20 * true_quality + rng.normal(0.0, np.where(is_new, 0.08, 0.03)), 0.4, 1.0
    )
    distance_km = np.round(rng.uniform(0.5, 30.0, size=total), 1)
    category_match = rng.uniform(0.5, 1.0, size=total)

    # --- Latent outcome model (ground truth) -------------------------------
    utility = (
        -1.8
        + 2.4 * true_quality
        + 1.3 * (category_match - 0.70)
        - 1.6 * (price_ratio - 1.0)        # price sensitivity => close/revenue tension
        - 0.9 * (distance_km / 30.0)
        - 0.6 * (response_time_hrs / 48.0)
        + 0.8 * (completion_rate - 0.80)
    )
    true_book_prob = _sigmoid(utility)
    revenue_if_booked = np.round(price_per_hour * est_hours * cfg.take_rate, 2)
    satisfaction_if_booked = np.clip(
        2.6 + 2.4 * true_quality + rng.normal(0.0, 0.40, size=total), 1.0, 5.0
    )

    # Graded relevance label for LambdaMART: booking propensity bucketed 0..4.
    relevance = np.digitize(true_book_prob, [0.10, 0.25, 0.45, 0.70]).astype(int)

    df = pd.DataFrame(
        {
            "session_id": session_id,
            "tasker_id": np.arange(total),
            "category": pd.Categorical.from_codes(cat_idx, categories=cfg.categories),
            "region": pd.Categorical.from_codes(reg_idx, categories=cfg.regions),
            "past_tasks": past_tasks,
            "tenure_days": tenure_days,
            "is_new": is_new.astype(int),
            "displayed_rating": np.round(displayed_rating, 3),
            "num_reviews": num_reviews,
            "price_per_hour": price_per_hour,
            "est_hours": est_hours,
            "response_time_hrs": np.round(response_time_hrs, 3),
            "completion_rate": np.round(completion_rate, 4),
            "distance_km": distance_km,
            "category_match": np.round(category_match, 4),
            # latent ground truth (evaluator only) -------------------------
            "true_quality": np.round(true_quality, 4),
            "true_book_prob": np.round(true_book_prob, 4),
            "revenue_if_booked": revenue_if_booked,
            "satisfaction_if_booked": np.round(satisfaction_if_booked, 3),
            "relevance": relevance,
        }
    )

    # --- Logging policy + position bias (for off-policy/IPS evaluation) ----
    # The production logs come from *some* deployed ranker. We emulate it with a
    # rating-driven heuristic, then record position-based examination so we can
    # later estimate a new policy's value counterfactually (IPS).
    logging_score = (
        df["displayed_rating"].to_numpy()
        + 0.5 * df["category_match"].to_numpy()
        + rng.normal(0.0, 0.3, size=total)
    )
    df["_logging_score"] = logging_score
    df["logged_position"] = (
        df.groupby("session_id")["_logging_score"].rank(ascending=False, method="first").astype(int) - 1
    )
    df.drop(columns="_logging_score", inplace=True)
    df["examination_prob"] = 1.0 / np.power(1.0 + df["logged_position"].to_numpy(), cfg.position_bias_eta)
    examined = rng.random(total) < df["examination_prob"].to_numpy()
    df["logged_examined"] = examined.astype(int)
    df["logged_booked"] = (
        (rng.random(total) < (examined * df["true_book_prob"].to_numpy()))
    ).astype(int)

    return df.sort_values("session_id", kind="mergesort").reset_index(drop=True)


def split_by_session(
    df: pd.DataFrame, test_size: float = 0.25, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole sessions (never split a query across train/test)."""
    rng = np.random.default_rng(seed)
    sessions = df["session_id"].unique()
    rng.shuffle(sessions)
    n_test = int(round(len(sessions) * test_size))
    test_sessions = set(sessions[:n_test].tolist())
    is_test = df["session_id"].isin(test_sessions)
    train = df.loc[~is_test].sort_values("session_id", kind="mergesort").reset_index(drop=True)
    test = df.loc[is_test].sort_values("session_id", kind="mergesort").reset_index(drop=True)
    return train, test
