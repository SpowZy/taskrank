"""Multi-objective scoring.

The ranker, revenue head and satisfaction head produce three signals on
different scales. We normalise each *within a session* (so a candidate is judged
against the others competing for the same booking), then take a weighted sum.

Why within-session normalisation? Because ranking is a per-query decision: a
$200 revenue prediction means "high" in a cheap category and "low" in an
expensive one. Min-max within the session makes the weighted trade-off
comparable everywhere, and is order-preserving so it never distorts a single
objective on its own.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from taskrank.config import ObjectiveWeights

_EPS = 1e-9


def normalize_within_sessions(values, session_ids, method: str = "minmax") -> np.ndarray:
    """Scale ``values`` to ~[0, 1] independently within each session."""
    s = pd.Series(np.asarray(values, dtype=float))
    grouped = s.groupby(np.asarray(session_ids))
    if method == "rank":
        return grouped.rank(pct=True).to_numpy()
    # default: min-max
    mn = grouped.transform("min")
    mx = grouped.transform("max")
    return ((s - mn) / (mx - mn + _EPS)).to_numpy()


@dataclass
class ObjectiveScores:
    close: np.ndarray
    revenue: np.ndarray
    satisfaction: np.ndarray
    score: np.ndarray


class MultiObjectiveScorer:
    """Combine close / revenue / satisfaction into one ranking score."""

    def __init__(self, weights: ObjectiveWeights | None = None, normalize: str = "minmax"):
        self.weights = weights or ObjectiveWeights()
        self.normalize = normalize

    def score(self, components, session_ids) -> ObjectiveScores:
        sess = np.asarray(session_ids)
        close_n = normalize_within_sessions(components.close_score, sess, self.normalize)

        # Expected revenue *contribution* ~ booking propensity x commission.
        # close_n is a within-session proxy for relative booking propensity.
        exp_rev_contrib = close_n * components.exp_revenue
        rev_n = normalize_within_sessions(exp_rev_contrib, sess, self.normalize)
        sat_n = normalize_within_sessions(components.exp_satisfaction, sess, self.normalize)

        w = self.weights
        final = w.close * close_n + w.revenue * rev_n + w.satisfaction * sat_n
        return ObjectiveScores(close=close_n, revenue=rev_n, satisfaction=sat_n, score=final)


def pareto_front(points: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated rows (all objectives maximised).

    Used for trade-off analysis: sweeping objective weights traces out a Pareto
    frontier of (revenue, close, satisfaction) operating points.
    """
    points = np.asarray(points, dtype=float)
    n = points.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        dominated = np.all(points >= points[i], axis=1) & np.any(points > points[i], axis=1)
        if np.any(dominated):
            keep[i] = False
    return keep
