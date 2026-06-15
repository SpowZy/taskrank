"""Composable ranking policies.

A *policy* maps a candidate frame to a score per candidate; the marketplace then
shows candidates in descending score order. Decoupling the policy from the model
lets us A/B-test ranking *strategies* (relevance-only vs. multi-objective vs.
multi-objective + uplift) while holding the trained model fixed.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from taskrank.config import Config
from taskrank.models import MarketplaceRanker
from taskrank.objectives import MultiObjectiveScorer, normalize_within_sessions
from taskrank.uplift import apply_uplift


class RankingPolicy(ABC):
    name: str = "policy"

    @abstractmethod
    def score(self, df: pd.DataFrame) -> np.ndarray:  # pragma: no cover - interface
        ...


class HeuristicPolicy(RankingPolicy):
    """Non-ML baseline: rank by displayed rating (what a naive site might do)."""

    name = "baseline_rating"

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return df["displayed_rating"].to_numpy(dtype=float)


class ModelPolicy(RankingPolicy):
    """Model-driven policy with optional multi-objective blend and uplift."""

    def __init__(
        self,
        model: MarketplaceRanker,
        config: Config,
        use_multi_objective: bool = True,
        use_uplift: bool = False,
        name: str | None = None,
    ):
        self.model = model
        self.config = config
        self.use_multi_objective = use_multi_objective
        self.use_uplift = use_uplift
        self.scorer = MultiObjectiveScorer(
            config.objectives.weights, config.objectives.normalize
        )
        if name is None:
            name = "multi_objective" if use_multi_objective else "relevance_only"
            if use_uplift:
                name += "+uplift"
        self.name = name

    def score(self, df: pd.DataFrame) -> np.ndarray:
        comp = self.model.predict_components(df)
        sess = df["session_id"].to_numpy()
        if self.use_multi_objective:
            base = self.scorer.score(comp, sess).score
        else:
            base = normalize_within_sessions(comp.close_score, sess, self.config.objectives.normalize)
        if self.use_uplift:
            base = apply_uplift(base, df, self.config.uplift)
        return base


def standard_policies(model: MarketplaceRanker, config: Config) -> list[RankingPolicy]:
    """The four policies compared in the demo / README."""
    return [
        HeuristicPolicy(),
        ModelPolicy(model, config, use_multi_objective=False, use_uplift=False),
        ModelPolicy(model, config, use_multi_objective=True, use_uplift=False),
        ModelPolicy(model, config, use_multi_objective=True, use_uplift=True),
    ]
