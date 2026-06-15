"""Cold-start uplift for inexperienced taskers.

This is the "uplifting inexperienced taskers" objective made concrete. A purely
exploitative ranker under-ranks new taskers because their *observed* signals are
noisy and sparse, yet some of them are genuinely excellent. Starving them of
impressions is both unfair and bad for long-term marketplace supply.

We add an **optimism-under-uncertainty** bonus, in the spirit of UCB bandits:

    bonus = exploration_coef * 1/sqrt(1 + past_tasks)   +   new_tasker_boost * is_new

The first term is large exactly when our estimate is least certain (few completed
tasks) and decays as a tasker accumulates history, i.e. exploration that
naturally winds down. The second is an explicit fairness floor for brand-new
taskers. The bonus lives on the same ~[0, 1] scale as the multi-objective score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from taskrank.config import UpliftConfig


def uplift_bonus(df: pd.DataFrame, cfg: UpliftConfig) -> np.ndarray:
    past_tasks = df["past_tasks"].to_numpy(dtype=float)
    is_new = df["is_new"].to_numpy(dtype=float)
    uncertainty = 1.0 / np.sqrt(1.0 + past_tasks)
    return cfg.exploration_coef * uncertainty + cfg.new_tasker_boost * is_new


def apply_uplift(scores: np.ndarray, df: pd.DataFrame, cfg: UpliftConfig) -> np.ndarray:
    if not cfg.enabled:
        return np.asarray(scores, dtype=float)
    return np.asarray(scores, dtype=float) + uplift_bonus(df, cfg)
