"""Turn the raw impression log into model-ready features.

Kept deliberately thin: the simulator already emits clean columns, so feature
building is about (a) selecting the observable columns, (b) enforcing stable
dtypes (XGBoost native categoricals), and (c) producing the query grouping the
ranker needs. The :func:`feature_metadata` helper captures the category levels
so the *serving* path can reconstruct identical dtypes for a single request.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from taskrank.data.simulator import CATEGORICAL_COLUMNS, FEATURE_COLUMNS


def sort_for_ranking(df: pd.DataFrame) -> pd.DataFrame:
    """Sort rows so that each session's rows are contiguous (XGBoost ranker req)."""
    return df.sort_values("session_id", kind="mergesort").reset_index(drop=True)


def make_feature_frame(df: pd.DataFrame, categories: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Return an X frame with ``FEATURE_COLUMNS`` and stable categorical dtypes.

    ``categories`` (from :func:`feature_metadata`) pins the category levels so a
    single-row serving request encodes to the same columns the model trained on.
    """
    X = df[FEATURE_COLUMNS].copy()
    for col in CATEGORICAL_COLUMNS:
        if categories is not None and col in categories:
            X[col] = pd.Categorical(X[col], categories=categories[col])
        else:
            X[col] = X[col].astype("category")
    return X


def qid_array(df: pd.DataFrame):
    """Query/group ids for the ranker (must be grouped; ``df`` is pre-sorted)."""
    return df["session_id"].to_numpy()


def feature_metadata(df: pd.DataFrame) -> dict[str, Any]:
    """Capture the information serving needs to rebuild identical features."""
    return {
        "feature_columns": list(FEATURE_COLUMNS),
        "categorical_columns": list(CATEGORICAL_COLUMNS),
        "categories": {
            col: list(map(str, pd.Categorical(df[col]).categories)) for col in CATEGORICAL_COLUMNS
        },
    }
