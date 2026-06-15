"""Feature-drift monitoring via the Population Stability Index (PSI).

A deployed ranker silently degrades when the live feature distribution drifts
from what it trained on (seasonality, new regions, a pricing change). PSI
quantifies that shift per feature. Conventional thresholds:

    PSI < 0.10   no significant shift
    0.10-0.25    moderate shift, investigate
    PSI > 0.25   significant shift, consider retraining

Wire :func:`feature_drift_report` into a scheduled job (reference = training
data, current = last 24h of live requests) and alert on ``severity != "ok"``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_EPS = 1e-6


def _psi_from_fractions(expected: np.ndarray, actual: np.ndarray) -> float:
    expected = np.clip(expected, _EPS, None)
    actual = np.clip(actual, _EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_psi(reference, current, bins: int = 10) -> float:
    """PSI for a numeric feature, using quantile bins fit on the reference."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    exp_counts, _ = np.histogram(reference, bins=edges)
    act_counts, _ = np.histogram(current, bins=edges)
    return _psi_from_fractions(exp_counts / exp_counts.sum(), act_counts / act_counts.sum())


def categorical_psi(reference, current) -> float:
    """PSI for a categorical feature over the union of observed categories."""
    ref = pd.Series(list(reference))
    cur = pd.Series(list(current))
    cats = pd.Index(pd.unique(pd.concat([ref, cur], ignore_index=True)))
    exp = ref.value_counts().reindex(cats, fill_value=0).to_numpy()
    act = cur.value_counts().reindex(cats, fill_value=0).to_numpy()
    return _psi_from_fractions(exp / exp.sum(), act / act.sum())


def psi_severity(psi: float) -> str:
    if psi < 0.10:
        return "ok"
    if psi < 0.25:
        return "moderate"
    return "significant"


def feature_drift_report(reference_df: pd.DataFrame, current_df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Per-feature PSI + severity, sorted by largest drift first."""
    rows = []
    for feat in features:
        if pd.api.types.is_numeric_dtype(reference_df[feat]):
            psi = numeric_psi(reference_df[feat].to_numpy(), current_df[feat].to_numpy())
        else:
            psi = categorical_psi(reference_df[feat], current_df[feat])
        rows.append({"feature": feat, "psi": round(psi, 4), "severity": psi_severity(psi)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
