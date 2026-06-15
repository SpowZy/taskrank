"""A/B-test harness for ranking policies.

Sessions are randomised between two arms; each arm is served by one policy and
its outcomes are sampled from the simulator. We report the lift on a primary
metric with a **bootstrap confidence interval** and a **Welch t-test** p-value,
plus a :func:`power_analysis` helper to size an experiment up front, the same
rigour you'd bring to a real launch decision.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats

from taskrank.evaluation.policy_sim import sample_session_outcomes


@dataclass
class ABResult:
    metric: str
    mean_control: float
    mean_treatment: float
    std_control: float
    std_treatment: float
    abs_lift: float
    rel_lift: float
    ci_low: float
    ci_high: float
    p_value: float
    significant: bool
    n_control: int
    n_treatment: int

    def as_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        sig = "SIGNIFICANT" if self.significant else "n.s."
        return (
            f"[{self.metric}] control={self.mean_control:.4f} treatment={self.mean_treatment:.4f} "
            f"({self.rel_lift:+.2%}, 95% CI [{self.ci_low:+.4f}, {self.ci_high:+.4f}], "
            f"p={self.p_value:.4f}, {sig})"
        )


def _bootstrap_diff_ci(
    control: np.ndarray, treatment: np.ndarray, n_boot: int, alpha: float, rng: np.random.Generator
) -> tuple[float, float]:
    diffs = np.empty(n_boot)
    nc, nt = len(control), len(treatment)
    for i in range(n_boot):
        bc = control[rng.integers(0, nc, nc)]
        bt = treatment[rng.integers(0, nt, nt)]
        diffs[i] = bt.mean() - bc.mean()
    lo = float(np.quantile(diffs, alpha / 2))
    hi = float(np.quantile(diffs, 1 - alpha / 2))
    return lo, hi


def run_ab_test(
    df: pd.DataFrame,
    policy_control,
    policy_treatment,
    metric: str = "revenue",
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 7,
) -> ABResult:
    rng = np.random.default_rng(seed)
    sessions = df["session_id"].unique()
    rng.shuffle(sessions)
    half = len(sessions) // 2
    ctrl_sessions = set(sessions[:half].tolist())

    ctrl_df = df[df["session_id"].isin(ctrl_sessions)]
    treat_df = df[~df["session_id"].isin(ctrl_sessions)]

    eta = 1.0
    ctrl_out = sample_session_outcomes(ctrl_df, policy_control.score(ctrl_df), eta, rng)
    treat_out = sample_session_outcomes(treat_df, policy_treatment.score(treat_df), eta, rng)

    c = ctrl_out[metric].to_numpy()
    t = treat_out[metric].to_numpy()
    mean_c, mean_t = float(c.mean()), float(t.mean())
    abs_lift = mean_t - mean_c
    rel_lift = abs_lift / mean_c if mean_c != 0 else float("nan")
    lo, hi = _bootstrap_diff_ci(c, t, n_bootstrap, alpha, rng)
    p_value = float(stats.ttest_ind(t, c, equal_var=False).pvalue)

    return ABResult(
        metric=metric,
        mean_control=mean_c,
        mean_treatment=mean_t,
        std_control=float(c.std(ddof=1)),
        std_treatment=float(t.std(ddof=1)),
        abs_lift=abs_lift,
        rel_lift=rel_lift,
        ci_low=lo,
        ci_high=hi,
        p_value=p_value,
        significant=bool(p_value < alpha),
        n_control=len(c),
        n_treatment=len(t),
    )


def power_analysis(
    baseline_mean: float,
    baseline_std: float,
    mde_rel: float = 0.05,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Sessions **per arm** to detect a relative lift ``mde_rel`` (normal approx)."""
    delta = baseline_mean * mde_rel
    if delta <= 0:
        return 0
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    n = 2 * ((z_alpha + z_beta) ** 2) * (baseline_std ** 2) / (delta ** 2)
    return int(np.ceil(n))
