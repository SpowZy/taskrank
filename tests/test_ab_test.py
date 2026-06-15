from taskrank.experiments import power_analysis, run_ab_test
from taskrank.policy import standard_policies


def test_ab_structure_and_arm_sizes(trained):
    model, test_df, cfg = trained
    pols = {p.name: p for p in standard_policies(model, cfg)}
    res = run_ab_test(test_df, pols["relevance_only"], pols["multi_objective+uplift"],
                      metric="revenue", n_bootstrap=300, alpha=0.05, seed=7)
    assert res.n_control + res.n_treatment == test_df["session_id"].nunique()
    assert res.ci_low <= res.ci_high
    assert 0.0 <= res.p_value <= 1.0
    assert res.std_control >= 0


def test_power_analysis_monotonic():
    # Detecting a smaller effect requires more samples.
    n_small = power_analysis(20.0, 18.0, mde_rel=0.02)
    n_large = power_analysis(20.0, 18.0, mde_rel=0.10)
    assert n_small > n_large > 0
