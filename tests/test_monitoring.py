import numpy as np
import pandas as pd

from taskrank.monitoring import categorical_psi, feature_drift_report, numeric_psi, psi_severity


def test_numeric_psi_zero_when_same():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    assert numeric_psi(x, x) < 0.01


def test_numeric_psi_flags_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    cur = rng.normal(2, 1, 5000)  # mean shifted by 2 sigma
    assert numeric_psi(ref, cur) > 0.25
    assert psi_severity(numeric_psi(ref, cur)) == "significant"


def test_categorical_psi():
    ref = ["a"] * 50 + ["b"] * 50
    same = ["a"] * 48 + ["b"] * 52
    shifted = ["a"] * 95 + ["b"] * 5
    assert categorical_psi(ref, same) < categorical_psi(ref, shifted)


def test_drift_report_all_ok_when_identical():
    df = pd.DataFrame({"x": np.arange(100.0), "cat": ["a", "b"] * 50})
    report = feature_drift_report(df, df.copy(), ["x", "cat"])
    assert (report["severity"] == "ok").all()
