import numpy as np
import pandas as pd

from taskrank.config import UpliftConfig
from taskrank.uplift import apply_uplift, uplift_bonus


def _df():
    return pd.DataFrame(
        {
            "past_tasks": [0, 3, 50, 300],
            "is_new": [1, 1, 0, 0],
        }
    )


def test_bonus_decreases_with_experience():
    bonus = uplift_bonus(_df(), UpliftConfig())
    assert bonus[0] > bonus[1] > bonus[2] > bonus[3]


def test_new_taskers_get_more_than_experienced():
    bonus = uplift_bonus(_df(), UpliftConfig())
    assert bonus[:2].mean() > bonus[2:].mean()


def test_disabled_is_noop():
    base = np.array([0.5, 0.5, 0.5, 0.5])
    out = apply_uplift(base, _df(), UpliftConfig(enabled=False))
    assert np.allclose(out, base)
