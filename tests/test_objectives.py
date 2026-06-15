from types import SimpleNamespace

import numpy as np

from taskrank.config import ObjectiveWeights
from taskrank.objectives import MultiObjectiveScorer, normalize_within_sessions, pareto_front


def test_normalize_within_sessions():
    vals = [1.0, 2.0, 3.0, 10.0, 20.0]
    sid = [0, 0, 0, 1, 1]
    out = normalize_within_sessions(vals, sid, "minmax")
    assert np.allclose(out, [0.0, 0.5, 1.0, 0.0, 1.0])


def _components():
    return SimpleNamespace(
        close_score=np.array([0.1, 0.9, 0.5, 0.3]),
        exp_revenue=np.array([50.0, 10.0, 80.0, 20.0]),
        exp_satisfaction=np.array([3.0, 5.0, 4.0, 2.0]),
    )


def test_weights_recover_single_objective():
    sid = np.zeros(4)
    comp = _components()
    close_only = MultiObjectiveScorer(ObjectiveWeights(1, 0, 0)).score(comp, sid)
    assert list(np.argsort(close_only.score)) == list(np.argsort(comp.close_score))

    sat_only = MultiObjectiveScorer(ObjectiveWeights(0, 0, 1)).score(comp, sid)
    assert list(np.argsort(sat_only.score)) == list(np.argsort(comp.exp_satisfaction))


def test_pareto_front():
    pts = np.array([[1.0, 1.0], [2.0, 2.0], [0.0, 3.0]])
    assert list(pareto_front(pts)) == [False, True, True]
