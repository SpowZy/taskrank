import numpy as np

from taskrank.evaluation import ndcg_at_k, recall_at_k


def test_ndcg_perfect_and_reversed():
    sid = [0, 0, 0, 0]
    y = [3, 2, 1, 0]
    assert ndcg_at_k(y, [4, 3, 2, 1], sid, 4) == 1.0
    assert ndcg_at_k(y, [1, 2, 3, 4], sid, 4) < 1.0


def test_ndcg_monotonic_invariance():
    sid = [0, 0, 0, 1, 1, 1]
    y = [2, 1, 0, 3, 1, 0]
    s = [0.9, 0.5, 0.1, 0.8, 0.2, 0.05]
    a = ndcg_at_k(y, s, sid, 3)
    b = ndcg_at_k(y, [2 * x + 1 for x in s], sid, 3)  # order-preserving transform
    assert abs(a - b) < 1e-9


def test_recall_at_k():
    sid = [0, 0, 0, 0]
    y = [1, 0, 1, 0]  # relevant items at index 0 and 2
    # Top-2 by score = indices 0 and 1 -> captures 1 of the 2 relevant items.
    assert recall_at_k(y, [9, 8, 1, 0], sid, 2) == 0.5
