import numpy as np

from taskrank.evaluation import ndcg_at_k, simulate_policy
from taskrank.models import MarketplaceRanker
from taskrank.policy import standard_policies


def test_predict_shapes(trained):
    model, test_df, _ = trained
    comp = model.predict_components(test_df)
    n = len(test_df)
    assert comp.close_score.shape == (n,)
    assert comp.exp_revenue.shape == (n,)
    assert comp.exp_satisfaction.shape == (n,)


def test_model_beats_random_and_baseline(trained):
    model, test_df, _ = trained
    comp = model.predict_components(test_df)
    sid, rel = test_df["session_id"], test_df["relevance"]
    model_ndcg = ndcg_at_k(rel, comp.close_score, sid, 5)
    rng = np.random.default_rng(0)
    random_ndcg = ndcg_at_k(rel, rng.random(len(test_df)), sid, 5)
    baseline_ndcg = ndcg_at_k(rel, test_df["displayed_rating"], sid, 5)
    assert model_ndcg > baseline_ndcg > random_ndcg
    assert model_ndcg > 0.85


def test_save_load_roundtrip(trained, tmp_path):
    model, test_df, _ = trained
    model.save(tmp_path)
    reloaded = MarketplaceRanker.load(tmp_path)
    a = model.predict_components(test_df).close_score
    b = reloaded.predict_components(test_df).close_score
    assert np.allclose(a, b)


def test_policies_and_uplift_exposure(trained):
    model, test_df, cfg = trained
    policies = standard_policies(model, cfg)
    assert len(policies) == 4
    metrics = {p.name: simulate_policy(test_df, p, eta=cfg.data.position_bias_eta, top_k=cfg.evaluation.top_k)
               for p in policies}
    for m in metrics.values():
        assert 0.0 <= m.close_rate <= 1.0
        assert 0.0 <= m.new_tasker_topk_share <= 1.0
    assert len(policies[0].score(test_df)) == len(test_df)
    # The central claim: uplift raises new-tasker exposure vs. the exploitative ranker.
    assert (metrics["multi_objective+uplift"].new_tasker_topk_share
            >= metrics["relevance_only"].new_tasker_topk_share)
