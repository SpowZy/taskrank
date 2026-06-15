import numpy as np

from taskrank.data import FEATURE_COLUMNS, split_by_session
from taskrank.data.simulator import CATEGORICAL_COLUMNS


def test_schema_and_ranges(sim_df):
    for col in FEATURE_COLUMNS + ["true_book_prob", "revenue_if_booked", "relevance"]:
        assert col in sim_df.columns
    assert sim_df[FEATURE_COLUMNS].isna().sum().sum() == 0
    assert sim_df["relevance"].between(0, 4).all()
    assert sim_df["session_id"].is_monotonic_increasing  # grouped for the ranker


def test_label_tracks_latent_truth(sim_df):
    # The graded relevance should strongly track true booking propensity...
    assert np.corrcoef(sim_df["true_book_prob"], sim_df["relevance"])[0, 1] > 0.6
    # ...while the *observable* rating is a much weaker signal (the learning gap).
    assert np.corrcoef(sim_df["displayed_rating"], sim_df["relevance"])[0, 1] < 0.6


def test_cold_start_rating_is_noisier_for_new(sim_df):
    new = sim_df[sim_df["is_new"] == 1]
    exp = sim_df[sim_df["is_new"] == 0]
    corr_new = np.corrcoef(new["displayed_rating"], new["true_quality"])[0, 1]
    corr_exp = np.corrcoef(exp["displayed_rating"], exp["true_quality"])[0, 1]
    assert corr_exp > corr_new  # experienced ratings are more informative


def test_split_is_leak_free(sim_df):
    train, test = split_by_session(sim_df, 0.25, 1)
    assert set(train["session_id"]).isdisjoint(set(test["session_id"]))
    frac = test["session_id"].nunique() / sim_df["session_id"].nunique()
    assert 0.2 < frac < 0.3
