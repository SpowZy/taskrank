"""Shared fixtures. The model is trained once per session (small + fast)."""
from __future__ import annotations

import pytest

from taskrank.config import Config
from taskrank.data import simulate_marketplace, split_by_session
from taskrank.models import MarketplaceRanker


@pytest.fixture(scope="session")
def small_config() -> Config:
    cfg = Config()
    cfg.data.n_sessions = 400
    cfg.model.n_estimators = 60
    cfg.model.aux_n_estimators = 60
    cfg.model.early_stopping_rounds = 20
    return cfg


@pytest.fixture(scope="session")
def sim_df(small_config):
    return simulate_marketplace(small_config.data, seed=123)


@pytest.fixture(scope="session")
def trained(small_config, sim_df):
    """Returns (model, held-out test_df, config)."""
    train_df, test_df = split_by_session(sim_df, 0.25, 123)
    fit_df, valid_df = split_by_session(train_df, 0.20, 7)
    model = MarketplaceRanker(small_config.model)
    model.fit(fit_df, valid_df)
    return model, test_df, small_config
