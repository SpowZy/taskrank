"""The model layer.

Three XGBoost models make up one :class:`MarketplaceRanker`:

* a **LambdaMART ranker** (``objective="rank:ndcg"``) that learns booking
  propensity / relevance, the "close rate" signal;
* a **revenue head** (regressor) predicting commission per booking;
* a **satisfaction head** (regressor) predicting the post-task star rating.

Keeping them separate lets the multi-objective layer combine *interpretable*
quantities (close, revenue, satisfaction) with tunable weights, instead of
baking a single fixed trade-off into one opaque label.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRanker, XGBRegressor

from taskrank.config import ModelConfig
from taskrank.data.simulator import TARGET_RELEVANCE
from taskrank.features.build import (
    feature_metadata,
    make_feature_frame,
    qid_array,
    sort_for_ranking,
)


@dataclass
class RankerComponents:
    """Raw per-candidate predictions, aligned row-for-row with the input frame."""

    close_score: np.ndarray       # LambdaMART relevance (booking propensity proxy)
    exp_revenue: np.ndarray       # predicted commission if booked
    exp_satisfaction: np.ndarray  # predicted satisfaction (1..5) if booked


class MarketplaceRanker:
    """End-to-end ranking model: LambdaMART + revenue/satisfaction heads."""

    def __init__(self, cfg: ModelConfig | None = None):
        self.cfg = cfg or ModelConfig()
        self.ranker: XGBRanker | None = None
        self.revenue_model: XGBRegressor | None = None
        self.satisfaction_model: XGBRegressor | None = None
        self.feature_meta: dict | None = None
        self.train_metrics: dict = {}

    # -- training -----------------------------------------------------------
    def _ranker_kwargs(self, with_early_stopping: bool) -> dict:
        c = self.cfg
        kwargs = dict(
            objective=c.ranker_objective,
            tree_method="hist",
            enable_categorical=True,
            n_estimators=c.n_estimators,
            learning_rate=c.learning_rate,
            max_depth=c.max_depth,
            subsample=c.subsample,
            colsample_bytree=c.colsample_bytree,
            min_child_weight=c.min_child_weight,
            reg_lambda=c.reg_lambda,
            eval_metric=[f"ndcg@{k}" for k in c.ndcg_eval_at],
            random_state=0,
        )
        if with_early_stopping:
            kwargs["early_stopping_rounds"] = c.early_stopping_rounds
        return kwargs

    def _regressor_kwargs(self) -> dict:
        c = self.cfg
        return dict(
            objective="reg:squarederror",
            tree_method="hist",
            enable_categorical=True,
            n_estimators=c.aux_n_estimators,
            learning_rate=c.learning_rate,
            max_depth=c.max_depth,
            subsample=c.subsample,
            colsample_bytree=c.colsample_bytree,
            min_child_weight=c.min_child_weight,
            reg_lambda=c.reg_lambda,
            random_state=0,
        )

    def fit(self, train_df: pd.DataFrame, valid_df: pd.DataFrame | None = None) -> dict:
        train_df = sort_for_ranking(train_df)
        self.feature_meta = feature_metadata(train_df)
        cats = self.feature_meta["categories"]

        X = make_feature_frame(train_df, cats)
        y_rel = train_df[TARGET_RELEVANCE].to_numpy()
        qid = qid_array(train_df)

        use_es = valid_df is not None
        self.ranker = XGBRanker(**self._ranker_kwargs(with_early_stopping=use_es))
        if use_es:
            valid_df = sort_for_ranking(valid_df)
            Xv = make_feature_frame(valid_df, cats)
            self.ranker.fit(
                X, y_rel, qid=qid,
                eval_set=[(Xv, valid_df[TARGET_RELEVANCE].to_numpy())],
                eval_qid=[qid_array(valid_df)],
                verbose=False,
            )
        else:
            self.ranker.fit(X, y_rel, qid=qid, verbose=False)

        # Revenue / satisfaction heads (plain regression on observable features).
        self.revenue_model = XGBRegressor(**self._regressor_kwargs())
        self.revenue_model.fit(X, train_df["revenue_if_booked"].to_numpy(), verbose=False)

        self.satisfaction_model = XGBRegressor(**self._regressor_kwargs())
        self.satisfaction_model.fit(X, train_df["satisfaction_if_booked"].to_numpy(), verbose=False)

        self.train_metrics = {
            "n_train_rows": int(len(train_df)),
            "n_train_sessions": int(train_df["session_id"].nunique()),
            "best_iteration": int(getattr(self.ranker, "best_iteration", self.cfg.n_estimators) or self.cfg.n_estimators),
        }
        return self.train_metrics

    # -- inference ----------------------------------------------------------
    def predict_components(self, df: pd.DataFrame) -> RankerComponents:
        if self.ranker is None:
            raise RuntimeError("Model is not trained/loaded.")
        X = make_feature_frame(df, self.feature_meta["categories"])
        return RankerComponents(
            close_score=np.asarray(self.ranker.predict(X), dtype=float),
            exp_revenue=np.asarray(self.revenue_model.predict(X), dtype=float),
            exp_satisfaction=np.asarray(self.satisfaction_model.predict(X), dtype=float),
        )

    def feature_importances(self) -> dict[str, float]:
        cols = self.feature_meta["feature_columns"]
        imp = self.ranker.feature_importances_
        return {c: float(v) for c, v in sorted(zip(cols, imp), key=lambda kv: -kv[1])}

    # -- persistence --------------------------------------------------------
    def save(self, model_dir: str | Path) -> Path:
        p = Path(model_dir)
        p.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p / "model.joblib")
        (p / "feature_metadata.json").write_text(
            json.dumps(self.feature_meta, indent=2), encoding="utf-8"
        )
        (p / "train_metrics.json").write_text(
            json.dumps(self.train_metrics, indent=2), encoding="utf-8"
        )
        return p / "model.joblib"

    @classmethod
    def load(cls, model_dir: str | Path) -> "MarketplaceRanker":
        return joblib.load(Path(model_dir) / "model.joblib")
