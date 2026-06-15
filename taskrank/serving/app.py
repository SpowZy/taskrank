"""FastAPI scoring service.

Run locally with::

    uvicorn taskrank.serving.app:app --reload

The service loads a trained :class:`MarketplaceRanker` (from ``TASKRANK_MODEL_DIR``
or the config default) and exposes a ``/rank`` endpoint that scores a session's
candidates with the same multi-objective + uplift logic used offline, so online
and offline rankings cannot drift apart. Objective weights and the uplift toggle
are per-request, which is what lets product run live experiments without a
redeploy.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional, Union

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from taskrank.config import Config, ObjectiveWeights, UpliftConfig
from taskrank.models import MarketplaceRanker
from taskrank.objectives import MultiObjectiveScorer
from taskrank.uplift import apply_uplift

app = FastAPI(
    title="TaskRank",
    version="0.1.0",
    description="Multi-objective marketplace ranking with cold-start tasker uplift.",
)

_CONFIG = Config()
Id = Union[int, str]


@lru_cache(maxsize=1)
def get_model() -> MarketplaceRanker:
    model_dir = os.environ.get("TASKRANK_MODEL_DIR", _CONFIG.serving.model_dir)
    return MarketplaceRanker.load(model_dir)


class Candidate(BaseModel):
    tasker_id: Id
    past_tasks: float
    tenure_days: float
    is_new: int = 0
    displayed_rating: float
    num_reviews: float
    price_per_hour: float
    est_hours: float
    response_time_hrs: float
    completion_rate: float
    distance_km: float
    category_match: float
    category: str
    region: str


class Weights(BaseModel):
    close: float = Field(ge=0)
    revenue: float = Field(ge=0)
    satisfaction: float = Field(ge=0)


class RankRequest(BaseModel):
    session_id: Id = 0
    candidates: list[Candidate]
    weights: Optional[Weights] = None
    use_uplift: bool = True
    top_k: Optional[int] = None


class ScoredCandidate(BaseModel):
    tasker_id: Id
    rank: int
    score: float
    close: float
    revenue: float
    satisfaction: float


class RankResponse(BaseModel):
    session_id: Id
    ranked: list[ScoredCandidate]


@app.get("/health")
def health() -> dict:
    try:
        get_model()
        loaded = True
    except Exception:
        loaded = False
    return {"status": "ok", "model_loaded": loaded}


@app.get("/model/info")
def model_info() -> dict:
    try:
        model = get_model()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"model not available: {exc}")
    return {
        "feature_columns": model.feature_meta["feature_columns"],
        "train_metrics": model.train_metrics,
        "top_features": list(model.feature_importances().items())[:8],
    }


@app.post("/rank", response_model=RankResponse)
def rank(req: RankRequest) -> RankResponse:
    if not req.candidates:
        raise HTTPException(status_code=400, detail="no candidates provided")
    try:
        model = get_model()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"model not available: {exc}")

    df = pd.DataFrame([c.model_dump() for c in req.candidates])
    df["session_id"] = req.session_id

    comp = model.predict_components(df)
    weights = ObjectiveWeights(**req.weights.model_dump()) if req.weights else _CONFIG.objectives.weights
    obj = MultiObjectiveScorer(weights, _CONFIG.objectives.normalize).score(comp, df["session_id"].to_numpy())

    scores = obj.score
    if req.use_uplift:
        scores = apply_uplift(
            scores,
            df,
            UpliftConfig(
                enabled=True,
                exploration_coef=_CONFIG.uplift.exploration_coef,
                new_tasker_boost=_CONFIG.uplift.new_tasker_boost,
            ),
        )

    order = list(scores.argsort()[::-1])
    top_k = req.top_k or len(order)
    ranked = [
        ScoredCandidate(
            tasker_id=req.candidates[i].tasker_id,
            rank=r,
            score=float(scores[i]),
            close=float(obj.close[i]),
            revenue=float(obj.revenue[i]),
            satisfaction=float(obj.satisfaction[i]),
        )
        for r, i in enumerate(order[:top_k])
    ]
    return RankResponse(session_id=req.session_id, ranked=ranked)
