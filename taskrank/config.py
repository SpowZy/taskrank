"""Typed, YAML-driven configuration for the whole framework.

A single :class:`Config` object is threaded through data generation, training,
evaluation and serving so that every run is fully described (and reproducible)
by one file. Calling :func:`load_config` with no path returns sane defaults, so
the library is usable out of the box.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


def _filter_known(cls: type, data: dict[str, Any]) -> dict[str, Any]:
    """Keep only keys that are real fields of the dataclass ``cls``."""
    valid = {f.name for f in fields(cls)}
    return {k: v for k, v in data.items() if k in valid}


@dataclass
class DataConfig:
    n_sessions: int = 4000
    min_candidates: int = 6
    max_candidates: int = 14
    new_tasker_fraction: float = 0.30
    categories: list[str] = field(
        default_factory=lambda: [
            "cleaning",
            "handyman",
            "moving",
            "furniture_assembly",
            "delivery",
            "yard_work",
        ]
    )
    regions: list[str] = field(
        default_factory=lambda: ["NYC", "SF", "LA", "CHI", "BOS"]
    )
    take_rate: float = 0.15
    position_bias_eta: float = 1.0
    rating_noise_new: float = 0.80
    rating_noise_exp: float = 0.25
    test_size: float = 0.25


@dataclass
class ModelConfig:
    ranker_objective: str = "rank:ndcg"
    n_estimators: int = 400
    learning_rate: float = 0.05
    max_depth: int = 6
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: float = 5.0
    reg_lambda: float = 1.0
    ndcg_eval_at: list[int] = field(default_factory=lambda: [5, 10])
    early_stopping_rounds: int = 40
    aux_n_estimators: int = 300


@dataclass
class ObjectiveWeights:
    close: float = 0.50
    revenue: float = 0.30
    satisfaction: float = 0.20

    def as_dict(self) -> dict[str, float]:
        return {"close": self.close, "revenue": self.revenue, "satisfaction": self.satisfaction}


@dataclass
class ObjectivesConfig:
    normalize: str = "minmax"
    weights: ObjectiveWeights = field(default_factory=ObjectiveWeights)


@dataclass
class UpliftConfig:
    enabled: bool = True
    exploration_coef: float = 0.15
    new_tasker_boost: float = 0.10


@dataclass
class EvaluationConfig:
    top_k: int = 5
    n_sim_sessions: int = 4000


@dataclass
class ABTestConfig:
    n_sessions: int = 8000
    n_bootstrap: int = 2000
    alpha: float = 0.05
    seed: int = 7


@dataclass
class ServingConfig:
    model_dir: str = "artifacts"
    top_k: int = 5


@dataclass
class Config:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    objectives: ObjectivesConfig = field(default_factory=ObjectivesConfig)
    uplift: UpliftConfig = field(default_factory=UpliftConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    ab_test: ABTestConfig = field(default_factory=ABTestConfig)
    serving: ServingConfig = field(default_factory=ServingConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Config":
        raw = dict(raw or {})
        objectives_raw = dict(raw.get("objectives", {}) or {})
        weights_raw = objectives_raw.pop("weights", {}) or {}
        objectives = ObjectivesConfig(
            **_filter_known(ObjectivesConfig, objectives_raw),
            weights=ObjectiveWeights(**_filter_known(ObjectiveWeights, weights_raw)),
        )
        return cls(
            seed=raw.get("seed", 42),
            data=DataConfig(**_filter_known(DataConfig, raw.get("data", {}) or {})),
            model=ModelConfig(**_filter_known(ModelConfig, raw.get("model", {}) or {})),
            objectives=objectives,
            uplift=UpliftConfig(**_filter_known(UpliftConfig, raw.get("uplift", {}) or {})),
            evaluation=EvaluationConfig(**_filter_known(EvaluationConfig, raw.get("evaluation", {}) or {})),
            ab_test=ABTestConfig(**_filter_known(ABTestConfig, raw.get("ab_test", {}) or {})),
            serving=ServingConfig(**_filter_known(ServingConfig, raw.get("serving", {}) or {})),
        )

    def to_dict(self) -> dict[str, Any]:
        def _unpack(obj: Any) -> Any:
            if is_dataclass(obj):
                return {f.name: _unpack(getattr(obj, f.name)) for f in fields(obj)}
            return obj

        return _unpack(self)


def load_config(path: str | Path | None = None) -> Config:
    """Load a :class:`Config` from a YAML file, or defaults when ``path`` is None."""
    if path is None:
        return Config()
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Config.from_dict(raw)
