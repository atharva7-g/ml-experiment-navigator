from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


class DatasetMeta(BaseModel):
    dataset_name: str
    n_features: int
    n_classes: int
    n_train: int
    n_test: int
    feature_names: list[str]
    class_names: list[str]


class ExperimentConfig(BaseModel):
    model_type: Literal["logistic_regression", "mlp"]
    dataset: str = "breast_cancer"
    hidden_layer_sizes: list[int] | None = None
    learning_rate: float = Field(default=0.001, gt=0)
    max_iter: int = Field(default=200, gt=0)


class ExperimentMetrics(BaseModel):
    model_type: str
    config: dict
    f1_score: float
    accuracy: float
    training_time_s: float
    loss_curve: list[float] | None = None
    val_score_curve: list[float] | None = None
    actual_epochs: int | None = None
    overfit_detected_at_epoch: int | None = None


class ExperimentResult(BaseModel):
    run_id: str = Field(default_factory=lambda: f"run_{uuid.uuid4().hex[:8]}")
    problem_id: str
    architecture_id: str | None = None
    dataset: DatasetMeta
    config: dict
    metrics: dict
    agent_reasoning: str = "Baseline run — no agent reasoning yet"
    spawned_by_hypothesis: str | None = None
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class Hypothesis(BaseModel):
    hypothesis_id: str = Field(default_factory=lambda: f"hyp_{uuid.uuid4().hex[:8]}")
    problem_id: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    context: str
    hypothesis: str
    spawned_from_run: str | None = None
    experiments_spawned: list[str] = Field(default_factory=list)
    outcome: str = "pending"
    metric_improvement: float | None = None
