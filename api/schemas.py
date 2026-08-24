from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]


class RunRequest(BaseModel):
    dataset: Literal["breast_cancer", "iris", "hard_synthetic"] = "breast_cancer"
    run_budget: int = Field(default=4, gt=0, le=20)


class RunCreated(BaseModel):
    run_id: str
    status: JobStatus


class RunStatus(BaseModel):
    run_id: str
    status: JobStatus
    dataset: str
    run_budget: int
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    result: dict | None = None
    error: str | None = None
