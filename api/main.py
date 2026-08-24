from __future__ import annotations

from fastapi import BackgroundTasks, FastAPI, HTTPException

from api.jobs import (
    cancel_job,
    create_job,
    execute_run,
    get_job,
    list_jobs,
    release_run_slot,
    try_acquire_run_slot,
)
from api.schemas import RunCreated, RunRequest, RunStatus
from mongo.client import MongoNavigatorClient

app = FastAPI(title="ML Experiment Navigator API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/runs", response_model=RunCreated, status_code=202)
def create_run(req: RunRequest, background_tasks: BackgroundTasks):
    if not try_acquire_run_slot():
        raise HTTPException(status_code=409, detail="A run is already in progress")

    job = create_job(dataset=req.dataset, run_budget=req.run_budget)

    def _run():
        try:
            execute_run(job["run_id"], req.dataset, req.run_budget)
        except Exception:
            release_run_slot()
            raise

    background_tasks.add_task(_run)
    return RunCreated(run_id=job["run_id"], status=job["status"])


@app.get("/runs", response_model=list[RunStatus])
def get_runs(limit: int = 20):
    return list_jobs(limit)


@app.get("/runs/{run_id}", response_model=RunStatus)
def get_run(run_id: str):
    job = get_job(run_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return job


@app.post("/runs/{run_id}/cancel", response_model=RunStatus)
def cancel_run(run_id: str):
    outcome = cancel_job(run_id)
    if not outcome["ok"]:
        if outcome["reason"] == "not_found":
            raise HTTPException(status_code=404, detail="Run not found")
        raise HTTPException(
            status_code=409,
            detail=f"Run is '{outcome['status']}' and can no longer be cancelled",
        )
    return get_job(run_id)


@app.get("/runs/{run_id}/experiments")
def get_run_experiments(run_id: str, limit: int = 20):
    job = get_job(run_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Run not found")
    problem_id = f"{job['dataset']}_v1"
    with MongoNavigatorClient() as mongo:
        experiments = mongo.get_experiments(problem_id, limit)

    return [
        {
            "run_id":        e.get("run_id"),
            "model_type":    (e.get("config") or {}).get("model_type", "mlp"),
            "hidden_layers": (e.get("config") or {}).get("hidden_layer_sizes"),
            "f1_score":      (e.get("metrics") or {}).get("f1_score"),
            "overfit_epoch": (e.get("metrics") or {}).get("overfit_detected_at_epoch"),
            "epochs":        (e.get("metrics") or {}).get("actual_epochs"),
            "loss_last_5":   ((e.get("metrics") or {}).get("val_loss_curve") or [])[-5:],
            "reasoning":     e.get("agent_reasoning", ""),
        }
        for e in experiments
    ]
