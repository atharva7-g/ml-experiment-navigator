from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone

from agent.navigator import run_agent
from mongo.client import MongoNavigatorClient

_run_lock = threading.Lock()
_run_in_progress = False


def try_acquire_run_slot() -> bool:
    global _run_in_progress
    with _run_lock:
        if _run_in_progress:
            return False
        _run_in_progress = True
        return True


def release_run_slot() -> None:
    global _run_in_progress
    with _run_lock:
        _run_in_progress = False


def create_job(dataset: str, run_budget: int) -> dict:
    doc = {
        "run_id":     str(uuid.uuid4()),
        "status":     "queued",
        "dataset":    dataset,
        "run_budget": run_budget,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "started_at": None,
        "finished_at": None,
        "result":     None,
        "error":      None,
    }
    with MongoNavigatorClient() as mongo:
        mongo.insert_job(doc)
    return doc


def get_job(run_id: str) -> dict | None:
    with MongoNavigatorClient() as mongo:
        return mongo.get_job(run_id)


def list_jobs(limit: int = 20) -> list[dict]:
    with MongoNavigatorClient() as mongo:
        return mongo.list_jobs(limit)


def execute_run(run_id: str, dataset: str, run_budget: int) -> None:
    with MongoNavigatorClient() as mongo:
        mongo.update_job(run_id, {
            "status":     "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
        })

    try:
        result = run_agent(dataset=dataset, run_budget=run_budget, verbose=False)
    except Exception as exc:
        with MongoNavigatorClient() as mongo:
            mongo.update_job(run_id, {
                "status":      "failed",
                "error":       str(exc),
                "finished_at": datetime.now(timezone.utc).isoformat(),
            })
    else:
        with MongoNavigatorClient() as mongo:
            mongo.update_job(run_id, {
                "status":      "completed",
                "result":      result,
                "finished_at": datetime.now(timezone.utc).isoformat(),
            })
    finally:
        release_run_slot()
