import time

import mongomock
import pytest
from fastapi.testclient import TestClient

import api.jobs as jobs_module
import mongo.client as mongo_client_module


@pytest.fixture(autouse=True)
def patch_mongo(monkeypatch):
    monkeypatch.setenv("MONGODB_URI", "mongodb://localhost/test")
    shared = mongomock.MongoClient()
    monkeypatch.setattr(mongo_client_module, "MongoClient", lambda *a, **k: shared)
    jobs_module._run_in_progress = False
    yield


@pytest.fixture
def client():
    from api.main import app
    return TestClient(app)


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_get_unknown_run_404(client):
    resp = client.get("/runs/does-not-exist")
    assert resp.status_code == 404


def test_create_run_and_poll(client, monkeypatch):
    def fake_run_agent(dataset, run_budget, verbose=False):
        return {
            "problem_id": f"{dataset}_v1",
            "total_experiments": 1,
            "best_f1": 0.9,
            "best_run_id": "run_abc",
            "best_reasoning": "test",
            "hypotheses_generated": 1,
        }

    monkeypatch.setattr("api.jobs.run_agent", fake_run_agent)

    resp = client.post("/runs", json={"dataset": "iris", "run_budget": 1})
    assert resp.status_code == 202
    body = resp.json()
    run_id = body["run_id"]
    assert body["status"] == "queued"

    # TestClient runs BackgroundTasks synchronously before returning the response.
    poll = client.get(f"/runs/{run_id}")
    assert poll.status_code == 200
    data = poll.json()
    assert data["status"] == "completed"
    assert data["result"]["best_f1"] == 0.9


def test_concurrent_run_returns_409(client, monkeypatch):
    def slow_run_agent(dataset, run_budget, verbose=False):
        time.sleep(0.2)
        return {"problem_id": "x", "total_experiments": 0, "best_f1": None,
                 "best_run_id": None, "best_reasoning": None, "hypotheses_generated": 0}

    monkeypatch.setattr("api.jobs.run_agent", slow_run_agent)
    jobs_module._run_in_progress = True

    resp = client.post("/runs", json={"dataset": "iris", "run_budget": 1})
    assert resp.status_code == 409

    jobs_module._run_in_progress = False


def test_invalid_run_budget_rejected(client):
    resp = client.post("/runs", json={"dataset": "iris", "run_budget": -1})
    assert resp.status_code == 422


def test_cancel_unknown_run_404(client):
    resp = client.post("/runs/does-not-exist/cancel")
    assert resp.status_code == 404


def test_cancel_queued_run(client, monkeypatch):
    # Stand in for a background task that hasn't picked the job up yet, so
    # it's still "queued" when we try to cancel it.
    monkeypatch.setattr("api.main.execute_run", lambda *a, **k: None)

    resp = client.post("/runs", json={"dataset": "iris", "run_budget": 1})
    run_id = resp.json()["run_id"]

    cancel_resp = client.post(f"/runs/{run_id}/cancel")
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["status"] == "cancelled"


def test_cancel_completed_run_returns_409(client, monkeypatch):
    def fake_run_agent(dataset, run_budget, verbose=False):
        return {"problem_id": f"{dataset}_v1", "total_experiments": 1, "best_f1": 0.9,
                "best_run_id": "run_abc", "best_reasoning": "test", "hypotheses_generated": 1}

    monkeypatch.setattr("api.jobs.run_agent", fake_run_agent)

    resp = client.post("/runs", json={"dataset": "iris", "run_budget": 1})
    run_id = resp.json()["run_id"]  # already completed by the time we get here

    cancel_resp = client.post(f"/runs/{run_id}/cancel")
    assert cancel_resp.status_code == 409
