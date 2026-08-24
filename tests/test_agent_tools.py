import mongomock
import pytest

import agent.navigator as navigator
from mongo.client import MongoNavigatorClient


@pytest.fixture
def mongo(monkeypatch):
    monkeypatch.setenv("MONGODB_URI", "mongodb://localhost/test")
    monkeypatch.setattr("mongo.client.MongoClient", mongomock.MongoClient)
    client = MongoNavigatorClient()
    navigator._mongo = client
    yield client
    navigator._mongo = None
    client.close()


def _insert(mongo, run_id, f1, model_type="mlp", hidden_layer_sizes=None, learning_rate=0.001):
    mongo.insert_experiment({
        "run_id":     run_id,
        "problem_id": "p1",
        "timestamp":  run_id,
        "config": {
            "model_type":         model_type,
            "hidden_layer_sizes": hidden_layer_sizes,
            "learning_rate":      learning_rate,
        },
        "metrics": {"f1_score": f1, "overfit_detected_at_epoch": None},
    })


def test_compare_experiments_picks_best(mongo):
    _insert(mongo, "run_a", 0.7)
    _insert(mongo, "run_b", 0.95)

    result = navigator.compare_experiments(["run_a", "run_b"])

    assert result["best_run_id"] == "run_b"
    assert result["best_f1"] == 0.95
    assert {r["run_id"] for r in result["runs"]} == {"run_a", "run_b"}
    assert result["missing_run_ids"] == []


def test_compare_experiments_reports_missing_ids(mongo):
    _insert(mongo, "run_a", 0.7)

    result = navigator.compare_experiments(["run_a", "does-not-exist"])

    assert result["missing_run_ids"] == ["does-not-exist"]


def test_compare_experiments_no_matches(mongo):
    result = navigator.compare_experiments(["nope"])
    assert "error" in result


def test_get_mongo_raises_when_uninitialised(monkeypatch):
    monkeypatch.setattr(navigator, "_mongo", None)
    with pytest.raises(RuntimeError):
        navigator._get_mongo()
