import mongomock
import pytest

from mongo.client import MongoNavigatorClient


@pytest.fixture
def mongo(monkeypatch):
    monkeypatch.setenv("MONGODB_URI", "mongodb://localhost/test")
    monkeypatch.setattr("mongo.client.MongoClient", mongomock.MongoClient)
    client = MongoNavigatorClient()
    yield client
    client.close()


def test_insert_and_get_experiments(mongo):
    doc = {"run_id": "run_1", "problem_id": "p1", "timestamp": "t1",
           "metrics": {"f1_score": 0.9}}
    mongo.insert_experiment(doc)
    results = mongo.get_experiments("p1")
    assert len(results) == 1
    assert results[0]["run_id"] == "run_1"


def test_get_best_experiment(mongo):
    mongo.insert_experiment({"run_id": "a", "problem_id": "p1", "timestamp": "t1",
                              "metrics": {"f1_score": 0.7}})
    mongo.insert_experiment({"run_id": "b", "problem_id": "p1", "timestamp": "t2",
                              "metrics": {"f1_score": 0.95}})
    best = mongo.get_best_experiment("p1")
    assert best["run_id"] == "b"


def test_get_experiment_count(mongo):
    mongo.insert_experiment({"run_id": "a", "problem_id": "p1", "timestamp": "t1",
                              "metrics": {"f1_score": 0.7}})
    assert mongo.get_experiment_count("p1") == 1
    assert mongo.get_experiment_count("nope") == 0


def test_insert_and_get_hypotheses(mongo):
    mongo.insert_hypothesis({"hypothesis_id": "h1", "problem_id": "p1", "created_at": "t1"})
    hyps = mongo.get_hypotheses("p1")
    assert len(hyps) == 1
    assert hyps[0]["hypothesis_id"] == "h1"


def test_get_experiments_by_ids(mongo):
    mongo.insert_experiment({"run_id": "a", "problem_id": "p1", "timestamp": "t1",
                              "metrics": {"f1_score": 0.7}})
    mongo.insert_experiment({"run_id": "b", "problem_id": "p1", "timestamp": "t2",
                              "metrics": {"f1_score": 0.95}})
    mongo.insert_experiment({"run_id": "c", "problem_id": "p1", "timestamp": "t3",
                              "metrics": {"f1_score": 0.1}})

    results = mongo.get_experiments_by_ids(["a", "b"])
    assert {r["run_id"] for r in results} == {"a", "b"}


def test_get_experiments_by_ids_missing(mongo):
    mongo.insert_experiment({"run_id": "a", "problem_id": "p1", "timestamp": "t1",
                              "metrics": {"f1_score": 0.7}})
    results = mongo.get_experiments_by_ids(["a", "does-not-exist"])
    assert [r["run_id"] for r in results] == ["a"]


def test_missing_uri_raises(monkeypatch):
    monkeypatch.delenv("MONGODB_URI", raising=False)
    with pytest.raises(EnvironmentError):
        MongoNavigatorClient()
