from __future__ import annotations

import os

from dotenv import load_dotenv
from pymongo import DESCENDING, MongoClient

load_dotenv()


class MongoNavigatorClient:
    def __init__(self):
        uri = os.environ.get("MONGODB_URI")
        if not uri:
            raise OSError(
                "MONGODB_URI not set.\n"
            )
        db_name = os.environ.get("MONGODB_DATABASE", "ml_navigator")
        self.client: MongoClient = MongoClient(uri, serverSelectionTimeoutMS=5000)
        self.db = self.client[db_name]
        self.client.admin.command("ping")

    def insert_experiment(self, doc: dict) -> str:
        self.db.experiments.insert_one(doc)
        return doc["run_id"]

    def get_experiments(self, problem_id: str, limit: int = 10) -> list[dict]:
        return list(
            self.db.experiments
            .find({"problem_id": problem_id}, {"_id": 0})
            .sort("timestamp", DESCENDING)
            .limit(limit)
        )

    def get_best_experiment(self, problem_id: str) -> dict | None:
        results = list(
            self.db.experiments.aggregate([
                {"$match":   {"problem_id": problem_id}},
                {"$sort":    {"metrics.f1_score": -1}},
                {"$limit":   1},
                {"$project": {"_id": 0}},
            ])
        )
        return results[0] if results else None

    def get_experiment_count(self, problem_id: str) -> int:
        return self.db.experiments.count_documents({"problem_id": problem_id})

    def get_experiments_by_ids(self, run_ids: list[str]) -> list[dict]:
        return list(
            self.db.experiments
            .find({"run_id": {"$in": run_ids}}, {"_id": 0})
        )

    def insert_hypothesis(self, doc: dict) -> str:
        self.db.hypotheses.insert_one(doc)
        return doc["hypothesis_id"]

    def get_hypotheses(self, problem_id: str) -> list[dict]:
        return list(
            self.db.hypotheses
            .find({"problem_id": problem_id}, {"_id": 0})
            .sort("created_at", DESCENDING)
        )

    def insert_architecture_pattern(self, doc: dict) -> str:
        self.db.architecture_patterns.insert_one(doc)
        return doc.get("pattern_id", "")

    def get_architecture_patterns(self, limit: int = 20) -> list[dict]:
        return list(
            self.db.architecture_patterns
            .find({}, {"_id": 0, "situation_embedding": 0})
            .sort("confidence_score", DESCENDING)
            .limit(limit)
        )

    def insert_report(self, doc: dict) -> str:
        self.db.reports.insert_one(doc)
        return str(doc.get("session_number", ""))

    def insert_job(self, doc: dict) -> str:
        self.db.jobs.insert_one(doc)
        return doc["run_id"]

    def update_job(self, run_id: str, updates: dict) -> None:
        self.db.jobs.update_one({"run_id": run_id}, {"$set": updates})

    def get_job(self, run_id: str) -> dict | None:
        return self.db.jobs.find_one({"run_id": run_id}, {"_id": 0})

    def list_jobs(self, limit: int = 20) -> list[dict]:
        return list(
            self.db.jobs
            .find({}, {"_id": 0})
            .sort("created_at", DESCENDING)
            .limit(limit)
        )

    def close(self):
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()