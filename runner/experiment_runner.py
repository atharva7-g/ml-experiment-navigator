import argparse
import json
import time
from datetime import UTC, datetime

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris, make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils import Bunch

from schemas import DatasetMeta, ExperimentResult


def _load_hard_synthetic():
    # Deliberately hard: overlapping classes, redundant/noisy features,
    # label noise, and imbalance — meant to actually produce over/underfitting
    # curves rather than the ~95%+ trivial separability of breast_cancer/iris.
    X, y = make_classification(
        n_samples=1500,
        n_features=40,
        n_informative=8,
        n_redundant=12,
        n_repeated=0,
        n_classes=2,
        n_clusters_per_class=3,
        class_sep=0.6,
        flip_y=0.08,
        weights=[0.85, 0.15],
        random_state=42,
    )
    return Bunch(
        data=X,
        target=y,
        feature_names=[f"f{i}" for i in range(X.shape[1])],
        target_names=["majority", "minority"],
    )


DATASETS = {
    "breast_cancer": load_breast_cancer,
    "iris": load_iris,
    "hard_synthetic": _load_hard_synthetic,
}


def load_dataset(name: str = "breast_cancer"):
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {list(DATASETS)}")

    raw = DATASETS[name]()
    X_train, X_test, y_train, y_test = train_test_split(
        raw.data, raw.target,
        test_size=0.2,
        random_state=42,
        stratify=raw.target,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    metadata = {
        "dataset_name":  name,
        "n_features":    raw.data.shape[1],
        "n_classes":     len(np.unique(raw.target)),
        "n_train":       len(X_train),
        "n_test":        len(X_test),
        "feature_names": list(raw.feature_names),
        "class_names":   list(raw.target_names),
    }
    return X_train, X_test, y_train, y_test, metadata


def run_logistic_regression(X_train, X_test, y_train, y_test, config: dict = None):
    cfg = {"max_iter": 1000, "random_state": 42, "C": 1.0}
    if config:
        cfg.update(config)

    t0 = time.perf_counter()
    model = LogisticRegression(**cfg)
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0

    y_pred = model.predict(X_test)
    return {
        "model_type":                "logistic_regression",
        "config":                    cfg,
        "f1_score":                  round(f1_score(y_test, y_pred, average="weighted"), 4),
        "accuracy":                  round(accuracy_score(y_test, y_pred), 4),
        "training_time_s":           round(elapsed, 4),
        "loss_curve":                None,
        "val_score_curve":           None,
        "actual_epochs":             None,
        "overfit_detected_at_epoch": None,
    }


def run_mlp_classifier(X_train, X_test, y_train, y_test, config: dict = None):
    default_cfg = {
        "hidden_layer_sizes":   (64, 32),
        "max_iter":             200,
        "learning_rate_init":   0.001,
        "random_state":         42,
        "early_stopping":       True,
        "validation_fraction":  0.15,
        "n_iter_no_change":     10,
    }
    if config:
        default_cfg.update(config)

    t0 = time.perf_counter()
    model = MLPClassifier(**default_cfg)
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0

    y_pred = model.predict(X_test)
    loss_curve      = [round(x, 5) for x in model.loss_curve_]
    val_score_curve = (
        [round(x, 5) for x in model.validation_scores_]
        if hasattr(model, "validation_scores_") else []
    )

    overfit_epoch = _detect_overfit(val_score_curve)

    cfg_serialisable: dict = dict(default_cfg)
    # default_cfg is a heterogeneous dict, so mypy widens its values to
    # object; the value here is always the (int, int) tuple set above.
    cfg_serialisable["hidden_layer_sizes"] = list(default_cfg["hidden_layer_sizes"])  # type: ignore[call-overload]

    return {
        "model_type":                "mlp_classifier",
        "config":                    cfg_serialisable,
        "f1_score":                  round(f1_score(y_test, y_pred, average="weighted"), 4),
        "accuracy":                  round(accuracy_score(y_test, y_pred), 4),
        "training_time_s":           round(elapsed, 4),
        "loss_curve":                loss_curve,
        "val_score_curve":           val_score_curve,
        "actual_epochs":             model.n_iter_,
        "overfit_detected_at_epoch": overfit_epoch,
    }


_PYTORCH_MLP_CODE = """
import torch.nn as nn

class GeneratedModel(nn.Module):
    def __init__(self, n_features, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, n_classes),
        )

    def forward(self, x):
        return self.net(x)
"""


def run_pytorch_mlp(dataset: str, config: dict = None):
    from runner.executor import execute_model_code
    cfg = {"learning_rate": 0.001, "max_iter": 100, "batch_size": 32}
    if config:
        cfg.update(config)
    result = execute_model_code(_PYTORCH_MLP_CODE, dataset=dataset, config=cfg)
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def _detect_overfit(val_scores: list, patience: int = 3) -> int | None:
    if len(val_scores) < patience + 2:
        return None
    peak_idx = int(np.argmax(val_scores))
    if peak_idx < len(val_scores) - patience:
        tail = val_scores[peak_idx + 1 : peak_idx + 1 + patience]
        if all(s < val_scores[peak_idx] for s in tail):
            return peak_idx
    return None

def build_experiment_doc(
    metrics:        dict,
    problem_id:     str,
    dataset_meta:   dict,
    agent_reasoning: str = "Baseline run — no agent reasoning yet",
    hypothesis_id:  str | None = None,
    architecture_id: str | None = None,
) -> dict:
    result = ExperimentResult(
        problem_id=problem_id,
        architecture_id=architecture_id,
        dataset=DatasetMeta(**dataset_meta),
        config=metrics["config"],
        metrics={
            "f1_score":                  metrics["f1_score"],
            "accuracy":                  metrics["accuracy"],
            "val_loss_curve":            metrics["loss_curve"],
            "val_score_curve":           metrics["val_score_curve"],
            "overfit_detected_at_epoch": metrics["overfit_detected_at_epoch"],
            "actual_epochs":             metrics["actual_epochs"],
            "training_time_s":           metrics["training_time_s"],
        },
        agent_reasoning=agent_reasoning,
        spawned_by_hypothesis=hypothesis_id,
    )
    return result.model_dump()


def _print_banner():
    print()
    print("  ╔══════════════════════════════════════════════════╗")
    print("  ║           ML Experiment Navigator  ·  Check       ║")
    print("  ╚══════════════════════════════════════════════════╝")
    print()


def _print_result(label: str, metrics: dict):
    overfit = metrics["overfit_detected_at_epoch"]
    overfit_str = f"  overfit@epoch {overfit}" if overfit is not None else ""
    epochs_str  = f"  {metrics['actual_epochs']} epochs" if metrics["actual_epochs"] else ""
    print(f"  {label:<26}  F1={metrics['f1_score']}  acc={metrics['accuracy']}"
          f"  {metrics['training_time_s']}s{epochs_str}{overfit_str}")


def main():
    parser = argparse.ArgumentParser(description="ML Experiment Navigator — baseline runner")
    parser.add_argument("--dataset", default="hard_synthetic", choices=list(DATASETS),
                        help="Dataset to use (default: hard_synthetic)")
    parser.add_argument("--output",  default="experiment_results.json",
                        help="Where to write the MongoDB docs (default: experiment_results.json)")
    parser.add_argument("--no-save", action="store_true",
                        help="Don't write output file, just print")
    parser.add_argument("--with-pytorch", action="store_true",
                        help="Also run a PyTorch MLP baseline (64->32, via train_scaffold.py)")
    args = parser.parse_args()

    _print_banner()

    print(f"  [1/3] Loading dataset: {args.dataset}")
    X_train, X_test, y_train, y_test, meta = load_dataset(args.dataset)
    print(f"        {meta['n_train']} train  /  {meta['n_test']} test  "
          f"·  {meta['n_features']} features  ·  {meta['n_classes']} classes\n")

    problem_id = f"{args.dataset}_v1"

    print("  [2/3] Running baseline experiments …")

    lr_metrics  = run_logistic_regression(X_train, X_test, y_train, y_test)
    mlp_metrics = run_mlp_classifier(X_train, X_test, y_train, y_test)

    _print_result("Logistic Regression", lr_metrics)
    _print_result("Shallow MLP (64→32)", mlp_metrics)

    docs = [
        build_experiment_doc(lr_metrics,  problem_id, meta),
        build_experiment_doc(mlp_metrics, problem_id, meta),
    ]

    if args.with_pytorch:
        pytorch_metrics = run_pytorch_mlp(args.dataset)
        _print_result("PyTorch MLP (64→32)", pytorch_metrics)
        docs.append(build_experiment_doc(pytorch_metrics, problem_id, meta))

    print()

    if not args.no_save:
        output = {
            "generated_at":       datetime.now(UTC).isoformat(),
            "dataset":            args.dataset,
            "ready_to_insert_to": "experiments",
            "experiments":        docs,
        }
        with open(args.output, "w") as f:
            json.dump(output, f, indent=2)
        print(f"  [3/3] Saved MongoDB docs → {args.output}")
    else:
        print("  [3/3] MongoDB documents (print only):")
        print(json.dumps(docs, indent=2))

    print()
    print("  ✓  Complete. Experiment documents are ready for MongoDB.")
    print()


if __name__ == "__main__":
    main()