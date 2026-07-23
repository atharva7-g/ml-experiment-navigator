from runner.experiment_runner import (
    build_experiment_doc,
    load_dataset,
    run_logistic_regression,
    run_mlp_classifier,
    _detect_overfit,
)


def test_load_dataset_breast_cancer():
    X_train, X_test, y_train, y_test, meta = load_dataset("breast_cancer")
    assert meta["dataset_name"] == "breast_cancer"
    assert len(X_train) == meta["n_train"]
    assert len(X_test) == meta["n_test"]
    assert meta["n_classes"] == 2


def test_load_dataset_unknown_raises():
    try:
        load_dataset("nonexistent")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_run_logistic_regression_produces_metrics():
    X_train, X_test, y_train, y_test, _ = load_dataset("iris")
    metrics = run_logistic_regression(X_train, X_test, y_train, y_test)
    assert 0.0 <= metrics["f1_score"] <= 1.0
    assert metrics["model_type"] == "logistic_regression"
    assert metrics["loss_curve"] is None


def test_hard_synthetic_is_actually_hard():
    X_train, X_test, y_train, y_test, meta = load_dataset("hard_synthetic")
    assert meta["dataset_name"] == "hard_synthetic"
    lr_metrics = run_logistic_regression(X_train, X_test, y_train, y_test)
    # Trivial datasets (breast_cancer/iris) hit ~0.95+; this one shouldn't.
    assert lr_metrics["f1_score"] < 0.9


def test_run_mlp_classifier_produces_curves():
    X_train, X_test, y_train, y_test, _ = load_dataset("iris")
    metrics = run_mlp_classifier(
        X_train, X_test, y_train, y_test, {"max_iter": 30, "hidden_layer_sizes": (8,)}
    )
    assert metrics["model_type"] == "mlp_classifier"
    assert isinstance(metrics["loss_curve"], list)
    assert metrics["actual_epochs"] is not None


def test_detect_overfit_no_signal():
    assert _detect_overfit([0.5, 0.6, 0.65]) is None


def test_detect_overfit_detects_decline():
    scores = [0.5, 0.6, 0.9, 0.7, 0.6, 0.5]
    assert _detect_overfit(scores, patience=3) == 2


def test_build_experiment_doc_schema():
    X_train, X_test, y_train, y_test, meta = load_dataset("iris")
    metrics = run_logistic_regression(X_train, X_test, y_train, y_test)
    doc = build_experiment_doc(metrics, "iris_v1", meta)
    assert doc["run_id"].startswith("run_")
    assert doc["problem_id"] == "iris_v1"
    assert doc["metrics"]["f1_score"] == metrics["f1_score"]
