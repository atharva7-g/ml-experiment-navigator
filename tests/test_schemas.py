import pytest
from pydantic import ValidationError

from schemas import ExperimentConfig, Hypothesis


def test_experiment_config_defaults():
    cfg = ExperimentConfig(model_type="mlp")
    assert cfg.dataset == "breast_cancer"
    assert cfg.max_iter == 200


def test_experiment_config_rejects_bad_model_type():
    with pytest.raises(ValidationError):
        ExperimentConfig(model_type="random_forest")


def test_experiment_config_rejects_negative_lr():
    with pytest.raises(ValidationError):
        ExperimentConfig(model_type="mlp", learning_rate=-0.1)


def test_hypothesis_autogenerates_id():
    hyp = Hypothesis(problem_id="p1", context="ctx", hypothesis="h")
    assert hyp.hypothesis_id.startswith("hyp_")
    assert hyp.outcome == "pending"
