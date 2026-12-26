import json

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from torch.utils.data import (
    DataLoader,
    TensorDataset
)

from pulmovision.components.model_evaluation import (
    ModelEvaluation
)

from pulmovision.entity.config_entity import (
    ModelEvaluationConfig
)

from pulmovision.models.model_factory import (
    ModelFactory
)


# =========================================
# Lightweight Test Model
# =========================================

class DummyModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.fc = nn.Linear(1, 1)

        with torch.no_grad():

            self.fc.weight.fill_(1.0)

            self.fc.bias.fill_(0.0)

    def forward(self, x):

        return self.fc(x)


# =========================================
# Evaluation Configuration
# =========================================

@pytest.fixture
def evaluation_config(tmp_path):

    return ModelEvaluationConfig(

        model_name="resnet18",

        stage="frozen",

        checkpoint_path=(
            tmp_path / "best.pth"
        ),

        metrics_dir=(
            tmp_path / "metrics"
        ),

        predictions_dir=(
            tmp_path / "predictions"
        ),

        threshold=0.5
    )


# =========================================
# Synthetic Dataset
# =========================================

@pytest.fixture
def data_loader():

    images = torch.tensor(
        [
            [-3.0],
            [-2.0],
            [-1.0],
            [1.0],
            [2.0],
            [3.0]
        ],
        dtype=torch.float32
    )

    labels = torch.tensor(
        [
            [0.0],
            [0.0],
            [0.0],
            [1.0],
            [1.0],
            [1.0]
        ],
        dtype=torch.float32
    )

    dataset = TensorDataset(
        images,
        labels
    )

    return DataLoader(
        dataset,
        batch_size=2,
        shuffle=False
    )


# =========================================
# Create Temporary Checkpoint
# =========================================

@pytest.fixture
def checkpoint(evaluation_config):

    model = DummyModel()

    checkpoint_data = {

        "epoch": 4,

        "model_name": "resnet18",

        "stage": "frozen",

        "model_state_dict": model.state_dict()
    }

    torch.save(
        checkpoint_data,
        evaluation_config.checkpoint_path
    )

    return checkpoint_data


# =========================================
# Mock Model Factory
# =========================================

@pytest.fixture
def evaluator(
    evaluation_config,
    checkpoint,
    monkeypatch
):

    monkeypatch.setattr(

        ModelFactory,

        "create_model",

        staticmethod(
            lambda *args, **kwargs: DummyModel()
        )
    )

    return ModelEvaluation(
        config=evaluation_config,
        device="cpu"
    )


# =========================================
# 1. Evaluator Initialization
# =========================================

def test_evaluator_initialization(evaluator):

    assert evaluator.model is None

    assert evaluator.checkpoint_epoch is None

    assert evaluator.device.type == "cpu"


# =========================================
# 2. Successful Checkpoint Loading
# =========================================

def test_load_model(evaluator):

    model = evaluator.load_model()

    assert isinstance(
        model,
        DummyModel
    )

    assert evaluator.model is model


# =========================================
# 3. Correct Checkpoint Epoch
# =========================================

def test_checkpoint_epoch(evaluator):

    evaluator.load_model()

    assert evaluator.checkpoint_epoch == 4


# =========================================
# 4. Evaluation Mode
# =========================================

def test_model_evaluation_mode(evaluator):

    evaluator.load_model()

    assert evaluator.model.training is False


# =========================================
# 5. Missing Checkpoint
# =========================================

def test_missing_checkpoint(
    evaluation_config
):

    evaluator = ModelEvaluation(
        config=evaluation_config,
        device="cpu"
    )

    with pytest.raises(FileNotFoundError):

        evaluator.load_model()


# =========================================
# 6. Invalid Checkpoint Format
# =========================================

def test_invalid_checkpoint_format(
    evaluator
):

    torch.save(
        [1, 2, 3],
        evaluator.config.checkpoint_path
    )

    with pytest.raises(
        ValueError,
        match="dictionary"
    ):

        evaluator.load_model()


# =========================================
# 7. Missing Checkpoint Keys
# =========================================

@pytest.mark.parametrize(
    "missing_key",
    [
        "epoch",
        "model_name",
        "stage",
        "model_state_dict"
    ]
)
def test_missing_checkpoint_keys(
    evaluator,
    checkpoint,
    missing_key
):

    checkpoint.pop(missing_key)

    torch.save(
        checkpoint,
        evaluator.config.checkpoint_path
    )

    with pytest.raises(
        ValueError,
        match="Missing checkpoint key"
    ):

        evaluator.load_model()


# =========================================
# 8. Incorrect Model Architecture
# =========================================

def test_model_name_mismatch(
    evaluator,
    checkpoint
):

    checkpoint["model_name"] = "densenet121"

    torch.save(
        checkpoint,
        evaluator.config.checkpoint_path
    )

    with pytest.raises(
        ValueError,
        match="model name mismatch"
    ):

        evaluator.load_model()


# =========================================
# 9. Incorrect Training Stage
# =========================================

def test_stage_mismatch(
    evaluator,
    checkpoint
):

    checkpoint["stage"] = "fine_tuned"

    torch.save(
        checkpoint,
        evaluator.config.checkpoint_path
    )

    with pytest.raises(
        ValueError,
        match="stage mismatch"
    ):

        evaluator.load_model()


# =========================================
# 10. Incompatible Model Weights
# =========================================

def test_incompatible_weights(
    evaluator,
    checkpoint
):

    checkpoint["model_state_dict"] = {

        "fc.weight": torch.randn(5, 5),

        "fc.bias": torch.randn(5)
    }

    torch.save(
        checkpoint,
        evaluator.config.checkpoint_path
    )

    with pytest.raises(RuntimeError):

        evaluator.load_model()


# =========================================
# 11. Prediction Without Loading Model
# =========================================

def test_predict_before_loading(
    evaluator,
    data_loader
):

    with pytest.raises(
        RuntimeError,
        match="Load the model"
    ):

        evaluator.predict(data_loader)


# =========================================
# 12. Prediction Count
# =========================================

def test_prediction_count(
    evaluator,
    data_loader
):

    evaluator.load_model()

    results = evaluator.predict(
        data_loader
    )

    assert len(results["y_true"]) == 6

    assert len(results["y_prob"]) == 6

    assert len(results["logits"]) == 6


# =========================================
# 13. Probability Range
# =========================================

def test_probability_range(
    evaluator,
    data_loader
):

    evaluator.load_model()

    results = evaluator.predict(
        data_loader
    )

    probabilities = results["y_prob"]

    assert np.all(probabilities >= 0)

    assert np.all(probabilities <= 1)


# =========================================
# 14. Sigmoid Correctness
# =========================================

def test_sigmoid_conversion(
    evaluator,
    data_loader
):

    evaluator.load_model()

    results = evaluator.predict(
        data_loader
    )

    logits = results["logits"]

    expected = 1 / (
        1 + np.exp(-logits)
    )

    np.testing.assert_allclose(
        results["y_prob"],
        expected,
        rtol=1e-6
    )


# =========================================
# 15. Correct Label Order
# =========================================

def test_prediction_order(
    evaluator,
    data_loader
):

    evaluator.load_model()

    results = evaluator.predict(
        data_loader
    )

    expected_labels = np.array(
        [0, 0, 0, 1, 1, 1]
    )

    np.testing.assert_array_equal(
        results["y_true"],
        expected_labels
    )


# =========================================
# 16. Shuffled Evaluation Loader
# =========================================

def test_shuffled_loader(
    evaluator,
    data_loader
):

    evaluator.load_model()

    shuffled_loader = DataLoader(
        data_loader.dataset,
        batch_size=2,
        shuffle=True
    )

    with pytest.raises(
        ValueError,
        match="sequential"
    ):

        evaluator.predict(shuffled_loader)


# =========================================
# 17. Dropped Last Batch
# =========================================

def test_drop_last(
    evaluator,
    data_loader
):

    evaluator.load_model()

    invalid_loader = DataLoader(
        data_loader.dataset,
        batch_size=4,
        shuffle=False,
        drop_last=True
    )

    with pytest.raises(
        ValueError,
        match="drop_last"
    ):

        evaluator.predict(invalid_loader)


# =========================================
# 18. Empty Dataset
# =========================================

def test_empty_dataset(evaluator):

    evaluator.load_model()

    dataset = TensorDataset(
        torch.empty(0, 1),
        torch.empty(0, 1)
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False
    )

    with pytest.raises(
        ValueError,
        match="empty"
    ):

        evaluator.predict(loader)


# =========================================
# 19. Invalid Labels
# =========================================

def test_invalid_labels(evaluator):

    evaluator.load_model()

    dataset = TensorDataset(

        torch.tensor([
            [-1.0],
            [1.0]
        ]),

        torch.tensor([
            [0.0],
            [2.0]
        ])
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False
    )

    with pytest.raises(
        ValueError,
        match="binary"
    ):

        evaluator.predict(loader)


# =========================================
# 20. Non-Finite Model Output
# =========================================

def test_non_finite_outputs(
    evaluator
):

    evaluator.load_model()

    dataset = TensorDataset(

        torch.tensor([
            [float("nan")],
            [1.0]
        ]),

        torch.tensor([
            [0.0],
            [1.0]
        ])
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False
    )

    with pytest.raises(
        ValueError,
        match="Non-finite"
    ):

        evaluator.predict(loader)


# =========================================
# 21. Inference Time
# =========================================

def test_inference_time(
    evaluator,
    data_loader
):

    evaluator.load_model()

    results = evaluator.predict(
        data_loader
    )

    assert (
        results["inference_time_seconds"] > 0
    )


# =========================================
# 22. End-to-End Evaluation
# =========================================

def test_complete_evaluation(
    evaluator,
    data_loader
):

    artifact = evaluator.evaluate(
        data_loader,
        split="validation"
    )

    assert artifact.total_samples == 6

    assert artifact.checkpoint_epoch == 4

    assert artifact.metrics["accuracy"] == 1.0

    assert artifact.metrics["recall"] == 1.0

    assert artifact.metrics["specificity"] == 1.0

    assert artifact.metrics["auc"] == 1.0


# =========================================
# 23. Metrics JSON Generation
# =========================================

def test_metrics_json(
    evaluator,
    data_loader
):

    artifact = evaluator.evaluate(
        data_loader
    )

    assert artifact.metrics_path.is_file()

    with open(
        artifact.metrics_path,
        "r",
        encoding="utf-8"
    ) as file:

        metrics = json.load(file)

    assert metrics["accuracy"] == 1.0

    assert metrics["total_samples"] == 6

    assert metrics["TP"] == 3

    assert metrics["TN"] == 3


# =========================================
# 24. Prediction CSV Generation
# =========================================

def test_prediction_csv(
    evaluator,
    data_loader
):

    artifact = evaluator.evaluate(
        data_loader
    )

    assert artifact.predictions_path.is_file()

    predictions = pd.read_csv(
        artifact.predictions_path
    )

    assert len(predictions) == 6

    assert predictions["sample_index"].is_unique

    assert predictions["correct"].all()


# =========================================
# 25. Invalid Dataset Split
# =========================================

def test_invalid_split(
    evaluator,
    data_loader
):

    with pytest.raises(
        ValueError,
        match="Unsupported evaluation split"
    ):

        evaluator.evaluate(
            data_loader,
            split="training"
        )


# =========================================
# 26. Custom Classification Threshold
# =========================================

def test_custom_threshold(
    evaluator,
    data_loader
):

    evaluator.config = replace(
        evaluator.config,
        threshold=0.9
    )

    artifact = evaluator.evaluate(
        data_loader
    )

    assert artifact.metrics["TP"] == 1

    assert artifact.metrics["FN"] == 2

    assert artifact.metrics["TN"] == 3

    assert artifact.metrics["FP"] == 0


# =========================================
# 27. Deterministic Inference
# =========================================

def test_deterministic_inference(
    evaluator,
    data_loader
):

    evaluator.load_model()

    first = evaluator.predict(data_loader)

    second = evaluator.predict(data_loader)

    np.testing.assert_allclose(
        first["y_prob"],
        second["y_prob"]
    )


# =========================================
# 28. No Gradient Accumulation
# =========================================

def test_no_gradients(
    evaluator,
    data_loader
):

    evaluator.load_model()

    evaluator.predict(data_loader)

    for parameter in evaluator.model.parameters():

        assert parameter.grad is None