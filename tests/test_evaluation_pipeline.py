from types import SimpleNamespace
from unittest.mock import MagicMock

import json

import pandas as pd
import pytest
import torch
import torch.nn as nn

from torch.utils.data import (
    DataLoader,
    TensorDataset
)

import pulmovision.pipeline.evaluation_pipeline as pipeline_module

from pulmovision.pipeline.evaluation_pipeline import (
    EvaluationPipeline
)

from pulmovision.models.model_factory import (
    ModelFactory
)

from pulmovision.entity.config_entity import (
    ModelEvaluationConfig
)


# =========================================
# Mock Configuration
# =========================================

class DummyConfig:

    def __init__(self, root):

        self.project_root = root

        self.logger = MagicMock()

        self.config = {
            "artifacts": {
                "root_dir": "artifacts",
                "metrics_dir": "artifacts/metrics",
                "model_dir": "artifacts/models",
                "plots_dir": "artifacts/plots"
            }
        }

    def get_models(self):

        return [
            "resnet18",
            "densenet121"
        ]

    def get_data_ingestion_config(self):

        return SimpleNamespace()

    def get_data_validation_config(self):

        return SimpleNamespace(
            expected_val_size=6
        )

    def get_data_transformation_config(self):

        return SimpleNamespace()

    def get_model_evaluation_config(
        self,
        model_name,
        stage
    ):

        root = self.project_root / "artifacts"

        return ModelEvaluationConfig(

            model_name=model_name,

            stage=stage,

            checkpoint_path=(
                root
                / "models"
                / model_name
                / stage
                / "best.pth"
            ),

            metrics_dir=(
                root
                / "evaluation"
                / model_name
                / stage
                / "metrics"
            ),

            predictions_dir=(
                root
                / "evaluation"
                / model_name
                / stage
                / "predictions"
            ),

            threshold=0.5
        )


# =========================================
# Lightweight Synthetic Model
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
# Configuration Fixture
# =========================================

@pytest.fixture
def config(tmp_path):

    return DummyConfig(tmp_path)


# =========================================
# Pipeline Fixture
# =========================================

@pytest.fixture
def pipeline(
    config,
    monkeypatch
):

    monkeypatch.setattr(
        pipeline_module,
        "ConfigurationManager",
        lambda project_root=None: config
    )

    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False
    )

    return EvaluationPipeline()


# =========================================
# Synthetic DataLoader
# =========================================

@pytest.fixture
def val_loader():

    images = torch.tensor([
        [-3.0],
        [-2.0],
        [-1.0],
        [1.0],
        [2.0],
        [3.0]
    ])

    labels = torch.tensor([
        [0.0],
        [0.0],
        [0.0],
        [1.0],
        [1.0],
        [1.0]
    ])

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
# Mock Comparison Results
# =========================================

@pytest.fixture
def comparison_results():

    comparison = pd.DataFrame({

        "model_name": [
            "resnet18",
            "resnet18",
            "densenet121",
            "densenet121"
        ],

        "stage": [
            "frozen",
            "fine_tuned",
            "frozen",
            "fine_tuned"
        ],

        "balanced_accuracy": [
            0.95,
            0.99,
            0.96,
            0.97
        ],

        "recall": [
            0.95,
            0.99,
            0.94,
            0.98
        ]
    })

    ranking = comparison.sort_values(
        "balanced_accuracy",
        ascending=False
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "rank",
        [1, 2, 3, 4]
    )

    return comparison, ranking


# =========================================
# Mock Pipeline Components
# =========================================

@pytest.fixture
def mocked_pipeline(
    pipeline,
    comparison_results,
    val_loader,
    monkeypatch
):

    ingestion_artifact = SimpleNamespace(
        train_dataset=[],
        val_dataset=val_loader.dataset
    )

    validation_artifact = SimpleNamespace(
        validation_status=True
    )

    transformation_artifact = SimpleNamespace(
        val_loader=val_loader
    )

    monkeypatch.setattr(
        pipeline,
        "run_data_ingestion",
        MagicMock(
            return_value=ingestion_artifact
        )
    )

    monkeypatch.setattr(
        pipeline,
        "run_data_validation",
        MagicMock(
            return_value=validation_artifact
        )
    )

    monkeypatch.setattr(
        pipeline,
        "run_data_transformation",
        MagicMock(
            return_value=transformation_artifact
        )
    )

    monkeypatch.setattr(
        pipeline,
        "run_model_comparison",
        MagicMock(
            return_value=comparison_results
        )
    )

    monkeypatch.setattr(
        pipeline,
        "run_visualization",
        MagicMock(
            return_value={
                "heatmap": "heatmap.png",
                "roc": "roc.png"
            }
        )
    )

    return pipeline


# =========================================
# 1. Pipeline Initialization
# =========================================

def test_pipeline_initialization(pipeline):

    assert pipeline.config is not None

    assert pipeline.logger is not None

    assert pipeline.generate_plots is True


# =========================================
# 2. CPU Device Selection
# =========================================

def test_cpu_device(pipeline):

    assert pipeline.device.type == "cpu"


# =========================================
# 3. Successful Pipeline Execution
# =========================================

def test_pipeline_execution(mocked_pipeline):

    results = mocked_pipeline.run()

    assert isinstance(results, dict)

    assert len(results["comparison"]) == 4

    assert len(results["ranking"]) == 4


# =========================================
# 4. Required Output Keys
# =========================================

def test_pipeline_output_keys(mocked_pipeline):

    results = mocked_pipeline.run()

    expected_keys = {
        "comparison",
        "ranking",
        "best_model",
        "plots",
        "elapsed_time"
    }

    assert set(results.keys()) == expected_keys


# =========================================
# 5. Best Model Selection
# =========================================

def test_best_model_selection(mocked_pipeline):

    results = mocked_pipeline.run()

    best_model = results["best_model"]

    assert best_model["model_name"] == "resnet18"

    assert best_model["stage"] == "fine_tuned"

    assert best_model["balanced_accuracy"] == (
        pytest.approx(0.99)
    )


# =========================================
# 6. Visualization Enabled
# =========================================

def test_visualization_enabled(mocked_pipeline):

    results = mocked_pipeline.run()

    mocked_pipeline.run_visualization.assert_called_once()

    assert len(results["plots"]) == 2


# =========================================
# 7. Visualization Disabled
# =========================================

def test_visualization_disabled(mocked_pipeline):

    mocked_pipeline.generate_plots = False

    results = mocked_pipeline.run()

    mocked_pipeline.run_visualization.assert_not_called()

    assert results["plots"] == {}


# =========================================
# 8. Execution Time
# =========================================

def test_execution_time(mocked_pipeline):

    results = mocked_pipeline.run()

    assert results["elapsed_time"] >= 0


# =========================================
# 9. Verify Pipeline Execution Order
# =========================================

def test_execution_order(mocked_pipeline):

    manager = MagicMock()

    manager.attach_mock(
        mocked_pipeline.run_data_ingestion,
        "ingestion"
    )

    manager.attach_mock(
        mocked_pipeline.run_data_validation,
        "validation"
    )

    manager.attach_mock(
        mocked_pipeline.run_data_transformation,
        "transformation"
    )

    manager.attach_mock(
        mocked_pipeline.run_model_comparison,
        "comparison"
    )

    manager.attach_mock(
        mocked_pipeline.run_visualization,
        "visualization"
    )

    mocked_pipeline.run()

    actual_order = [
        call[0]
        for call in manager.mock_calls
    ]

    assert actual_order == [
        "ingestion",
        "validation",
        "transformation",
        "comparison",
        "visualization"
    ]


# =========================================
# 10. Verify Artifact Passing
# =========================================

def test_artifact_passing(mocked_pipeline):

    mocked_pipeline.run()

    ingestion = (
        mocked_pipeline
        .run_data_ingestion
        .return_value
    )

    validation = (
        mocked_pipeline
        .run_data_validation
        .return_value
    )

    transformation = (
        mocked_pipeline
        .run_data_transformation
        .return_value
    )

    mocked_pipeline.run_data_validation.assert_called_once_with(
        ingestion
    )

    mocked_pipeline.run_data_transformation.assert_called_once_with(
        ingestion,
        validation
    )

    mocked_pipeline.run_model_comparison.assert_called_once_with(
        transformation
    )


# =========================================
# 11. Failed Dataset Validation
# =========================================

def test_failed_validation(
    pipeline,
    monkeypatch
):

    validator = MagicMock()

    validator.initiate_data_validation.return_value = (
        SimpleNamespace(
            validation_status=False
        )
    )

    monkeypatch.setattr(
        pipeline_module,
        "DataValidation",
        MagicMock(return_value=validator)
    )

    with pytest.raises(
        RuntimeError,
        match="Dataset validation failed"
    ):

        pipeline.run_data_validation(
            SimpleNamespace()
        )


# =========================================
# 12. Pipeline Failure Handling
# =========================================

@pytest.mark.parametrize(
    "failed_stage",
    [
        "run_data_ingestion",
        "run_data_validation",
        "run_data_transformation",
        "run_model_comparison",
        "run_visualization"
    ]
)
def test_pipeline_failure(
    mocked_pipeline,
    failed_stage
):

    method = getattr(
        mocked_pipeline,
        failed_stage
    )

    method.side_effect = RuntimeError(
        "Simulated pipeline failure"
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated pipeline failure"
    ):

        mocked_pipeline.run()

    mocked_pipeline.logger.exception.assert_called_once()


# =========================================
# 13. Stop After Ingestion Failure
# =========================================

def test_stop_after_ingestion_failure(
    mocked_pipeline
):

    mocked_pipeline.run_data_ingestion.side_effect = (
        RuntimeError("Ingestion failed")
    )

    with pytest.raises(RuntimeError):

        mocked_pipeline.run()

    mocked_pipeline.run_data_validation.assert_not_called()

    mocked_pipeline.run_data_transformation.assert_not_called()

    mocked_pipeline.run_model_comparison.assert_not_called()

    mocked_pipeline.run_visualization.assert_not_called()


# =========================================
# 14. Stop After Validation Failure
# =========================================

def test_stop_after_validation_failure(
    mocked_pipeline
):

    mocked_pipeline.run_data_validation.side_effect = (
        RuntimeError("Validation failed")
    )

    with pytest.raises(RuntimeError):

        mocked_pipeline.run()

    mocked_pipeline.run_data_transformation.assert_not_called()

    mocked_pipeline.run_model_comparison.assert_not_called()

    mocked_pipeline.run_visualization.assert_not_called()


# =========================================
# Synthetic Integration Test Setup
# =========================================

@pytest.fixture
def synthetic_pipeline(
    pipeline,
    config,
    val_loader,
    monkeypatch
):

    monkeypatch.setattr(
        ModelFactory,
        "create_model",
        staticmethod(
            lambda *args, **kwargs: DummyModel()
        )
    )

    for model_name in config.get_models():

        for stage in ("frozen", "fine_tuned"):

            evaluation_config = (
                config.get_model_evaluation_config(
                    model_name,
                    stage
                )
            )

            checkpoint_path = (
                evaluation_config.checkpoint_path
            )

            checkpoint_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            model = DummyModel()

            torch.save(
                {
                    "epoch": 4,
                    "model_name": model_name,
                    "stage": stage,
                    "model_state_dict": model.state_dict()
                },
                checkpoint_path
            )

            history_path = (
                config.project_root
                / "artifacts"
                / "metrics"
                / model_name
                / stage
                / "training_history.csv"
            )

            history_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            history = pd.DataFrame([{

                "epoch": 4,

                "val_accuracy": 1.0,

                "val_precision": 1.0,

                "val_recall": 1.0,

                "val_specificity": 1.0,

                "val_f1": 1.0,

                "val_balanced_accuracy": 1.0,

                "val_auc": 1.0,

                "val_average_precision": 1.0
            }])

            history.to_csv(
                history_path,
                index=False
            )

    monkeypatch.setattr(
        pipeline,
        "run_data_ingestion",
        lambda: SimpleNamespace()
    )

    monkeypatch.setattr(
        pipeline,
        "run_data_validation",
        lambda ingestion: SimpleNamespace(
            validation_status=True
        )
    )

    monkeypatch.setattr(
        pipeline,
        "run_data_transformation",
        lambda ingestion, validation: SimpleNamespace(
            val_loader=val_loader
        )
    )

    pipeline.generate_plots = False

    return pipeline


# =========================================
# 15. Real Evaluation and Comparison
# =========================================

def test_synthetic_pipeline_integration(
    synthetic_pipeline
):

    results = synthetic_pipeline.run()

    comparison = results["comparison"]

    ranking = results["ranking"]

    assert len(comparison) == 4

    assert len(ranking) == 4

    assert (
        comparison["accuracy"] == 1.0
    ).all()

    assert (
        comparison["total_errors"] == 0
    ).all()

    assert (
        comparison["total_samples"] == 6
    ).all()

    assert (
        comparison["balanced_accuracy"] == 1.0
    ).all()

    assert set(
        zip(
            comparison["model_name"],
            comparison["stage"]
        )
    ) == {
        ("resnet18", "frozen"),
        ("resnet18", "fine_tuned"),
        ("densenet121", "frozen"),
        ("densenet121", "fine_tuned")
    }


# =========================================
# 16. Verify Generated Comparison Files
# =========================================

def test_integration_comparison_artifacts(
    synthetic_pipeline,
    config
):

    synthetic_pipeline.run()

    comparison_dir = (
        config.project_root
        / "artifacts"
        / "evaluation"
        / "comparison"
    )

    expected_files = [
        "model_comparison.csv",
        "model_comparison.json",
        "model_ranking.csv",
        "best_validation_model.json"
    ]

    for filename in expected_files:

        path = comparison_dir / filename

        assert path.is_file()

        assert path.stat().st_size > 0

    with open(
        comparison_dir / "best_validation_model.json",
        "r",
        encoding="utf-8"
    ) as file:

        best_model = json.load(file)

    assert best_model["selection_split"] == (
        "validation"
    )

    assert best_model["balanced_accuracy"] == 1.0


# =========================================
# 17. Verify Individual Prediction Files
# =========================================

def test_integration_prediction_artifacts(
    synthetic_pipeline,
    config
):

    synthetic_pipeline.run()

    for model_name in config.get_models():

        for stage in ("frozen", "fine_tuned"):

            evaluation_config = (
                config.get_model_evaluation_config(
                    model_name,
                    stage
                )
            )

            prediction_path = (
                evaluation_config.predictions_dir
                / "validation_predictions.csv"
            )

            metrics_path = (
                evaluation_config.metrics_dir
                / "validation_metrics.json"
            )

            assert prediction_path.is_file()

            assert metrics_path.is_file()

            predictions = pd.read_csv(
                prediction_path
            )

            assert len(predictions) == 6

            assert predictions["correct"].all()

            assert predictions[
                "sample_index"
            ].is_unique


# =========================================
# 18. Verify Test Data Remains Unused
# =========================================

def test_no_test_predictions_generated(
    synthetic_pipeline,
    config
):

    synthetic_pipeline.run()

    root = (
        config.project_root
        / "artifacts"
        / "evaluation"
    )

    assert not list(
        root.rglob("official_test_predictions.csv")
    )

    assert not list(
        root.rglob("unique_test_predictions.csv")
    )