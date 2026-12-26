import json

from types import SimpleNamespace

import pandas as pd
import pytest

from pulmovision.components.model_comparison import (
    ModelComparison
)

from pulmovision.entity.config_entity import (
    ModelEvaluationArtifact,
    ModelEvaluationConfig
)


# =========================================
# Mock Configuration
# =========================================

class DummyConfig:

    def __init__(self, root):

        self.project_root = root

        self.config = {

            "artifacts": {

                "root_dir": "artifacts",

                "metrics_dir": "artifacts/metrics",

                "model_dir": "artifacts/models"
            }
        }

    def get_models(self):

        return [
            "resnet18",
            "densenet121"
        ]

    def get_data_validation_config(self):

        return SimpleNamespace(
            expected_val_size=8
        )

    def get_model_evaluation_config(
        self,
        model_name,
        stage
    ):

        root = self.project_root

        return ModelEvaluationConfig(

            model_name=model_name,

            stage=stage,

            checkpoint_path=(
                root
                / "artifacts"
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
# Fixtures
# =========================================

@pytest.fixture
def config(tmp_path):

    return DummyConfig(tmp_path)


@pytest.fixture
def comparison(config):

    return ModelComparison(
        config=config,
        device="cpu"
    )


@pytest.fixture
def checkpoints(config):

    paths = []

    for model_name in config.get_models():

        for stage in ("frozen", "fine_tuned"):

            evaluation_config = (
                config.get_model_evaluation_config(
                    model_name,
                    stage
                )
            )

            path = evaluation_config.checkpoint_path

            path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            path.touch()

            paths.append(path)

    return paths


@pytest.fixture
def sample_metrics():

    return {

        "accuracy": 0.75,

        "precision": 0.75,

        "recall": 0.75,

        "specificity": 0.75,

        "f1": 0.75,

        "balanced_accuracy": 0.75,

        "auc": 0.90,

        "average_precision": 0.92,

        "TP": 3,

        "TN": 3,

        "FP": 1,

        "FN": 1,

        "total_samples": 8,

        "threshold": 0.5,

        "total_parameters": 1000,

        "parameter_size_mb": 0.0038,

        "checkpoint_size_mb": 0.01,

        "inference_time_seconds": 0.1,

        "average_time_per_image_ms": 12.5,

        "images_per_second": 80.0
    }


@pytest.fixture
def artifact(
    tmp_path,
    sample_metrics
):

    return ModelEvaluationArtifact(

        model_name="resnet18",

        stage="frozen",

        split="validation",

        checkpoint_epoch=4,

        metrics=sample_metrics,

        metrics_path=(
            tmp_path / "metrics.json"
        ),

        predictions_path=(
            tmp_path / "predictions.csv"
        ),

        inference_time_seconds=0.1,

        total_samples=8
    )


@pytest.fixture
def training_history(
    config,
    artifact
):

    history_path = (
        config.project_root
        / "artifacts"
        / "metrics"
        / artifact.model_name
        / artifact.stage
        / "training_history.csv"
    )

    history_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    row = {

        "epoch": artifact.checkpoint_epoch
    }

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "balanced_accuracy",
        "auc",
        "average_precision"
    ]

    for metric in metric_names:

        row[f"val_{metric}"] = (
            artifact.metrics[metric]
        )

    pd.DataFrame(
        [row]
    ).to_csv(
        history_path,
        index=False
    )

    return history_path


@pytest.fixture
def ranking_data():

    return pd.DataFrame({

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

        "accuracy": [
            0.92, 0.98, 0.94, 0.96
        ],

        "balanced_accuracy": [
            0.91, 0.97, 0.93, 0.95
        ],

        "recall": [
            0.92, 0.99, 0.94, 0.96
        ],

        "specificity": [
            0.90, 0.95, 0.92, 0.94
        ],

        "auc": [
            0.95, 0.99, 0.96, 0.98
        ],

        "f1": [
            0.92, 0.98, 0.94, 0.96
        ],

        "FP": [
            8, 2, 6, 4
        ],

        "FN": [
            6, 1, 5, 3
        ],

        "threshold": [
            0.5, 0.5, 0.5, 0.5
        ]
    })


# =========================================
# 1. Initialization
# =========================================

def test_comparison_initialization(
    comparison
):

    assert comparison.device.type == "cpu"

    assert len(comparison.models) == 2

    assert len(comparison.stages) == 2


# =========================================
# 2. Directory Creation
# =========================================

def test_comparison_directory(
    comparison
):

    assert comparison.comparison_dir.is_dir()


# =========================================
# 3. Available Checkpoints
# =========================================

def test_all_checkpoints_present(
    comparison,
    checkpoints
):

    comparison.verify_checkpoints()

    assert len(checkpoints) == 4


# =========================================
# 4. Missing Checkpoints
# =========================================

def test_missing_checkpoints(
    comparison
):

    with pytest.raises(
        FileNotFoundError,
        match="Missing model checkpoints"
    ):

        comparison.verify_checkpoints()


# =========================================
# 5. Individual Missing Checkpoint
# =========================================

@pytest.mark.parametrize(
    "index",
    [0, 1, 2, 3]
)
def test_single_missing_checkpoint(
    comparison,
    checkpoints,
    index
):

    checkpoints[index].unlink()

    with pytest.raises(FileNotFoundError):

        comparison.verify_checkpoints()


# =========================================
# 6. Training History Verification
# =========================================

def test_valid_training_history(
    comparison,
    artifact,
    training_history
):

    comparison.verify_training_history(
        artifact
    )


# =========================================
# 7. Missing Training History
# =========================================

def test_missing_training_history(
    comparison,
    artifact
):

    with pytest.raises(
        FileNotFoundError
    ):

        comparison.verify_training_history(
            artifact
        )


# =========================================
# 8. Incorrect Training Metrics
# =========================================

@pytest.mark.parametrize(
    "metric",
    [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "balanced_accuracy",
        "auc",
        "average_precision"
    ]
)
def test_metric_mismatch(
    comparison,
    artifact,
    training_history,
    metric
):

    history = pd.read_csv(
        training_history
    )

    history.loc[0, f"val_{metric}"] = 0.1

    history.to_csv(
        training_history,
        index=False
    )

    with pytest.raises(
        ValueError,
        match="Metric mismatch"
    ):

        comparison.verify_training_history(
            artifact
        )


# =========================================
# 9. Missing Checkpoint Epoch
# =========================================

def test_missing_checkpoint_epoch(
    comparison,
    artifact,
    training_history
):

    history = pd.read_csv(
        training_history
    )

    history["epoch"] = 99

    history.to_csv(
        training_history,
        index=False
    )

    with pytest.raises(
        ValueError,
        match="Checkpoint epoch"
    ):

        comparison.verify_training_history(
            artifact
        )


# =========================================
# 10. Duplicate Checkpoint Epoch
# =========================================

def test_duplicate_checkpoint_epoch(
    comparison,
    artifact,
    training_history
):

    history = pd.read_csv(
        training_history
    )

    history = pd.concat(
        [history, history],
        ignore_index=True
    )

    history.to_csv(
        training_history,
        index=False
    )

    with pytest.raises(
        ValueError,
        match="Checkpoint epoch"
    ):

        comparison.verify_training_history(
            artifact
        )


# =========================================
# 11. Comparison Record Generation
# =========================================

def test_create_record(
    comparison,
    artifact
):

    record = comparison.create_record(
        artifact
    )

    assert record["model_name"] == "resnet18"

    assert record["stage"] == "frozen"

    assert record["best_epoch"] == 4

    assert record["accuracy"] == 0.75

    assert record["total_samples"] == 8


# =========================================
# 12. Total Errors
# =========================================

def test_total_errors(
    comparison,
    artifact
):

    record = comparison.create_record(
        artifact
    )

    assert record["total_errors"] == 2

    assert record["total_errors"] == (
        record["FP"] + record["FN"]
    )


# =========================================
# 13. CSV Generation
# =========================================

def test_comparison_csv(
    comparison,
    ranking_data
):

    comparison.save_comparison(
        ranking_data
    )

    path = (
        comparison.comparison_dir
        / "model_comparison.csv"
    )

    assert path.is_file()

    saved = pd.read_csv(path)

    assert len(saved) == 4


# =========================================
# 14. JSON Generation
# =========================================

def test_comparison_json(
    comparison,
    ranking_data
):

    comparison.save_comparison(
        ranking_data
    )

    path = (
        comparison.comparison_dir
        / "model_comparison.json"
    )

    assert path.is_file()

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        records = json.load(file)

    assert len(records) == 4

    assert records[0]["model_name"] == "resnet18"


# =========================================
# 15. Correct Model Ranking
# =========================================

def test_model_ranking(
    comparison,
    ranking_data
):

    ranking = comparison.generate_ranking(
        ranking_data
    )

    assert ranking.iloc[0]["model_name"] == (
        "resnet18"
    )

    assert ranking.iloc[0]["stage"] == (
        "fine_tuned"
    )

    assert ranking[
        "balanced_accuracy"
    ].is_monotonic_decreasing


# =========================================
# 16. Ranking Numbers
# =========================================

def test_ranking_numbers(
    comparison,
    ranking_data
):

    ranking = comparison.generate_ranking(
        ranking_data
    )

    assert ranking["rank"].tolist() == [
        1, 2, 3, 4
    ]


# =========================================
# 17. Recall Tie Breaker
# =========================================

def test_recall_tie_breaker(
    comparison,
    ranking_data
):

    ranking_data["balanced_accuracy"] = 0.95

    ranking_data.loc[0, "recall"] = 1.0

    ranking = comparison.generate_ranking(
        ranking_data
    )

    assert ranking.iloc[0]["recall"] == 1.0


# =========================================
# 18. AUC Tie Breaker
# =========================================

def test_auc_tie_breaker(
    comparison,
    ranking_data
):

    ranking_data["balanced_accuracy"] = 0.95

    ranking_data["recall"] = 0.95

    ranking_data.loc[2, "auc"] = 1.0

    ranking = comparison.generate_ranking(
        ranking_data
    )

    assert ranking.iloc[0]["auc"] == 1.0


# =========================================
# 19. F1 Tie Breaker
# =========================================

def test_f1_tie_breaker(
    comparison,
    ranking_data
):

    ranking_data["balanced_accuracy"] = 0.95

    ranking_data["recall"] = 0.95

    ranking_data["auc"] = 0.99

    ranking_data.loc[3, "f1"] = 1.0

    ranking = comparison.generate_ranking(
        ranking_data
    )

    assert ranking.iloc[0]["f1"] == 1.0


# =========================================
# 20. Best Model JSON
# =========================================

def test_best_model_json(
    comparison,
    ranking_data
):

    comparison.generate_ranking(
        ranking_data
    )

    path = (
        comparison.comparison_dir
        / "best_validation_model.json"
    )

    assert path.is_file()

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        best_model = json.load(file)

    assert best_model["model_name"] == "resnet18"

    assert best_model["stage"] == "fine_tuned"

    assert best_model["selection_split"] == (
        "validation"
    )


# =========================================
# 21. Ranking CSV
# =========================================

def test_ranking_csv(
    comparison,
    ranking_data
):

    comparison.generate_ranking(
        ranking_data
    )

    path = (
        comparison.comparison_dir
        / "model_ranking.csv"
    )

    assert path.is_file()

    saved = pd.read_csv(path)

    assert len(saved) == 4

    assert saved.iloc[0]["rank"] == 1


# =========================================
# 22. Incorrect Validation Dataset Size
# =========================================

def test_invalid_validation_size(
    comparison,
    checkpoints
):

    loader = SimpleNamespace(
        dataset=list(range(5))
    )

    with pytest.raises(
        ValueError,
        match="Unexpected validation dataset size"
    ):

        comparison.compare(loader)