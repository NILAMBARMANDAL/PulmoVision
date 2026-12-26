import hashlib
import json
import subprocess
import sys

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

import final_evaluate as cli


# =========================================
# Helper Functions
# =========================================

def write_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )


# =========================================
# Fixtures
# =========================================

@pytest.fixture
def config(tmp_path):

    config = MagicMock()

    config.project_root = tmp_path

    config.logger = MagicMock()

    return config


@pytest.fixture
def metrics():

    return {
        "accuracy": 0.75,
        "precision": 0.75,
        "recall": 0.75,
        "specificity": 0.75,
        "f1": 0.75,
        "balanced_accuracy": 0.75,
        "auc": 0.875,
        "average_precision": 0.90,
        "threshold": 0.5,
        "TP": 3,
        "TN": 3,
        "FP": 1,
        "FN": 1,
        "total_samples": 8,
        "average_time_per_image_ms": 2.5,
        "images_per_second": 400.0
    }


@pytest.fixture
def selection(metrics):

    return {
        "model_name": "resnet18",
        "stage": "fine_tuned",
        "checkpoint_epoch": 4,
        "checkpoint_sha256": "a" * 64,
        "selected_threshold": 0.5,
        "selection_split": "validation",
        "official_test_size": 8,
        "unique_test_size": 8,
        "validation_metrics": metrics.copy(),
        "validation_auc": 0.95,
        "validation_average_precision": 0.96
    }


@pytest.fixture
def predictions():

    return pd.DataFrame({
        "sample_index": list(range(8)),

        "true_label": [
            0, 0, 0, 0,
            1, 1, 1, 1
        ],

        "predicted_label": [
            0, 0, 0, 1,
            1, 1, 1, 0
        ],

        "probability": [
            0.1, 0.2, 0.3, 0.8,
            0.9, 0.8, 0.7, 0.2
        ],

        "correct": [
            True, True, True, False,
            True, True, True, False
        ]
    })


@pytest.fixture
def artifact(tmp_path, metrics, predictions):

    metrics_path = (
        tmp_path
        / "metrics"
        / "official_test_metrics.json"
    )

    predictions_path = (
        tmp_path
        / "predictions"
        / "official_test_predictions.csv"
    )

    write_json(
        metrics_path,
        metrics
    )

    predictions_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    predictions.to_csv(
        predictions_path,
        index=False
    )

    return SimpleNamespace(
        model_name="resnet18",
        stage="fine_tuned",
        checkpoint_epoch=4,
        split="official_test",
        total_samples=8,
        metrics=metrics.copy(),
        metrics_path=metrics_path,
        predictions_path=predictions_path,
        inference_time_seconds=0.02
    )


@pytest.fixture
def checksum_files(config, selection):

    selection_path = (
        config.project_root
        / "artifacts"
        / "final_model_selection.json"
    )

    checksum_path = (
        config.project_root
        / "config"
        / "selection"
        / "final_model_selection.sha256"
    )

    write_json(
        selection_path,
        selection
    )

    checksum_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    digest = hashlib.sha256(
        selection_path.read_bytes()
    ).hexdigest()

    checksum_path.write_text(
        digest,
        encoding="ascii"
    )

    return selection_path, checksum_path, digest


@pytest.fixture
def main_context(
    tmp_path,
    config,
    selection,
    monkeypatch
):

    evaluator = MagicMock()

    evaluator.output_dir = (
        tmp_path / "final_evaluation"
    )

    evaluator.metrics_dir = (
        evaluator.output_dir / "metrics"
    )

    evaluator.predictions_dir = (
        evaluator.output_dir / "predictions"
    )

    evaluator.selection_path = (
        evaluator.output_dir
        / "final_model_selection.json"
    )

    evaluator.metrics_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    evaluator.predictions_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    evaluator.verify_integrity.return_value = (
        selection
    )

    loaders = SimpleNamespace(
        test_loader=SimpleNamespace(
            dataset=range(8)
        ),
        unique_test_loader=SimpleNamespace(
            dataset=range(8)
        )
    )

    arguments = SimpleNamespace(
        verify_only=False
    )

    checksum = MagicMock()

    prepare = MagicMock(
        return_value=loaders
    )

    monkeypatch.setattr(
        cli,
        "ConfigurationManager",
        MagicMock(return_value=config)
    )

    monkeypatch.setattr(
        cli,
        "FinalEvaluation",
        MagicMock(return_value=evaluator)
    )

    monkeypatch.setattr(
        cli,
        "parse_arguments",
        MagicMock(return_value=arguments)
    )

    monkeypatch.setattr(
        cli,
        "verify_selection_checksum",
        checksum
    )

    monkeypatch.setattr(
        cli,
        "prepare_data",
        prepare
    )

    monkeypatch.setattr(
        cli.torch.cuda,
        "is_available",
        lambda: False
    )

    return SimpleNamespace(
        config=config,
        evaluator=evaluator,
        loaders=loaders,
        arguments=arguments,
        checksum=checksum,
        prepare=prepare
    )


# =========================================
# CLI Arguments
# =========================================

def test_default_arguments(monkeypatch):

    monkeypatch.setattr(
        sys,
        "argv",
        ["final_evaluate.py"]
    )

    args = cli.parse_arguments()

    assert args.verify_only is False


def test_verify_only_argument(monkeypatch):

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "final_evaluate.py",
            "--verify-only"
        ]
    )

    args = cli.parse_arguments()

    assert args.verify_only is True


def test_invalid_argument(monkeypatch):

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "final_evaluate.py",
            "--invalid-option"
        ]
    )

    with pytest.raises(SystemExit) as exc:

        cli.parse_arguments()

    assert exc.value.code == 2


def test_help_argument(monkeypatch, capsys):

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "final_evaluate.py",
            "--help"
        ]
    )

    with pytest.raises(SystemExit) as exc:

        cli.parse_arguments()

    assert exc.value.code == 0

    output = capsys.readouterr().out

    assert "--verify-only" in output


# =========================================
# Selection Checksum Verification
# =========================================

def test_valid_selection_checksum(
    config,
    checksum_files,
    capsys
):

    selection_path, _, digest = checksum_files

    with patch.object(
        cli.subprocess,
        "check_output",
        return_value=digest
    ):

        cli.verify_selection_checksum(
            config,
            selection_path
        )

    output = capsys.readouterr().out

    assert "verified successfully" in output


def test_missing_checksum_file(
    config,
    checksum_files
):

    selection_path, checksum_path, _ = checksum_files

    checksum_path.unlink()

    with pytest.raises(
        FileNotFoundError,
        match="Selection checksum file missing"
    ):

        cli.verify_selection_checksum(
            config,
            selection_path
        )


def test_missing_selection_record(
    config,
    checksum_files
):

    selection_path, _, _ = checksum_files

    selection_path.unlink()

    with pytest.raises(
        FileNotFoundError,
        match="Frozen selection record missing"
    ):

        cli.verify_selection_checksum(
            config,
            selection_path
        )


def test_modified_checksum_file(
    config,
    checksum_files
):

    selection_path, checksum_path, digest = (
        checksum_files
    )

    checksum_path.write_text(
        "0" * 64,
        encoding="ascii"
    )

    with patch.object(
        cli.subprocess,
        "check_output",
        return_value=digest
    ):

        with pytest.raises(
            ValueError,
            match="Checksum file differs"
        ):

            cli.verify_selection_checksum(
                config,
                selection_path
            )


def test_modified_selection_record(
    config,
    checksum_files
):

    selection_path, _, digest = checksum_files

    write_json(
        selection_path,
        {"selected_threshold": 0.9}
    )

    with patch.object(
        cli.subprocess,
        "check_output",
        return_value=digest
    ):

        with pytest.raises(
            ValueError,
            match="Frozen model selection has changed"
        ):

            cli.verify_selection_checksum(
                config,
                selection_path
            )


def test_checksum_whitespace_handling(
    config,
    checksum_files
):

    selection_path, checksum_path, digest = (
        checksum_files
    )

    checksum_path.write_text(
        f"  {digest.upper()}\n",
        encoding="ascii"
    )

    with patch.object(
        cli.subprocess,
        "check_output",
        return_value=digest + "\n"
    ):

        cli.verify_selection_checksum(
            config,
            selection_path
        )


def test_git_checksum_command(
    config,
    checksum_files
):

    selection_path, _, digest = checksum_files

    with patch.object(
        cli.subprocess,
        "check_output",
        return_value=digest
    ) as mock_git:

        cli.verify_selection_checksum(
            config,
            selection_path
        )

        mock_git.assert_called_once_with(
            [
                "git",
                "show",
                "cad95b4:config/selection/"
                "final_model_selection.sha256"
            ],
            cwd=config.project_root,
            text=True
        )


def test_git_command_failure(
    config,
    checksum_files
):

    selection_path, _, _ = checksum_files

    with patch.object(
        cli.subprocess,
        "check_output",
        side_effect=subprocess.CalledProcessError(
            1,
            ["git", "show"]
        )
    ):

        with pytest.raises(
            subprocess.CalledProcessError
        ):

            cli.verify_selection_checksum(
                config,
                selection_path
            )


# =========================================
# Data Preparation
# =========================================

def test_successful_data_preparation(config):

    with (
        patch.object(cli, "DataIngestion") as ingestion,
        patch.object(cli, "DataValidation") as validation,
        patch.object(cli, "DataTransformation") as transformation
    ):

        ingestion_artifact = MagicMock()

        validation_artifact = SimpleNamespace(
            validation_status=True
        )

        transformation_artifact = MagicMock()

        ingestion.return_value.initiate_data_ingestion.return_value = (
            ingestion_artifact
        )

        validation.return_value.initiate_data_validation.return_value = (
            validation_artifact
        )

        transformation.return_value.initiate_data_transformation.return_value = (
            transformation_artifact
        )

        result = cli.prepare_data(config)

        assert result is transformation_artifact

        validation.assert_called_once_with(
            config.get_data_validation_config.return_value,
            ingestion_artifact
        )

        transformation.assert_called_once_with(
            config.get_data_transformation_config.return_value,
            ingestion_artifact,
            validation_artifact
        )


def test_failed_dataset_validation(config):

    with (
        patch.object(cli, "DataIngestion"),
        patch.object(cli, "DataValidation") as validation,
        patch.object(cli, "DataTransformation") as transformation
    ):

        validation.return_value.initiate_data_validation.return_value = (
            SimpleNamespace(
                validation_status=False
            )
        )

        with pytest.raises(
            RuntimeError,
            match="Dataset validation failed"
        ):

            cli.prepare_data(config)

        transformation.assert_not_called()


def test_ingestion_failure_stops_pipeline(config):

    with (
        patch.object(cli, "DataIngestion") as ingestion,
        patch.object(cli, "DataValidation") as validation
    ):

        ingestion.return_value.initiate_data_ingestion.side_effect = (
            RuntimeError("Ingestion failed")
        )

        with pytest.raises(
            RuntimeError,
            match="Ingestion failed"
        ):

            cli.prepare_data(config)

        validation.assert_not_called()


# =========================================
# Result Verification
# =========================================

def test_valid_results(
    artifact,
    selection,
    capsys
):

    cli.verify_results(
        artifact,
        8,
        selection
    )

    output = capsys.readouterr().out

    assert "verified successfully" in output


@pytest.mark.parametrize(
    "attribute,value,error",
    [
        (
            "total_samples",
            7,
            "Incorrect evaluation sample count"
        ),
        (
            "model_name",
            "densenet121",
            "Evaluated model mismatch"
        ),
        (
            "stage",
            "frozen",
            "Evaluated stage mismatch"
        ),
        (
            "checkpoint_epoch",
            10,
            "Evaluated checkpoint epoch mismatch"
        )
    ]
)
def test_artifact_metadata_mismatch(
    artifact,
    selection,
    attribute,
    value,
    error
):

    setattr(
        artifact,
        attribute,
        value
    )

    with pytest.raises(
        ValueError,
        match=error
    ):

        cli.verify_results(
            artifact,
            8,
            selection
        )


def test_threshold_mismatch(
    artifact,
    selection
):

    artifact.metrics["threshold"] = 0.75

    with pytest.raises(
        ValueError,
        match="Classification threshold mismatch"
    ):

        cli.verify_results(
            artifact,
            8,
            selection
        )


def test_confusion_matrix_mismatch(
    artifact,
    selection
):

    artifact.metrics["TP"] = 99

    with pytest.raises(
        ValueError,
        match="Confusion matrix count mismatch"
    ):

        cli.verify_results(
            artifact,
            8,
            selection
        )


def test_incorrect_accuracy(
    artifact,
    selection
):

    artifact.metrics["accuracy"] = 0.99

    with pytest.raises(
        ValueError,
        match="Accuracy verification failed"
    ):

        cli.verify_results(
            artifact,
            8,
            selection
        )


@pytest.mark.parametrize(
    "attribute,error",
    [
        (
            "metrics_path",
            "Evaluation metrics missing"
        ),
        (
            "predictions_path",
            "Evaluation predictions missing"
        )
    ]
)
def test_missing_result_files(
    artifact,
    selection,
    attribute,
    error
):

    getattr(
        artifact,
        attribute
    ).unlink()

    with pytest.raises(
        FileNotFoundError,
        match=error
    ):

        cli.verify_results(
            artifact,
            8,
            selection
        )


def test_prediction_count_mismatch(
    artifact,
    selection,
    predictions
):

    predictions.iloc[:-1].to_csv(
        artifact.predictions_path,
        index=False
    )

    with pytest.raises(
        ValueError,
        match="Prediction count mismatch"
    ):

        cli.verify_results(
            artifact,
            8,
            selection
        )


def test_duplicate_prediction_indices(
    artifact,
    selection,
    predictions
):

    predictions.loc[1, "sample_index"] = 0

    predictions.to_csv(
        artifact.predictions_path,
        index=False
    )

    with pytest.raises(
        ValueError,
        match="Duplicate prediction indices"
    ):

        cli.verify_results(
            artifact,
            8,
            selection
        )


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.5, float("inf"), float("nan")]
)
def test_invalid_prediction_probabilities(
    artifact,
    selection,
    predictions,
    value
):

    predictions.loc[0, "probability"] = value

    predictions.to_csv(
        artifact.predictions_path,
        index=False
    )

    with pytest.raises(
        ValueError,
        match="Invalid prediction probabilities"
    ):

        cli.verify_results(
            artifact,
            8,
            selection
        )


@pytest.mark.parametrize(
    "label",
    [-1, 2, 99]
)
def test_invalid_ground_truth(
    artifact,
    selection,
    predictions,
    label
):

    predictions.loc[0, "true_label"] = label

    predictions.to_csv(
        artifact.predictions_path,
        index=False
    )

    with pytest.raises(
        ValueError,
        match="Invalid ground-truth labels"
    ):

        cli.verify_results(
            artifact,
            8,
            selection
        )


def test_prediction_threshold_mismatch(
    artifact,
    selection,
    predictions
):

    predictions.loc[0, "predicted_label"] = 1

    predictions.to_csv(
        artifact.predictions_path,
        index=False
    )

    with pytest.raises(
        ValueError,
        match="Prediction threshold verification failed"
    ):

        cli.verify_results(
            artifact,
            8,
            selection
        )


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
def test_invalid_saved_metrics(
    artifact,
    selection,
    metric
):

    saved = artifact.metrics.copy()

    saved[metric] = 1.5

    write_json(
        artifact.metrics_path,
        saved
    )

    with pytest.raises(
        ValueError,
        match=f"Invalid metric: {metric}"
    ):

        cli.verify_results(
            artifact,
            8,
            selection
        )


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
def test_saved_metric_mismatch(
    artifact,
    selection,
    metric
):

    saved = artifact.metrics.copy()

    saved[metric] = 0.123

    write_json(
        artifact.metrics_path,
        saved
    )

    with pytest.raises(
        ValueError,
        match=f"Saved metric mismatch: {metric}"
    ):

        cli.verify_results(
            artifact,
            8,
            selection
        )


# =========================================
# Display Results
# =========================================

def test_display_results(
    artifact,
    capsys
):

    cli.display_results(
        artifact,
        "TEST PERFORMANCE"
    )

    output = capsys.readouterr().out

    assert "TEST PERFORMANCE" in output
    assert "resnet18" in output
    assert "fine_tuned" in output
    assert "Classification Metrics" in output
    assert "Confusion Matrix" in output
    assert "Computational Performance" in output


# =========================================
# Generalization Comparison
# =========================================

def test_comparison_generation(
    selection,
    artifact,
    tmp_path
):

    comparison = cli.create_comparison(
        selection,
        artifact,
        artifact,
        tmp_path
    )

    assert len(comparison) == 8

    assert set(comparison.columns) == {
        "metric",
        "validation",
        "official_test",
        "unique_test",
        "official_gap",
        "unique_gap"
    }


def test_comparison_gap_calculation(
    selection,
    artifact,
    tmp_path
):

    selection["validation_metrics"]["accuracy"] = 0.95

    comparison = cli.create_comparison(
        selection,
        artifact,
        artifact,
        tmp_path
    )

    row = comparison[
        comparison["metric"] == "accuracy"
    ].iloc[0]

    assert row["official_gap"] == pytest.approx(0.20)

    assert row["unique_gap"] == pytest.approx(0.20)


def test_negative_generalization_gap(
    selection,
    artifact,
    tmp_path
):

    selection["validation_metrics"]["recall"] = 0.65

    comparison = cli.create_comparison(
        selection,
        artifact,
        artifact,
        tmp_path
    )

    row = comparison[
        comparison["metric"] == "recall"
    ].iloc[0]

    assert row["official_gap"] == pytest.approx(-0.10)


def test_comparison_csv(
    selection,
    artifact,
    tmp_path
):

    result = cli.create_comparison(
        selection,
        artifact,
        artifact,
        tmp_path
    )

    path = (
        tmp_path
        / "validation_test_comparison.csv"
    )

    assert path.is_file()

    saved = pd.read_csv(path)

    pd.testing.assert_frame_equal(
        result,
        saved,
        check_exact=False,
        atol=1e-10,
        rtol=0
    )


def test_distinct_test_results(
    selection,
    artifact,
    tmp_path
):

    unique = SimpleNamespace(
        metrics=artifact.metrics.copy()
    )

    unique.metrics["accuracy"] = 0.625

    result = cli.create_comparison(
        selection,
        artifact,
        unique,
        tmp_path
    )

    row = result[
        result["metric"] == "accuracy"
    ].iloc[0]

    assert row["official_test"] == pytest.approx(0.75)

    assert row["unique_test"] == pytest.approx(0.625)


# =========================================
# Summary Generation
# =========================================

def test_summary_creation(
    selection,
    artifact,
    tmp_path
):

    path = cli.save_summary(
        selection,
        artifact,
        artifact,
        tmp_path
    )

    assert path.is_file()

    assert path.name == "final_evaluation_summary.json"


def test_summary_metadata(
    selection,
    artifact,
    tmp_path
):

    path = cli.save_summary(
        selection,
        artifact,
        artifact,
        tmp_path
    )

    summary = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert summary["model_name"] == "resnet18"
    assert summary["stage"] == "fine_tuned"
    assert summary["checkpoint_epoch"] == 4
    assert summary["selected_threshold"] == 0.5
    assert summary["selection_split"] == "validation"

    assert (
        summary["checkpoint_sha256"]
        == selection["checkpoint_sha256"]
    )


def test_summary_validation_metrics(
    selection,
    artifact,
    tmp_path
):

    path = cli.save_summary(
        selection,
        artifact,
        artifact,
        tmp_path
    )

    summary = json.loads(
        path.read_text(encoding="utf-8")
    )

    validation = summary["validation_metrics"]

    assert validation["auc"] == pytest.approx(0.95)

    assert validation["average_precision"] == pytest.approx(
        0.96
    )


def test_summary_distinct_splits(
    selection,
    artifact,
    tmp_path
):

    unique_path = (
        tmp_path
        / "unique_test_metrics.json"
    )

    unique_metrics = artifact.metrics.copy()

    unique_metrics["accuracy"] = 0.625

    write_json(
        unique_path,
        unique_metrics
    )

    unique = SimpleNamespace(
        metrics_path=unique_path
    )

    path = cli.save_summary(
        selection,
        artifact,
        unique,
        tmp_path
    )

    summary = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert summary["official_test_metrics"][
        "accuracy"
    ] == pytest.approx(0.75)

    assert summary["unique_test_metrics"][
        "accuracy"
    ] == pytest.approx(0.625)


# =========================================
# Main CLI Execution
# =========================================

def test_verify_only_prevents_inference(
    main_context,
    capsys
):

    main_context.arguments.verify_only = True

    cli.main()

    evaluator = main_context.evaluator

    evaluator.verify_integrity.assert_called_once()

    evaluator.evaluate_official_test.assert_not_called()

    evaluator.evaluate_unique_test.assert_not_called()

    main_context.prepare.assert_called_once()

    output = capsys.readouterr().out

    assert "PRE-FLIGHT CHECKS PASSED" in output

    assert "No test inference performed" in output


def test_checksum_failure_stops_execution(
    main_context
):

    main_context.checksum.side_effect = ValueError(
        "Checksum verification failed"
    )

    with pytest.raises(
        ValueError,
        match="Checksum verification failed"
    ):

        cli.main()

    main_context.prepare.assert_not_called()

    main_context.evaluator.verify_integrity.assert_not_called()

    main_context.evaluator.evaluate_official_test.assert_not_called()


def test_integrity_failure_stops_execution(
    main_context
):

    main_context.evaluator.verify_integrity.side_effect = (
        ValueError("Integrity verification failed")
    )

    with pytest.raises(
        ValueError,
        match="Integrity verification failed"
    ):

        cli.main()

    main_context.prepare.assert_not_called()

    main_context.evaluator.evaluate_official_test.assert_not_called()


@pytest.mark.parametrize(
    "loader_name,error",
    [
        (
            "test_loader",
            "Official test dataset size mismatch"
        ),
        (
            "unique_test_loader",
            "Unique test dataset size mismatch"
        )
    ]
)
def test_dataset_size_guard(
    main_context,
    loader_name,
    error
):

    loader = getattr(
        main_context.loaders,
        loader_name
    )

    loader.dataset = range(3)

    with pytest.raises(
        ValueError,
        match=error
    ):

        cli.main()

    main_context.evaluator.evaluate_official_test.assert_not_called()

    main_context.evaluator.evaluate_unique_test.assert_not_called()


@pytest.mark.parametrize(
    "directory,filename",
    [
        (
            "metrics_dir",
            "official_test_metrics.json"
        ),
        (
            "metrics_dir",
            "unique_test_metrics.json"
        ),
        (
            "predictions_dir",
            "official_test_predictions.csv"
        ),
        (
            "predictions_dir",
            "unique_test_predictions.csv"
        ),
        (
            "output_dir",
            "final_evaluation_summary.json"
        ),
        (
            "output_dir",
            "validation_test_comparison.csv"
        )
    ]
)
def test_overwrite_protection(
    main_context,
    directory,
    filename
):

    evaluator = main_context.evaluator

    path = getattr(
        evaluator,
        directory
    ) / filename

    path.write_text(
        "ORIGINAL CONTENT",
        encoding="utf-8"
    )

    with pytest.raises(
        FileExistsError,
        match="Existing final evaluation outputs"
    ):

        cli.main()

    evaluator.evaluate_official_test.assert_not_called()

    evaluator.evaluate_unique_test.assert_not_called()

    assert path.read_text(
        encoding="utf-8"
    ) == "ORIGINAL CONTENT"


def test_complete_cli_execution(
    main_context,
    capsys
):

    evaluator = main_context.evaluator

    official = MagicMock()

    unique = MagicMock()

    evaluator.evaluate_official_test.return_value = official

    evaluator.evaluate_unique_test.return_value = unique

    with (
        patch.object(cli, "verify_results") as verify,
        patch.object(cli, "display_results") as display,
        patch.object(cli, "create_comparison") as compare,
        patch.object(cli, "save_summary") as save
    ):

        save.return_value = (
            evaluator.output_dir
            / "final_evaluation_summary.json"
        )

        cli.main()

        evaluator.evaluate_official_test.assert_called_once_with(
            main_context.loaders.test_loader
        )

        evaluator.evaluate_unique_test.assert_called_once_with(
            main_context.loaders.unique_test_loader
        )

        assert verify.call_count == 2

        assert display.call_count == 2

        selection = evaluator.verify_integrity.return_value

        compare.assert_called_once_with(
            selection,
            official,
            unique,
            evaluator.output_dir
        )

        save.assert_called_once_with(
            selection,
            official,
            unique,
            evaluator.output_dir
        )

    output = capsys.readouterr().out

    assert "FINAL EVALUATION COMPLETED SUCCESSFULLY" in output