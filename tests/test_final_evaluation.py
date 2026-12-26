import hashlib
import json

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from pulmovision.components.final_evaluation import (
    FinalEvaluation
)

from pulmovision.entity.config_entity import (
    ModelEvaluationConfig
)


# =========================================
# Helper Functions
# =========================================

def calculate_checksum(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(path, data):

    path.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )


# =========================================
# Configuration Fixture
# =========================================

@pytest.fixture
def config(tmp_path):

    config = MagicMock()

    config.project_root = tmp_path

    config.logger = MagicMock()

    config.config = {
        "classes": {
            0: "Normal",
            1: "Pneumonia"
        },
        "artifacts": {
            "root_dir": "artifacts/clean_training"
        }
    }

    checkpoint_path = (
        tmp_path
        / "artifacts"
        / "clean_training"
        / "models"
        / "resnet18"
        / "fine_tuned"
        / "best.pth"
    )

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {
        "model_name": "resnet18",
        "stage": "fine_tuned",
        "epoch": 4,
        "model_state_dict": {
            "fc.weight": torch.ones(1, 512),
            "fc.bias": torch.zeros(1)
        }
    }

    torch.save(
        checkpoint,
        checkpoint_path
    )

    split_file = (
        tmp_path
        / "data"
        / "processed"
        / "clean_splits.json"
    )

    split_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    write_json(
        split_file,
        {
            "train": [0, 1, 2],
            "validation": [3, 4],
            "test": [5, 6]
        }
    )

    config.get_model_evaluation_config.return_value = (
        ModelEvaluationConfig(
            model_name="resnet18",
            stage="fine_tuned",
            checkpoint_path=checkpoint_path,
            metrics_dir=tmp_path / "original_metrics",
            predictions_dir=tmp_path / "original_predictions",
            threshold=0.7
        )
    )

    config.get_data_ingestion_config.return_value = (
        SimpleNamespace(
            dataset_name="PneumoniaMNIST",
            split_file=split_file
        )
    )

    config.get_data_validation_config.return_value = (
        SimpleNamespace(
            expected_val_size=524,
            expected_test_size=624,
            expected_unique_test_size=621
        )
    )

    config.get_data_transformation_config.return_value = (
        SimpleNamespace(
            image_size=224,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        )
    )

    return config


# =========================================
# Frozen Selection Fixture
# =========================================

@pytest.fixture
def selection(config):

    checkpoint_path = (
        config.get_model_evaluation_config
        .return_value.checkpoint_path
    )

    split_file = (
        config.get_data_ingestion_config
        .return_value.split_file
    )

    return {
        "project": "PulmoVision",
        "model_name": "resnet18",
        "stage": "fine_tuned",
        "checkpoint_epoch": 4,
        "checkpoint_path": str(
            checkpoint_path.relative_to(
                config.project_root
            )
        ),
        "checkpoint_sha256": calculate_checksum(
            checkpoint_path
        ),
        "split_file_sha256": calculate_checksum(
            split_file
        ),
        "selected_threshold": 0.5,
        "selection_split": "validation",
        "selection_locked": True,
        "test_metrics_used_for_selection": False,
        "image_size": 224,
        "normalization_mean": [
            0.485, 0.456, 0.406
        ],
        "normalization_std": [
            0.229, 0.224, 0.225
        ],
        "class_mapping": {
            "0": "Normal",
            "1": "Pneumonia"
        },
        "dataset": "PneumoniaMNIST",
        "validation_size": 524,
        "official_test_size": 624,
        "unique_test_size": 621
    }


# =========================================
# Final Evaluator Fixture
# =========================================

@pytest.fixture
def evaluator(config, selection):

    output_dir = (
        config.project_root
        / "artifacts"
        / "clean_training"
        / "final_evaluation"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    selection_path = (
        output_dir
        / "final_model_selection.json"
    )

    write_json(
        selection_path,
        selection
    )

    with patch(
        "pulmovision.components.final_evaluation.ModelSelection"
    ) as mock_selector:

        selector = mock_selector.return_value

        selector.output_dir = output_dir
        selector.selection_path = selection_path

        selector.read_json.side_effect = read_json

        selector.calculate_checksum.side_effect = (
            calculate_checksum
        )

        instance = FinalEvaluation(
            config=config,
            device="cpu"
        )

        yield instance


# =========================================
# Initialization
# =========================================

def test_initialization(evaluator):

    assert evaluator.device == torch.device("cpu")


def test_metrics_directory_created(evaluator):

    assert evaluator.metrics_dir.is_dir()


def test_predictions_directory_created(evaluator):

    assert evaluator.predictions_dir.is_dir()


def test_selection_file_exists(evaluator):

    assert evaluator.selection_path.is_file()


def test_output_directory(evaluator):

    assert evaluator.output_dir.name == "final_evaluation"


# =========================================
# Frozen Selection Validation
# =========================================

def test_load_selection(evaluator, selection):

    result = evaluator.load_selection()

    assert result == selection


def test_missing_selection_file(evaluator):

    evaluator.selection_path.unlink()

    with pytest.raises(
        FileNotFoundError,
        match="Final model selection missing"
    ):

        evaluator.load_selection()


def test_invalid_selection_json(evaluator):

    evaluator.selection_path.write_text(
        "{invalid json}",
        encoding="utf-8"
    )

    with pytest.raises(json.JSONDecodeError):

        evaluator.load_selection()


@pytest.mark.parametrize(
    "key",
    [
        "model_name",
        "stage",
        "checkpoint_epoch",
        "checkpoint_path",
        "checkpoint_sha256",
        "split_file_sha256",
        "selected_threshold",
        "selection_split",
        "selection_locked",
        "test_metrics_used_for_selection",
        "image_size",
        "normalization_mean",
        "normalization_std",
        "class_mapping",
        "dataset",
        "validation_size",
        "official_test_size",
        "unique_test_size"
    ]
)
def test_missing_selection_keys(
    evaluator,
    selection,
    key
):

    del selection[key]

    write_json(
        evaluator.selection_path,
        selection
    )

    with pytest.raises(
        ValueError,
        match=f"Missing selection key: {key}"
    ):

        evaluator.load_selection()


@pytest.mark.parametrize(
    "value",
    [False, None, 1, "True"]
)
def test_unlocked_selection(
    evaluator,
    selection,
    value
):

    selection["selection_locked"] = value

    write_json(
        evaluator.selection_path,
        selection
    )

    with pytest.raises(
        ValueError,
        match="Model selection is not locked"
    ):

        evaluator.load_selection()


@pytest.mark.parametrize(
    "split",
    [
        "training",
        "official_test",
        "unique_test",
        "test",
        ""
    ]
)
def test_invalid_selection_split(
    evaluator,
    selection,
    split
):

    selection["selection_split"] = split

    write_json(
        evaluator.selection_path,
        selection
    )

    with pytest.raises(
        ValueError,
        match="must use validation data"
    ):

        evaluator.load_selection()


@pytest.mark.parametrize(
    "value",
    [True, None, 0, "False"]
)
def test_test_metrics_selection_guard(
    evaluator,
    selection,
    value
):

    selection[
        "test_metrics_used_for_selection"
    ] = value

    write_json(
        evaluator.selection_path,
        selection
    )

    with pytest.raises(
        ValueError,
        match="Test metrics were used"
    ):

        evaluator.load_selection()


@pytest.mark.parametrize(
    "threshold",
    [
        -0.1,
        1.1,
        None,
        "0.5",
        True,
        False,
        float("nan"),
        float("inf")
    ]
)
def test_invalid_threshold(
    evaluator,
    selection,
    threshold
):

    selection["selected_threshold"] = threshold

    write_json(
        evaluator.selection_path,
        selection
    )

    with pytest.raises(
        ValueError,
        match="Invalid classification threshold"
    ):

        evaluator.load_selection()


@pytest.mark.parametrize(
    "threshold",
    [0, 0.25, 0.5, 0.75, 1]
)
def test_valid_threshold(
    evaluator,
    selection,
    threshold
):

    selection["selected_threshold"] = threshold

    write_json(
        evaluator.selection_path,
        selection
    )

    result = evaluator.load_selection()

    assert result["selected_threshold"] == threshold


# =========================================
# Checkpoint Integrity
# =========================================

def test_valid_checkpoint(
    evaluator,
    selection
):

    assert evaluator.verify_checkpoint(
        selection
    ) is True


def test_checkpoint_path_mismatch(
    evaluator,
    selection
):

    selection["checkpoint_path"] = (
        "models/incorrect_checkpoint.pth"
    )

    with pytest.raises(
        ValueError,
        match="Checkpoint path mismatch"
    ):

        evaluator.verify_checkpoint(selection)


def test_missing_checkpoint(
    evaluator,
    selection,
    config
):

    path = (
        config.get_model_evaluation_config
        .return_value.checkpoint_path
    )

    path.unlink()

    with pytest.raises(
        FileNotFoundError,
        match="Checkpoint missing"
    ):

        evaluator.verify_checkpoint(selection)


def test_checkpoint_checksum_mismatch(
    evaluator,
    selection
):

    selection["checkpoint_sha256"] = "0" * 64

    with pytest.raises(
        ValueError,
        match="Checkpoint checksum mismatch"
    ):

        evaluator.verify_checkpoint(selection)


def test_modified_checkpoint(
    evaluator,
    selection,
    config
):

    path = (
        config.get_model_evaluation_config
        .return_value.checkpoint_path
    )

    path.write_bytes(
        b"modified checkpoint"
    )

    with pytest.raises(
        ValueError,
        match="Checkpoint checksum mismatch"
    ):

        evaluator.verify_checkpoint(selection)


def test_checksum_checked_before_loading(
    evaluator,
    selection
):

    selection["checkpoint_sha256"] = "invalid"

    with patch(
        "pulmovision.components.final_evaluation.torch.load"
    ) as mock_load:

        with pytest.raises(
            ValueError,
            match="Checkpoint checksum mismatch"
        ):

            evaluator.verify_checkpoint(selection)

        mock_load.assert_not_called()


@pytest.mark.parametrize(
    "key,value,error",
    [
        (
            "model_name",
            "densenet121",
            "Checkpoint model name mismatch"
        ),
        (
            "stage",
            "frozen",
            "Checkpoint training stage mismatch"
        ),
        (
            "epoch",
            99,
            "Checkpoint epoch mismatch"
        ),
        (
            "model_state_dict",
            {},
            "Checkpoint contains no model weights"
        )
    ]
)
def test_checkpoint_metadata_mismatch(
    evaluator,
    selection,
    config,
    key,
    value,
    error
):

    path = (
        config.get_model_evaluation_config
        .return_value.checkpoint_path
    )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    checkpoint[key] = value

    torch.save(checkpoint, path)

    # Update only the synthetic checksum so that
    # metadata verification is reached.

    selection["checkpoint_sha256"] = (
        calculate_checksum(path)
    )

    with pytest.raises(
        ValueError,
        match=error
    ):

        evaluator.verify_checkpoint(selection)


def test_safe_checkpoint_loading(
    evaluator,
    selection,
    config
):

    path = (
        config.get_model_evaluation_config
        .return_value.checkpoint_path
    )

    with patch(
        "pulmovision.components.final_evaluation.torch.load",
        wraps=torch.load
    ) as mock_load:

        evaluator.verify_checkpoint(selection)

        mock_load.assert_called_once_with(
            path.resolve(),
            map_location="cpu",
            weights_only=True
        )


# =========================================
# Dataset Integrity
# =========================================

def test_valid_dataset(evaluator, selection):

    assert evaluator.verify_dataset(
        selection
    ) is True


def test_missing_split_file(
    evaluator,
    selection,
    config
):

    path = (
        config.get_data_ingestion_config
        .return_value.split_file
    )

    path.unlink()

    with pytest.raises(
        FileNotFoundError,
        match="Split file missing"
    ):

        evaluator.verify_dataset(selection)


def test_dataset_checksum_mismatch(
    evaluator,
    selection
):

    selection["split_file_sha256"] = "0" * 64

    with pytest.raises(
        ValueError,
        match="Dataset split checksum mismatch"
    ):

        evaluator.verify_dataset(selection)


def test_modified_split_file(
    evaluator,
    selection,
    config
):

    path = (
        config.get_data_ingestion_config
        .return_value.split_file
    )

    write_json(
        path,
        {"train": [999]}
    )

    with pytest.raises(
        ValueError,
        match="Dataset split checksum mismatch"
    ):

        evaluator.verify_dataset(selection)


@pytest.mark.parametrize(
    "key,value,error",
    [
        (
            "dataset",
            "OtherDataset",
            "Dataset name mismatch"
        ),
        (
            "validation_size",
            100,
            "Validation dataset size mismatch"
        ),
        (
            "official_test_size",
            100,
            "Official test size mismatch"
        ),
        (
            "unique_test_size",
            100,
            "Unique test size mismatch"
        )
    ]
)
def test_dataset_metadata_mismatch(
    evaluator,
    selection,
    key,
    value,
    error
):

    selection[key] = value

    with pytest.raises(
        ValueError,
        match=error
    ):

        evaluator.verify_dataset(selection)


# =========================================
# Preprocessing Integrity
# =========================================

def test_valid_preprocessing(
    evaluator,
    selection
):

    assert evaluator.verify_preprocessing(
        selection
    ) is True


@pytest.mark.parametrize(
    "key,value,error",
    [
        (
            "image_size",
            128,
            "Image size mismatch"
        ),
        (
            "normalization_mean",
            [0.5, 0.5, 0.5],
            "Normalization mean mismatch"
        ),
        (
            "normalization_std",
            [0.5, 0.5, 0.5],
            "Normalization standard deviation mismatch"
        ),
        (
            "class_mapping",
            {
                "0": "Pneumonia",
                "1": "Normal"
            },
            "Class mapping mismatch"
        )
    ]
)
def test_preprocessing_mismatch(
    evaluator,
    selection,
    key,
    value,
    error
):

    selection[key] = value

    with pytest.raises(
        ValueError,
        match=error
    ):

        evaluator.verify_preprocessing(selection)


def test_integer_class_mapping_keys(
    evaluator,
    selection,
    config
):

    config.config["classes"] = {
        0: "Normal",
        1: "Pneumonia"
    }

    assert evaluator.verify_preprocessing(
        selection
    ) is True


def test_string_class_mapping_keys(
    evaluator,
    selection,
    config
):

    config.config["classes"] = {
        "0": "Normal",
        "1": "Pneumonia"
    }

    assert evaluator.verify_preprocessing(
        selection
    ) is True


# =========================================
# Complete Integrity Verification
# =========================================

def test_complete_integrity(
    evaluator,
    selection
):

    result = evaluator.verify_integrity()

    assert result == selection


def test_integrity_calls_all_verifiers(
    evaluator
):

    with (
        patch.object(
            evaluator,
            "verify_checkpoint",
            wraps=evaluator.verify_checkpoint
        ) as checkpoint,

        patch.object(
            evaluator,
            "verify_dataset",
            wraps=evaluator.verify_dataset
        ) as dataset,

        patch.object(
            evaluator,
            "verify_preprocessing",
            wraps=evaluator.verify_preprocessing
        ) as preprocessing
    ):

        result = evaluator.verify_integrity()

        checkpoint.assert_called_once_with(result)

        dataset.assert_called_once_with(result)

        preprocessing.assert_called_once_with(result)


def test_failed_integrity_stops_evaluation(
    evaluator
):

    loader = SimpleNamespace(
        dataset=range(624)
    )

    with (
        patch.object(
            evaluator,
            "verify_checkpoint",
            side_effect=ValueError(
                "Checkpoint verification failed"
            )
        ),

        patch(
            "pulmovision.components.final_evaluation.ModelEvaluation"
        ) as mock_evaluation
    ):

        with pytest.raises(
            ValueError,
            match="Checkpoint verification failed"
        ):

            evaluator.evaluate_official_test(loader)

        mock_evaluation.assert_not_called()


def test_selection_unchanged(evaluator):

    original = evaluator.selection_path.read_bytes()

    evaluator.verify_integrity()

    assert (
        evaluator.selection_path.read_bytes()
        == original
    )


def test_checkpoint_unchanged(
    evaluator,
    config
):

    path = (
        config.get_model_evaluation_config
        .return_value.checkpoint_path
    )

    original = path.read_bytes()

    evaluator.verify_integrity()

    assert path.read_bytes() == original


# =========================================
# Evaluation Configuration
# =========================================

def test_build_evaluation_config(
    evaluator,
    selection
):

    result = evaluator.build_evaluation_config(
        selection
    )

    assert isinstance(
        result,
        ModelEvaluationConfig
    )


def test_frozen_threshold_override(
    evaluator,
    selection,
    config
):

    base_config = (
        config.get_model_evaluation_config
        .return_value
    )

    result = evaluator.build_evaluation_config(
        selection
    )

    assert base_config.threshold == 0.7

    assert result.threshold == 0.5


def test_final_metrics_directory(
    evaluator,
    selection
):

    result = evaluator.build_evaluation_config(
        selection
    )

    assert result.metrics_dir == evaluator.metrics_dir


def test_final_predictions_directory(
    evaluator,
    selection
):

    result = evaluator.build_evaluation_config(
        selection
    )

    assert (
        result.predictions_dir
        == evaluator.predictions_dir
    )


def test_base_config_unchanged(
    evaluator,
    selection,
    config
):

    original = (
        config.get_model_evaluation_config
        .return_value
    )

    result = evaluator.build_evaluation_config(
        selection
    )

    assert original is not result

    assert original.threshold == 0.7

    assert original.metrics_dir != result.metrics_dir

    assert (
        original.predictions_dir
        != result.predictions_dir
    )

    assert (
        original.checkpoint_path
        == result.checkpoint_path
    )


# =========================================
# Official and Unique Test Evaluation
# =========================================

@pytest.mark.parametrize(
    "method,split,size",
    [
        (
            "evaluate_official_test",
            "official_test",
            624
        ),
        (
            "evaluate_unique_test",
            "unique_test",
            621
        )
    ]
)
def test_successful_evaluation(
    evaluator,
    method,
    split,
    size
):

    loader = SimpleNamespace(
        dataset=range(size)
    )

    artifact = SimpleNamespace(
        total_samples=size
    )

    with patch(
        "pulmovision.components.final_evaluation.ModelEvaluation"
    ) as mock_evaluation:

        instance = mock_evaluation.return_value

        instance.evaluate.return_value = artifact

        result = getattr(
            evaluator,
            method
        )(loader)

        assert result is artifact

        instance.evaluate.assert_called_once_with(
            data_loader=loader,
            split=split
        )

        evaluation_config = (
            mock_evaluation.call_args.kwargs["config"]
        )

        assert evaluation_config.threshold == 0.5

        assert (
            evaluation_config.metrics_dir
            == evaluator.metrics_dir
        )

        assert (
            evaluation_config.predictions_dir
            == evaluator.predictions_dir
        )

        assert (
            mock_evaluation.call_args.kwargs["device"]
            == torch.device("cpu")
        )


@pytest.mark.parametrize(
    "method,size,error",
    [
        (
            "evaluate_official_test",
            621,
            "Incorrect official test dataset size"
        ),
        (
            "evaluate_unique_test",
            624,
            "Incorrect unique test dataset size"
        ),
        (
            "evaluate_official_test",
            0,
            "Incorrect official test dataset size"
        ),
        (
            "evaluate_unique_test",
            0,
            "Incorrect unique test dataset size"
        )
    ]
)
def test_incorrect_loader_size(
    evaluator,
    method,
    size,
    error
):

    loader = SimpleNamespace(
        dataset=range(size)
    )

    with patch(
        "pulmovision.components.final_evaluation.ModelEvaluation"
    ) as mock_evaluation:

        with pytest.raises(
            ValueError,
            match=error
        ):

            getattr(
                evaluator,
                method
            )(loader)

        mock_evaluation.assert_not_called()


@pytest.mark.parametrize(
    "method,size,error",
    [
        (
            "evaluate_official_test",
            624,
            "Incomplete official test evaluation"
        ),
        (
            "evaluate_unique_test",
            621,
            "Incomplete unique test evaluation"
        )
    ]
)
def test_incomplete_evaluation(
    evaluator,
    method,
    size,
    error
):

    loader = SimpleNamespace(
        dataset=range(size)
    )

    with patch(
        "pulmovision.components.final_evaluation.ModelEvaluation"
    ) as mock_evaluation:

        instance = mock_evaluation.return_value

        instance.evaluate.return_value = (
            SimpleNamespace(
                total_samples=size - 1
            )
        )

        with pytest.raises(
            ValueError,
            match=error
        ):

            getattr(
                evaluator,
                method
            )(loader)


@pytest.mark.parametrize(
    "method,size",
    [
        ("evaluate_official_test", 624),
        ("evaluate_unique_test", 621)
    ]
)
def test_evaluation_requires_integrity(
    evaluator,
    method,
    size
):

    loader = SimpleNamespace(
        dataset=range(size)
    )

    with (
        patch.object(
            evaluator,
            "verify_integrity",
            side_effect=ValueError(
                "Integrity verification failed"
            )
        ) as integrity,

        patch(
            "pulmovision.components.final_evaluation.ModelEvaluation"
        ) as mock_evaluation
    ):

        with pytest.raises(
            ValueError,
            match="Integrity verification failed"
        ):

            getattr(
                evaluator,
                method
            )(loader)

        integrity.assert_called_once()

        mock_evaluation.assert_not_called()