import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from pulmovision.components.bootstrap_evaluation import (
    BootstrapEvaluation
)


@pytest.fixture
def sample_data():

    labels = np.array([
        0, 0, 0, 0,
        1, 1, 1, 1
    ])

    probabilities = np.array([
        0.1, 0.2, 0.3, 0.8,
        0.9, 0.8, 0.7, 0.2
    ])

    return labels, probabilities


@pytest.fixture
def config(tmp_path):

    root = (
        tmp_path
        / "artifacts"
        / "clean_training"
        / "final_evaluation"
    )

    root.mkdir(parents=True)

    summary = {
        "model_name": "resnet18",
        "stage": "fine_tuned",
        "checkpoint_epoch": 4,
        "selected_threshold": 0.5,
        "selection_split": "validation",
        "official_test_metrics": {},
        "unique_test_metrics": {}
    }

    with (root / "final_evaluation_summary.json").open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file)

    return SimpleNamespace(
        project_root=tmp_path,
        logger=MagicMock(),
        config={
            "artifacts": {
                "root_dir": "artifacts/clean_training"
            }
        }
    )


@pytest.fixture
def evaluator(config):

    return BootstrapEvaluation(
        config,
        n_bootstrap=30,
        confidence_level=0.95,
        seed=42
    )


@pytest.fixture
def prediction_data(evaluator, sample_data, monkeypatch):

    labels, probabilities = sample_data

    predictions = (
        probabilities >= evaluator.threshold
    ).astype(int)

    df = pd.DataFrame({
        "sample_index": np.arange(len(labels)),
        "true_label": labels,
        "predicted_label": predictions,
        "probability": probabilities,
        "logit": np.log(
            probabilities / (1 - probabilities)
        ),
        "correct": labels == predictions
    })

    monkeypatch.setattr(
        evaluator,
        "EXPECTED_SIZES",
        {
            "official_test": 8,
            "unique_test": 8
        }
    )

    evaluator.predictions_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for split in evaluator.EXPECTED_SIZES:

        path = (
            evaluator.predictions_dir
            / f"{split}_predictions.csv"
        )

        df.to_csv(path, index=False)

        metrics = evaluator.calculate_metrics(
            labels,
            probabilities
        )

        metrics.update({
            "model_name": "resnet18",
            "stage": "fine_tuned",
            "checkpoint_epoch": 4,
            "threshold": 0.5,
            "total_samples": 8,
            "split": split
        })

        evaluator.summary[f"{split}_metrics"] = metrics

    return df


# =========================================
# Initialization
# =========================================

def test_initialization(evaluator):

    assert evaluator.n_bootstrap == 30
    assert evaluator.confidence_level == 0.95
    assert evaluator.seed == 42


def test_frozen_threshold(evaluator):

    assert evaluator.threshold == 0.5


def test_default_iterations(config):

    evaluator = BootstrapEvaluation(config)

    assert evaluator.n_bootstrap == 2000


@pytest.mark.parametrize(
    "iterations",
    [-10, 0, 1, 2.5]
)
def test_invalid_iterations(config, iterations):

    with pytest.raises(ValueError):

        BootstrapEvaluation(
            config,
            n_bootstrap=iterations
        )


@pytest.mark.parametrize(
    "confidence",
    [-0.1, 0, 1, 1.1]
)
def test_invalid_confidence(config, confidence):

    with pytest.raises(ValueError):

        BootstrapEvaluation(
            config,
            confidence_level=confidence
        )


def test_missing_summary(config, evaluator):

    evaluator.summary_path.unlink()

    with pytest.raises(FileNotFoundError):

        BootstrapEvaluation(config)


def test_invalid_selection_split(config, evaluator):

    summary = evaluator.summary.copy()

    summary["selection_split"] = "official_test"

    evaluator.summary_path.write_text(
        json.dumps(summary),
        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        BootstrapEvaluation(config)


# =========================================
# Metric calculations
# =========================================

def test_confusion_matrix(evaluator, sample_data):

    metrics = evaluator.calculate_metrics(
        *sample_data
    )

    assert metrics["TP"] == 3
    assert metrics["TN"] == 3
    assert metrics["FP"] == 1
    assert metrics["FN"] == 1


@pytest.mark.parametrize(
    "metric",
    [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "balanced_accuracy"
    ]
)
def test_metric_values(
    evaluator,
    sample_data,
    metric
):

    metrics = evaluator.calculate_metrics(
        *sample_data
    )

    assert metrics[metric] == pytest.approx(0.75)


def test_perfect_predictions(evaluator):

    labels = np.array([0, 0, 1, 1])

    probabilities = np.array([
        0.01, 0.1, 0.9, 0.99
    ])

    metrics = evaluator.calculate_metrics(
        labels,
        probabilities
    )

    for metric in evaluator.METRICS:

        assert metrics[metric] == pytest.approx(1.0)


def test_safe_divide(evaluator):

    assert evaluator.safe_divide(10, 2) == 5.0


def test_zero_denominator(evaluator):

    assert evaluator.safe_divide(10, 0) == 0.0


def test_threshold_boundary(evaluator):

    labels = np.array([0, 1])

    probabilities = np.array([0.49, 0.5])

    metrics = evaluator.calculate_metrics(
        labels,
        probabilities
    )

    assert metrics["accuracy"] == 1.0


# =========================================
# Bootstrap sampling
# =========================================

def test_bootstrap_shape(evaluator, sample_data):

    distribution = evaluator.bootstrap(
        "official_test",
        *sample_data
    )

    assert distribution.shape == (30, 8)


def test_bootstrap_columns(evaluator, sample_data):

    distribution = evaluator.bootstrap(
        "official_test",
        *sample_data
    )

    assert list(distribution.columns) == list(
        evaluator.METRICS
    )


def test_bootstrap_reproducibility(
    evaluator,
    sample_data
):

    first = evaluator.bootstrap(
        "official_test",
        *sample_data
    )

    second = evaluator.bootstrap(
        "official_test",
        *sample_data
    )

    pd.testing.assert_frame_equal(
        first,
        second
    )


def test_different_random_seeds(config, sample_data):

    first = BootstrapEvaluation(
        config,
        n_bootstrap=30,
        seed=42
    )

    second = BootstrapEvaluation(
        config,
        n_bootstrap=30,
        seed=123
    )

    result_1 = first.bootstrap(
        "official_test",
        *sample_data
    )

    result_2 = second.bootstrap(
        "official_test",
        *sample_data
    )

    assert not result_1.equals(result_2)


def test_bootstrap_metric_range(
    evaluator,
    sample_data
):

    distribution = evaluator.bootstrap(
        "official_test",
        *sample_data
    )

    assert (distribution >= 0).all().all()
    assert (distribution <= 1).all().all()


def test_bootstrap_finite_values(
    evaluator,
    sample_data
):

    distribution = evaluator.bootstrap(
        "official_test",
        *sample_data
    )

    assert np.isfinite(
        distribution.to_numpy()
    ).all()


def test_stratified_sampling(
    evaluator,
    sample_data,
    monkeypatch
):

    original = evaluator.calculate_metrics

    class_counts = []

    def record_counts(labels, probabilities):

        class_counts.append((
            int(np.sum(labels == 0)),
            int(np.sum(labels == 1))
        ))

        return original(labels, probabilities)

    monkeypatch.setattr(
        evaluator,
        "calculate_metrics",
        record_counts
    )

    evaluator.bootstrap(
        "official_test",
        *sample_data
    )

    assert len(class_counts) == 30

    assert all(
        counts == (4, 4)
        for counts in class_counts
    )


# =========================================
# Confidence intervals
# =========================================

def test_confidence_interval_bounds(
    evaluator,
    sample_data
):

    original = evaluator.calculate_metrics(
        *sample_data
    )

    distribution = evaluator.bootstrap(
        "official_test",
        *sample_data
    )

    intervals = evaluator.calculate_intervals(
        "official_test",
        original,
        distribution
    )

    assert (
        intervals["ci_lower"]
        <= intervals["ci_upper"]
    ).all()

    assert (intervals["ci_lower"] >= 0).all()
    assert (intervals["ci_upper"] <= 1).all()


def test_interval_width(evaluator, sample_data):

    original = evaluator.calculate_metrics(
        *sample_data
    )

    distribution = evaluator.bootstrap(
        "official_test",
        *sample_data
    )

    intervals = evaluator.calculate_intervals(
        "official_test",
        original,
        distribution
    )

    np.testing.assert_allclose(
        intervals["ci_width"],
        intervals["ci_upper"] - intervals["ci_lower"]
    )


def test_standard_error(evaluator, sample_data):

    original = evaluator.calculate_metrics(
        *sample_data
    )

    distribution = evaluator.bootstrap(
        "official_test",
        *sample_data
    )

    intervals = evaluator.calculate_intervals(
        "official_test",
        original,
        distribution
    )

    expected = distribution["accuracy"].std(
        ddof=1
    )

    actual = intervals.loc[
        intervals["metric"] == "accuracy",
        "standard_error"
    ].iloc[0]

    assert actual == pytest.approx(expected)


def test_known_percentiles(evaluator):

    values = np.linspace(0, 1, 101)

    distribution = pd.DataFrame({
        metric: values
        for metric in evaluator.METRICS
    })

    original = {
        metric: 0.5
        for metric in evaluator.METRICS
    }

    intervals = evaluator.calculate_intervals(
        "official_test",
        original,
        distribution
    )

    np.testing.assert_allclose(
        intervals["ci_lower"],
        0.025
    )

    np.testing.assert_allclose(
        intervals["ci_upper"],
        0.975
    )


# =========================================
# Prediction validation
# =========================================

def test_missing_predictions(evaluator):

    with pytest.raises(FileNotFoundError):

        evaluator.load_predictions("official_test")


def test_invalid_split(evaluator):

    with pytest.raises(ValueError):

        evaluator.load_predictions("training")


def test_load_predictions(evaluator, prediction_data):

    labels, probabilities = evaluator.load_predictions(
        "official_test"
    )

    assert len(labels) == 8
    assert len(probabilities) == 8


@pytest.mark.parametrize(
    "column,value",
    [
        ("true_label", 5),
        ("predicted_label", 3),
        ("probability", 1.5),
        ("probability", -0.5),
        ("probability", np.inf),
        ("logit", np.inf),
        ("sample_index", 99)
    ]
)
def test_corrupted_predictions(
    evaluator,
    prediction_data,
    column,
    value
):

    df = prediction_data.copy()

    df.loc[0, column] = value

    path = (
        evaluator.predictions_dir
        / "official_test_predictions.csv"
    )

    df.to_csv(path, index=False)

    with pytest.raises(ValueError):

        evaluator.load_predictions("official_test")


def test_prediction_threshold_mismatch(
    evaluator,
    prediction_data
):

    df = prediction_data.copy()

    df.loc[0, "predicted_label"] = 1

    df.to_csv(
        evaluator.predictions_dir
        / "official_test_predictions.csv",
        index=False
    )

    with pytest.raises(ValueError):

        evaluator.load_predictions("official_test")


def test_incorrect_metrics(
    evaluator,
    prediction_data,
    sample_data
):

    metrics = evaluator.calculate_metrics(
        *sample_data
    )

    metrics["accuracy"] = 0.15

    with pytest.raises(ValueError):

        evaluator.verify_metrics(
            "official_test",
            metrics
        )


# =========================================
# End-to-end bootstrap evaluation
# =========================================

def test_complete_bootstrap(
    evaluator,
    prediction_data
):

    results = evaluator.run()

    assert len(results) == 16

    assert set(results["split"]) == {
        "official_test",
        "unique_test"
    }


def test_bootstrap_artifacts(
    evaluator,
    prediction_data
):

    evaluator.run()

    expected = [
        "confidence_intervals.csv",
        "bootstrap_summary.json",
        "official_test_bootstrap_distribution.csv",
        "unique_test_bootstrap_distribution.csv"
    ]

    for filename in expected:

        path = evaluator.output_dir / filename

        assert path.is_file()
        assert path.stat().st_size > 0


def test_bootstrap_json(
    evaluator,
    prediction_data
):

    evaluator.run()

    path = (
        evaluator.output_dir
        / "bootstrap_summary.json"
    )

    with path.open("r", encoding="utf-8") as file:

        report = json.load(file)

    assert report["seed"] == 42
    assert report["iterations"] == 30
    assert report["confidence_level"] == 0.95
    assert report["threshold"] == 0.5
    assert len(report["results"]) == 16