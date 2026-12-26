import pytest
import numpy as np

from pulmovision.utils.metrics import (
    MetricsCalculator
)


# =========================================
# Test Fixtures
# =========================================

@pytest.fixture
def sample_predictions():

    y_true = [
        0, 0, 0, 0,
        1, 1, 1, 1
    ]

    y_prob = [
        0.1, 0.2, 0.3, 0.8,
        0.9, 0.8, 0.7, 0.2
    ]

    return y_true, y_prob


# =========================================
# Perfect Predictions
# =========================================

def test_perfect_predictions():

    metrics = MetricsCalculator.calculate(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9]
    )

    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["specificity"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["auc"] == 1.0
    assert metrics["average_precision"] == 1.0


# =========================================
# Confusion Matrix
# =========================================

def test_confusion_matrix(sample_predictions):

    y_true, y_prob = sample_predictions

    metrics = MetricsCalculator.calculate(
        y_true,
        y_prob
    )

    assert metrics["TP"] == 3
    assert metrics["TN"] == 3
    assert metrics["FP"] == 1
    assert metrics["FN"] == 1


# =========================================
# Accuracy
# =========================================

def test_accuracy(sample_predictions):

    y_true, y_prob = sample_predictions

    metrics = MetricsCalculator.calculate(
        y_true,
        y_prob
    )

    assert metrics["accuracy"] == pytest.approx(
        0.75
    )


# =========================================
# Precision
# =========================================

def test_precision(sample_predictions):

    y_true, y_prob = sample_predictions

    metrics = MetricsCalculator.calculate(
        y_true,
        y_prob
    )

    assert metrics["precision"] == pytest.approx(
        0.75
    )


# =========================================
# Recall
# =========================================

def test_recall(sample_predictions):

    y_true, y_prob = sample_predictions

    metrics = MetricsCalculator.calculate(
        y_true,
        y_prob
    )

    assert metrics["recall"] == pytest.approx(
        0.75
    )


# =========================================
# Specificity
# =========================================

def test_specificity(sample_predictions):

    y_true, y_prob = sample_predictions

    metrics = MetricsCalculator.calculate(
        y_true,
        y_prob
    )

    assert metrics["specificity"] == pytest.approx(
        0.75
    )


# =========================================
# F1 Score
# =========================================

def test_f1_score(sample_predictions):

    y_true, y_prob = sample_predictions

    metrics = MetricsCalculator.calculate(
        y_true,
        y_prob
    )

    assert metrics["f1"] == pytest.approx(
        0.75
    )


# =========================================
# Balanced Accuracy
# =========================================

def test_balanced_accuracy(sample_predictions):

    y_true, y_prob = sample_predictions

    metrics = MetricsCalculator.calculate(
        y_true,
        y_prob
    )

    assert metrics["balanced_accuracy"] == pytest.approx(
        0.75
    )


# =========================================
# Imbalanced Dataset
# =========================================

def test_imbalanced_predictions():

    y_true = [0] * 90 + [1] * 10

    y_prob = [0.1] * 100

    metrics = MetricsCalculator.calculate(
        y_true,
        y_prob
    )

    assert metrics["accuracy"] == pytest.approx(
        0.90
    )

    assert metrics["recall"] == 0.0

    assert metrics["specificity"] == 1.0

    assert metrics["balanced_accuracy"] == pytest.approx(
        0.50
    )


# =========================================
# Threshold Behaviour
# =========================================

def test_threshold_boundary():

    metrics = MetricsCalculator.calculate(
        [0, 1],
        [0.49, 0.50],
        threshold=0.5
    )

    assert metrics["TP"] == 1
    assert metrics["TN"] == 1


def test_lower_threshold_increases_recall():

    y_true = [0, 0, 1, 1]

    y_prob = [0.1, 0.4, 0.45, 0.8]

    default = MetricsCalculator.calculate(
        y_true,
        y_prob,
        threshold=0.5
    )

    lower = MetricsCalculator.calculate(
        y_true,
        y_prob,
        threshold=0.3
    )

    assert lower["recall"] > default["recall"]

    assert lower["specificity"] < default["specificity"]


def test_auc_threshold_independence(
    sample_predictions
):

    y_true, y_prob = sample_predictions

    first = MetricsCalculator.calculate(
        y_true,
        y_prob,
        threshold=0.3
    )

    second = MetricsCalculator.calculate(
        y_true,
        y_prob,
        threshold=0.7
    )

    assert first["auc"] == pytest.approx(
        second["auc"]
    )


# =========================================
# Invalid Probabilities
# =========================================

@pytest.mark.parametrize(
    "probabilities",
    [
        [-0.1, 0.9],
        [0.1, 1.5],
        [np.nan, 0.9],
        [0.1, np.inf],
        [0.1, -np.inf]
    ]
)
def test_invalid_probabilities(probabilities):

    with pytest.raises(ValueError):

        MetricsCalculator.calculate(
            [0, 1],
            probabilities
        )


# =========================================
# Invalid Labels
# =========================================

def test_invalid_labels():

    with pytest.raises(ValueError):

        MetricsCalculator.calculate(
            [0, 1, 2],
            [0.1, 0.5, 0.8]
        )


def test_mismatched_lengths():

    with pytest.raises(ValueError):

        MetricsCalculator.calculate(
            [0, 1, 1],
            [0.1, 0.9]
        )


def test_empty_inputs():

    with pytest.raises(ValueError):

        MetricsCalculator.calculate(
            [],
            []
        )


def test_single_class():

    with pytest.raises(ValueError):

        MetricsCalculator.calculate(
            [1, 1, 1],
            [0.7, 0.8, 0.9]
        )


# =========================================
# Invalid Thresholds
# =========================================

@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1]
)
def test_invalid_threshold(threshold):

    with pytest.raises(ValueError):

        MetricsCalculator.calculate(
            [0, 1],
            [0.1, 0.9],
            threshold=threshold
        )


# =========================================
# Sample Count
# =========================================

def test_total_samples(sample_predictions):

    y_true, y_prob = sample_predictions

    metrics = MetricsCalculator.calculate(
        y_true,
        y_prob
    )

    assert metrics["total_samples"] == 8


def test_confusion_matrix_total(
    sample_predictions
):

    y_true, y_prob = sample_predictions

    metrics = MetricsCalculator.calculate(
        y_true,
        y_prob
    )

    total = (
        metrics["TP"]
        + metrics["TN"]
        + metrics["FP"]
        + metrics["FN"]
    )

    assert total == len(y_true)