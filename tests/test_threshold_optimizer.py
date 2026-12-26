import json

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pulmovision.components.threshold_optimizer import (
    ThresholdOptimizer
)

from pulmovision.entity.config_entity import (
    ThresholdOptimizationConfig
)

from pulmovision.utils.metrics import (
    MetricsCalculator
)


# =========================================
# Configuration Fixture
# =========================================

@pytest.fixture
def config(tmp_path):

    return ThresholdOptimizationConfig(

        model_name="resnet18",

        stage="fine_tuned",

        predictions_path=(
            tmp_path / "validation_predictions.csv"
        ),

        output_dir=(
            tmp_path / "threshold_optimization"
        ),

        default_threshold=0.5,

        minimum_recall=0.75,

        strategies=(
            "default",
            "youden_j",
            "f1",
            "f2",
            "recall_constrained"
        ),

        selection_strategy="recall_constrained",

        tie_breaker="closest_to_default",

        use_unique_probabilities=True
    )


# =========================================
# Optimizer Fixture
# =========================================

@pytest.fixture
def optimizer(config):

    return ThresholdOptimizer(config)


# =========================================
# Synthetic Predictions
# =========================================

@pytest.fixture
def predictions(config):

    df = pd.DataFrame({

        "sample_index": range(8),

        "true_label": [
            0, 0, 0, 0,
            1, 1, 1, 1
        ],

        "probability": [
            0.1, 0.2, 0.3, 0.8,
            0.9, 0.8, 0.7, 0.2
        ]
    })

    df.to_csv(
        config.predictions_path,
        index=False
    )

    return df


# =========================================
# Threshold Table Fixture
# =========================================

@pytest.fixture
def threshold_table(
    optimizer,
    predictions
):

    y_true, y_prob = optimizer.load_predictions()

    thresholds = optimizer.generate_thresholds(
        y_prob
    )

    return optimizer.calculate_threshold_table(
        y_true,
        y_prob,
        thresholds
    )


# =========================================
# 1. Initialization
# =========================================

def test_optimizer_initialization(
    optimizer,
    config
):

    assert optimizer.config == config

    assert optimizer.config.output_dir.is_dir()


# =========================================
# 2. Load Predictions
# =========================================

def test_load_predictions(
    optimizer,
    predictions
):

    y_true, y_prob = optimizer.load_predictions()

    assert len(y_true) == 8

    assert len(y_prob) == 8

    assert y_true.dtype == np.int64

    assert y_prob.dtype == np.float64


# =========================================
# 3. Missing Prediction File
# =========================================

def test_missing_prediction_file(
    optimizer
):

    with pytest.raises(FileNotFoundError):

        optimizer.load_predictions()


# =========================================
# 4. Missing Prediction Columns
# =========================================

@pytest.mark.parametrize(
    "column",
    [
        "sample_index",
        "true_label",
        "probability"
    ]
)
def test_missing_columns(
    optimizer,
    config,
    predictions,
    column
):

    predictions.drop(
        columns=[column]
    ).to_csv(
        config.predictions_path,
        index=False
    )

    with pytest.raises(
        ValueError,
        match="Missing prediction column"
    ):

        optimizer.load_predictions()


# =========================================
# 5. Empty Predictions
# =========================================

def test_empty_predictions(
    optimizer,
    config,
    predictions
):

    predictions.iloc[:0].to_csv(
        config.predictions_path,
        index=False
    )

    with pytest.raises(
        ValueError,
        match="empty"
    ):

        optimizer.load_predictions()


# =========================================
# 6. Duplicate Sample Indices
# =========================================

def test_duplicate_indices(
    optimizer,
    config,
    predictions
):

    predictions.loc[1, "sample_index"] = 0

    predictions.to_csv(
        config.predictions_path,
        index=False
    )

    with pytest.raises(
        ValueError,
        match="Duplicate sample indices"
    ):

        optimizer.load_predictions()


# =========================================
# 7. Invalid Labels
# =========================================

def test_invalid_labels(
    optimizer,
    config,
    predictions
):

    predictions.loc[0, "true_label"] = 2

    predictions.to_csv(
        config.predictions_path,
        index=False
    )

    with pytest.raises(
        ValueError,
        match="binary"
    ):

        optimizer.load_predictions()


# =========================================
# 8. Invalid Probabilities
# =========================================

@pytest.mark.parametrize(
    "value",
    [
        -0.1,
        1.1,
        np.nan,
        np.inf,
        -np.inf
    ]
)
def test_invalid_probabilities(
    optimizer,
    config,
    predictions,
    value
):

    predictions.loc[0, "probability"] = value

    predictions.to_csv(
        config.predictions_path,
        index=False
    )

    with pytest.raises(ValueError):

        optimizer.load_predictions()


# =========================================
# 9. Single Class Dataset
# =========================================

def test_single_class(
    optimizer,
    config,
    predictions
):

    predictions["true_label"] = 1

    predictions.to_csv(
        config.predictions_path,
        index=False
    )

    with pytest.raises(
        ValueError,
        match="Both classes"
    ):

        optimizer.load_predictions()


# =========================================
# 10. Threshold Generation
# =========================================

def test_threshold_generation(
    optimizer
):

    probabilities = np.array([
        0.1,
        0.2,
        0.2,
        0.8,
        0.9
    ])

    thresholds = optimizer.generate_thresholds(
        probabilities
    )

    expected = np.array([
        0.0,
        0.1,
        0.2,
        0.5,
        0.8,
        0.9,
        1.0
    ])

    np.testing.assert_allclose(
        thresholds,
        expected
    )


# =========================================
# 11. Threshold Uniqueness
# =========================================

def test_unique_thresholds(
    optimizer,
    predictions
):

    thresholds = optimizer.generate_thresholds(
        predictions["probability"].to_numpy()
    )

    assert len(thresholds) == len(
        np.unique(thresholds)
    )


# =========================================
# 12. Sorted Thresholds
# =========================================

def test_sorted_thresholds(
    optimizer
):

    thresholds = optimizer.generate_thresholds(
        np.array([0.9, 0.3, 0.1, 0.6])
    )

    assert np.all(
        np.diff(thresholds) > 0
    )


# =========================================
# 13. Safe Division
# =========================================

def test_safe_division(optimizer):

    result = optimizer.safe_divide(
        np.array([10, 6, 9]),
        np.array([2, 3, 3])
    )

    np.testing.assert_allclose(
        result,
        [5, 2, 3]
    )


def test_zero_division(optimizer):

    result = optimizer.safe_divide(
        np.array([10, 0, 6]),
        np.array([0, 0, 3])
    )

    np.testing.assert_allclose(
        result,
        [0, 0, 2]
    )


# =========================================
# 14. Default Threshold Metrics
# =========================================

def test_default_threshold_metrics(
    optimizer,
    threshold_table
):

    row = optimizer.select_threshold(
        threshold_table,
        "default"
    )

    assert row["threshold"] == 0.5

    assert row["TP"] == 3

    assert row["TN"] == 3

    assert row["FP"] == 1

    assert row["FN"] == 1

    assert row["accuracy"] == pytest.approx(0.75)


# =========================================
# 15. Threshold Boundary Behaviour
# =========================================

def test_threshold_boundary(
    optimizer
):

    table = optimizer.calculate_threshold_table(

        np.array([0, 1]),

        np.array([0.49, 0.50]),

        np.array([0.50])
    )

    row = table.iloc[0]

    assert row["TP"] == 1

    assert row["TN"] == 1

    assert row["accuracy"] == 1.0


# =========================================
# 16. Recall Monotonicity
# =========================================

def test_recall_monotonicity(
    threshold_table
):

    assert threshold_table[
        "recall"
    ].is_monotonic_decreasing


# =========================================
# 17. Specificity Monotonicity
# =========================================

def test_specificity_monotonicity(
    threshold_table
):

    assert threshold_table[
        "specificity"
    ].is_monotonic_increasing


# =========================================
# 18. Confusion Matrix Consistency
# =========================================

def test_confusion_matrix_counts(
    threshold_table
):

    total = (
        threshold_table["TP"]
        + threshold_table["TN"]
        + threshold_table["FP"]
        + threshold_table["FN"]
    )

    assert (total == 8).all()


# =========================================
# 19. Youden J Formula
# =========================================

def test_youden_j_formula(
    threshold_table
):

    expected = (
        threshold_table["recall"]
        + threshold_table["specificity"]
        - 1
    )

    np.testing.assert_allclose(
        threshold_table["youden_j"],
        expected
    )


# =========================================
# 20. F2 Formula
# =========================================

def test_f2_formula(
    threshold_table
):

    tp = threshold_table["TP"]

    fp = threshold_table["FP"]

    fn = threshold_table["FN"]

    expected = (
        5 * tp
        / (5 * tp + fp + 4 * fn)
    )

    np.testing.assert_allclose(
        threshold_table["f2"],
        expected
    )


# =========================================
# 21. Optimization Strategies
# =========================================

@pytest.mark.parametrize(
    "strategy",
    [
        "youden_j",
        "f1",
        "f2"
    ]
)
def test_optimal_strategy(
    optimizer,
    threshold_table,
    strategy
):

    selected = optimizer.select_threshold(
        threshold_table,
        strategy
    )

    assert selected[strategy] == pytest.approx(
        threshold_table[strategy].max()
    )


# =========================================
# 22. Recall-Constrained Optimization
# =========================================

def test_recall_constraint(
    optimizer,
    threshold_table
):

    selected = optimizer.select_threshold(
        threshold_table,
        "recall_constrained"
    )

    assert selected["recall"] >= 0.75

    eligible = threshold_table[
        threshold_table["recall"] >= 0.75
    ]

    assert selected["specificity"] == (
        pytest.approx(
            eligible["specificity"].max()
        )
    )


# =========================================
# 23. Unsupported Strategy
# =========================================

def test_unsupported_strategy(
    optimizer,
    threshold_table
):

    with pytest.raises(
        ValueError,
        match="Unsupported strategy"
    ):

        optimizer.select_threshold(
            threshold_table,
            "invalid_strategy"
        )


# =========================================
# 24. Tie Breaker
# =========================================

def test_tie_breaker(
    optimizer
):

    candidates = pd.DataFrame({

        "threshold": [
            0.2,
            0.4,
            0.5,
            0.8
        ],

        "f1": [
            0.95,
            0.95,
            0.95,
            0.95
        ]
    })

    selected = optimizer.resolve_tie(
        candidates
    )

    assert selected["threshold"] == 0.5


# =========================================
# 25. Empty Candidates
# =========================================

def test_empty_candidates(
    optimizer
):

    with pytest.raises(
        ValueError,
        match="No eligible"
    ):

        optimizer.resolve_tie(
            pd.DataFrame()
        )


# =========================================
# 26. Unsupported Tie Breaker
# =========================================

def test_invalid_tie_breaker(
    optimizer,
    threshold_table
):

    optimizer.config = replace(
        optimizer.config,
        tie_breaker="invalid"
    )

    with pytest.raises(
        ValueError,
        match="Unsupported tie breaker"
    ):

        optimizer.resolve_tie(
            threshold_table
        )


# =========================================
# 27. All Strategies Evaluated
# =========================================

def test_strategy_comparison(
    optimizer,
    threshold_table
):

    comparison = optimizer.compare_strategies(
        threshold_table
    )

    assert len(comparison) == 5

    assert set(comparison["strategy"]) == set(
        optimizer.config.strategies
    )


# =========================================
# 28. Threshold Table Validation
# =========================================

def test_valid_threshold_table(
    optimizer,
    threshold_table
):

    optimizer.validate_threshold_table(
        threshold_table
    )


def test_invalid_threshold_table(
    optimizer,
    threshold_table
):

    threshold_table.loc[0, "TP"] = 999

    with pytest.raises(
        ValueError,
        match="Confusion matrix"
    ):

        optimizer.validate_threshold_table(
            threshold_table
        )


# =========================================
# 29. Verify Against Metrics Calculator
# =========================================

def test_metrics_consistency(
    optimizer,
    predictions,
    threshold_table
):

    y_true, y_prob = optimizer.load_predictions()

    for _, row in threshold_table.iterrows():

        reference = MetricsCalculator.calculate(
            y_true,
            y_prob,
            threshold=float(row["threshold"])
        )

        for metric in [
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "balanced_accuracy"
        ]:

            assert row[metric] == pytest.approx(
                reference[metric]
            )

        for metric in ["TP", "TN", "FP", "FN"]:

            assert row[metric] == reference[metric]


# =========================================
# 30. Complete Optimization
# =========================================

def test_complete_optimization(
    optimizer,
    predictions
):

    artifact = optimizer.optimize()

    assert artifact.model_name == "resnet18"

    assert artifact.stage == "fine_tuned"

    assert artifact.selected_strategy == (
        "recall_constrained"
    )

    assert 0 <= artifact.selected_threshold <= 1

    assert artifact.optimized_metrics[
        "recall"
    ] >= 0.75


# =========================================
# 31. Generated CSV Files
# =========================================

def test_generated_csv_files(
    optimizer,
    predictions
):

    artifact = optimizer.optimize()

    assert artifact.threshold_table_path.is_file()

    assert artifact.strategy_comparison_path.is_file()

    table = pd.read_csv(
        artifact.threshold_table_path
    )

    comparison = pd.read_csv(
        artifact.strategy_comparison_path
    )

    assert not table.empty

    assert len(comparison) == 5


# =========================================
# 32. Generated JSON File
# =========================================

def test_generated_json(
    optimizer,
    predictions
):

    artifact = optimizer.optimize()

    assert artifact.selected_threshold_path.is_file()

    with open(
        artifact.selected_threshold_path,
        "r",
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    assert summary["model_name"] == "resnet18"

    assert summary["stage"] == "fine_tuned"

    assert summary["optimization_split"] == (
        "validation"
    )

    assert summary["total_samples"] == 8

    assert summary["selected_threshold"] == (
        artifact.selected_threshold
    )


# =========================================
# 33. Perfect Separation
# =========================================

def test_perfect_separation(
    optimizer
):

    y_true = np.array([
        0, 0, 1, 1
    ])

    y_prob = np.array([
        0.1, 0.2, 0.8, 0.9
    ])

    thresholds = optimizer.generate_thresholds(
        y_prob
    )

    table = optimizer.calculate_threshold_table(
        y_true,
        y_prob,
        thresholds
    )

    selected = optimizer.select_threshold(
        table,
        "youden_j"
    )

    assert selected["accuracy"] == 1.0

    assert selected["recall"] == 1.0

    assert selected["specificity"] == 1.0

    assert selected["threshold"] == 0.5


# =========================================
# 34. Optimization Changes Threshold
# =========================================

def test_threshold_improvement(
    optimizer
):

    y_true = np.array([
        0, 0, 1, 1
    ])

    y_prob = np.array([
        0.1, 0.2, 0.3, 0.4
    ])

    thresholds = optimizer.generate_thresholds(
        y_prob
    )

    table = optimizer.calculate_threshold_table(
        y_true,
        y_prob,
        thresholds
    )

    default = optimizer.select_threshold(
        table,
        "default"
    )

    optimized = optimizer.select_threshold(
        table,
        "youden_j"
    )

    assert default["accuracy"] == 0.5

    assert optimized["accuracy"] == 1.0

    assert optimized["threshold"] == pytest.approx(
        0.3
    )

    assert optimized["FN"] == 0

    assert optimized["FP"] == 0