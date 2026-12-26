import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from pulmovision.components.generalization_analysis import (
    GeneralizationAnalysis
)

from pulmovision.utils.metrics import MetricsCalculator


# =========================================
# Fixtures
# =========================================

@pytest.fixture
def config(tmp_path):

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
def sample_data():

    labels = np.array([
        0, 0, 0, 0,
        1, 1, 1, 1
    ])

    probabilities = np.array([
        0.1, 0.2, 0.3, 0.8,
        0.9, 0.8, 0.7, 0.2
    ])

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    return pd.DataFrame({
        "sample_index": np.arange(8),
        "true_label": labels,
        "predicted_label": predictions,
        "probability": probabilities,
        "logit": np.log(
            probabilities / (1 - probabilities)
        ),
        "correct": labels == predictions
    })


@pytest.fixture
def analyzer(config, sample_data, monkeypatch):

    root = (
        config.project_root
        / config.config["artifacts"]["root_dir"]
    )

    final_dir = root / "final_evaluation"

    final_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics = MetricsCalculator.calculate(
        sample_data["true_label"].to_numpy(),
        sample_data["probability"].to_numpy(),
        threshold=0.5
    )

    summary = {
        "model_name": "resnet18",
        "stage": "fine_tuned",
        "checkpoint_epoch": 4,
        "selected_threshold": 0.5,
        "selection_split": "validation",
        "validation_metrics": metrics.copy(),
        "official_test_metrics": metrics.copy(),
        "unique_test_metrics": metrics.copy()
    }

    summary_path = (
        final_dir
        / "final_evaluation_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            default=lambda value: value.item()
        )

    instance = GeneralizationAnalysis(config)

    monkeypatch.setattr(
        instance,
        "EXPECTED_SIZES",
        {
            "validation": 8,
            "official_test": 8,
            "unique_test": 8
        }
    )

    for path in instance.prediction_paths.values():

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        sample_data.to_csv(
            path,
            index=False
        )

    return instance


@pytest.fixture
def datasets(sample_data):

    return {
        "validation": sample_data.copy(),
        "official_test": sample_data.copy(),
        "unique_test": sample_data.copy()
    }


@pytest.fixture
def metrics(analyzer):

    return {
        split: analyzer.summary[
            f"{split}_metrics"
        ].copy()

        for split in analyzer.EXPECTED_SIZES
    }


# =========================================
# Initialization
# =========================================

def test_initialization(analyzer):

    assert analyzer.model_name == "resnet18"
    assert analyzer.stage == "fine_tuned"
    assert analyzer.threshold == 0.5


def test_prediction_paths(analyzer):

    assert len(analyzer.prediction_paths) == 3

    for path in analyzer.prediction_paths.values():

        assert path.is_file()


def test_output_directory(analyzer):

    assert analyzer.output_dir.name == "generalization"


def test_missing_summary(analyzer, config):

    analyzer.summary_path.unlink()

    with pytest.raises(FileNotFoundError):

        GeneralizationAnalysis(config)


@pytest.mark.parametrize(
    "key",
    [
        "model_name",
        "stage",
        "selected_threshold",
        "selection_split",
        "checkpoint_epoch",
        "validation_metrics",
        "official_test_metrics",
        "unique_test_metrics"
    ]
)
def test_missing_summary_keys(
    analyzer,
    config,
    key
):

    summary = analyzer.summary.copy()

    del summary[key]

    analyzer.summary_path.write_text(
        json.dumps(summary),
        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        GeneralizationAnalysis(config)


def test_invalid_selection_split(
    analyzer,
    config
):

    summary = analyzer.summary.copy()

    summary["selection_split"] = "official_test"

    analyzer.summary_path.write_text(
        json.dumps(summary),
        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        GeneralizationAnalysis(config)


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1]
)
def test_invalid_threshold(
    analyzer,
    config,
    threshold
):

    summary = analyzer.summary.copy()

    summary["selected_threshold"] = threshold

    analyzer.summary_path.write_text(
        json.dumps(summary),
        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        GeneralizationAnalysis(config)


# =========================================
# Prediction loading
# =========================================

@pytest.mark.parametrize(
    "split",
    [
        "validation",
        "official_test",
        "unique_test"
    ]
)
def test_load_predictions(analyzer, split):

    df = analyzer.load_predictions(split)

    assert len(df) == 8
    assert df.shape[1] == 6


def test_invalid_split(analyzer):

    with pytest.raises(ValueError):

        analyzer.load_predictions("training")


def test_missing_predictions(analyzer):

    analyzer.prediction_paths[
        "official_test"
    ].unlink()

    with pytest.raises(FileNotFoundError):

        analyzer.load_predictions("official_test")


@pytest.mark.parametrize(
    "column",
    [
        "sample_index",
        "true_label",
        "predicted_label",
        "probability",
        "logit",
        "correct"
    ]
)
def test_missing_prediction_columns(
    analyzer,
    sample_data,
    column
):

    df = sample_data.drop(columns=[column])

    df.to_csv(
        analyzer.prediction_paths["validation"],
        index=False
    )

    with pytest.raises(ValueError):

        analyzer.load_predictions("validation")


def test_invalid_sample_count(
    analyzer,
    sample_data
):

    sample_data.iloc[:-1].to_csv(
        analyzer.prediction_paths["validation"],
        index=False
    )

    with pytest.raises(ValueError):

        analyzer.load_predictions("validation")


@pytest.mark.parametrize(
    "column,value",
    [
        ("true_label", 3),
        ("predicted_label", -1),
        ("probability", -0.5),
        ("probability", 1.5),
        ("probability", np.inf),
        ("probability", np.nan),
        ("logit", np.inf),
        ("sample_index", 99)
    ]
)
def test_corrupted_predictions(
    analyzer,
    sample_data,
    column,
    value
):

    df = sample_data.copy()

    df.loc[0, column] = value

    df.to_csv(
        analyzer.prediction_paths["validation"],
        index=False
    )

    with pytest.raises(ValueError):

        analyzer.load_predictions("validation")


def test_single_class(
    analyzer,
    sample_data
):

    df = sample_data.copy()

    df["true_label"] = 1

    df.to_csv(
        analyzer.prediction_paths["validation"],
        index=False
    )

    with pytest.raises(ValueError):

        analyzer.load_predictions("validation")


def test_inconsistent_predictions(
    analyzer,
    sample_data
):

    df = sample_data.copy()

    df.loc[0, "predicted_label"] = 1

    df.to_csv(
        analyzer.prediction_paths["validation"],
        index=False
    )

    with pytest.raises(ValueError):

        analyzer.load_predictions("validation")


def test_incorrect_correctness_flag(
    analyzer,
    sample_data
):

    df = sample_data.copy()

    df.loc[0, "correct"] = False

    df.to_csv(
        analyzer.prediction_paths["validation"],
        index=False
    )

    with pytest.raises(ValueError):

        analyzer.load_predictions("validation")


# =========================================
# Metric verification
# =========================================

def test_verify_metrics(
    analyzer,
    sample_data
):

    result = analyzer.verify_metrics(
        "validation",
        sample_data
    )

    assert result["accuracy"] == pytest.approx(0.75)

    assert result["TP"] == 3
    assert result["TN"] == 3
    assert result["FP"] == 1
    assert result["FN"] == 1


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
    analyzer,
    sample_data,
    metric
):

    analyzer.summary[
        "validation_metrics"
    ][metric] = 0.123

    with pytest.raises(ValueError):

        analyzer.verify_metrics(
            "validation",
            sample_data
        )


@pytest.mark.parametrize(
    "key",
    ["TP", "TN", "FP", "FN", "total_samples"]
)
def test_count_mismatch(
    analyzer,
    sample_data,
    key
):

    analyzer.summary[
        "validation_metrics"
    ][key] = 999

    with pytest.raises(ValueError):

        analyzer.verify_metrics(
            "validation",
            sample_data
        )


def test_threshold_mismatch(
    analyzer,
    sample_data
):

    analyzer.summary[
        "validation_metrics"
    ]["threshold"] = 0.7

    with pytest.raises(ValueError):

        analyzer.verify_metrics(
            "validation",
            sample_data
        )


# =========================================
# Generalization gap
# =========================================

def test_gap_shape(analyzer, metrics):

    result = analyzer.calculate_generalization_gap(
        metrics
    )

    assert len(result) == 16


def test_zero_gap(analyzer, metrics):

    result = analyzer.calculate_generalization_gap(
        metrics
    )

    np.testing.assert_allclose(
        result["gap"],
        0.0
    )


def test_positive_gap(analyzer, metrics):

    metrics["validation"]["accuracy"] = 0.95

    metrics["official_test"]["accuracy"] = 0.85

    result = analyzer.calculate_generalization_gap(
        metrics
    )

    row = result[
        (result["split"] == "official_test")
        & (result["metric"] == "accuracy")
    ].iloc[0]

    assert row["gap"] == pytest.approx(0.10)

    assert row["gap_percentage_points"] == pytest.approx(
        10.0
    )


def test_negative_gap(analyzer, metrics):

    metrics["validation"]["recall"] = 0.80

    metrics["official_test"]["recall"] = 0.90

    result = analyzer.calculate_generalization_gap(
        metrics
    )

    row = result[
        (result["split"] == "official_test")
        & (result["metric"] == "recall")
    ].iloc[0]

    assert row["gap"] == pytest.approx(-0.10)


def test_gap_metric_names(analyzer, metrics):

    result = analyzer.calculate_generalization_gap(
        metrics
    )

    assert set(result["metric"]) == set(
        analyzer.METRICS
    )


# =========================================
# Class distribution
# =========================================

def test_class_counts(analyzer, datasets):

    result = analyzer.analyze_class_distribution(
        datasets
    )

    assert (result["normal_count"] == 4).all()

    assert (result["pneumonia_count"] == 4).all()


def test_class_prevalence(analyzer, datasets):

    result = analyzer.analyze_class_distribution(
        datasets
    )

    np.testing.assert_allclose(
        result["normal_prevalence"],
        0.5
    )

    np.testing.assert_allclose(
        result["pneumonia_prevalence"],
        0.5
    )


def test_prevalence_sum(analyzer, datasets):

    result = analyzer.analyze_class_distribution(
        datasets
    )

    np.testing.assert_allclose(
        result["normal_prevalence"]
        + result["pneumonia_prevalence"],
        1.0
    )


def test_class_ratio(analyzer, datasets):

    result = analyzer.analyze_class_distribution(
        datasets
    )

    np.testing.assert_allclose(
        result["positive_negative_ratio"],
        1.0
    )


# =========================================
# Probability distribution
# =========================================

def test_probability_distribution_shape(
    analyzer,
    datasets
):

    result = analyzer.analyze_probability_distribution(
        datasets
    )

    assert len(result) == 6


def test_normal_probability_mean(
    analyzer,
    datasets
):

    result = analyzer.analyze_probability_distribution(
        datasets
    )

    normal = result[
        result["true_label"] == 0
    ]

    np.testing.assert_allclose(
        normal["mean"],
        0.35
    )


def test_pneumonia_probability_mean(
    analyzer,
    datasets
):

    result = analyzer.analyze_probability_distribution(
        datasets
    )

    pneumonia = result[
        result["true_label"] == 1
    ]

    np.testing.assert_allclose(
        pneumonia["mean"],
        0.65
    )


def test_probability_quantiles(
    analyzer,
    datasets
):

    result = analyzer.analyze_probability_distribution(
        datasets
    )

    assert (result["minimum"] <= result["q25"]).all()

    assert (result["q25"] <= result["median"]).all()

    assert (result["median"] <= result["q75"]).all()

    assert (result["q75"] <= result["maximum"]).all()


# =========================================
# Classification errors
# =========================================

def test_error_counts(analyzer, metrics):

    result = analyzer.analyze_errors(metrics)

    assert (result["total_errors"] == 2).all()


def test_error_rate(analyzer, metrics):

    result = analyzer.analyze_errors(metrics)

    np.testing.assert_allclose(
        result["error_rate"],
        0.25
    )


def test_false_positive_rate(analyzer, metrics):

    result = analyzer.analyze_errors(metrics)

    np.testing.assert_allclose(
        result["false_positive_rate"],
        0.25
    )


def test_false_negative_rate(analyzer, metrics):

    result = analyzer.analyze_errors(metrics)

    np.testing.assert_allclose(
        result["false_negative_rate"],
        0.25
    )


def test_misclassified_count(analyzer, datasets):

    result = analyzer.extract_misclassified_samples(
        datasets
    )

    assert len(result) == 6


def test_misclassification_types(analyzer, datasets):

    result = analyzer.extract_misclassified_samples(
        datasets
    )

    assert set(result["error_type"]) == {"FP", "FN"}


def test_misclassified_indices(analyzer, datasets):

    result = analyzer.extract_misclassified_samples(
        datasets
    )

    assert set(result["sample_index"]) == {3, 7}


def test_predicted_class_score(analyzer, datasets):

    result = analyzer.extract_misclassified_samples(
        datasets
    )

    np.testing.assert_allclose(
        result["predicted_class_score"],
        0.8
    )


# =========================================
# End-to-end integration
# =========================================

def test_complete_analysis(analyzer):

    results = analyzer.run()

    assert set(results.keys()) == {
        "generalization_gap",
        "class_distribution",
        "probability_distribution",
        "error_analysis",
        "misclassified_samples"
    }


def test_generated_artifacts(analyzer):

    analyzer.run()

    expected_files = [
        "generalization_gap.csv",
        "class_distribution.csv",
        "probability_distribution.csv",
        "error_analysis.csv",
        "misclassified_samples.csv",
        "generalization_report.json"
    ]

    for filename in expected_files:

        path = analyzer.output_dir / filename

        assert path.is_file()
        assert path.stat().st_size > 0


def test_json_report(analyzer):

    analyzer.run()

    path = (
        analyzer.output_dir
        / "generalization_report.json"
    )

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    assert report["model_name"] == "resnet18"
    assert report["stage"] == "fine_tuned"
    assert report["checkpoint_epoch"] == 4
    assert report["selected_threshold"] == 0.5
    assert report["analysis_type"] == "descriptive"

    assert len(report["generalization_gap"]) == 16
    assert len(report["class_distribution"]) == 3
    assert len(report["probability_distribution"]) == 6
    assert len(report["error_analysis"]) == 3


def test_deterministic_analysis(analyzer):

    first = analyzer.run()

    second = analyzer.run()

    for key in first:

        pd.testing.assert_frame_equal(
            first[key],
            second[key]
        )


def test_source_predictions_unchanged(analyzer):

    original = {
        split: path.read_bytes()

        for split, path
        in analyzer.prediction_paths.items()
    }

    analyzer.run()

    for split, path in analyzer.prediction_paths.items():

        assert path.read_bytes() == original[split]