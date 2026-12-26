import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from PIL import Image

from pulmovision.utils.final_visualization import (
    FinalVisualizer
)

import matplotlib.pyplot as plt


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
def artifacts(config):

    root = (
        config.project_root
        / config.config["artifacts"]["root_dir"]
    )

    final_dir = root / "final_evaluation"

    bootstrap_dir = final_dir / "bootstrap"

    analysis_dir = final_dir / "generalization"

    predictions_dir = final_dir / "predictions"

    validation_dir = (
        root
        / "evaluation"
        / "resnet18"
        / "fine_tuned"
        / "predictions"
    )

    for directory in (
        bootstrap_dir,
        analysis_dir,
        predictions_dir,
        validation_dir
    ):

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    summary = {
        "model_name": "resnet18",
        "stage": "fine_tuned",
        "checkpoint_epoch": 4,
        "selected_threshold": 0.5,
        "selection_split": "validation",
        "validation_metrics": {
            "total_samples": 8
        },
        "official_test_metrics": {
            "total_samples": 8
        },
        "unique_test_metrics": {
            "total_samples": 8
        }
    }

    summary_path = (
        final_dir
        / "final_evaluation_summary.json"
    )

    summary_path.write_text(
        json.dumps(summary),
        encoding="utf-8"
    )

    labels = np.array([
        0, 0, 0, 0,
        1, 1, 1, 1
    ])

    probabilities = np.array([
        0.1, 0.2, 0.3, 0.8,
        0.9, 0.8, 0.7, 0.2
    ])

    predicted = (
        probabilities >= 0.5
    ).astype(int)

    predictions = pd.DataFrame({
        "sample_index": np.arange(8),
        "true_label": labels,
        "predicted_label": predicted,
        "probability": probabilities,
        "logit": np.log(
            probabilities / (1 - probabilities)
        ),
        "correct": labels == predicted
    })

    predictions.to_csv(
        validation_dir
        / "validation_predictions.csv",
        index=False
    )

    for split in (
        "official_test",
        "unique_test"
    ):

        predictions.to_csv(
            predictions_dir
            / f"{split}_predictions.csv",
            index=False
        )

    interval_rows = []
    gap_rows = []

    rng = np.random.default_rng(42)

    for split in (
        "official_test",
        "unique_test"
    ):

        distribution = {}

        for metric in FinalVisualizer.METRICS:

            values = rng.uniform(
                0.70,
                0.80,
                size=100
            )

            distribution[metric] = values

            lower, upper = np.percentile(
                values,
                [2.5, 97.5]
            )

            interval_rows.append({
                "split": split,
                "metric": metric,
                "estimate": 0.75,
                "bootstrap_mean": np.mean(values),
                "standard_error": np.std(
                    values,
                    ddof=1
                ),
                "ci_lower": lower,
                "ci_upper": upper,
                "ci_width": upper - lower,
                "confidence_level": 0.95,
                "iterations": 100
            })

            gap_rows.append({
                "split": split,
                "metric": metric,
                "validation": 0.80,
                "test": 0.75,
                "gap": 0.05,
                "gap_percentage_points": 5.0
            })

        pd.DataFrame(distribution).to_csv(
            bootstrap_dir
            / f"{split}_bootstrap_distribution.csv",
            index=False
        )

    pd.DataFrame(interval_rows).to_csv(
        bootstrap_dir
        / "confidence_intervals.csv",
        index=False
    )

    pd.DataFrame(gap_rows).to_csv(
        analysis_dir
        / "generalization_gap.csv",
        index=False
    )

    class_rows = []
    error_rows = []

    for split in (
        "validation",
        "official_test",
        "unique_test"
    ):

        class_rows.append({
            "split": split,
            "total_samples": 8,
            "normal_count": 4,
            "pneumonia_count": 4,
            "normal_prevalence": 0.5,
            "pneumonia_prevalence": 0.5,
            "positive_negative_ratio": 1.0
        })

        error_rows.append({
            "split": split,
            "TP": 3,
            "TN": 3,
            "FP": 1,
            "FN": 1,
            "total_errors": 2,
            "error_rate": 0.25,
            "false_positive_rate": 0.25,
            "false_negative_rate": 0.25
        })

    pd.DataFrame(class_rows).to_csv(
        analysis_dir / "class_distribution.csv",
        index=False
    )

    pd.DataFrame(error_rows).to_csv(
        analysis_dir / "error_analysis.csv",
        index=False
    )

    return final_dir


@pytest.fixture
def visualizer(config, artifacts):

    return FinalVisualizer(config)


@pytest.fixture(autouse=True)
def cleanup_figures():

    yield

    plt.close("all")


# =========================================
# Initialization
# =========================================

def test_initialization(visualizer):

    assert visualizer.model_name == "resnet18"
    assert visualizer.stage == "fine_tuned"
    assert visualizer.threshold == 0.5


def test_output_directory_created(visualizer):

    assert visualizer.output_dir.is_dir()


def test_output_directory_name(visualizer):

    assert visualizer.output_dir.name == "plots"


def test_metrics_count(visualizer):

    assert len(visualizer.METRICS) == 8


def test_metric_labels(visualizer):

    assert set(visualizer.METRICS) == set(
        visualizer.METRIC_LABELS
    )


def test_prediction_splits(visualizer):

    assert set(visualizer.predictions) == {
        "validation",
        "official_test",
        "unique_test"
    }


def test_prediction_sample_counts(visualizer):

    for df in visualizer.predictions.values():

        assert len(df) == 8


def test_confidence_interval_count(visualizer):

    assert len(visualizer.intervals) == 16


def test_generalization_gap_count(visualizer):

    assert len(visualizer.gaps) == 16


def test_class_distribution_count(visualizer):

    assert len(visualizer.classes) == 3


def test_error_analysis_count(visualizer):

    assert len(visualizer.errors) == 3


# =========================================
# Missing and corrupted artifacts
# =========================================

def test_missing_summary(config, artifacts):

    path = (
        artifacts
        / "final_evaluation_summary.json"
    )

    path.unlink()

    with pytest.raises(FileNotFoundError):

        FinalVisualizer(config)


def test_invalid_json(config, artifacts):

    path = (
        artifacts
        / "final_evaluation_summary.json"
    )

    path.write_text(
        "{invalid json}",
        encoding="utf-8"
    )

    with pytest.raises(json.JSONDecodeError):

        FinalVisualizer(config)


@pytest.mark.parametrize(
    "relative_path",
    [
        "bootstrap/confidence_intervals.csv",
        "generalization/generalization_gap.csv",
        "generalization/class_distribution.csv",
        "generalization/error_analysis.csv",
        "predictions/official_test_predictions.csv",
        "predictions/unique_test_predictions.csv"
    ]
)
def test_missing_csv(
    config,
    artifacts,
    relative_path
):

    path = artifacts / relative_path

    path.unlink()

    with pytest.raises(FileNotFoundError):

        FinalVisualizer(config)


def test_missing_validation_predictions(
    config,
    artifacts
):

    path = (
        artifacts.parent
        / "evaluation"
        / "resnet18"
        / "fine_tuned"
        / "predictions"
        / "validation_predictions.csv"
    )

    path.unlink()

    with pytest.raises(FileNotFoundError):

        FinalVisualizer(config)


def test_empty_csv(config, artifacts):

    path = (
        artifacts
        / "bootstrap"
        / "confidence_intervals.csv"
    )

    pd.DataFrame(
        columns=["metric", "estimate"]
    ).to_csv(
        path,
        index=False
    )

    with pytest.raises(ValueError):

        FinalVisualizer(config)


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, np.inf, np.nan]
)
def test_invalid_probabilities(
    config,
    artifacts,
    value
):

    path = (
        artifacts
        / "predictions"
        / "official_test_predictions.csv"
    )

    df = pd.read_csv(path)

    df.loc[0, "probability"] = value

    df.to_csv(
        path,
        index=False
    )

    with pytest.raises(ValueError):

        FinalVisualizer(config)


def test_sample_count_mismatch(config, artifacts):

    path = (
        artifacts
        / "predictions"
        / "official_test_predictions.csv"
    )

    df = pd.read_csv(path)

    df.iloc[:-1].to_csv(
        path,
        index=False
    )

    with pytest.raises(ValueError):

        FinalVisualizer(config)


# =========================================
# Individual visualization tests
# =========================================

@pytest.mark.parametrize(
    "method,filename",
    [
        (
            "plot_confidence_intervals",
            "confidence_intervals.png"
        ),
        (
            "plot_generalization_gap",
            "generalization_gap.png"
        ),
        (
            "plot_class_distribution",
            "class_distribution.png"
        ),
        (
            "plot_probability_distribution",
            "probability_distribution.png"
        ),
        (
            "plot_confusion_matrices",
            "confusion_matrices.png"
        ),
        (
            "plot_error_rates",
            "error_rates.png"
        ),
        (
            "plot_bootstrap_distributions",
            "bootstrap_distributions.png"
        )
    ]
)
def test_individual_plot_generation(
    visualizer,
    method,
    filename
):

    plot_function = getattr(
        visualizer,
        method
    )

    path = plot_function()

    assert path.is_file()

    assert path.name == filename

    assert path.parent == visualizer.output_dir

    assert path.stat().st_size > 0

    with Image.open(path) as image:

        assert image.format == "PNG"

        assert image.width > 0
        assert image.height > 0

        image.verify()

    assert len(plt.get_fignums()) == 0


# =========================================
# Plot content verification
# =========================================

def test_confusion_matrix_values(
    visualizer,
    monkeypatch
):

    captured = {}

    def capture_plot(fig, filename):

        captured["figure"] = fig

        return visualizer.output_dir / filename

    monkeypatch.setattr(
        visualizer,
        "save_plot",
        capture_plot
    )

    visualizer.plot_confusion_matrices()

    fig = captured["figure"]

    assert len(fig.axes) == 3

    expected = np.array([
        [0.75, 0.25],
        [0.25, 0.75]
    ])

    for ax in fig.axes:

        actual = ax.images[0].get_array()

        np.testing.assert_allclose(
            actual,
            expected
        )


def test_generalization_gap_values(
    visualizer,
    monkeypatch
):

    captured = {}

    def capture_plot(fig, filename):

        captured["figure"] = fig

        return visualizer.output_dir / filename

    monkeypatch.setattr(
        visualizer,
        "save_plot",
        capture_plot
    )

    visualizer.plot_generalization_gap()

    ax = captured["figure"].axes[0]

    heights = [
        bar.get_height()
        for bar in ax.patches
    ]

    assert len(heights) == 16

    np.testing.assert_allclose(
        heights,
        5.0
    )


def test_error_rate_values(
    visualizer,
    monkeypatch
):

    captured = {}

    def capture_plot(fig, filename):

        captured["figure"] = fig

        return visualizer.output_dir / filename

    monkeypatch.setattr(
        visualizer,
        "save_plot",
        capture_plot
    )

    visualizer.plot_error_rates()

    fig = captured["figure"]

    assert len(fig.axes) == 2

    for ax in fig.axes:

        heights = [
            bar.get_height()
            for bar in ax.patches
        ]

        np.testing.assert_allclose(
            heights,
            25.0
        )


def test_class_distribution_values(
    visualizer,
    monkeypatch
):

    captured = {}

    def capture_plot(fig, filename):

        captured["figure"] = fig

        return visualizer.output_dir / filename

    monkeypatch.setattr(
        visualizer,
        "save_plot",
        capture_plot
    )

    visualizer.plot_class_distribution()

    ax = captured["figure"].axes[0]

    heights = [
        bar.get_height()
        for bar in ax.patches
    ]

    assert len(heights) == 6

    np.testing.assert_allclose(
        heights,
        50.0
    )


def test_probability_threshold_line(
    visualizer,
    monkeypatch
):

    captured = {}

    def capture_plot(fig, filename):

        captured["figure"] = fig

        return visualizer.output_dir / filename

    monkeypatch.setattr(
        visualizer,
        "save_plot",
        capture_plot
    )

    visualizer.plot_probability_distribution()

    fig = captured["figure"]

    assert len(fig.axes) == 2

    for ax in fig.axes:

        threshold_lines = [
            line
            for line in ax.lines
            if np.allclose(
                line.get_xdata(),
                visualizer.threshold
            )
        ]

        assert len(threshold_lines) == 1


def test_bootstrap_subplot_count(
    visualizer,
    monkeypatch
):

    captured = {}

    def capture_plot(fig, filename):

        captured["figure"] = fig

        return visualizer.output_dir / filename

    monkeypatch.setattr(
        visualizer,
        "save_plot",
        capture_plot
    )

    visualizer.plot_bootstrap_distributions()

    fig = captured["figure"]

    assert len(fig.axes) == 8


# =========================================
# Resource management
# =========================================

def test_save_plot_closes_figure(visualizer):

    fig, ax = plt.subplots()

    ax.plot([1, 2], [3, 4])

    figure_number = fig.number

    visualizer.save_plot(
        fig,
        "temporary_test.png"
    )

    assert not plt.fignum_exists(
        figure_number
    )


def test_failed_save_closes_figure(
    visualizer,
    monkeypatch
):

    fig, _ = plt.subplots()

    figure_number = fig.number

    monkeypatch.setattr(
        fig,
        "savefig",
        MagicMock(
            side_effect=OSError("Simulated save failure")
        )
    )

    with pytest.raises(OSError):

        visualizer.save_plot(
            fig,
            "failure.png"
        )

    assert not plt.fignum_exists(
        figure_number
    )


@pytest.mark.parametrize(
    "split",
    ["official_test", "unique_test"]
)
def test_missing_bootstrap_distribution(
    visualizer,
    split
):

    path = (
        visualizer.bootstrap_dir
        / f"{split}_bootstrap_distribution.csv"
    )

    path.unlink()

    with pytest.raises(FileNotFoundError):

        visualizer.plot_bootstrap_distributions()


# =========================================
# End-to-end visualization
# =========================================

def test_generate_all(visualizer):

    plots = visualizer.generate_all()

    assert len(plots) == 7

    assert set(plots.keys()) == {
        "confidence_intervals",
        "generalization_gap",
        "class_distribution",
        "probability_distribution",
        "confusion_matrices",
        "error_rates",
        "bootstrap_distributions"
    }

    for path in plots.values():

        assert path.is_file()

        assert path.stat().st_size > 0

    assert len(plt.get_fignums()) == 0


def test_source_data_unchanged(
    visualizer,
    monkeypatch
):

    original = {
        path: path.read_bytes()

        for path in visualizer.root_dir.rglob("*")

        if path.is_file()
    }

    def lightweight_save(fig, filename):

        path = visualizer.output_dir / filename

        try:

            fig.savefig(
                path,
                dpi=30
            )

        finally:

            plt.close(fig)

        return path

    monkeypatch.setattr(
        visualizer,
        "save_plot",
        lightweight_save
    )

    visualizer.generate_all()

    for path, content in original.items():

        assert path.read_bytes() == content


def test_missing_generated_plot(
    visualizer,
    monkeypatch
):

    def fake_save(fig, filename):

        plt.close(fig)

        return visualizer.output_dir / filename

    monkeypatch.setattr(
        visualizer,
        "save_plot",
        fake_save
    )

    with pytest.raises(RuntimeError):

        visualizer.generate_all()