import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class FinalVisualizer:

    COLORS = {
        "validation": "#2563EB",
        "official_test": "#DC2626",
        "unique_test": "#059669"
    }

    LABELS = {
        "validation": "Validation",
        "official_test": "Official Test",
        "unique_test": "Unique Test"
    }

    METRICS = [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "balanced_accuracy",
        "auc",
        "average_precision"
    ]

    METRIC_LABELS = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "specificity": "Specificity",
        "f1": "F1 Score",
        "balanced_accuracy": "Balanced Accuracy",
        "auc": "ROC-AUC",
        "average_precision": "Average Precision"
    }

    def __init__(self, config):

        self.config = config
        self.logger = config.logger

        self.root_dir = (
            config.project_root
            / config.config["artifacts"]["root_dir"]
        )

        self.final_dir = (
            self.root_dir / "final_evaluation"
        )

        self.bootstrap_dir = (
            self.final_dir / "bootstrap"
        )

        self.analysis_dir = (
            self.final_dir / "generalization"
        )

        self.output_dir = (
            self.final_dir / "plots"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.summary = self.load_json(
            self.final_dir
            / "final_evaluation_summary.json"
        )

        self.model_name = self.summary["model_name"]
        self.stage = self.summary["stage"]

        self.threshold = float(
            self.summary["selected_threshold"]
        )

        self.intervals = self.load_csv(
            self.bootstrap_dir
            / "confidence_intervals.csv"
        )

        self.gaps = self.load_csv(
            self.analysis_dir
            / "generalization_gap.csv"
        )

        self.classes = self.load_csv(
            self.analysis_dir
            / "class_distribution.csv"
        )

        self.errors = self.load_csv(
            self.analysis_dir
            / "error_analysis.csv"
        )

        self.predictions = self.load_predictions()

    @staticmethod
    def load_json(path):

        if not path.is_file():

            raise FileNotFoundError(
                f"Missing JSON file: {path}"
            )

        with path.open(
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    @staticmethod
    def load_csv(path):

        if not path.is_file():

            raise FileNotFoundError(
                f"Missing CSV file: {path}"
            )

        df = pd.read_csv(path)

        if df.empty:

            raise ValueError(
                f"Empty CSV file: {path}"
            )

        return df

    def load_predictions(self):

        paths = {
            "validation": (
                self.root_dir
                / "evaluation"
                / self.model_name
                / self.stage
                / "predictions"
                / "validation_predictions.csv"
            ),
            "official_test": (
                self.final_dir
                / "predictions"
                / "official_test_predictions.csv"
            ),
            "unique_test": (
                self.final_dir
                / "predictions"
                / "unique_test_predictions.csv"
            )
        }

        predictions = {}

        for split, path in paths.items():

            df = self.load_csv(path)

            expected = self.summary[
                f"{split}_metrics"
            ]["total_samples"]

            if len(df) != expected:

                raise ValueError(
                    f"Sample count mismatch: {split}"
                )

            if not df["probability"].between(0, 1).all():

                raise ValueError(
                    f"Invalid probabilities: {split}"
                )

            predictions[split] = df

        return predictions

    def save_plot(self, fig, filename):

        path = self.output_dir / filename

        try:

            fig.savefig(
                path,
                dpi=250,
                bbox_inches="tight",
                facecolor="white"
            )

        finally:

            plt.close(fig)

        self.logger.info(
            f"Plot saved: {path}"
        )

        return path

    def plot_confidence_intervals(self):

        fig, ax = plt.subplots(
            figsize=(12, 7)
        )

        positions = np.arange(
            len(self.METRICS)
        )

        for split, offset in (
            ("official_test", -0.12),
            ("unique_test", 0.12)
        ):

            data = self.intervals[
                self.intervals["split"] == split
            ].set_index("metric").loc[self.METRICS]

            estimates = data["estimate"].to_numpy() * 100

            lower = data["ci_lower"].to_numpy() * 100

            upper = data["ci_upper"].to_numpy() * 100

            y = positions + offset

            ax.hlines(
                y,
                lower,
                upper,
                color=self.COLORS[split],
                linewidth=2
            )

            ax.scatter(
                estimates,
                y,
                color=self.COLORS[split],
                s=55,
                label=self.LABELS[split],
                zorder=3
            )

        ax.set_yticks(
            positions,
            [
                self.METRIC_LABELS[m]
                for m in self.METRICS
            ]
        )

        ax.invert_yaxis()

        ax.set_xlabel("Metric value (%)")

        ax.set_title(
            "Held-Out Performance with 95% Bootstrap Confidence Intervals",
            fontsize=15,
            fontweight="bold"
        )

        ax.grid(
            axis="x",
            alpha=0.25
        )

        ax.legend()

        fig.tight_layout()

        return self.save_plot(
            fig,
            "confidence_intervals.png"
        )

    def plot_generalization_gap(self):

        fig, ax = plt.subplots(
            figsize=(13, 7)
        )

        positions = np.arange(
            len(self.METRICS)
        )

        width = 0.35

        for split, offset in (
            ("official_test", -width / 2),
            ("unique_test", width / 2)
        ):

            data = self.gaps[
                self.gaps["split"] == split
            ].set_index("metric").loc[self.METRICS]

            values = data[
                "gap_percentage_points"
            ].to_numpy()

            bars = ax.bar(
                positions + offset,
                values,
                width,
                color=self.COLORS[split],
                label=self.LABELS[split]
            )

            ax.bar_label(
                bars,
                fmt="%.2f",
                padding=3,
                fontsize=8
            )

        ax.axhline(
            0,
            color="black",
            linewidth=0.8
        )

        ax.set_xticks(
            positions,
            [
                self.METRIC_LABELS[m]
                for m in self.METRICS
            ],
            rotation=25,
            ha="right"
        )

        ax.set_ylabel(
            "Validation − Test (percentage points)"
        )

        ax.set_title(
            "Generalization Gap Across Classification Metrics",
            fontsize=15,
            fontweight="bold"
        )

        ax.grid(axis="y", alpha=0.25)

        ax.legend()

        ax.margins(y=0.15)

        fig.tight_layout()

        return self.save_plot(
            fig,
            "generalization_gap.png"
        )

    def plot_class_distribution(self):

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        data = self.classes.set_index(
            "split"
        ).loc[list(self.LABELS)]

        normal = (
            data["normal_prevalence"].to_numpy() * 100
        )

        pneumonia = (
            data["pneumonia_prevalence"].to_numpy() * 100
        )

        positions = np.arange(len(data))

        ax.bar(
            positions,
            normal,
            color="#2563EB",
            label="Normal"
        )

        ax.bar(
            positions,
            pneumonia,
            bottom=normal,
            color="#F97316",
            label="Pneumonia"
        )

        for i in range(len(data)):

            ax.text(
                i,
                normal[i] / 2,
                f"{normal[i]:.2f}%",
                ha="center",
                va="center",
                color="white",
                fontweight="bold"
            )

            ax.text(
                i,
                normal[i] + pneumonia[i] / 2,
                f"{pneumonia[i]:.2f}%",
                ha="center",
                va="center",
                color="white",
                fontweight="bold"
            )

        ax.set_xticks(
            positions,
            [
                f"{self.LABELS[s]}\n(n={int(data.loc[s, 'total_samples'])})"
                for s in data.index
            ]
        )

        ax.set_ylim(0, 100)

        ax.set_ylabel("Class prevalence (%)")

        ax.set_title(
            "Class Distribution Across Dataset Splits",
            fontsize=15,
            fontweight="bold"
        )

        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.01, 1)
        )

        fig.tight_layout()

        return self.save_plot(
            fig,
            "class_distribution.png"
        )

    def plot_probability_distribution(self):

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(15, 6)
        )

        bins = np.linspace(0, 1, 31)

        for ax, label, title in (
            (axes[0], 0, "Actual Normal Images"),
            (axes[1], 1, "Actual Pneumonia Images")
        ):

            for split, df in self.predictions.items():

                values = df.loc[
                    df["true_label"] == label,
                    "probability"
                ].to_numpy()

                weights = np.full(
                    len(values),
                    100 / len(values)
                )

                ax.hist(
                    values,
                    bins=bins,
                    weights=weights,
                    histtype="step",
                    linewidth=2,
                    color=self.COLORS[split],
                    label=self.LABELS[split]
                )

            ax.axvline(
                self.threshold,
                color="black",
                linestyle="--",
                label=f"Threshold = {self.threshold}"
            )

            ax.set_title(
                title,
                fontweight="bold"
            )

            ax.set_xlabel(
                "Predicted pneumonia score"
            )

            ax.set_ylabel(
                "Images within class (%)"
            )

            ax.set_xlim(0, 1)

            ax.grid(alpha=0.2)

            ax.legend(fontsize=8)

        fig.suptitle(
            "Prediction Score Distribution Across Dataset Splits",
            fontsize=15,
            fontweight="bold"
        )

        fig.tight_layout()

        return self.save_plot(
            fig,
            "probability_distribution.png"
        )

    def plot_confusion_matrices(self):

        fig, axes = plt.subplots(
            1,
            3,
            figsize=(16, 5)
        )

        data = self.errors.set_index("split")

        for ax, split in zip(axes, self.LABELS):

            row = data.loc[split]

            matrix = np.array([
                [row["TN"], row["FP"]],
                [row["FN"], row["TP"]]
            ], dtype=int)

            normalized = (
                matrix
                / matrix.sum(axis=1, keepdims=True)
            )

            ax.imshow(
                normalized,
                cmap="Blues",
                vmin=0,
                vmax=1
            )

            for i in range(2):

                for j in range(2):

                    ax.text(
                        j,
                        i,
                        f"{matrix[i, j]}\n"
                        f"({normalized[i, j] * 100:.2f}%)",
                        ha="center",
                        va="center",
                        fontsize=13,
                        fontweight="bold",
                        color=(
                            "white"
                            if normalized[i, j] > 0.5
                            else "#172554"
                        )
                    )

            ax.set_xticks(
                [0, 1],
                ["Normal", "Pneumonia"]
            )

            ax.set_yticks(
                [0, 1],
                ["Normal", "Pneumonia"]
            )

            ax.set_xlabel("Predicted label")

            ax.set_ylabel("Actual label")

            ax.set_title(
                self.LABELS[split],
                fontweight="bold"
            )

        fig.suptitle(
            "Confusion Matrices — Counts and Row Percentages",
            fontsize=15,
            fontweight="bold"
        )

        fig.tight_layout()

        return self.save_plot(
            fig,
            "confusion_matrices.png"
        )

    def plot_error_rates(self):

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(13, 5)
        )

        data = self.errors.set_index(
            "split"
        ).loc[list(self.LABELS)]

        for ax, metric, title in (
            (
                axes[0],
                "false_positive_rate",
                "False Positive Rate"
            ),
            (
                axes[1],
                "false_negative_rate",
                "False Negative Rate"
            )
        ):

            values = data[metric].to_numpy() * 100

            bars = ax.bar(
                list(self.LABELS.values()),
                values,
                color=list(self.COLORS.values()),
                width=0.6
            )

            ax.bar_label(
                bars,
                fmt="%.3f%%",
                padding=4,
                fontsize=10
            )

            ax.set_title(
                title,
                fontweight="bold"
            )

            ax.set_ylabel("Error rate (%)")

            ax.set_ylim(
                0,
                max(float(values.max()) * 1.25, 0.1)
            )

            ax.grid(axis="y", alpha=0.25)

        fig.suptitle(
            "Classification Error Rates by Split",
            fontsize=15,
            fontweight="bold"
        )

        fig.tight_layout()

        return self.save_plot(
            fig,
            "error_rates.png"
        )

    def plot_bootstrap_distributions(self):

        fig, axes = plt.subplots(
            2,
            4,
            figsize=(19, 10)
        )

        distributions = {
            split: self.load_csv(
                self.bootstrap_dir
                / f"{split}_bootstrap_distribution.csv"
            )
            for split in ("official_test", "unique_test")
        }

        for ax, metric in zip(
            axes.flatten(),
            self.METRICS
        ):

            combined = np.concatenate([
                df[metric].to_numpy() * 100
                for df in distributions.values()
            ])

            bins = np.histogram_bin_edges(
                combined,
                bins=25
            )

            for split, df in distributions.items():

                values = df[metric].to_numpy() * 100

                ax.hist(
                    values,
                    bins=bins,
                    alpha=0.45,
                    color=self.COLORS[split],
                    label=self.LABELS[split]
                )

            ax.set_title(
                self.METRIC_LABELS[metric],
                fontweight="bold"
            )

            ax.set_xlabel("Metric value (%)")

            ax.set_ylabel("Bootstrap frequency")

            ax.grid(alpha=0.2)

        handles, labels = (
            axes[0, 0].get_legend_handles_labels()
        )

        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.95),
            ncol=2
        )

        fig.suptitle(
            "Stratified Bootstrap Distributions",
            fontsize=17,
            fontweight="bold"
        )

        fig.tight_layout(
            rect=[0, 0, 1, 0.90]
        )

        return self.save_plot(
            fig,
            "bootstrap_distributions.png"
        )

    def generate_all(self):

        self.logger.info(
            "Starting final evaluation visualization"
        )

        plots = {
            "confidence_intervals": (
                self.plot_confidence_intervals()
            ),
            "generalization_gap": (
                self.plot_generalization_gap()
            ),
            "class_distribution": (
                self.plot_class_distribution()
            ),
            "probability_distribution": (
                self.plot_probability_distribution()
            ),
            "confusion_matrices": (
                self.plot_confusion_matrices()
            ),
            "error_rates": (
                self.plot_error_rates()
            ),
            "bootstrap_distributions": (
                self.plot_bootstrap_distributions()
            )
        }

        for name, path in plots.items():

            if not path.is_file() or path.stat().st_size == 0:

                raise RuntimeError(
                    f"Failed to generate plot: {name}"
                )

        self.logger.info(
            f"Generated {len(plots)} final evaluation plots"
        )

        return plots