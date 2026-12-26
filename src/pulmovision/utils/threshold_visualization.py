import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from pulmovision.entity.config_entity import (
    ThresholdOptimizationConfig
)

from pulmovision.logger import setup_logger


class ThresholdVisualizer:

    def __init__(
        self,
        config: ThresholdOptimizationConfig
    ):

        self.config = config

        self.logger = setup_logger()

        self.output_dir = (
            self.config.output_dir / "plots"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.table_path = (
            self.config.output_dir
            / "threshold_table.csv"
        )

        self.summary_path = (
            self.config.output_dir
            / "selected_threshold.json"
        )

        self.predictions_path = (
            self.config.predictions_path
        )

        self.validate_files()

        self.table = pd.read_csv(
            self.table_path
        ).sort_values(
            "threshold"
        ).reset_index(drop=True)

        self.predictions = pd.read_csv(
            self.predictions_path
        )

        with open(
            self.summary_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.summary = json.load(file)

        self.selected_threshold = float(
            self.summary["selected_threshold"]
        )

        self.default_threshold = float(
            self.summary["default_threshold"]
        )

        self.minimum_recall = float(
            self.summary["minimum_recall"]
        )

        self.validate_data()

        self.model_title = (
            f"{self.config.model_name.upper()} "
            f"{self.config.stage.replace('_', ' ').title()}"
        )

        sns.set_theme(
            style="whitegrid",
            context="notebook"
        )

    # =========================================
    # Validate Input Files
    # =========================================

    def validate_files(self):

        required_files = [
            self.table_path,
            self.summary_path,
            self.predictions_path
        ]

        for path in required_files:

            if not path.is_file():

                raise FileNotFoundError(
                    f"Required file missing: {path}"
                )

    # =========================================
    # Validate Data
    # =========================================

    def validate_data(self):

        required_columns = [
            "threshold",
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "f2",
            "balanced_accuracy",
            "FP",
            "FN"
        ]

        for column in required_columns:

            if column not in self.table.columns:

                raise ValueError(
                    f"Missing threshold column: {column}"
                )

        if self.table.empty:

            raise ValueError(
                "Threshold table is empty"
            )

        if not np.isfinite(
            self.table[required_columns].to_numpy(
                dtype=float
            )
        ).all():

            raise ValueError(
                "Non-finite threshold values detected"
            )

        if not self.table[
            "threshold"
        ].between(0, 1).all():

            raise ValueError(
                "Invalid threshold values"
            )

        if self.summary["model_name"] != (
            self.config.model_name
        ):

            raise ValueError(
                "Model name mismatch"
            )

        if self.summary["stage"] != self.config.stage:

            raise ValueError(
                "Model stage mismatch"
            )

        if self.summary["optimization_split"] != (
            "validation"
        ):

            raise ValueError(
                "Expected validation optimization results"
            )

        if not np.isclose(
            self.table["threshold"].to_numpy(),
            self.selected_threshold,
            rtol=0,
            atol=1e-12
        ).any():

            raise ValueError(
                "Selected threshold missing from table"
            )

        if not self.predictions[
            "probability"
        ].between(0, 1).all():

            raise ValueError(
                "Invalid prediction probabilities"
            )

        if set(
            self.predictions["true_label"].unique()
        ) != {0, 1}:

            raise ValueError(
                "Both binary classes are required"
            )

    # =========================================
    # Save Figure
    # =========================================

    def save_figure(
        self,
        fig,
        filename
    ):

        path = self.output_dir / filename

        try:

            fig.savefig(
                path,
                dpi=300,
                bbox_inches="tight",
                facecolor="white"
            )

        finally:

            plt.close(fig)

        self.logger.info(
            f"Plot saved: {path}"
        )

        return path

    # =========================================
    # Threshold Reference Lines
    # =========================================

    def add_threshold_lines(
        self,
        ax
    ):

        if np.isclose(
            self.selected_threshold,
            self.default_threshold,
            rtol=0,
            atol=1e-12
        ):

            ax.axvline(
                self.selected_threshold,
                color="#111827",
                linestyle="--",
                linewidth=2,
                label=(
                    "Default = Selected "
                    f"({self.selected_threshold:.4f})"
                )
            )

        else:

            ax.axvline(
                self.default_threshold,
                color="#64748B",
                linestyle="--",
                linewidth=2,
                label=(
                    f"Default "
                    f"({self.default_threshold:.4f})"
                )
            )

            ax.axvline(
                self.selected_threshold,
                color="#DC2626",
                linestyle="--",
                linewidth=2,
                label=(
                    f"Selected "
                    f"({self.selected_threshold:.4f})"
                )
            )

    # =========================================
    # 1. Threshold vs Classification Metrics
    # =========================================

    def plot_threshold_metrics(self):

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(18, 7)
        )

        metrics = {
            "accuracy": ("Accuracy", "#2563EB"),
            "precision": ("Precision", "#9333EA"),
            "recall": ("Recall", "#DC2626"),
            "specificity": ("Specificity", "#059669"),
            "f1": ("F1 Score", "#D97706"),
            "f2": ("F2 Score", "#0891B2"),
            "balanced_accuracy": (
                "Balanced Accuracy",
                "#DB2777"
            )
        }

        for ax in axes:

            for metric, (label, color) in metrics.items():

                ax.step(
                    self.table["threshold"],
                    self.table[metric],
                    where="pre",
                    color=color,
                    linewidth=2,
                    label=label
                )

            self.add_threshold_lines(ax)

            ax.set_xlabel(
                "Classification Threshold"
            )

            ax.set_ylabel("Metric Score")

            ax.set_xlim(0, 1)

            ax.grid(alpha=0.25)

        axes[0].set_ylim(0, 1.02)

        axes[0].set_title(
            "Full Metric Range",
            fontweight="bold"
        )

        axes[1].set_ylim(0.90, 1.005)

        axes[1].set_title(
            "High-Performance Region",
            fontweight="bold"
        )

        handles, labels = (
            axes[0].get_legend_handles_labels()
        )

        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=4,
            fontsize=10
        )

        fig.suptitle(
            f"PulmoVision — Threshold Analysis\n"
            f"{self.model_title}",
            fontsize=19,
            fontweight="bold"
        )

        fig.tight_layout(
            rect=[0, 0.13, 1, 0.90]
        )

        return self.save_figure(
            fig,
            "threshold_metrics.png"
        )

    # =========================================
    # 2. Recall and Specificity Trade-off
    # =========================================

    def plot_recall_specificity(self):

        fig, ax = plt.subplots(
            figsize=(13, 7)
        )

        ax.step(
            self.table["threshold"],
            self.table["recall"],
            where="pre",
            color="#DC2626",
            linewidth=2.5,
            label="Recall"
        )

        ax.step(
            self.table["threshold"],
            self.table["specificity"],
            where="pre",
            color="#059669",
            linewidth=2.5,
            label="Specificity"
        )

        ax.axhline(
            self.minimum_recall,
            color="#2563EB",
            linestyle=":",
            linewidth=2,
            label=(
                f"Minimum Recall "
                f"({self.minimum_recall:.2%})"
            )
        )

        self.add_threshold_lines(ax)

        selected = self.summary[
            "optimized_metrics"
        ]

        ax.scatter(
            self.selected_threshold,
            selected["recall"],
            color="#DC2626",
            edgecolor="black",
            s=110,
            zorder=5
        )

        ax.scatter(
            self.selected_threshold,
            selected["specificity"],
            color="#059669",
            edgecolor="black",
            s=110,
            zorder=5
        )

        ax.set_title(
            "PulmoVision — Recall and Specificity Trade-off",
            fontsize=18,
            fontweight="bold",
            pad=18
        )

        ax.set_xlabel(
            "Classification Threshold"
        )

        ax.set_ylabel("Score")

        ax.set_xlim(0, 1)

        ax.set_ylim(0, 1.03)

        ax.legend(
            loc="lower center",
            fontsize=11
        )

        ax.grid(alpha=0.3)

        fig.tight_layout()

        return self.save_figure(
            fig,
            "recall_specificity_tradeoff.png"
        )

    # =========================================
    # 3. Classification Error Analysis
    # =========================================

    def plot_classification_errors(self):

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(17, 7)
        )

        for ax in axes:

            ax.step(
                self.table["threshold"],
                self.table["FP"],
                where="pre",
                color="#2563EB",
                linewidth=2.5,
                label="False Positives"
            )

            ax.step(
                self.table["threshold"],
                self.table["FN"],
                where="pre",
                color="#DC2626",
                linewidth=2.5,
                label="False Negatives"
            )

            ax.step(
                self.table["threshold"],
                self.table["FP"] + self.table["FN"],
                where="pre",
                color="#9333EA",
                linewidth=2,
                linestyle="--",
                label="Total Errors"
            )

            self.add_threshold_lines(ax)

            ax.set_xlabel(
                "Classification Threshold"
            )

            ax.set_ylabel(
                "Number of Misclassified Images"
            )

            ax.set_xlim(0, 1)

            ax.grid(alpha=0.3)

            ax.legend(fontsize=10)

        axes[0].set_title(
            "Full Error Range",
            fontweight="bold"
        )

        axes[0].set_ylim(bottom=0)

        axes[1].set_title(
            "Low-Error Region",
            fontweight="bold"
        )

        axes[1].set_ylim(0, 30)

        fig.suptitle(
            "PulmoVision — Classification Errors "
            "Across Thresholds",
            fontsize=19,
            fontweight="bold"
        )

        fig.tight_layout(
            rect=[0, 0, 1, 0.94]
        )

        return self.save_figure(
            fig,
            "threshold_classification_errors.png"
        )

    # =========================================
    # 4. Probability Distribution
    # =========================================

    def plot_probability_distribution(self):

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(17, 7)
        )

        normal = self.predictions.loc[
            self.predictions["true_label"] == 0,
            "probability"
        ]

        pneumonia = self.predictions.loc[
            self.predictions["true_label"] == 1,
            "probability"
        ]

        bins = np.linspace(
            0,
            1,
            51
        )

        for ax in axes:

            ax.hist(
                normal,
                bins=bins,
                color="#2563EB",
                alpha=0.7,
                edgecolor="white",
                label=f"Normal (n={len(normal)})"
            )

            ax.hist(
                pneumonia,
                bins=bins,
                color="#DC2626",
                alpha=0.7,
                edgecolor="white",
                label=f"Pneumonia (n={len(pneumonia)})"
            )

            self.add_threshold_lines(ax)

            ax.set_xlabel(
                "Predicted Pneumonia Score"
            )

            ax.set_ylabel("Number of Images")

            ax.set_xlim(0, 1)

            ax.legend(fontsize=10)

            ax.grid(alpha=0.25)

        axes[0].set_title(
            "Linear Frequency Scale",
            fontweight="bold"
        )

        axes[1].set_yscale("log")

        axes[1].set_ylim(bottom=0.8)

        axes[1].set_title(
            "Logarithmic Frequency Scale",
            fontweight="bold"
        )

        fig.suptitle(
            "PulmoVision — Validation Score Distribution",
            fontsize=19,
            fontweight="bold"
        )

        fig.tight_layout(
            rect=[0, 0, 1, 0.94]
        )

        return self.save_figure(
            fig,
            "probability_distribution.png"
        )

    # =========================================
    # Generate All Visualizations
    # =========================================

    def generate_all(self):

        self.logger.info(
            "Starting threshold visualization"
        )

        plots = {

            "threshold_metrics": (
                self.plot_threshold_metrics()
            ),

            "recall_specificity": (
                self.plot_recall_specificity()
            ),

            "classification_errors": (
                self.plot_classification_errors()
            ),

            "probability_distribution": (
                self.plot_probability_distribution()
            )
        }

        self.logger.info(
            f"Generated {len(plots)} threshold plots"
        )

        return plots