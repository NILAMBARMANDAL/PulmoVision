import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix
)

from pulmovision.config.configuration import (
    ConfigurationManager
)

from pulmovision.logger import setup_logger


class EvaluationVisualizer:

    def __init__(
        self,
        config: ConfigurationManager
    ):

        self.config = config

        self.logger = setup_logger()

        artifacts = config.config["artifacts"]

        self.evaluation_dir = (
            config.project_root
            / artifacts["root_dir"]
            / "evaluation"
        )

        self.metrics_dir = (
            config.project_root
            / artifacts["metrics_dir"]
        )

        self.plots_dir = (
            config.project_root
            / artifacts["plots_dir"]
            / "evaluation"
        )

        self.plots_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.comparison_path = (
            self.evaluation_dir
            / "comparison"
            / "model_comparison.csv"
        )

        if not self.comparison_path.is_file():

            raise FileNotFoundError(
                f"Comparison CSV missing: "
                f"{self.comparison_path}"
            )

        self.comparison = pd.read_csv(
            self.comparison_path
        )

        self.names = {
            ("resnet18", "frozen"):
                "ResNet18 Frozen",

            ("resnet18", "fine_tuned"):
                "ResNet18 Fine-tuned",

            ("densenet121", "frozen"):
                "DenseNet121 Frozen",

            ("densenet121", "fine_tuned"):
                "DenseNet121 Fine-tuned"
        }

        self.colors = [
            "#2563EB",
            "#059669",
            "#F59E0B",
            "#9333EA"
        ]

        self.comparison["display_name"] = [

            self.names[
                (row.model_name, row.stage)
            ]

            for row in self.comparison.itertuples()
        ]

        if (
            len(self.comparison) != 4
            or self.comparison["display_name"].nunique() != 4
        ):

            raise ValueError(
                "Expected four distinct model experiments"
            )

        sns.set_theme(
            style="whitegrid",
            context="notebook"
        )

    # =========================================
    # Save Figure
    # =========================================

    def save_figure(
        self,
        fig,
        filename
    ):

        path = self.plots_dir / filename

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
    # Load Predictions
    # =========================================

    def load_predictions(
        self,
        model_name,
        stage
    ):

        path = (
            self.evaluation_dir
            / model_name
            / stage
            / "predictions"
            / "validation_predictions.csv"
        )

        if not path.is_file():

            raise FileNotFoundError(
                f"Predictions missing: {path}"
            )

        predictions = pd.read_csv(path)

        required_columns = [
            "true_label",
            "predicted_label",
            "probability",
            "sample_index"
        ]

        for column in required_columns:

            if column not in predictions.columns:

                raise ValueError(
                    f"Missing prediction column: {column}"
                )

        if not predictions[
            "probability"
        ].between(0, 1).all():

            raise ValueError(
                "Invalid prediction probabilities"
            )

        return predictions

    # =========================================
    # Load Training History
    # =========================================

    def load_history(
        self,
        model_name,
        stage
    ):

        path = (
            self.metrics_dir
            / model_name
            / stage
            / "training_history.csv"
        )

        if not path.is_file():

            raise FileNotFoundError(
                f"Training history missing: {path}"
            )

        return pd.read_csv(path)

    # =========================================
    # 1. Performance Heatmap
    # =========================================

    def plot_heatmap(self):

        metrics = [
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "balanced_accuracy",
            "auc",
            "average_precision"
        ]

        display_metrics = [
            "Accuracy",
            "Precision",
            "Recall",
            "Specificity",
            "F1 Score",
            "Balanced Accuracy",
            "ROC-AUC",
            "Average Precision"
        ]

        heatmap_df = (
            self.comparison
            .set_index("display_name")[metrics]
            .copy()
        )

        heatmap_df.columns = display_metrics

        fig, ax = plt.subplots(
            figsize=(17, 6)
        )

        sns.heatmap(
            heatmap_df,
            annot=True,
            fmt=".4f",
            cmap="YlGnBu",
            vmin=min(
                0.94,
                float(heatmap_df.min().min())
            ),
            vmax=1.0,
            linewidths=1.5,
            linecolor="white",
            annot_kws={
                "size": 12,
                "weight": "bold"
            },
            cbar_kws={
                "label": "Validation Score"
            },
            ax=ax
        )

        ax.set_title(
            "PulmoVision — Validation Performance Comparison",
            fontsize=19,
            fontweight="bold",
            pad=22
        )

        ax.set_xlabel("Evaluation Metrics")

        ax.set_ylabel("Model Architecture")

        plt.setp(
            ax.get_xticklabels(),
            rotation=25,
            ha="right"
        )

        plt.setp(
            ax.get_yticklabels(),
            rotation=0
        )

        fig.tight_layout()

        return self.save_figure(
            fig,
            "performance_heatmap.png"
        )

    # =========================================
    # 2. Confusion Matrices
    # =========================================

    def plot_confusion_matrices(self):

        fig, axes = plt.subplots(
            2,
            2,
            figsize=(13, 11)
        )

        axes = axes.flatten()

        for ax, row in zip(
            axes,
            self.comparison.itertuples()
        ):

            predictions = self.load_predictions(
                row.model_name,
                row.stage
            )

            matrix = confusion_matrix(
                predictions["true_label"],
                predictions["predicted_label"],
                labels=[0, 1]
            )

            annotations = np.array([
                [
                    f"TN\n{matrix[0, 0]}",
                    f"FP\n{matrix[0, 1]}"
                ],
                [
                    f"FN\n{matrix[1, 0]}",
                    f"TP\n{matrix[1, 1]}"
                ]
            ])

            sns.heatmap(
                matrix,
                annot=annotations,
                fmt="",
                cmap="Blues",
                cbar=False,
                square=True,
                vmin=0,
                vmax=self.comparison[
                    "total_samples"
                ].max(),
                linewidths=2,
                linecolor="white",
                xticklabels=[
                    "Normal",
                    "Pneumonia"
                ],
                yticklabels=[
                    "Normal",
                    "Pneumonia"
                ],
                annot_kws={
                    "size": 16,
                    "weight": "bold"
                },
                ax=ax
            )

            ax.set_title(
                row.display_name,
                fontsize=14,
                fontweight="bold",
                pad=12
            )

            ax.set_xlabel("Predicted Class")

            ax.set_ylabel("Actual Class")

            ax.tick_params(
                axis="y",
                rotation=0
            )

        fig.suptitle(
            "PulmoVision — Validation Confusion Matrices",
            fontsize=20,
            fontweight="bold"
        )

        fig.tight_layout(
            rect=[0, 0, 1, 0.95]
        )

        return self.save_figure(
            fig,
            "confusion_matrices.png"
        )

    # =========================================
    # 3. ROC Curves
    # =========================================

    def plot_roc_curves(self):

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(16, 7)
        )

        for row, color in zip(
            self.comparison.itertuples(),
            self.colors
        ):

            predictions = self.load_predictions(
                row.model_name,
                row.stage
            )

            y_true = predictions["true_label"]

            y_prob = predictions["probability"]

            fpr, tpr, _ = roc_curve(
                y_true,
                y_prob
            )

            auc = roc_auc_score(
                y_true,
                y_prob
            )

            for ax in axes:

                ax.plot(
                    fpr,
                    tpr,
                    color=color,
                    linewidth=2.5,
                    label=(
                        f"{row.display_name} "
                        f"(AUC={auc:.4f})"
                    )
                )

        axes[0].plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray",
            label="Random classifier"
        )

        axes[0].set_xlim(0, 1)

        axes[0].set_ylim(0, 1.02)

        axes[0].set_title(
            "Full ROC Curve",
            fontweight="bold"
        )

        axes[1].set_xlim(0, 0.15)

        axes[1].set_ylim(0.85, 1.005)

        axes[1].set_title(
            "Zoomed ROC Curve",
            fontweight="bold"
        )

        for ax in axes:

            ax.set_xlabel(
                "False Positive Rate"
            )

            ax.set_ylabel(
                "True Positive Rate"
            )

            ax.legend(
                loc="lower right",
                fontsize=9
            )

            ax.grid(
                alpha=0.3
            )

        fig.suptitle(
            "PulmoVision — Validation ROC Curves",
            fontsize=19,
            fontweight="bold"
        )

        fig.tight_layout(
            rect=[0, 0, 1, 0.94]
        )

        return self.save_figure(
            fig,
            "roc_curves.png"
        )

    # =========================================
    # 4. Precision-Recall Curves
    # =========================================

    def plot_pr_curves(self):

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(16, 7)
        )

        baseline = None

        for row, color in zip(
            self.comparison.itertuples(),
            self.colors
        ):

            predictions = self.load_predictions(
                row.model_name,
                row.stage
            )

            y_true = predictions["true_label"]

            y_prob = predictions["probability"]

            precision, recall, _ = (
                precision_recall_curve(
                    y_true,
                    y_prob
                )
            )

            ap = average_precision_score(
                y_true,
                y_prob
            )

            baseline = y_true.mean()

            for ax in axes:

                ax.step(
                    recall,
                    precision,
                    where="post",
                    color=color,
                    linewidth=2.5,
                    label=(
                        f"{row.display_name} "
                        f"(AP={ap:.4f})"
                    )
                )

        axes[0].axhline(
            baseline,
            color="gray",
            linestyle="--",
            label=f"Baseline={baseline:.4f}"
        )

        axes[0].set_xlim(0, 1)

        axes[0].set_ylim(0, 1.02)

        axes[0].set_title(
            "Full Precision-Recall Curve",
            fontweight="bold"
        )

        axes[1].set_xlim(0.85, 1.005)

        axes[1].set_ylim(0.90, 1.005)

        axes[1].set_title(
            "Zoomed Precision-Recall Curve",
            fontweight="bold"
        )

        for ax in axes:

            ax.set_xlabel("Recall")

            ax.set_ylabel("Precision")

            ax.legend(
                loc="lower left",
                fontsize=9
            )

            ax.grid(alpha=0.3)

        fig.suptitle(
            "PulmoVision — Validation Precision-Recall Curves",
            fontsize=19,
            fontweight="bold"
        )

        fig.tight_layout(
            rect=[0, 0, 1, 0.94]
        )

        return self.save_figure(
            fig,
            "precision_recall_curves.png"
        )

    # =========================================
    # Training Curves
    # =========================================

    def plot_training_curves(
        self,
        metric
    ):

        if metric not in ("loss", "accuracy"):

            raise ValueError(
                "Metric must be loss or accuracy"
            )

        fig, axes = plt.subplots(
            2,
            2,
            figsize=(15, 10)
        )

        axes = axes.flatten()

        for ax, row in zip(
            axes,
            self.comparison.itertuples()
        ):

            history = self.load_history(
                row.model_name,
                row.stage
            )

            ax.plot(
                history["epoch"],
                history[f"train_{metric}"],
                color="#2563EB",
                marker="o",
                linewidth=2,
                label="Training"
            )

            ax.plot(
                history["epoch"],
                history[f"val_{metric}"],
                color="#DC2626",
                marker="s",
                linewidth=2,
                label="Validation"
            )

            ax.axvline(
                x=row.best_epoch,
                color="#059669",
                linestyle="--",
                linewidth=1.8,
                label=(
                    f"Best checkpoint "
                    f"(Epoch {row.best_epoch})"
                )
            )

            ax.set_title(
                row.display_name,
                fontsize=14,
                fontweight="bold"
            )

            ax.set_xlabel("Epoch")

            ax.set_ylabel(metric.capitalize())

            ax.set_xticks(
                history["epoch"]
            )

            ax.legend(fontsize=9)

            ax.grid(alpha=0.3)

        fig.suptitle(
            f"PulmoVision — Training and Validation "
            f"{metric.capitalize()}",
            fontsize=19,
            fontweight="bold"
        )

        fig.tight_layout(
            rect=[0, 0, 1, 0.95]
        )

        return self.save_figure(
            fig,
            f"training_{metric}_curves.png"
        )

    # =========================================
    # 7. Classification Errors
    # =========================================

    def plot_classification_errors(self):

        fig, ax = plt.subplots(
            figsize=(13, 7)
        )

        x = np.arange(
            len(self.comparison)
        )

        fp = self.comparison["FP"].to_numpy()

        fn = self.comparison["FN"].to_numpy()

        bars_fp = ax.bar(
            x,
            fp,
            width=0.55,
            color="#2563EB",
            label="False Positives"
        )

        bars_fn = ax.bar(
            x,
            fn,
            width=0.55,
            bottom=fp,
            color="#DC2626",
            label="False Negatives"
        )

        ax.bar_label(
            bars_fp,
            label_type="center",
            color="white",
            fontweight="bold",
            fontsize=13
        )

        ax.bar_label(
            bars_fn,
            label_type="center",
            color="white",
            fontweight="bold",
            fontsize=13
        )

        for index, total in enumerate(fp + fn):

            ax.text(
                index,
                total + 0.35,
                f"Total: {total}",
                ha="center",
                fontweight="bold",
                fontsize=12
            )

        ax.set_xticks(x)

        ax.set_xticklabels(
            self.comparison["display_name"],
            rotation=15,
            ha="right"
        )

        ax.set_ylabel(
            "Number of Misclassified Images"
        )

        ax.set_ylim(
            0,
            max(1, (fp + fn).max()) * 1.2
        )

        ax.set_title(
            "PulmoVision — Validation Classification Errors",
            fontsize=18,
            fontweight="bold",
            pad=20
        )

        ax.legend()

        ax.grid(
            axis="y",
            alpha=0.25
        )

        ax.grid(
            axis="x",
            visible=False
        )

        fig.tight_layout()

        return self.save_figure(
            fig,
            "classification_errors.png"
        )

    # =========================================
    # Generate All Visualizations
    # =========================================

    def generate_all(self):

        self.logger.info(
            "Starting evaluation visualization"
        )

        plots = {

            "heatmap":
                self.plot_heatmap(),

            "confusion_matrices":
                self.plot_confusion_matrices(),

            "roc_curves":
                self.plot_roc_curves(),

            "precision_recall_curves":
                self.plot_pr_curves(),

            "loss_curves":
                self.plot_training_curves("loss"),

            "accuracy_curves":
                self.plot_training_curves("accuracy"),

            "classification_errors":
                self.plot_classification_errors()
        }

        self.logger.info(
            f"Generated {len(plots)} evaluation plots"
        )

        return plots