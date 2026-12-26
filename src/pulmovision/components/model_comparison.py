import gc
import json
from pathlib import Path

import pandas as pd
import torch

from pulmovision.components.model_evaluation import (
    ModelEvaluation
)

from pulmovision.config.configuration import (
    ConfigurationManager
)

from pulmovision.logger import setup_logger


class ModelComparison:

    def __init__(
        self,
        config: ConfigurationManager,
        device
    ):

        self.config = config

        self.device = torch.device(device)

        self.logger = setup_logger()

        self.models = config.get_models()

        self.stages = (
            "frozen",
            "fine_tuned"
        )

        self.comparison_dir = (
            config.project_root
            / config.config["artifacts"]["root_dir"]
            / "evaluation"
            / "comparison"
        )

        self.comparison_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # =========================================
    # Verify Available Checkpoints
    # =========================================

    def verify_checkpoints(self):

        missing_checkpoints = []

        for model_name in self.models:

            for stage in self.stages:

                evaluation_config = (
                    self.config.get_model_evaluation_config(
                        model_name,
                        stage
                    )
                )

                checkpoint_path = (
                    evaluation_config.checkpoint_path
                )

                if not checkpoint_path.is_file():

                    missing_checkpoints.append(
                        str(checkpoint_path)
                    )

        if missing_checkpoints:

            raise FileNotFoundError(
                "Missing model checkpoints:\n"
                + "\n".join(missing_checkpoints)
            )

        self.logger.info(
            "All model checkpoints verified"
        )

    # =========================================
    # Evaluate Individual Model
    # =========================================

    def evaluate_model(
        self,
        model_name,
        stage,
        val_loader
    ):

        evaluation_config = (
            self.config.get_model_evaluation_config(
                model_name,
                stage
            )
        )

        evaluator = ModelEvaluation(
            config=evaluation_config,
            device=self.device
        )

        try:

            artifact = evaluator.evaluate(
                data_loader=val_loader,
                split="validation"
            )

            return artifact

        finally:

            del evaluator

            gc.collect()

            if self.device.type == "cuda":

                torch.cuda.empty_cache()

    # =========================================
    # Verify Evaluation Against Training
    # =========================================

    def verify_training_history(
        self,
        artifact
    ):

        history_path = (
            self.config.project_root
            / self.config.config["artifacts"]["metrics_dir"]
            / artifact.model_name
            / artifact.stage
            / "training_history.csv"
        )

        if not history_path.is_file():

            raise FileNotFoundError(
                f"Training history missing: {history_path}"
            )

        history = pd.read_csv(history_path)

        rows = history[
            history["epoch"]
            == artifact.checkpoint_epoch
        ]

        if len(rows) != 1:

            raise ValueError(
                "Checkpoint epoch missing or duplicated "
                "in training history"
            )

        checkpoint_row = rows.iloc[0]

        metrics_to_verify = [
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "balanced_accuracy",
            "auc",
            "average_precision"
        ]

        for metric in metrics_to_verify:

            training_value = float(
                checkpoint_row[f"val_{metric}"]
            )

            evaluation_value = float(
                artifact.metrics[metric]
            )

            if (
                not pd.notna(training_value)
                or not pd.notna(evaluation_value)
                or abs(
                    training_value - evaluation_value
                ) > 1e-5
            ):

                raise ValueError(
                    f"Metric mismatch for "
                    f"{artifact.model_name} "
                    f"{artifact.stage}: {metric}. "
                    f"Training={training_value}, "
                    f"Evaluation={evaluation_value}"
                )

        self.logger.info(
            f"Training history verified: "
            f"{artifact.model_name} | "
            f"{artifact.stage}"
        )

    # =========================================
    # Generate Comparison Record
    # =========================================

    def create_record(
        self,
        artifact
    ):

        metrics = artifact.metrics

        return {

            "model_name": artifact.model_name,

            "stage": artifact.stage,

            "best_epoch": artifact.checkpoint_epoch,

            "accuracy": metrics["accuracy"],

            "precision": metrics["precision"],

            "recall": metrics["recall"],

            "specificity": metrics["specificity"],

            "f1": metrics["f1"],

            "balanced_accuracy": metrics[
                "balanced_accuracy"
            ],

            "auc": metrics["auc"],

            "average_precision": metrics[
                "average_precision"
            ],

            "TP": metrics["TP"],

            "TN": metrics["TN"],

            "FP": metrics["FP"],

            "FN": metrics["FN"],

            "total_errors": (
                metrics["FP"] + metrics["FN"]
            ),

            "total_samples": artifact.total_samples,

            "threshold": metrics["threshold"],

            "total_parameters": metrics[
                "total_parameters"
            ],

            "parameter_size_mb": metrics[
                "parameter_size_mb"
            ],

            "checkpoint_size_mb": metrics[
                "checkpoint_size_mb"
            ],

            "inference_time_seconds": metrics[
                "inference_time_seconds"
            ],

            "average_time_per_image_ms": metrics[
                "average_time_per_image_ms"
            ],

            "images_per_second": metrics[
                "images_per_second"
            ]
        }

    # =========================================
    # Save Comparison Results
    # =========================================

    def save_comparison(
        self,
        comparison_df
    ):

        csv_path = (
            self.comparison_dir
            / "model_comparison.csv"
        )

        json_path = (
            self.comparison_dir
            / "model_comparison.json"
        )

        comparison_df.to_csv(
            csv_path,
            index=False
        )

        comparison_df.to_json(
            json_path,
            orient="records",
            indent=4,
            double_precision=12
        )

        self.logger.info(
            f"Comparison CSV saved: {csv_path}"
        )

        self.logger.info(
            f"Comparison JSON saved: {json_path}"
        )

    # =========================================
    # Generate Model Ranking
    # =========================================

    def generate_ranking(
        self,
        comparison_df
    ):

        ranking = comparison_df.sort_values(

            by=[
                "balanced_accuracy",
                "recall",
                "auc",
                "f1"
            ],

            ascending=[
                False,
                False,
                False,
                False
            ]

        ).reset_index(drop=True)

        ranking.insert(
            0,
            "rank",
            range(1, len(ranking) + 1)
        )

        ranking_path = (
            self.comparison_dir
            / "model_ranking.csv"
        )

        ranking.to_csv(
            ranking_path,
            index=False
        )

        best_model = ranking.iloc[0]

        best_model_summary = {

            "model_name": str(
                best_model["model_name"]
            ),

            "stage": str(
                best_model["stage"]
            ),

            "selection_split": "validation",

            "selection_metric": "balanced_accuracy",

            "threshold": float(
                best_model["threshold"]
            ),

            "accuracy": float(
                best_model["accuracy"]
            ),

            "balanced_accuracy": float(
                best_model["balanced_accuracy"]
            ),

            "recall": float(
                best_model["recall"]
            ),

            "specificity": float(
                best_model["specificity"]
            ),

            "auc": float(
                best_model["auc"]
            ),

            "f1": float(
                best_model["f1"]
            ),

            "false_negatives": int(
                best_model["FN"]
            ),

            "false_positives": int(
                best_model["FP"]
            )
        }

        best_model_path = (
            self.comparison_dir
            / "best_validation_model.json"
        )

        with open(
            best_model_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                best_model_summary,
                file,
                indent=4,
                allow_nan=False
            )

        self.logger.info(
            f"Best validation candidate: "
            f"{best_model['model_name']} | "
            f"{best_model['stage']}"
        )

        return ranking

    # =========================================
    # Complete Comparison
    # =========================================

    def compare(
        self,
        val_loader
    ):

        self.logger.info(
            "Starting automated model comparison"
        )

        self.verify_checkpoints()

        expected_samples = (
            self.config
            .get_data_validation_config()
            .expected_val_size
        )

        if len(val_loader.dataset) != expected_samples:

            raise ValueError(
                "Unexpected validation dataset size"
            )

        records = []

        reference_labels = None

        for model_name in self.models:

            for stage in self.stages:

                self.logger.info(
                    "=" * 60
                )

                self.logger.info(
                    f"Evaluating {model_name} | {stage}"
                )

                artifact = self.evaluate_model(
                    model_name=model_name,
                    stage=stage,
                    val_loader=val_loader
                )

                self.verify_training_history(
                    artifact
                )

                predictions = pd.read_csv(
                    artifact.predictions_path
                )

                labels = predictions[
                    ["sample_index", "true_label"]
                ]

                if reference_labels is None:

                    reference_labels = labels.copy()

                elif not reference_labels.equals(labels):

                    raise ValueError(
                        "Validation sample order or "
                        "labels differ between models"
                    )

                record = self.create_record(
                    artifact
                )

                records.append(record)

        comparison_df = pd.DataFrame(records)

        expected_models = (
            len(self.models) * len(self.stages)
        )

        if len(comparison_df) != expected_models:

            raise RuntimeError(
                "Incomplete model comparison"
            )

        self.save_comparison(
            comparison_df
        )

        ranking = self.generate_ranking(
            comparison_df
        )

        self.logger.info(
            "Model comparison completed successfully"
        )

        return comparison_df, ranking