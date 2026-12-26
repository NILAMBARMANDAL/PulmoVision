import hashlib
import json
import math

from datetime import datetime, timezone
from pathlib import Path

import torch

from pulmovision.config.configuration import (
    ConfigurationManager
)

from pulmovision.logger import setup_logger


class ModelSelection:

    def __init__(
        self,
        config: ConfigurationManager
    ):

        self.config = config

        self.logger = setup_logger()

        self.artifact_root = (
            config.project_root
            / config.config["artifacts"]["root_dir"]
        )

        self.best_model_path = (
            self.artifact_root
            / "evaluation"
            / "comparison"
            / "best_validation_model.json"
        )

        self.output_dir = (
            self.artifact_root
            / "final_evaluation"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.selection_path = (
            self.output_dir
            / "final_model_selection.json"
        )

    # =========================================
    # Read JSON
    # =========================================

    @staticmethod
    def read_json(path: Path):

        if not path.is_file():

            raise FileNotFoundError(
                f"Required file missing: {path}"
            )

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if not isinstance(data, dict):

            raise ValueError(
                f"Expected JSON dictionary: {path}"
            )

        return data

    # =========================================
    # Calculate SHA-256 Checksum
    # =========================================

    @staticmethod
    def calculate_checksum(path: Path):

        if not path.is_file():

            raise FileNotFoundError(
                f"File missing: {path}"
            )

        checksum = hashlib.sha256()

        with open(path, "rb") as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):

                checksum.update(chunk)

        return checksum.hexdigest()

    # =========================================
    # Load Best Validation Model
    # =========================================

    def load_best_model(self):

        self.logger.info(
            "Loading best validation model"
        )

        best_model = self.read_json(
            self.best_model_path
        )

        required_keys = [
            "model_name",
            "stage",
            "selection_split",
            "selection_metric",
            "balanced_accuracy",
            "accuracy",
            "recall",
            "specificity",
            "threshold",
            "auc"
        ]

        for key in required_keys:

            if key not in best_model:

                raise ValueError(
                    f"Missing model selection key: {key}"
                )

        if best_model["selection_split"] != "validation":

            raise ValueError(
                "Model selection must use validation data"
            )

        if best_model["model_name"] not in (
            self.config.get_models()
        ):

            raise ValueError(
                "Unsupported selected model"
            )

        if best_model["stage"] not in (
            "frozen",
            "fine_tuned"
        ):

            raise ValueError(
                "Invalid selected model stage"
            )

        if best_model["selection_metric"] != (
            "balanced_accuracy"
        ):

            raise ValueError(
                "Unexpected model selection metric"
            )

        self.logger.info(
            f"Selected model: "
            f"{best_model['model_name']}"
        )

        self.logger.info(
            f"Selected stage: "
            f"{best_model['stage']}"
        )

        return best_model

    # =========================================
    # Load Optimized Threshold
    # =========================================

    def load_threshold(
        self,
        model_name,
        stage
    ):

        threshold_config = (
            self.config.get_threshold_optimization_config(
                model_name,
                stage
            )
        )

        path = (
            threshold_config.output_dir
            / "selected_threshold.json"
        )

        threshold_data = self.read_json(path)

        required_keys = [
            "model_name",
            "stage",
            "optimization_split",
            "selected_strategy",
            "selected_threshold",
            "default_threshold",
            "minimum_recall",
            "default_metrics",
            "optimized_metrics"
        ]

        for key in required_keys:

            if key not in threshold_data:

                raise ValueError(
                    f"Missing threshold key: {key}"
                )

        if threshold_data["model_name"] != model_name:

            raise ValueError(
                "Threshold model mismatch"
            )

        if threshold_data["stage"] != stage:

            raise ValueError(
                "Threshold stage mismatch"
            )

        if threshold_data["optimization_split"] != (
            "validation"
        ):

            raise ValueError(
                "Threshold optimization must use "
                "validation predictions"
            )

        threshold = threshold_data[
            "selected_threshold"
        ]

        if (
            type(threshold) not in (int, float)
            or not 0 <= threshold <= 1
        ):

            raise ValueError(
                "Invalid selected threshold"
            )

        if threshold_data["selected_strategy"] != (
            threshold_config.selection_strategy
        ):

            raise ValueError(
                "Threshold selection strategy mismatch"
            )

        if not math.isclose(
            threshold_data["minimum_recall"],
            threshold_config.minimum_recall,
            rel_tol=0,
            abs_tol=1e-12
        ):

            raise ValueError(
                "Minimum recall configuration mismatch"
            )

        optimized = threshold_data[
            "optimized_metrics"
        ]

        if not math.isclose(
            optimized["threshold"],
            threshold,
            rel_tol=0,
            abs_tol=1e-12
        ):

            raise ValueError(
                "Optimized threshold mismatch"
            )

        if (
            threshold_data["selected_strategy"]
            == "recall_constrained"
            and optimized["recall"]
            < threshold_config.minimum_recall
        ):

            raise ValueError(
                "Recall constraint violated"
            )

        self.logger.info(
            f"Selected threshold: {threshold}"
        )

        return threshold_data

    # =========================================
    # Verify Checkpoint
    # =========================================

    def verify_checkpoint(
        self,
        model_name,
        stage
    ):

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

            raise FileNotFoundError(
                f"Checkpoint missing: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        if not isinstance(checkpoint, dict):

            raise ValueError(
                "Invalid checkpoint format"
            )

        required_keys = [
            "epoch",
            "model_name",
            "stage",
            "model_state_dict"
        ]

        for key in required_keys:

            if key not in checkpoint:

                raise ValueError(
                    f"Missing checkpoint key: {key}"
                )

        if checkpoint["model_name"] != model_name:

            raise ValueError(
                "Checkpoint architecture mismatch"
            )

        if checkpoint["stage"] != stage:

            raise ValueError(
                "Checkpoint stage mismatch"
            )

        if (
            type(checkpoint["epoch"]) is not int
            or checkpoint["epoch"] <= 0
        ):

            raise ValueError(
                "Invalid checkpoint epoch"
            )

        if not checkpoint["model_state_dict"]:

            raise ValueError(
                "Model state dictionary is empty"
            )

        checksum = self.calculate_checksum(
            checkpoint_path
        )

        checkpoint_info = {

            "checkpoint_path": (
                checkpoint_path.relative_to(
                    self.config.project_root
                ).as_posix()
            ),

            "checkpoint_epoch": int(
                checkpoint["epoch"]
            ),

            "checkpoint_sha256": checksum,

            "checkpoint_size_mib": (
                checkpoint_path.stat().st_size
                / (1024 ** 2)
            )
        }

        self.logger.info(
            f"Checkpoint verified from "
            f"epoch {checkpoint['epoch']}"
        )

        self.logger.info(
            f"Checkpoint SHA-256: {checksum}"
        )

        return checkpoint_info

    # =========================================
    # Verify Validation Results
    # =========================================

    def verify_validation_results(
        self,
        best_model,
        threshold_data,
        checkpoint_info
    ):

        evaluation_config = (
            self.config.get_model_evaluation_config(
                best_model["model_name"],
                best_model["stage"]
            )
        )

        metrics_path = (
            evaluation_config.metrics_dir
            / "validation_metrics.json"
        )

        metrics = self.read_json(
            metrics_path
        )

        if metrics["split"] != "validation":

            raise ValueError(
                "Invalid evaluation split"
            )

        if metrics["model_name"] != best_model["model_name"]:

            raise ValueError(
                "Validation model mismatch"
            )

        if metrics["stage"] != best_model["stage"]:

            raise ValueError(
                "Validation stage mismatch"
            )

        if metrics["checkpoint_epoch"] != (
            checkpoint_info["checkpoint_epoch"]
        ):

            raise ValueError(
                "Validation checkpoint epoch mismatch"
            )

        expected_samples = (
            self.config
            .get_data_validation_config()
            .expected_val_size
        )

        if metrics["total_samples"] != expected_samples:

            raise ValueError(
                "Unexpected validation sample count"
            )

        # Verify ranking metrics
        ranking_metrics = [
            "accuracy",
            "balanced_accuracy",
            "recall",
            "specificity",
            "auc",
            "f1",
            "threshold"
        ]

        for name in ranking_metrics:

            if not math.isclose(
                float(metrics[name]),
                float(best_model[name]),
                rel_tol=0,
                abs_tol=1e-6
            ):

                raise ValueError(
                    f"Ranking metric mismatch: {name}"
                )

        # Verify default threshold
        if not math.isclose(
            metrics["threshold"],
            threshold_data["default_threshold"],
            rel_tol=0,
            abs_tol=1e-12
        ):

            raise ValueError(
                "Baseline threshold mismatch"
            )

        # Verify original evaluation against
        # threshold optimization baseline
        baseline = threshold_data[
            "default_metrics"
        ]

        baseline_metrics = [
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "balanced_accuracy",
            "f1",
            "TP",
            "TN",
            "FP",
            "FN",
            "total_samples"
        ]

        for name in baseline_metrics:

            if not math.isclose(
                float(metrics[name]),
                float(baseline[name]),
                rel_tol=0,
                abs_tol=1e-6
            ):

                raise ValueError(
                    f"Baseline metric mismatch: {name}"
                )

        self.logger.info(
            "Validation results verified successfully"
        )

        return metrics

    # =========================================
    # Verify Existing Selection
    # =========================================

    def verify_existing_selection(self):

        selection = self.read_json(
            self.selection_path
        )

        checkpoint_path = (
            self.config.project_root
            / selection["checkpoint_path"]
        )

        current_checksum = self.calculate_checksum(
            checkpoint_path
        )

        if current_checksum != (
            selection["checkpoint_sha256"]
        ):

            raise ValueError(
                "Checkpoint has changed since selection"
            )

        if selection["selection_split"] != "validation":

            raise ValueError(
                "Invalid selection split"
            )

        if not 0 <= selection["selected_threshold"] <= 1:

            raise ValueError(
                "Invalid stored threshold"
            )

        self.logger.info(
            "Existing selection checksum verified"
        )

        return selection

    # =========================================
    # Freeze Final Selection
    # =========================================

    def freeze_selection(self):

        self.logger.info(
            "Starting final model selection"
        )

        # Prevent accidental replacement
        if self.selection_path.exists():

            self.logger.info(
                "Final selection already exists"
            )

            return self.verify_existing_selection()

        # Load validation-selected model
        best_model = self.load_best_model()

        model_name = best_model["model_name"]

        stage = best_model["stage"]

        # Load threshold optimization results
        threshold_data = self.load_threshold(
            model_name,
            stage
        )

        # Verify saved checkpoint
        checkpoint_info = self.verify_checkpoint(
            model_name,
            stage
        )

        # Verify validation metrics
        validation_metrics = (
            self.verify_validation_results(
                best_model,
                threshold_data,
                checkpoint_info
            )
        )

        data_validation = (
            self.config.get_data_validation_config()
        )

        transformation = (
            self.config.get_data_transformation_config()
        )

        split_file = (
            self.config
            .get_data_ingestion_config()
            .split_file
        )

        # Create final selection record
        selection = {

            "project": self.config.config[
                "project"
            ]["name"],

            "selection_timestamp_utc": (
                datetime.now(timezone.utc).isoformat()
            ),

            "model_name": model_name,

            "stage": stage,

            "selection_split": "validation",

            "selection_metric": best_model[
                "selection_metric"
            ],

            "checkpoint_epoch": checkpoint_info[
                "checkpoint_epoch"
            ],

            "checkpoint_path": checkpoint_info[
                "checkpoint_path"
            ],

            "checkpoint_sha256": checkpoint_info[
                "checkpoint_sha256"
            ],

            "checkpoint_size_mib": checkpoint_info[
                "checkpoint_size_mib"
            ],

            "selected_threshold": threshold_data[
                "selected_threshold"
            ],

            "threshold_strategy": threshold_data[
                "selected_strategy"
            ],

            "minimum_validation_recall": threshold_data[
                "minimum_recall"
            ],

            "validation_metrics": threshold_data[
                "optimized_metrics"
            ],

            "validation_auc": validation_metrics[
                "auc"
            ],

            "validation_average_precision": (
                validation_metrics["average_precision"]
            ),

            "dataset": self.config.config[
                "data"
            ]["dataset_name"],

            "image_size": transformation.image_size,

            "normalization_mean": list(
                transformation.mean
            ),

            "normalization_std": list(
                transformation.std
            ),

            "class_mapping": self.config.config[
                "classes"
            ],

            "split_file_sha256": (
                self.calculate_checksum(split_file)
            ),

            "validation_size": (
                data_validation.expected_val_size
            ),

            "official_test_size": (
                data_validation.expected_test_size
            ),

            "unique_test_size": (
                data_validation.expected_unique_test_size
            ),

            "test_metrics_used_for_selection": False,

            "selection_locked": True
        }

        # Exclusive creation prevents overwriting
        with open(
            self.selection_path,
            "x",
            encoding="utf-8"
        ) as file:

            json.dump(
                selection,
                file,
                indent=4,
                allow_nan=False
            )

        self.logger.info(
            f"Final selection saved: "
            f"{self.selection_path}"
        )

        self.logger.info(
            "Final model selection completed successfully"
        )

        return selection