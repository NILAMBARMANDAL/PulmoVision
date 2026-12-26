import json

from dataclasses import replace

import numpy as np
import torch

from pulmovision.components.model_selection import (
    ModelSelection
)

from pulmovision.components.model_evaluation import (
    ModelEvaluation
)

from pulmovision.config.configuration import (
    ConfigurationManager
)


class FinalEvaluation:

    def __init__(
        self,
        config: ConfigurationManager,
        device
    ):

        self.config = config

        self.device = torch.device(device)

        self.logger = config.logger

        self.selector = ModelSelection(config)

        self.selection_path = (
            self.selector.selection_path
        )

        self.output_dir = (
            self.selector.output_dir
        )

        self.metrics_dir = (
            self.output_dir / "metrics"
        )

        self.predictions_dir = (
            self.output_dir / "predictions"
        )

        self.metrics_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.predictions_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # =========================================
    # Load Frozen Selection
    # =========================================

    def load_selection(self):

        if not self.selection_path.is_file():

            raise FileNotFoundError(
                "Final model selection missing. "
                "Run python freeze_model.py first."
            )

        selection = self.selector.read_json(
            self.selection_path
        )

        required_keys = [
            "model_name",
            "stage",
            "checkpoint_epoch",
            "checkpoint_path",
            "checkpoint_sha256",
            "split_file_sha256",
            "selected_threshold",
            "selection_split",
            "selection_locked",
            "test_metrics_used_for_selection",
            "image_size",
            "normalization_mean",
            "normalization_std",
            "class_mapping",
            "dataset",
            "validation_size",
            "official_test_size",
            "unique_test_size"
        ]

        for key in required_keys:

            if key not in selection:

                raise ValueError(
                    f"Missing selection key: {key}"
                )

        if selection["selection_locked"] is not True:

            raise ValueError(
                "Model selection is not locked"
            )

        if selection["selection_split"] != "validation":

            raise ValueError(
                "Model selection must use validation data"
            )

        if selection[
            "test_metrics_used_for_selection"
        ] is not False:

            raise ValueError(
                "Test metrics were used for model selection"
            )

        threshold = selection[
            "selected_threshold"
        ]

        if (
            type(threshold) not in (int, float)
            or not 0 <= threshold <= 1
        ):

            raise ValueError(
                "Invalid classification threshold"
            )

        self.logger.info(
            "Frozen model selection loaded"
        )

        return selection

    # =========================================
    # Verify Checkpoint Integrity
    # =========================================

    def verify_checkpoint(
        self,
        selection
    ):

        evaluation_config = (
            self.config.get_model_evaluation_config(
                selection["model_name"],
                selection["stage"]
            )
        )

        expected_path = (
            evaluation_config.checkpoint_path.resolve()
        )

        recorded_path = (
            self.config.project_root
            / selection["checkpoint_path"]
        ).resolve()

        if expected_path != recorded_path:

            raise ValueError(
                "Checkpoint path mismatch"
            )

        if not recorded_path.is_file():

            raise FileNotFoundError(
                f"Checkpoint missing: {recorded_path}"
            )

        current_hash = (
            self.selector.calculate_checksum(
                recorded_path
            )
        )

        if current_hash != selection[
            "checkpoint_sha256"
        ]:

            raise ValueError(
                "Checkpoint checksum mismatch"
            )

        checkpoint = torch.load(
            recorded_path,
            map_location="cpu",
            weights_only=True
        )

        if checkpoint["model_name"] != (
            selection["model_name"]
        ):

            raise ValueError(
                "Checkpoint model name mismatch"
            )

        if checkpoint["stage"] != selection["stage"]:

            raise ValueError(
                "Checkpoint training stage mismatch"
            )

        if checkpoint["epoch"] != (
            selection["checkpoint_epoch"]
        ):

            raise ValueError(
                "Checkpoint epoch mismatch"
            )

        if not checkpoint["model_state_dict"]:

            raise ValueError(
                "Checkpoint contains no model weights"
            )

        self.logger.info(
            "Checkpoint integrity verified"
        )

        return True

    # =========================================
    # Verify Dataset Integrity
    # =========================================

    def verify_dataset(
        self,
        selection
    ):

        ingestion_config = (
            self.config.get_data_ingestion_config()
        )

        validation_config = (
            self.config.get_data_validation_config()
        )

        split_file = ingestion_config.split_file

        if not split_file.is_file():

            raise FileNotFoundError(
                f"Split file missing: {split_file}"
            )

        current_hash = (
            self.selector.calculate_checksum(
                split_file
            )
        )

        if current_hash != selection[
            "split_file_sha256"
        ]:

            raise ValueError(
                "Dataset split checksum mismatch"
            )

        if ingestion_config.dataset_name != (
            selection["dataset"]
        ):

            raise ValueError(
                "Dataset name mismatch"
            )

        if validation_config.expected_val_size != (
            selection["validation_size"]
        ):

            raise ValueError(
                "Validation dataset size mismatch"
            )

        if validation_config.expected_test_size != (
            selection["official_test_size"]
        ):

            raise ValueError(
                "Official test size mismatch"
            )

        if (
            validation_config.expected_unique_test_size
            != selection["unique_test_size"]
        ):

            raise ValueError(
                "Unique test size mismatch"
            )

        self.logger.info(
            "Dataset split integrity verified"
        )

        return True

    # =========================================
    # Verify Preprocessing Configuration
    # =========================================

    def verify_preprocessing(
        self,
        selection
    ):

        transformation = (
            self.config.get_data_transformation_config()
        )

        if transformation.image_size != (
            selection["image_size"]
        ):

            raise ValueError(
                "Image size mismatch"
            )

        if not np.array_equal(
            transformation.mean,
            selection["normalization_mean"]
        ):

            raise ValueError(
                "Normalization mean mismatch"
            )

        if not np.array_equal(
            transformation.std,
            selection["normalization_std"]
        ):

            raise ValueError(
                "Normalization standard deviation mismatch"
            )

        current_classes = {

            str(key): value

            for key, value in (
                self.config.config["classes"].items()
            )
        }

        if current_classes != selection["class_mapping"]:

            raise ValueError(
                "Class mapping mismatch"
            )

        self.logger.info(
            "Preprocessing configuration verified"
        )

        return True

    # =========================================
    # Verify Complete Selection
    # =========================================

    def verify_integrity(self):

        self.logger.info("=" * 60)

        self.logger.info(
            "STARTING FINAL INTEGRITY VERIFICATION"
        )

        self.logger.info("=" * 60)

        selection = self.load_selection()

        self.verify_checkpoint(selection)

        self.verify_dataset(selection)

        self.verify_preprocessing(selection)

        self.logger.info(
            f"Model: {selection['model_name']}"
        )

        self.logger.info(
            f"Stage: {selection['stage']}"
        )

        self.logger.info(
            f"Checkpoint epoch: "
            f"{selection['checkpoint_epoch']}"
        )

        self.logger.info(
            f"Selected threshold: "
            f"{selection['selected_threshold']}"
        )

        self.logger.info(
            "All integrity checks passed"
        )

        return selection

    # =========================================
    # Build Final Evaluation Configuration
    # =========================================

    def build_evaluation_config(
        self,
        selection
    ):

        base_config = (
            self.config.get_model_evaluation_config(
                selection["model_name"],
                selection["stage"]
            )
        )

        return replace(

            base_config,

            threshold=float(
                selection["selected_threshold"]
            ),

            metrics_dir=self.metrics_dir,

            predictions_dir=self.predictions_dir
        )

    # =========================================
    # Evaluate Official Test Dataset
    # =========================================

    def evaluate_official_test(
        self,
        test_loader
    ):

        selection = self.verify_integrity()

        expected_samples = selection[
            "official_test_size"
        ]

        if len(test_loader.dataset) != expected_samples:

            raise ValueError(
                "Incorrect official test dataset size"
            )

        evaluation_config = (
            self.build_evaluation_config(selection)
        )

        evaluator = ModelEvaluation(
            config=evaluation_config,
            device=self.device
        )

        self.logger.info(
            "Starting official test evaluation"
        )

        artifact = evaluator.evaluate(
            data_loader=test_loader,
            split="official_test"
        )

        if artifact.total_samples != expected_samples:

            raise ValueError(
                "Incomplete official test evaluation"
            )

        self.logger.info(
            "Official test evaluation completed"
        )

        return artifact

    # =========================================
    # Evaluate Deduplicated Test Dataset
    # =========================================

    def evaluate_unique_test(
        self,
        unique_test_loader
    ):

        selection = self.verify_integrity()

        expected_samples = selection[
            "unique_test_size"
        ]

        if (
            len(unique_test_loader.dataset)
            != expected_samples
        ):

            raise ValueError(
                "Incorrect unique test dataset size"
            )

        evaluation_config = (
            self.build_evaluation_config(selection)
        )

        evaluator = ModelEvaluation(
            config=evaluation_config,
            device=self.device
        )

        self.logger.info(
            "Starting unique test evaluation"
        )

        artifact = evaluator.evaluate(
            data_loader=unique_test_loader,
            split="unique_test"
        )

        if artifact.total_samples != expected_samples:

            raise ValueError(
                "Incomplete unique test evaluation"
            )

        self.logger.info(
            "Unique test evaluation completed"
        )

        return artifact