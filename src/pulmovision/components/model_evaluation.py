import json
import time

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, SequentialSampler

from pulmovision.entity.config_entity import (
    ModelEvaluationConfig,
    ModelEvaluationArtifact
)

from pulmovision.models.model_factory import ModelFactory

from pulmovision.utils.metrics import MetricsCalculator

from pulmovision.logger import setup_logger


class ModelEvaluation:

    def __init__(
        self,
        config: ModelEvaluationConfig,
        device
    ):

        self.config = config

        self.device = torch.device(device)

        self.logger = setup_logger()

        self.model = None

        self.checkpoint_epoch = None

    # =========================================
    # Checkpoint Loading
    # =========================================

    def load_model(self):

        checkpoint_path = self.config.checkpoint_path

        if not checkpoint_path.is_file():

            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        self.logger.info(
            f"Loading checkpoint: {checkpoint_path}"
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        if not isinstance(checkpoint, dict):

            raise ValueError(
                "Checkpoint must be a dictionary"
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

        if checkpoint["model_name"] != self.config.model_name:

            raise ValueError(
                "Checkpoint model name mismatch"
            )

        if checkpoint["stage"] != self.config.stage:

            raise ValueError(
                "Checkpoint training stage mismatch"
            )

        model = ModelFactory.create_model(

            model_name=self.config.model_name,

            pretrained=False,

            fine_tune=(
                self.config.stage == "fine_tuned"
            )
        )

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        model = model.to(self.device)

        model.eval()

        self.model = model

        self.checkpoint_epoch = int(
            checkpoint["epoch"]
        )

        self.logger.info(
            f"Model loaded successfully from "
            f"epoch {self.checkpoint_epoch}"
        )

        return self.model

    # =========================================
    # Model Inference
    # =========================================

    @torch.inference_mode()
    def predict(
        self,
        data_loader: DataLoader
    ):

        if self.model is None:

            raise RuntimeError(
                "Load the model before inference"
            )

        if not isinstance(
            data_loader.sampler,
            SequentialSampler
        ):

            raise ValueError(
                "Evaluation requires a sequential DataLoader"
            )

        if data_loader.drop_last:

            raise ValueError(
                "Evaluation requires drop_last=False"
            )

        self.model.eval()

        all_labels = []

        all_probabilities = []

        all_logits = []

        if self.device.type == "cuda":

            torch.cuda.synchronize(self.device)

        start_time = time.perf_counter()

        for images, labels in data_loader:

            images = images.to(
                self.device,
                non_blocking=True
            )

            labels = labels.reshape(-1)

            outputs = self.model(images)

            if outputs.shape != (images.size(0), 1):

                raise ValueError(
                    f"Unexpected model output shape: "
                    f"{outputs.shape}"
                )

            if labels.numel() != images.size(0):

                raise ValueError(
                    "Image and label count mismatch"
                )

            logits = outputs.reshape(-1)

            if not torch.isfinite(logits).all():

                raise ValueError(
                    "Non-finite model outputs detected"
                )

            probabilities = torch.sigmoid(logits)

            all_labels.extend(
                labels.cpu().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().tolist()
            )

            all_logits.extend(
                logits.cpu().tolist()
            )

        if self.device.type == "cuda":

            torch.cuda.synchronize(self.device)

        inference_time = (
            time.perf_counter() - start_time
        )

        if len(all_labels) == 0:

            raise ValueError(
                "Evaluation dataset is empty"
            )

        if len(all_labels) != len(data_loader.dataset):

            raise ValueError(
                "Not all evaluation samples were processed"
            )

        y_true = np.asarray(all_labels)

        if not np.isin(y_true, [0, 1]).all():

            raise ValueError(
                "Labels must be binary"
            )

        y_true = y_true.astype(np.int64)

        y_prob = np.asarray(
            all_probabilities,
            dtype=np.float64
        )

        logits = np.asarray(
            all_logits,
            dtype=np.float64
        )

        return {
            "y_true": y_true,
            "y_prob": y_prob,
            "logits": logits,
            "inference_time_seconds": inference_time
        }

    # =========================================
    # Save Individual Predictions
    # =========================================

    def save_predictions(
        self,
        y_true,
        y_prob,
        logits,
        split
    ):

        threshold = self.config.threshold

        y_pred = (
            y_prob >= threshold
        ).astype(np.int64)

        prediction_df = pd.DataFrame({

            "sample_index": np.arange(len(y_true)),

            "true_label": y_true,

            "predicted_label": y_pred,

            "probability": y_prob,

            "logit": logits,

            "correct": y_true == y_pred
        })

        predictions_path = (
            self.config.predictions_dir
            / f"{split}_predictions.csv"
        )

        self.config.predictions_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        prediction_df.to_csv(
            predictions_path,
            index=False
        )

        self.logger.info(
            f"Predictions saved: {predictions_path}"
        )

        return predictions_path

    # =========================================
    # Save Evaluation Metrics
    # =========================================

    def save_metrics(
        self,
        metrics,
        split
    ):

        metrics_path = (
            self.config.metrics_dir
            / f"{split}_metrics.json"
        )

        self.config.metrics_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        serializable_metrics = {

            key: (
                value.item()
                if isinstance(value, np.generic)
                else value
            )

            for key, value in metrics.items()
        }

        with open(
            metrics_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                serializable_metrics,
                file,
                indent=4,
                allow_nan=False
            )

        self.logger.info(
            f"Metrics saved: {metrics_path}"
        )

        return metrics_path

    # =========================================
    # Complete Model Evaluation
    # =========================================

    def evaluate(
        self,
        data_loader: DataLoader,
        split: str = "validation"
    ) -> ModelEvaluationArtifact:

        supported_splits = (
            "validation",
            "official_test",
            "unique_test"
        )

        if split not in supported_splits:

            raise ValueError(
                f"Unsupported evaluation split: {split}"
            )

        self.logger.info(
            f"Starting evaluation: "
            f"{self.config.model_name} | "
            f"{self.config.stage} | "
            f"{split}"
        )

        # Load trained model
        self.load_model()

        # Perform inference
        results = self.predict(data_loader)

        y_true = results["y_true"]

        y_prob = results["y_prob"]

        logits = results["logits"]

        inference_time = results[
            "inference_time_seconds"
        ]

        # Calculate classification metrics
        metrics = MetricsCalculator.calculate(
            y_true,
            y_prob,
            threshold=self.config.threshold
        )

        total_samples = len(y_true)

        # Calculate parameter statistics
        total_parameters = sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

        parameter_size_bytes = sum(
            parameter.numel() * parameter.element_size()
            for parameter in self.model.parameters()
        )

        checkpoint_size_bytes = (
            self.config.checkpoint_path.stat().st_size
        )

        # Add evaluation metadata
        metrics.update({

            "model_name": self.config.model_name,

            "stage": self.config.stage,

            "split": split,

            "checkpoint_epoch": self.checkpoint_epoch,

            "total_samples": total_samples,

            "total_parameters": total_parameters,

            "parameter_size_mb": (
                parameter_size_bytes / (1024 ** 2)
            ),

            "checkpoint_size_mb": (
                checkpoint_size_bytes / (1024 ** 2)
            ),

            "inference_time_seconds": inference_time,

            "average_time_per_image_ms": (
                inference_time / total_samples * 1000
            ),

            "images_per_second": (
                total_samples / max(inference_time, 1e-12)
            )
        })

        # Save individual predictions
        predictions_path = self.save_predictions(
            y_true=y_true,
            y_prob=y_prob,
            logits=logits,
            split=split
        )

        # Save evaluation metrics
        metrics_path = self.save_metrics(
            metrics=metrics,
            split=split
        )

        self.logger.info(
            f"Accuracy: {metrics['accuracy']:.4f}"
        )

        self.logger.info(
            f"Recall: {metrics['recall']:.4f}"
        )

        self.logger.info(
            f"Specificity: {metrics['specificity']:.4f}"
        )

        self.logger.info(
            f"ROC-AUC: {metrics['auc']:.4f}"
        )

        self.logger.info(
            "Model evaluation completed successfully"
        )

        return ModelEvaluationArtifact(

            model_name=self.config.model_name,

            stage=self.config.stage,

            split=split,

            checkpoint_epoch=self.checkpoint_epoch,

            metrics=metrics,

            metrics_path=metrics_path,

            predictions_path=predictions_path,

            inference_time_seconds=inference_time,

            total_samples=total_samples
        )