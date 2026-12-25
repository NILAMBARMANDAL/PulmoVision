import random

from dataclasses import replace
from datetime import datetime

import numpy as np
import torch

from torch.utils.data import DataLoader, Subset

from pulmovision.config.configuration import (
    ConfigurationManager
)

from pulmovision.components.data_ingestion import (
    DataIngestion
)

from pulmovision.components.data_validation import (
    DataValidation
)

from pulmovision.components.data_transformation import (
    DataTransformation
)

from pulmovision.components.model_trainer import (
    ModelTrainer
)

from pulmovision.components.checkpoint_manager import (
    CheckpointManager
)

from pulmovision.models.model_factory import (
    ModelFactory
)


class TrainingPipeline:

    def __init__(
        self,
        model_name="resnet18",
        stage="frozen",
        resume=False,
        smoke_test=False
    ):

        self.model_name = model_name.strip().lower()

        self.stage = stage.strip().lower()

        self.resume = resume

        self.smoke_test = smoke_test

        self.config = ConfigurationManager()

        self.logger = self.config.logger

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        self.seed = self.config.config[
            "project"
        ]["seed"]

        self._set_seed()

        if self.smoke_test and self.resume:

            raise ValueError(
                "Smoke tests cannot resume a full training run"
            )

    # =========================================
    # Reproducibility
    # =========================================

    def _set_seed(self):

        random.seed(self.seed)

        np.random.seed(self.seed)

        torch.manual_seed(self.seed)

        if torch.cuda.is_available():

            torch.cuda.manual_seed_all(
                self.seed
            )

        self.logger.info(
            "Random seed set to %s",
            self.seed
        )

    # =========================================
    # Stage 1: Data ingestion
    # =========================================

    def run_data_ingestion(self):

        self.logger.info(
            "STAGE 1: DATA INGESTION"
        )

        ingestion_config = (
            self.config.get_data_ingestion_config()
        )

        ingestion = DataIngestion(
            ingestion_config
        )

        artifact = (
            ingestion.initiate_data_ingestion()
        )

        self.logger.info(
            "Data ingestion completed"
        )

        return artifact

    # =========================================
    # Stage 2: Data validation
    # =========================================

    def run_data_validation(
        self,
        ingestion_artifact
    ):

        self.logger.info(
            "STAGE 2: DATA VALIDATION"
        )

        validation_config = (
            self.config.get_data_validation_config()
        )

        validation = DataValidation(

            validation_config,

            ingestion_artifact
        )

        artifact = (
            validation.initiate_data_validation()
        )

        if not artifact.validation_status:

            raise RuntimeError(
                "Data validation failed"
            )

        self.logger.info(
            "Data validation completed"
        )

        return artifact

    # =========================================
    # Stage 3: Data transformation
    # =========================================

    def run_data_transformation(
        self,
        ingestion_artifact,
        validation_artifact
    ):

        self.logger.info(
            "STAGE 3: DATA TRANSFORMATION"
        )

        transformation_config = (
            self.config.get_data_transformation_config()
        )

        transformation = DataTransformation(

            transformation_config,

            ingestion_artifact,

            validation_artifact
        )

        artifact = (
            transformation.initiate_data_transformation()
        )

        self.logger.info(
            "Data transformation completed"
        )

        return artifact

    # =========================================
    # Stage 4: Model initialization
    # =========================================

    def initialize_model(
        self,
        trainer_config
    ):

        self.logger.info(
            "STAGE 4: MODEL INITIALIZATION"
        )

        # Initialize a fresh pretrained model
        # only for new frozen-stage training.

        use_pretrained = (

            trainer_config.pretrained

            and self.stage == "frozen"

            and not self.resume
        )

        model = ModelFactory.create_model(

            model_name=self.model_name,

            pretrained=use_pretrained,

            fine_tune=False
        )

        if self.stage == "fine_tuned":

            if not self.resume:

                self.logger.info(
                    "Loading best frozen checkpoint"
                )

                frozen_config = (
                    self.config.get_model_trainer_config(
                        self.model_name,
                        "frozen"
                    )
                )

                checkpoint_manager = CheckpointManager(

                    checkpoint_dir=frozen_config.model_dir,

                    model_name=self.model_name,

                    stage="frozen"
                )

                if not checkpoint_manager.best_path.exists():

                    raise FileNotFoundError(

                        "Best frozen checkpoint is missing. "

                        "Complete frozen training first. "

                        f"Expected: "
                        f"{checkpoint_manager.best_path}"
                    )

                checkpoint = checkpoint_manager.load(

                    model=model,

                    checkpoint_type="best",

                    device="cpu"
                )

                self.logger.info(

                    "Frozen checkpoint loaded from epoch %s",

                    checkpoint["epoch"]
                )

            model.unfreeze_last_block()

        else:

            model.freeze_backbone()

        model = model.to(self.device)

        counts = model.get_parameter_counts()

        self.logger.info(
            "Model: %s",
            self.model_name
        )

        self.logger.info(
            "Stage: %s",
            self.stage
        )

        self.logger.info(
            "Total parameters: %s",
            counts["total"]
        )

        self.logger.info(
            "Trainable parameters: %s",
            counts["trainable"]
        )

        self.logger.info(
            "Frozen parameters: %s",
            counts["frozen"]
        )

        self.logger.info(
            "Trainable percentage: %.5f%%",
            counts["trainable_percentage"]
        )

        return model

    # =========================================
    # Select balanced smoke-test samples
    # =========================================

    def _get_smoke_indices(
        self,
        raw_subset,
        samples_per_class
    ):

        labels = np.asarray(
            raw_subset.dataset.labels
        ).reshape(-1)

        indices = np.asarray(
            raw_subset.indices,
            dtype=np.int64
        )

        selected_labels = labels[indices]

        rng = np.random.default_rng(
            self.seed
        )

        selected_positions = []

        for class_id in (0, 1):

            positions = np.flatnonzero(
                selected_labels == class_id
            )

            if len(positions) < samples_per_class:

                raise ValueError(
                    f"Insufficient samples for class {class_id}"
                )

            chosen = rng.choice(

                positions,

                size=samples_per_class,

                replace=False
            )

            selected_positions.extend(
                chosen.tolist()
            )

        rng.shuffle(selected_positions)

        return selected_positions

    # =========================================
    # Small real-data smoke test
    # =========================================

    def prepare_smoke_test(
        self,
        ingestion_artifact,
        transformation_artifact,
        trainer_config
    ):

        self.logger.info(
            "Preparing small real-data smoke test"
        )

        train_positions = self._get_smoke_indices(

            ingestion_artifact.train_dataset,

            samples_per_class=32
        )

        val_positions = self._get_smoke_indices(

            ingestion_artifact.val_dataset,

            samples_per_class=16
        )

        train_subset = Subset(

            transformation_artifact.train_loader.dataset,

            train_positions
        )

        val_subset = Subset(

            transformation_artifact.val_loader.dataset,

            val_positions
        )

        # Keep the raw subset for class-weight calculation.

        raw_train = ingestion_artifact.train_dataset

        raw_indices = [

            int(raw_train.indices[position])

            for position in train_positions
        ]

        raw_train_subset = Subset(

            raw_train.dataset,

            raw_indices
        )

        generator = torch.Generator()

        generator.manual_seed(self.seed)

        train_loader = DataLoader(

            train_subset,

            batch_size=8,

            shuffle=True,

            num_workers=0,

            pin_memory=self.device.type == "cuda",

            generator=generator
        )

        val_loader = DataLoader(

            val_subset,

            batch_size=8,

            shuffle=False,

            num_workers=0,

            pin_memory=self.device.type == "cuda"
        )

        # Separate smoke-test artifacts from full training.

        smoke_root = (

            self.config.project_root

            / "artifacts"

            / "smoke_tests"

            / datetime.now().strftime(
                "%Y%m%d_%H%M%S_%f"
            )
        )

        trainer_config = replace(

            trainer_config,

            epochs=2,

            model_dir=smoke_root / "models",

            metrics_dir=smoke_root / "metrics"
        )

        self.logger.info(
            "Smoke training samples: %s",
            len(train_subset)
        )

        self.logger.info(
            "Smoke validation samples: %s",
            len(val_subset)
        )

        return (

            train_loader,

            val_loader,

            raw_train_subset,

            trainer_config
        )

    # =========================================
    # Stage 5: Model training
    # =========================================

    def run_model_training(
        self,
        ingestion_artifact,
        transformation_artifact
    ):

        trainer_config = (
            self.config.get_model_trainer_config(

                model_name=self.model_name,

                stage=self.stage
            )
        )

        train_loader = (
            transformation_artifact.train_loader
        )

        val_loader = (
            transformation_artifact.val_loader
        )

        train_dataset = (
            ingestion_artifact.train_dataset
        )

        if self.smoke_test:

            (

                train_loader,

                val_loader,

                train_dataset,

                trainer_config

            ) = self.prepare_smoke_test(

                ingestion_artifact,

                transformation_artifact,

                trainer_config
            )

        model = self.initialize_model(
            trainer_config
        )

        self.logger.info(
            "STAGE 5: MODEL TRAINING"
        )

        self.logger.info(
            "Device: %s",
            self.device
        )

        if self.device.type == "cuda":

            self.logger.info(
                "GPU: %s",
                torch.cuda.get_device_name(0)
            )

        self.logger.info(
            "Training batches: %s",
            len(train_loader)
        )

        self.logger.info(
            "Validation batches: %s",
            len(val_loader)
        )

        self.logger.info(
            "Maximum epochs: %s",
            trainer_config.epochs
        )

        trainer = ModelTrainer(

            config=trainer_config,

            model=model,

            device=self.device,

            train_dataset=train_dataset
        )

        # Protect existing training checkpoints.

        if not self.resume:

            if (
                trainer.checkpoint_manager.last_path.exists()
                or trainer.checkpoint_manager.best_path.exists()
                or trainer.history_path.exists()
            ):

                raise FileExistsError(

                    "Existing training artifacts detected. "

                    "Use resume for interrupted training "

                    "or choose a separate artifact directory."
                )

        artifact = trainer.fit(

            train_loader=train_loader,

            val_loader=val_loader,

            resume=self.resume
        )

        return artifact

    # =========================================
    # Complete pipeline
    # =========================================

    def run(self):

        self.logger.info("=" * 60)

        self.logger.info(
            "STARTING PULMOVISION TRAINING PIPELINE"
        )

        self.logger.info("=" * 60)

        try:

            ingestion_artifact = (
                self.run_data_ingestion()
            )

            validation_artifact = (
                self.run_data_validation(
                    ingestion_artifact
                )
            )

            transformation_artifact = (
                self.run_data_transformation(

                    ingestion_artifact,

                    validation_artifact
                )
            )

            training_artifact = (
                self.run_model_training(

                    ingestion_artifact,

                    transformation_artifact
                )
            )

            self.logger.info(
                "Training pipeline completed successfully"
            )

            self.logger.info(
                "Best epoch: %s",
                training_artifact.best_epoch
            )

            self.logger.info(
                "Best validation loss: %.6f",
                training_artifact.best_val_loss
            )

            self.logger.info(
                "Best checkpoint: %s",
                training_artifact.best_model_path
            )

            self.logger.info(
                "Training history: %s",
                training_artifact.history_path
            )

            return training_artifact

        except Exception:

            self.logger.exception(
                "Training pipeline failed"
            )

            raise