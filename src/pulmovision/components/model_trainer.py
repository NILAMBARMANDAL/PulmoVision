import csv
import logging
import os
import time

from tempfile import NamedTemporaryFile

import torch
import torch.nn as nn

from pulmovision.entity.config_entity import (
    ModelTrainerConfig,
    ModelTrainerArtifact
)

from pulmovision.components.optimizer_factory import (
    OptimizerFactory
)

from pulmovision.components.scheduler_factory import (
    SchedulerFactory
)

from pulmovision.components.loss_factory import (
    LossFactory
)

from pulmovision.components.early_stopping import (
    EarlyStopping
)

from pulmovision.components.checkpoint_manager import (
    CheckpointManager
)

from pulmovision.utils.metrics import (
    MetricsCalculator
)


logger = logging.getLogger(__name__)


class ModelTrainer:

    def __init__(
        self,
        config: ModelTrainerConfig,
        model,
        device,
        train_dataset=None
    ):

        self.config = config
        self.device = torch.device(device)
        self.model = model.to(self.device)

        self.train_dataset = train_dataset

        self.history = []
        self.start_epoch = 1

        self._validate_stage()
        self._initialize_components()
        self._initialize_directories()

    # =========================================
    # Validate training stage
    # =========================================

    def _validate_stage(self):

        if self.config.stage not in (
            "frozen",
            "fine_tuned"
        ):

            raise ValueError(
                "Invalid training stage"
            )

        expected_fine_tuning = (
            self.config.stage == "fine_tuned"
        )

        if self.model.fine_tuning != expected_fine_tuning:

            raise ValueError(
                "Model fine-tuning status does not "
                "match the configured training stage"
            )

        if self.config.early_stopping_config["mode"] != "min":

            raise ValueError(
                "Validation loss requires mode='min'"
            )

        if self.config.scheduler_config["mode"] != "min":

            raise ValueError(
                "Validation loss scheduler requires mode='min'"
            )

    # =========================================
    # Initialize training components
    # =========================================

    def _initialize_components(self):

        self.criterion = LossFactory.create_loss(

            loss_name=self.config.loss_config["name"],

            device=self.device,

            dataset=self.train_dataset,

            use_pos_weight=self.config.loss_config[
                "use_pos_weight"
            ]
        )

        self.optimizer = OptimizerFactory.create_optimizer(

            model=self.model,

            optimizer_config=self.config.optimizer_config,

            fine_tuning_config=self.config.fine_tuning_config
        )

        self.scheduler = SchedulerFactory.create_scheduler(

            optimizer=self.optimizer,

            scheduler_config=self.config.scheduler_config
        )

        self.early_stopping = EarlyStopping(

            patience=self.config.patience,

            min_delta=self.config.early_stopping_config[
                "min_delta"
            ],

            mode=self.config.early_stopping_config[
                "mode"
            ]
        )

        self.checkpoint_manager = CheckpointManager(

            checkpoint_dir=self.config.model_dir,

            model_name=self.config.model_name,

            stage=self.config.stage
        )

        logger.info(
            "Training components initialized"
        )

    # =========================================
    # Initialize directories
    # =========================================

    def _initialize_directories(self):

        self.metrics_dir = (
            self.config.metrics_dir
            / self.config.model_name
            / self.config.stage
        )

        self.metrics_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.history_path = (
            self.metrics_dir / "training_history.csv"
        )

    # =========================================
    # Run one epoch
    # =========================================

    def _run_epoch(self, loader, training):

        if training:
            self.model.train()
        else:
            self.model.eval()

        total_loss = 0.0
        total_samples = 0

        all_labels = []
        all_probabilities = []

        with torch.set_grad_enabled(training):

            for images, labels in loader:

                images = images.to(
                    self.device,
                    non_blocking=True
                )

                labels = labels.to(
                    self.device,
                    dtype=torch.float32,
                    non_blocking=True
                ).reshape(-1, 1)

                if training:

                    self.optimizer.zero_grad(
                        set_to_none=True
                    )

                # Forward propagation

                outputs = self.model(images)

                if outputs.shape != labels.shape:

                    raise ValueError(
                        f"Output shape {outputs.shape} "
                        f"does not match labels {labels.shape}"
                    )

                # Calculate loss

                loss = self.criterion(
                    outputs,
                    labels
                )

                if not torch.isfinite(loss).item():

                    raise FloatingPointError(
                        "Non-finite loss detected"
                    )

                # Backward propagation

                if training:

                    loss.backward()

                    nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        max_norm=1.0,
                        error_if_nonfinite=True
                    )

                    self.optimizer.step()

                # Prediction probabilities

                probabilities = torch.sigmoid(
                    outputs.detach()
                )

                batch_size = images.size(0)

                total_loss += loss.item() * batch_size

                total_samples += batch_size

                all_labels.extend(
                    labels.detach()
                    .cpu()
                    .reshape(-1)
                    .tolist()
                )

                all_probabilities.extend(
                    probabilities
                    .cpu()
                    .reshape(-1)
                    .tolist()
                )

        if total_samples == 0:

            raise ValueError(
                "DataLoader contains no samples"
            )

        epoch_loss = total_loss / total_samples

        metrics = MetricsCalculator.calculate(

            y_true=all_labels,

            y_prob=all_probabilities,

            threshold=self.config.threshold
        )

        metrics["loss"] = float(epoch_loss)

        return metrics

    # =========================================
    # Training epoch
    # =========================================

    def train_one_epoch(self, train_loader):

        return self._run_epoch(
            loader=train_loader,
            training=True
        )

    # =========================================
    # Validation epoch
    # =========================================

    def validate_one_epoch(self, val_loader):

        return self._run_epoch(
            loader=val_loader,
            training=False
        )

    # =========================================
    # Learning rates
    # =========================================

    def get_learning_rates(self):

        return [
            group["lr"]
            for group in self.optimizer.param_groups
        ]

    # =========================================
    # Save training history
    # =========================================

    def save_history(self):

        if not self.history:
            return

        temp_path = None

        try:

            with NamedTemporaryFile(

                mode="w",
                newline="",
                encoding="utf-8",
                dir=self.metrics_dir,
                delete=False

            ) as file:

                temp_path = file.name

                writer = csv.DictWriter(
                    file,
                    fieldnames=list(self.history[0])
                )

                writer.writeheader()

                writer.writerows(self.history)

            os.replace(
                temp_path,
                self.history_path
            )

        finally:

            if temp_path and os.path.exists(temp_path):

                os.remove(temp_path)

    # =========================================
    # Resume interrupted training
    # =========================================

    def resume_training(self):

        if self.history:

            raise RuntimeError(
                "Resume requires a fresh trainer"
            )

        if not self.checkpoint_manager.last_path.exists():

            raise FileNotFoundError(
                "Latest checkpoint does not exist"
            )

        checkpoint = self.checkpoint_manager.load(

            model=self.model,

            optimizer=self.optimizer,

            scheduler=self.scheduler,

            early_stopping=self.early_stopping,

            checkpoint_type="last",

            device="cpu"
        )

        last_epoch = checkpoint["epoch"]

        if self.early_stopping.early_stop:

            raise RuntimeError(
                "Training already reached early stopping"
            )

        if last_epoch >= self.config.epochs:

            raise RuntimeError(
                "All configured epochs are already completed"
            )

        history = []

        if last_epoch > 1:

            if not self.history_path.exists():

                raise FileNotFoundError(
                    "Training history is missing"
                )

            with open(

                self.history_path,
                "r",
                newline="",
                encoding="utf-8"

            ) as file:

                for row in csv.DictReader(file):

                    if int(row["epoch"]) >= last_epoch:
                        continue

                    for key, value in row.items():

                        if value == "":

                            row[key] = None

                        elif value in ("True", "False"):

                            row[key] = value == "True"

                        else:

                            try:

                                row[key] = int(value)

                            except ValueError:

                                row[key] = float(value)

                    history.append(row)

        # Recover latest epoch from checkpoint

        history.append(
            checkpoint["metrics"]
        )

        if len(history) != last_epoch:

            raise RuntimeError(
                "Training history and checkpoint mismatch"
            )

        recorded_epochs = [

            int(row["epoch"])

            for row in history
        ]

        if recorded_epochs != list(
            range(1, last_epoch + 1)
        ):

            raise RuntimeError(
                "Training history contains inconsistent epochs"
            )

        if not self.checkpoint_manager.best_path.exists():

            raise FileNotFoundError(
                "Best checkpoint is missing"
            )

        self.history = history

        self.start_epoch = last_epoch + 1

        logger.info(
            "Checkpoint restored from epoch %s",
            last_epoch
        )

        logger.info(
            "Resuming training from epoch %s",
            self.start_epoch
        )

        logger.info(
            "Restored learning rates: %s",
            self.get_learning_rates()
        )

        return checkpoint

    # =========================================
    # Restore best model
    # =========================================

    def restore_best_model(self):

        checkpoint = self.checkpoint_manager.load(

            model=self.model,

            checkpoint_type="best",

            device="cpu"
        )

        self.model.eval()

        logger.info(
            "Restored best model from epoch %s",
            checkpoint["epoch"]
        )

        return checkpoint

    # =========================================
    # Complete training loop
    # =========================================

    def fit(
        self,
        train_loader,
        val_loader,
        resume=False
    ):

        if self.history:

            raise RuntimeError(
                "Create a fresh trainer for a new run"
            )

        if resume:

            self.resume_training()

        logger.info(
            "Starting training: %s | Stage: %s",
            self.config.model_name,
            self.config.stage
        )

        start_time = time.perf_counter()

        for epoch in range(
            self.start_epoch,
            self.config.epochs + 1
        ):

            epoch_start = time.perf_counter()

            learning_rates = self.get_learning_rates()

            # Training

            train_metrics = self.train_one_epoch(
                train_loader
            )

            # Validation

            val_metrics = self.validate_one_epoch(
                val_loader
            )

            val_loss = val_metrics["loss"]

            # Scheduler

            self.scheduler.step(val_loss)

            # Early stopping

            improved = self.early_stopping.step(
                score=val_loss,
                epoch=epoch
            )

            epoch_time = (
                time.perf_counter() - epoch_start
            )

            # Training history

            record = {

                "epoch": epoch,

                "epoch_seconds": round(
                    epoch_time, 3
                ),

                "learning_rate": learning_rates[-1],

                "backbone_lr": (
                    learning_rates[0]
                    if len(learning_rates) > 1
                    else None
                ),

                "improved": improved
            }

            for key, value in train_metrics.items():

                record[f"train_{key}"] = value

            for key, value in val_metrics.items():

                record[f"val_{key}"] = value

            self.history.append(record)

            # Save checkpoints

            self.checkpoint_manager.save(

                model=self.model,

                optimizer=self.optimizer,

                scheduler=self.scheduler,

                early_stopping=self.early_stopping,

                epoch=epoch,

                metrics=record,

                is_best=improved
            )

            self.save_history()

            print(

                f"Epoch {epoch:02d}/{self.config.epochs} | "

                f"Train Loss: {train_metrics['loss']:.4f} | "

                f"Val Loss: {val_loss:.4f} | "

                f"Train Acc: {train_metrics['accuracy']:.4f} | "

                f"Val Acc: {val_metrics['accuracy']:.4f} | "

                f"Recall: {val_metrics['recall']:.4f} | "

                f"AUC: {val_metrics['auc']:.4f} | "

                f"Time: {epoch_time:.1f}s"
            )

            if improved:

                logger.info(
                    "Best checkpoint updated at epoch %s",
                    epoch
                )

            if self.early_stopping.early_stop:

                print(
                    f"Early stopping triggered at epoch {epoch}"
                )

                break

        total_time = (
            time.perf_counter() - start_time
        )

        if self.config.early_stopping_config[
            "restore_best_weights"
        ]:

            self.restore_best_model()

        print("\nTraining completed")

        print(
            "Best epoch:",
            self.early_stopping.best_epoch
        )

        print(
            "Best validation loss:",
            self.early_stopping.best_score
        )

        print(
            f"Training time: {total_time / 60:.2f} minutes"
        )

        return ModelTrainerArtifact(

            model_name=self.config.model_name,

            stage=self.config.stage,

            best_epoch=self.early_stopping.best_epoch,

            best_val_loss=self.early_stopping.best_score,

            best_model_path=self.checkpoint_manager.best_path,

            last_model_path=self.checkpoint_manager.last_path,

            history_path=self.history_path,

            total_epochs=len(self.history),

            early_stopped=self.early_stopping.early_stop
        )