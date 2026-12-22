import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


class CheckpointManager:

    def __init__(
        self,
        checkpoint_dir,
        model_name,
        stage
    ):

        self.checkpoint_dir = (
            Path(checkpoint_dir)
            / model_name
            / stage
        )

        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.best_path = (
            self.checkpoint_dir / "best.pth"
        )

        self.last_path = (
            self.checkpoint_dir / "last.pth"
        )

        self.model_name = model_name

        self.stage = stage

    def _save_atomic(self, state, path):

        temp_path = None

        try:

            with NamedTemporaryFile(

                dir=path.parent,

                suffix=".tmp",

                delete=False

            ) as temp_file:

                temp_path = Path(temp_file.name)

            torch.save(state, temp_path)

            os.replace(temp_path, path)

        finally:

            if temp_path is not None:

                temp_path.unlink(
                    missing_ok=True
                )

    def save(
        self,
        model,
        optimizer,
        scheduler,
        early_stopping,
        epoch,
        metrics,
        is_best=False
    ):

        checkpoint = {

            "epoch": epoch,

            "model_name": self.model_name,

            "stage": self.stage,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": (
                optimizer.state_dict()
            ),

            "scheduler_state_dict": (
                scheduler.state_dict()
            ),

            "early_stopping_state_dict": (
                early_stopping.state_dict()
            ),

            "metrics": metrics
        }

        self._save_atomic(
            checkpoint,
            self.last_path
        )

        if is_best:

            self._save_atomic(
                checkpoint,
                self.best_path
            )

    def load(
        self,
        model,
        optimizer=None,
        scheduler=None,
        early_stopping=None,
        checkpoint_type="best",
        device="cpu"
    ):

        if checkpoint_type not in ("best", "last"):

            raise ValueError(
                "Checkpoint type must be best or last"
            )

        path = (

            self.best_path

            if checkpoint_type == "best"

            else self.last_path
        )

        if not path.exists():

            raise FileNotFoundError(
                f"Checkpoint not found: {path}"
            )

        checkpoint = torch.load(

            path,

            map_location=device,

            weights_only=True
        )

        if checkpoint["model_name"] != self.model_name:

            raise ValueError(
                "Checkpoint architecture mismatch"
            )

        if checkpoint["stage"] != self.stage:

            raise ValueError(
                "Checkpoint training stage mismatch"
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        if optimizer is not None:

            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

        if scheduler is not None:

            scheduler.load_state_dict(
                checkpoint["scheduler_state_dict"]
            )

        if early_stopping is not None:

            early_stopping.load_state_dict(
                checkpoint["early_stopping_state_dict"]
            )

        return checkpoint