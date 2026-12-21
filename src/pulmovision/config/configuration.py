from pathlib import Path

from pulmovision.logger import setup_logger

from pulmovision.utils.common import (
    read_yaml,
    create_directories
)

from pulmovision.exception import ConfigurationError


class ConfigurationManager:

    def __init__(self, project_root=None):

        self.project_root = (
            Path(project_root).resolve()
            if project_root is not None
            else Path(__file__).resolve().parents[3]
        )

        self.config_path = (
            self.project_root
            / "config"
            / "config.yaml"
        )

        self.params_path = (
            self.project_root
            / "config"
            / "params.yaml"
        )

        self.config = read_yaml(
            self.config_path
        )

        self.params = read_yaml(
            self.params_path
        )

        self.validate_config()

        self.logger = setup_logger(

            log_dir=(
                self.project_root
                / self.config["logging"]["log_dir"]
            ),

            level=self.config["logging"]["level"]

        )

        self.create_artifact_directories()

        self.logger.info(
            "Configuration initialized successfully"
        )

    def validate_config(self):

        required_sections = [
            "project",
            "data",
            "artifacts",
            "logging",
            "classes"
        ]

        for section in required_sections:

            if section not in self.config:

                raise ConfigurationError(
                    f"Missing configuration section: {section}"
                )

        required_parameters = [
            "training",
            "optimizer",
            "fine_tuning",
            "scheduler",
            "augmentation",
            "normalization",
            "models"
        ]

        for section in required_parameters:

            if section not in self.params:

                raise ConfigurationError(
                    f"Missing parameter section: {section}"
                )

        training = self.params["training"]

        if training["batch_size"] <= 0:

            raise ConfigurationError(
                "Batch size must be positive"
            )

        if training["epochs"] <= 0:

            raise ConfigurationError(
                "Epoch count must be positive"
            )

        if not 0 <= training["threshold"] <= 1:

            raise ConfigurationError(
                "Threshold must be between 0 and 1"
            )

    def create_artifact_directories(self):

        artifacts = self.config["artifacts"]

        directories = [

            self.project_root / artifacts["root_dir"],

            self.project_root / artifacts["model_dir"],

            self.project_root / artifacts["metrics_dir"],

            self.project_root / artifacts["plots_dir"]

        ]

        create_directories(directories)

    def get_data_config(self):

        return self.config["data"]

    def get_training_params(self):

        return self.params["training"]

    def get_models(self):

        return self.params["models"]