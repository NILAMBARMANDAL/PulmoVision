from pathlib import Path

from pulmovision.entity.config_entity import (
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig
)

from pulmovision.logger import setup_logger

from pulmovision.exception import ConfigurationError

from pulmovision.utils.common import (
    read_yaml,
    create_directories
)


class ConfigurationManager:

    def __init__(self, project_root=None):

        self.project_root = (
            Path(project_root).resolve()
            if project_root is not None
            else Path(__file__).resolve().parents[3]
        )

        self.config_path = (
            self.project_root / "config" / "config.yaml"
        )

        self.params_path = (
            self.project_root / "config" / "params.yaml"
        )

        self.config = read_yaml(self.config_path)

        self.params = read_yaml(self.params_path)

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
            "classes",
            "validation"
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

        if training["num_workers"] < 0:

            raise ConfigurationError(
                "num_workers cannot be negative"
            )

        if not 0 <= training["threshold"] <= 1:

            raise ConfigurationError(
                "Threshold must be between 0 and 1"
            )

        normalization = self.params["normalization"]

        if (
            len(normalization["imagenet_mean"]) != 3
            or len(normalization["imagenet_std"]) != 3
        ):

            raise ConfigurationError(
                "RGB normalization requires three values"
            )

        if any(
            value <= 0
            for value in normalization["imagenet_std"]
        ):

            raise ConfigurationError(
                "Standard deviation must be positive"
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

    def get_data_ingestion_config(self):

        data = self.config["data"]

        return DataIngestionConfig(

            dataset_name=data["dataset_name"],

            raw_dir=self.project_root / data["raw_dir"],

            processed_dir=(
                self.project_root
                / data["processed_dir"]
            ),

            split_file=(
                self.project_root
                / data["split_file"]
            ),

            image_size=data["image_size"]
        )

    def get_data_validation_config(self):

        validation = self.config["validation"]

        return DataValidationConfig(

            expected_train_size=validation[
                "expected_train_size"
            ],

            expected_val_size=validation[
                "expected_val_size"
            ],

            expected_test_size=validation[
                "expected_test_size"
            ],

            expected_unique_test_size=validation[
                "expected_unique_test_size"
            ],

            image_size=self.config["data"]["image_size"],

            valid_labels=tuple(
                validation["valid_labels"]
            ),

            expected_dtype=validation[
                "expected_dtype"
            ],

            report_file=(
                self.project_root
                / validation["report_file"]
            )
        )

    def get_data_transformation_config(self):

        training = self.params["training"]

        augmentation = self.params["augmentation"]

        normalization = self.params["normalization"]

        return DataTransformationConfig(

            image_size=self.config["data"]["image_size"],

            batch_size=training["batch_size"],

            num_workers=training["num_workers"],

            rotation=augmentation["rotation"],

            translation=augmentation["translation"],

            scale_min=augmentation["scale_min"],

            scale_max=augmentation["scale_max"],

            brightness=augmentation["brightness"],

            contrast=augmentation["contrast"],

            mean=tuple(
                normalization["imagenet_mean"]
            ),

            std=tuple(
                normalization["imagenet_std"]
            ),

            seed=self.config["project"]["seed"]
        )