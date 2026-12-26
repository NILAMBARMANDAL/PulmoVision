from pathlib import Path

from pulmovision.entity.config_entity import (
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig,
    ModelTrainerConfig,
    ModelEvaluationConfig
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

        # Load configuration files
        self.config = read_yaml(self.config_path)

        self.params = read_yaml(self.params_path)

        # Validate configuration
        self.validate_config()

        # Initialize logging
        self.logger = setup_logger(
            log_dir=(
                self.project_root
                / self.config["logging"]["log_dir"]
            ),
            level=self.config["logging"]["level"]
        )

        # Create artifact directories
        self.create_artifact_directories()

        self.logger.info(
            "Configuration initialized successfully"
        )

    # =========================================
    # Configuration Validation
    # =========================================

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
            "models",
            "loss",
            "early_stopping",
            "model_training"
        ]

        for section in required_parameters:

            if section not in self.params:

                raise ConfigurationError(
                    f"Missing parameter section: {section}"
                )

        # Training parameters
        training = self.params["training"]

        if (
            type(training["batch_size"]) is not int
            or training["batch_size"] <= 0
        ):

            raise ConfigurationError(
                "Batch size must be a positive integer"
            )

        if (
            type(training["epochs"]) is not int
            or training["epochs"] <= 0
        ):

            raise ConfigurationError(
                "Epoch count must be a positive integer"
            )

        if (
            type(training["patience"]) is not int
            or training["patience"] <= 0
        ):

            raise ConfigurationError(
                "Training patience must be a positive integer"
            )

        if (
            type(training["num_workers"]) is not int
            or training["num_workers"] < 0
        ):

            raise ConfigurationError(
                "num_workers must be a non-negative integer"
            )

        if not 0 <= training["threshold"] <= 1:

            raise ConfigurationError(
                "Threshold must be between 0 and 1"
            )

        # Fine-tuning parameters
        fine_tuning = self.params["fine_tuning"]

        if (
            type(fine_tuning["epochs"]) is not int
            or fine_tuning["epochs"] <= 0
        ):

            raise ConfigurationError(
                "Fine-tuning epochs must be a positive integer"
            )

        if (
            type(fine_tuning["patience"]) is not int
            or fine_tuning["patience"] <= 0
        ):

            raise ConfigurationError(
                "Fine-tuning patience must be a positive integer"
            )

        if fine_tuning["backbone_lr"] <= 0:

            raise ConfigurationError(
                "Backbone learning rate must be positive"
            )

        if fine_tuning["classifier_lr"] <= 0:

            raise ConfigurationError(
                "Classifier learning rate must be positive"
            )

        # Normalization parameters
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

        # Model training parameters
        model_training = self.params["model_training"]

        if not isinstance(
            model_training["pretrained"],
            bool
        ):

            raise ConfigurationError(
                "Pretrained must be a boolean"
            )

        # Loss parameters
        if not isinstance(
            self.params["loss"]["use_pos_weight"],
            bool
        ):

            raise ConfigurationError(
                "use_pos_weight must be a boolean"
            )

        # Early stopping parameters
        early_stopping = self.params["early_stopping"]

        if early_stopping["mode"] not in ("min", "max"):

            raise ConfigurationError(
                "Early stopping mode must be min or max"
            )

        if early_stopping["min_delta"] < 0:

            raise ConfigurationError(
                "Minimum delta cannot be negative"
            )

        if not isinstance(
            early_stopping["restore_best_weights"],
            bool
        ):

            raise ConfigurationError(
                "restore_best_weights must be a boolean"
            )

        # Model availability
        if not isinstance(self.params["models"], list):

            raise ConfigurationError(
                "Models must be provided as a list"
            )

        if not self.params["models"]:

            raise ConfigurationError(
                "At least one model must be configured"
            )

    # =========================================
    # Artifact Directories
    # =========================================

    def create_artifact_directories(self):

        artifacts = self.config["artifacts"]

        directories = [
            self.project_root / artifacts["root_dir"],
            self.project_root / artifacts["model_dir"],
            self.project_root / artifacts["metrics_dir"],
            self.project_root / artifacts["plots_dir"]
        ]

        create_directories(directories)

    # =========================================
    # General Configuration
    # =========================================

    def get_data_config(self):

        return self.config["data"]

    def get_training_params(self):

        return self.params["training"]

    def get_models(self):

        return self.params["models"]

    # =========================================
    # Data Ingestion Configuration
    # =========================================

    def get_data_ingestion_config(self):

        data = self.config["data"]

        return DataIngestionConfig(

            dataset_name=data["dataset_name"],

            raw_dir=(
                self.project_root
                / data["raw_dir"]
            ),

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

    # =========================================
    # Data Validation Configuration
    # =========================================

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

    # =========================================
    # Data Transformation Configuration
    # =========================================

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

    # =========================================
    # Model Training Configuration
    # =========================================

    def get_model_trainer_config(
        self,
        model_name,
        stage="frozen"
    ):

        model_name = model_name.strip().lower()

        stage = stage.strip().lower()

        if model_name not in self.params["models"]:

            raise ConfigurationError(
                f"Unsupported model: {model_name}"
            )

        if stage not in ("frozen", "fine_tuned"):

            raise ConfigurationError(
                f"Unsupported training stage: {stage}"
            )

        training = self.params["training"]

        fine_tuning = self.params["fine_tuning"]

        artifacts = self.config["artifacts"]

        if stage == "frozen":

            epochs = training["epochs"]

            patience = training["patience"]

        else:

            epochs = fine_tuning["epochs"]

            patience = fine_tuning["patience"]

        return ModelTrainerConfig(

            model_name=model_name,

            stage=stage,

            epochs=epochs,

            patience=patience,

            threshold=training["threshold"],

            pretrained=self.params[
                "model_training"
            ]["pretrained"],

            model_dir=(
                self.project_root
                / artifacts["model_dir"]
            ),

            metrics_dir=(
                self.project_root
                / artifacts["metrics_dir"]
            ),

            optimizer_config=self.params[
                "optimizer"
            ].copy(),

            fine_tuning_config=fine_tuning.copy(),

            scheduler_config=self.params[
                "scheduler"
            ].copy(),

            early_stopping_config=self.params[
                "early_stopping"
            ].copy(),

            loss_config=self.params[
                "loss"
            ].copy()
        )

    # =========================================
    # Model Evaluation Configuration
    # =========================================

    def get_model_evaluation_config(
        self,
        model_name: str,
        stage: str
    ) -> ModelEvaluationConfig:

        # Normalize user input
        model_name = model_name.strip().lower()

        stage = stage.strip().lower()

        # Validate model name
        supported_models = self.params["models"]

        if model_name not in supported_models:

            raise ConfigurationError(
                f"Unsupported model: {model_name}. "
                f"Available models: {supported_models}"
            )

        # Validate training stage
        supported_stages = (
            "frozen",
            "fine_tuned"
        )

        if stage not in supported_stages:

            raise ConfigurationError(
                f"Unsupported stage: {stage}. "
                f"Available stages: {supported_stages}"
            )

        artifacts = self.config["artifacts"]

        # Locate the best saved checkpoint
        checkpoint_path = (
            self.project_root
            / artifacts["model_dir"]
            / model_name
            / stage
            / "best.pth"
        )

        # Create evaluation output directories
        evaluation_dir = (
            self.project_root
            / artifacts["root_dir"]
            / "evaluation"
            / model_name
            / stage
        )

        metrics_dir = (
            evaluation_dir
            / "metrics"
        )

        predictions_dir = (
            evaluation_dir
            / "predictions"
        )

        create_directories([
            metrics_dir,
            predictions_dir
        ])

        return ModelEvaluationConfig(

            model_name=model_name,

            stage=stage,

            checkpoint_path=checkpoint_path,

            metrics_dir=metrics_dir,

            predictions_dir=predictions_dir,

            threshold=self.params[
                "training"
            ]["threshold"]
        )