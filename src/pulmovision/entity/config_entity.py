from dataclasses import dataclass
from pathlib import Path

from torch.utils.data import Dataset, DataLoader


# =========================================
# Data Ingestion
# =========================================

@dataclass(frozen=True)
class DataIngestionConfig:

    dataset_name: str
    raw_dir: Path
    processed_dir: Path
    split_file: Path
    image_size: int


@dataclass(frozen=True)
class DataIngestionArtifact:

    train_dataset: Dataset
    val_dataset: Dataset
    test_dataset: Dataset
    unique_test_dataset: Dataset


# =========================================
# Data Validation
# =========================================

@dataclass(frozen=True)
class DataValidationConfig:

    expected_train_size: int
    expected_val_size: int
    expected_test_size: int
    expected_unique_test_size: int

    image_size: int
    valid_labels: tuple[int, ...]
    expected_dtype: str

    report_file: Path


@dataclass(frozen=True)
class DataValidationArtifact:

    validation_status: bool
    report_file: Path
    report: dict


# =========================================
# Data Transformation
# =========================================

@dataclass(frozen=True)
class DataTransformationConfig:

    image_size: int
    batch_size: int
    num_workers: int

    rotation: float
    translation: float

    scale_min: float
    scale_max: float

    brightness: float
    contrast: float

    mean: tuple[float, ...]
    std: tuple[float, ...]

    seed: int


@dataclass(frozen=True)
class DataTransformationArtifact:

    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    unique_test_loader: DataLoader


# =========================================
# Model Training
# =========================================

@dataclass(frozen=True)
class ModelTrainerConfig:

    model_name: str
    stage: str

    epochs: int
    patience: int
    threshold: float

    pretrained: bool

    model_dir: Path
    metrics_dir: Path

    optimizer_config: dict
    fine_tuning_config: dict
    scheduler_config: dict
    early_stopping_config: dict
    loss_config: dict


@dataclass(frozen=True)
class ModelTrainerArtifact:

    model_name: str
    stage: str

    best_epoch: int
    best_val_loss: float

    best_model_path: Path
    last_model_path: Path
    history_path: Path

    total_epochs: int
    early_stopped: bool


# =========================================
# Model Evaluation
# =========================================

@dataclass(frozen=True)
class ModelEvaluationConfig:

    model_name: str
    stage: str

    checkpoint_path: Path

    metrics_dir: Path
    predictions_dir: Path

    threshold: float


@dataclass(frozen=True)
class ModelEvaluationArtifact:

    model_name: str
    stage: str
    split: str

    checkpoint_epoch: int

    metrics: dict

    metrics_path: Path
    predictions_path: Path

    inference_time_seconds: float
    total_samples: int


# =========================================
# Threshold Optimization
# =========================================

@dataclass(frozen=True)
class ThresholdOptimizationConfig:

    model_name: str
    stage: str

    predictions_path: Path
    output_dir: Path

    default_threshold: float
    minimum_recall: float

    strategies: tuple[str, ...]

    selection_strategy: str
    tie_breaker: str

    use_unique_probabilities: bool


@dataclass(frozen=True)
class ThresholdOptimizationArtifact:

    model_name: str
    stage: str

    selected_strategy: str
    selected_threshold: float

    default_metrics: dict
    optimized_metrics: dict

    threshold_table_path: Path
    strategy_comparison_path: Path
    selected_threshold_path: Path