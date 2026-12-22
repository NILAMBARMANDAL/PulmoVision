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