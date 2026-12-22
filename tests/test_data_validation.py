import numpy as np
import pytest

from PIL import Image
from torch.utils.data import Dataset, Subset

from pulmovision.components.data_validation import (
    DataValidation
)

from pulmovision.entity.config_entity import (
    DataValidationConfig,
    DataIngestionArtifact
)

from pulmovision.exception import DataValidationError


class DummyDataset(Dataset):

    def __init__(self, size, seed):

        rng = np.random.default_rng(seed)

        self.imgs = rng.integers(
            low=0,
            high=256,
            size=(size, 224, 224),
            dtype=np.uint8
        )

        self.labels = np.array(
            [[i % 2] for i in range(size)],
            dtype=np.int64
        )

    def __len__(self):

        return len(self.imgs)

    def __getitem__(self, index):

        return (
            Image.fromarray(self.imgs[index]),
            self.labels[index]
        )


@pytest.fixture
def validation_config(tmp_path):

    return DataValidationConfig(

        expected_train_size=20,
        expected_val_size=10,
        expected_test_size=10,
        expected_unique_test_size=10,

        image_size=224,

        valid_labels=(0, 1),

        expected_dtype="uint8",

        report_file=tmp_path / "validation_report.json"
    )


@pytest.fixture
def ingestion_artifact():

    train = DummyDataset(20, seed=42)

    val = DummyDataset(10, seed=43)

    test = DummyDataset(10, seed=44)

    return DataIngestionArtifact(

        train_dataset=Subset(
            train, list(range(20))
        ),

        val_dataset=Subset(
            val, list(range(10))
        ),

        test_dataset=Subset(
            test, list(range(10))
        ),

        unique_test_dataset=Subset(
            test, list(range(10))
        )
    )


@pytest.fixture
def validator(validation_config, ingestion_artifact):

    return DataValidation(
        validation_config,
        ingestion_artifact
    )


# Test 1: Valid dataset
def test_valid_dataset(validator):

    result = validator.initiate_data_validation()

    assert result.validation_status is True


# Test 2: Report generation
def test_validation_report(validator, validation_config):

    validator.initiate_data_validation()

    assert validation_config.report_file.exists()


# Test 3: Invalid label
def test_invalid_label(validator, ingestion_artifact):

    ingestion_artifact.train_dataset.dataset.labels[0] = [7]

    with pytest.raises(DataValidationError):

        validator.initiate_data_validation()


# Test 4: Duplicate training image
def test_duplicate_training_image(
    validator,
    ingestion_artifact
):

    images = ingestion_artifact.train_dataset.dataset.imgs

    images[2] = images[0].copy()

    with pytest.raises(DataValidationError):

        validator.initiate_data_validation()


# Test 5: Train-validation leakage
def test_train_validation_leakage(
    validator,
    ingestion_artifact
):

    train = ingestion_artifact.train_dataset.dataset

    val = ingestion_artifact.val_dataset.dataset

    val.imgs[0] = train.imgs[0].copy()

    with pytest.raises(DataValidationError):

        validator.initiate_data_validation()


# Test 6: Train-test leakage
def test_train_test_leakage(
    validator,
    ingestion_artifact
):

    train = ingestion_artifact.train_dataset.dataset

    test = ingestion_artifact.test_dataset.dataset

    test.imgs[0] = train.imgs[0].copy()

    with pytest.raises(DataValidationError):

        validator.initiate_data_validation()


# Test 7: Incorrect image dimensions
def test_invalid_image_size(
    validator,
    ingestion_artifact
):

    train = ingestion_artifact.train_dataset.dataset

    train.imgs = train.imgs[:, :100, :100]

    with pytest.raises(DataValidationError):

        validator.initiate_data_validation()


# Test 8: Incorrect image dtype
def test_invalid_image_dtype(
    validator,
    ingestion_artifact
):

    train = ingestion_artifact.train_dataset.dataset

    train.imgs = train.imgs.astype(np.float32)

    with pytest.raises(DataValidationError):

        validator.initiate_data_validation()


# Test 9: Invalid index
def test_invalid_dataset_index(
    validator,
    ingestion_artifact
):

    ingestion_artifact.train_dataset.indices[0] = 999

    with pytest.raises(DataValidationError):

        validator.initiate_data_validation()


# Test 10: Missing training samples
def test_missing_training_samples(
    validator,
    ingestion_artifact
):

    ingestion_artifact.train_dataset.indices.pop()

    with pytest.raises(DataValidationError):

        validator.initiate_data_validation()