import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from PIL import Image

from torch.utils.data import (
    Dataset,
    DataLoader,
    RandomSampler,
    SequentialSampler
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

from pulmovision.entity.config_entity import (
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig
)

from pulmovision.exception import (
    DataTransformationError
)


# Synthetic dataset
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

        image = Image.fromarray(
            self.imgs[index]
        )

        label = self.labels[index]

        return image, label


# Ingestion configuration
@pytest.fixture
def ingestion_config(tmp_path):

    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"

    raw_dir.mkdir()
    processed_dir.mkdir()

    split_file = processed_dir / "clean_splits.json"

    splits = {

        "train_indices": list(range(22)),

        "val_indices": list(range(10)),

        "official_test_indices": list(range(10)),

        "unique_test_indices": list(range(9))
    }

    split_file.write_text(
        json.dumps(splits),
        encoding="utf-8"
    )

    return DataIngestionConfig(

        dataset_name="PneumoniaMNIST",

        raw_dir=raw_dir,

        processed_dir=processed_dir,

        split_file=split_file,

        image_size=224
    )


# Validation configuration
@pytest.fixture
def validation_config(tmp_path):

    return DataValidationConfig(

        expected_train_size=22,

        expected_val_size=10,

        expected_test_size=10,

        expected_unique_test_size=9,

        image_size=224,

        valid_labels=(0, 1),

        expected_dtype="uint8",

        report_file=tmp_path / "validation_report.json"
    )


# Transformation configuration
@pytest.fixture
def transformation_config():

    return DataTransformationConfig(

        image_size=224,

        batch_size=8,

        num_workers=0,

        rotation=5,

        translation=0.03,

        scale_min=0.98,

        scale_max=1.02,

        brightness=0.1,

        contrast=0.1,

        mean=(0.485, 0.456, 0.406),

        std=(0.229, 0.224, 0.225),

        seed=42
    )


# Mock raw dataset loading
@pytest.fixture
def ingestion_artifact(
    monkeypatch,
    ingestion_config
):

    train = DummyDataset(25, seed=42)

    val = DummyDataset(10, seed=43)

    test = DummyDataset(10, seed=44)

    # Simulate one duplicate in official test data
    test.imgs[9] = test.imgs[1].copy()
    test.labels[9] = test.labels[1].copy()

    datasets = {

        "train": train,

        "val": val,

        "test": test
    }

    def mock_load_raw_dataset(self, split):

        return datasets[split]

    monkeypatch.setattr(

        DataIngestion,

        "load_raw_dataset",

        mock_load_raw_dataset
    )

    ingestion = DataIngestion(
        ingestion_config
    )

    return ingestion.initiate_data_ingestion()


# Run actual validation
@pytest.fixture
def validation_artifact(
    validation_config,
    ingestion_artifact
):

    validation = DataValidation(

        validation_config,

        ingestion_artifact
    )

    return validation.initiate_data_validation()


# Run actual transformation
@pytest.fixture
def transformation_artifact(

    transformation_config,

    ingestion_artifact,

    validation_artifact
):

    transformation = DataTransformation(

        transformation_config,

        ingestion_artifact,

        validation_artifact
    )

    return transformation.initiate_data_transformation()


# Test 1: Clean indices applied correctly
def test_clean_indices(ingestion_artifact):

    dataset = ingestion_artifact.train_dataset

    assert len(dataset.dataset) == 25

    assert len(dataset) == 22

    assert list(dataset.indices) == list(range(22))


# Test 2: Dataset sizes
def test_dataset_sizes(ingestion_artifact):

    assert len(ingestion_artifact.train_dataset) == 22

    assert len(ingestion_artifact.val_dataset) == 10

    assert len(ingestion_artifact.test_dataset) == 10

    assert len(
        ingestion_artifact.unique_test_dataset
    ) == 9


# Test 3: Ingestion and validation integration
def test_ingestion_validation(validation_artifact):

    assert validation_artifact.validation_status is True


# Test 4: DataLoader creation
def test_dataloader_creation(transformation_artifact):

    loaders = [

        transformation_artifact.train_loader,

        transformation_artifact.val_loader,

        transformation_artifact.test_loader,

        transformation_artifact.unique_test_loader
    ]

    for loader in loaders:

        assert isinstance(loader, DataLoader)


# Test 5: Batch dimensions
def test_batch_dimensions(transformation_artifact):

    loader = transformation_artifact.train_loader

    images, labels = next(iter(loader))

    assert images.shape == (8, 3, 224, 224)

    assert labels.shape == (8, 1)

    assert images.dtype == torch.float32

    assert labels.dtype == torch.float32


# Test 6: Number of batches
def test_batch_count(transformation_artifact):

    assert len(
        transformation_artifact.train_loader
    ) == 3

    assert len(
        transformation_artifact.val_loader
    ) == 2

    assert len(
        transformation_artifact.test_loader
    ) == 2

    assert len(
        transformation_artifact.unique_test_loader
    ) == 2


# Test 7: Last batch retention
def test_last_batch(transformation_artifact):

    loader = transformation_artifact.train_loader

    batch_sizes = [

        images.shape[0]

        for images, labels in loader
    ]

    assert batch_sizes == [8, 8, 6]

    assert sum(batch_sizes) == 22


# Test 8: Training shuffle
def test_training_shuffle(transformation_artifact):

    loader = transformation_artifact.train_loader

    assert isinstance(
        loader.sampler,
        RandomSampler
    )


# Test 9: Evaluation loaders must be sequential
def test_evaluation_sampler(transformation_artifact):

    loaders = [

        transformation_artifact.val_loader,

        transformation_artifact.test_loader,

        transformation_artifact.unique_test_loader
    ]

    for loader in loaders:

        assert isinstance(
            loader.sampler,
            SequentialSampler
        )


# Test 10: Deterministic validation
def test_validation_determinism(
    transformation_artifact
):

    loader = transformation_artifact.val_loader

    images1, labels1 = next(iter(loader))

    images2, labels2 = next(iter(loader))

    assert torch.equal(images1, images2)

    assert torch.equal(labels1, labels2)


# Test 11: Failed validation blocks transformation
def test_failed_validation_blocks_transformation(

    transformation_config,

    ingestion_artifact,

    validation_artifact
):

    failed_validation = replace(

        validation_artifact,

        validation_status=False
    )

    with pytest.raises(DataTransformationError):

        transformation = DataTransformation(

            transformation_config,

            ingestion_artifact,

            failed_validation
        )

        transformation.initiate_data_transformation()


# Test 12: Complete data pipeline
def test_complete_data_pipeline(
    transformation_artifact
):

    loader = transformation_artifact.train_loader

    total_samples = 0

    for images, labels in loader:

        assert images.ndim == 4

        assert labels.ndim == 2

        assert images.shape[0] == labels.shape[0]

        assert torch.isfinite(images).all()

        assert torch.isfinite(labels).all()

        assert torch.all(
            (labels == 0) | (labels == 1)
        )

        total_samples += images.shape[0]

    assert total_samples == 22