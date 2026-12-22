import numpy as np
import pytest
import torch

from PIL import Image
from torch.utils.data import Dataset

from pulmovision.components.data_transformation import (
    TransformedDataset
)

from torchvision import transforms


class DummyDataset(Dataset):

    def __init__(self, size=10, image_size=224):

        self.size = size

        rng = np.random.default_rng(42)

        self.imgs = rng.integers(
            low=0,
            high=256,
            size=(size, image_size, image_size),
            dtype=np.uint8
        )

        self.labels = np.array(
            [[i % 2] for i in range(size)],
            dtype=np.int64
        )

    def __len__(self):

        return self.size

    def __getitem__(self, index):

        image = Image.fromarray(
            self.imgs[index]
        )

        label = self.labels[index]

        return image, label


@pytest.fixture
def dummy_dataset():

    return DummyDataset()


@pytest.fixture
def image_transform():

    return transforms.Compose([

        transforms.Grayscale(
            num_output_channels=3
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    ])


@pytest.fixture
def transformed_dataset(
    dummy_dataset,
    image_transform
):

    return TransformedDataset(
        dummy_dataset,
        image_transform
    )


# Test 1
def test_dataset_length(transformed_dataset):

    assert len(transformed_dataset) == 10


# Test 2
def test_image_shape(transformed_dataset):

    image, label = transformed_dataset[0]

    assert image.shape == (3, 224, 224)


# Test 3
def test_label_shape(transformed_dataset):

    image, label = transformed_dataset[0]

    assert label.shape == (1,)


# Test 4
def test_image_dtype(transformed_dataset):

    image, label = transformed_dataset[0]

    assert image.dtype == torch.float32


# Test 5
def test_label_dtype(transformed_dataset):

    image, label = transformed_dataset[0]

    assert label.dtype == torch.float32


# Test 6
def test_valid_labels(transformed_dataset):

    for index in range(len(transformed_dataset)):

        image, label = transformed_dataset[index]

        assert label.item() in (0, 1)


# Test 7
def test_finite_pixel_values(transformed_dataset):

    image, label = transformed_dataset[0]

    assert torch.isfinite(image).all()


# Test 8
def test_deterministic_transformation(
    transformed_dataset
):

    image1, label1 = transformed_dataset[0]

    image2, label2 = transformed_dataset[0]

    assert torch.equal(image1, image2)

    assert torch.equal(label1, label2)


# Test 9
def test_invalid_index(transformed_dataset):

    with pytest.raises(IndexError):

        transformed_dataset[100]