import torch

from torch.utils.data import Dataset, DataLoader

from torchvision import transforms

from pulmovision.logger import logger

from pulmovision.exception import DataTransformationError

from pulmovision.entity.config_entity import (
    DataIngestionArtifact,
    DataValidationArtifact,
    DataTransformationConfig,
    DataTransformationArtifact
)


class TransformedDataset(Dataset):

    def __init__(self, dataset, transform):

        self.dataset = dataset

        self.transform = transform

    def __len__(self):

        return len(self.dataset)

    def __getitem__(self, idx):

        image, label = self.dataset[idx]

        image = self.transform(image)

        label = torch.as_tensor(
            label,
            dtype=torch.float32
        ).reshape(1)

        return image, label


class DataTransformation:

    def __init__(
        self,
        config: DataTransformationConfig,
        ingestion_artifact: DataIngestionArtifact,
        validation_artifact: DataValidationArtifact
    ):

        self.config = config

        self.ingestion_artifact = ingestion_artifact

        self.validation_artifact = validation_artifact

    def get_train_transform(self):

        return transforms.Compose([

            transforms.RandomAffine(

                degrees=self.config.rotation,

                translate=(
                    self.config.translation,
                    self.config.translation
                ),

                scale=(
                    self.config.scale_min,
                    self.config.scale_max
                ),

                interpolation=(
                    transforms.InterpolationMode.BILINEAR
                )
            ),

            transforms.ColorJitter(

                brightness=self.config.brightness,

                contrast=self.config.contrast
            ),

            transforms.Grayscale(
                num_output_channels=3
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=self.config.mean,
                std=self.config.std
            )

        ])

    def get_eval_transform(self):

        return transforms.Compose([

            transforms.Grayscale(
                num_output_channels=3
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=self.config.mean,
                std=self.config.std
            )

        ])

    def create_loader(self, dataset, shuffle=False):

        generator = torch.Generator()

        generator.manual_seed(self.config.seed)

        return DataLoader(

            dataset=dataset,

            batch_size=self.config.batch_size,

            shuffle=shuffle,

            num_workers=self.config.num_workers,

            pin_memory=torch.cuda.is_available(),

            drop_last=False,

            generator=generator

        )

    def initiate_data_transformation(self):

        try:

            logger.info(
                "Starting data transformation"
            )

            if not self.validation_artifact.validation_status:

                raise DataTransformationError(
                    "Data validation failed. Transformation stopped."
                )

            train_transform = self.get_train_transform()

            eval_transform = self.get_eval_transform()

            logger.info(
                "Image transformations initialized"
            )

            artifact = self.ingestion_artifact

            train_dataset = TransformedDataset(
                artifact.train_dataset,
                train_transform
            )

            val_dataset = TransformedDataset(
                artifact.val_dataset,
                eval_transform
            )

            test_dataset = TransformedDataset(
                artifact.test_dataset,
                eval_transform
            )

            unique_test_dataset = TransformedDataset(
                artifact.unique_test_dataset,
                eval_transform
            )

            train_loader = self.create_loader(
                train_dataset,
                shuffle=True
            )

            val_loader = self.create_loader(
                val_dataset
            )

            test_loader = self.create_loader(
                test_dataset
            )

            unique_test_loader = self.create_loader(
                unique_test_dataset
            )

            logger.info(
                f"Training batches: {len(train_loader)}"
            )

            logger.info(
                f"Validation batches: {len(val_loader)}"
            )

            logger.info(
                f"Official test batches: {len(test_loader)}"
            )

            logger.info(
                f"Unique test batches: {len(unique_test_loader)}"
            )

            transformation_artifact = (
                DataTransformationArtifact(

                    train_loader=train_loader,

                    val_loader=val_loader,

                    test_loader=test_loader,

                    unique_test_loader=unique_test_loader
                )
            )

            logger.info(
                "Data transformation completed successfully"
            )

            return transformation_artifact

        except DataTransformationError:

            raise

        except Exception as e:

            raise DataTransformationError(
                f"Data transformation failed: {e}"
            ) from e