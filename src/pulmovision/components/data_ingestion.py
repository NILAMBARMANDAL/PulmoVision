from medmnist import PneumoniaMNIST
from torch.utils.data import Subset

from pulmovision.logger import logger

from pulmovision.exception import DataIngestionError

from pulmovision.utils.common import (
    read_json,
    create_directories
)

from pulmovision.entity.config_entity import (
    DataIngestionConfig,
    DataIngestionArtifact
)


class DataIngestion:

    def __init__(self, config: DataIngestionConfig):

        self.config = config

    def load_raw_dataset(self, split: str):

        logger.info(
            f"Loading raw dataset: {split}"
        )

        if self.config.dataset_name != "PneumoniaMNIST":

            raise DataIngestionError(
                f"Unsupported dataset: {self.config.dataset_name}"
            )

        dataset = PneumoniaMNIST(

            split=split,

            root=str(self.config.raw_dir),

            download=False,

            size=self.config.image_size

        )

        logger.info(
            f"Loaded {len(dataset)} raw {split} images"
        )

        return dataset

    def load_clean_splits(self):

        logger.info(
            "Loading cleaned dataset indices"
        )

        if not self.config.split_file.is_file():

            raise DataIngestionError(
                f"Clean split file missing: {self.config.split_file}"
            )

        splits = read_json(
            self.config.split_file
        )

        required_keys = [

            "train_indices",
            "val_indices",
            "official_test_indices",
            "unique_test_indices"

        ]

        for key in required_keys:

            if key not in splits:

                raise DataIngestionError(
                    f"Missing split key: {key}"
                )

        return splits

    def initiate_data_ingestion(self):

        try:

            logger.info(
                "Starting data ingestion"
            )

            create_directories([

                self.config.raw_dir,

                self.config.processed_dir

            ])

            # Load original datasets

            raw_train = self.load_raw_dataset(
                "train"
            )

            raw_val = self.load_raw_dataset(
                "val"
            )

            raw_test = self.load_raw_dataset(
                "test"
            )

            # Load cleaned split information

            splits = self.load_clean_splits()

            # Apply cleaned indices

            train_dataset = Subset(

                raw_train,

                splits["train_indices"]

            )

            val_dataset = Subset(

                raw_val,

                splits["val_indices"]

            )

            test_dataset = Subset(

                raw_test,

                splits["official_test_indices"]

            )

            unique_test_dataset = Subset(

                raw_test,

                splits["unique_test_indices"]

            )

            logger.info(
                f"Clean training images: {len(train_dataset)}"
            )

            logger.info(
                f"Validation images: {len(val_dataset)}"
            )

            logger.info(
                f"Official test images: {len(test_dataset)}"
            )

            logger.info(
                f"Unique test images: {len(unique_test_dataset)}"
            )

            artifact = DataIngestionArtifact(

                train_dataset=train_dataset,

                val_dataset=val_dataset,

                test_dataset=test_dataset,

                unique_test_dataset=unique_test_dataset

            )

            logger.info(
                "Data ingestion completed successfully"
            )

            return artifact

        except DataIngestionError:

            raise

        except Exception as e:

            raise DataIngestionError(
                f"Data ingestion failed: {e}"
            ) from e