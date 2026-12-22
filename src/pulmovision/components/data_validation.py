import hashlib

import numpy as np

from collections import Counter
from datetime import datetime, timezone
from numbers import Integral

from torch.utils.data import Subset

from pulmovision.logger import logger

from pulmovision.exception import DataValidationError

from pulmovision.utils.common import save_json

from pulmovision.entity.config_entity import (
    DataValidationConfig,
    DataValidationArtifact,
    DataIngestionArtifact
)


class DataValidation:

    def __init__(
        self,
        config: DataValidationConfig,
        ingestion_artifact: DataIngestionArtifact
    ):

        self.config = config

        self.ingestion_artifact = ingestion_artifact

        self.report = {}

    @staticmethod
    def generate_hash(image):

        return hashlib.sha256(
            image.tobytes()
        ).hexdigest()

    def validate_dataset(
        self,
        dataset,
        name,
        expected_size,
        allow_duplicates=False,
        check_labels=True
    ):

        logger.info(f"Validating {name} dataset")

        if not isinstance(dataset, Subset):

            raise DataValidationError(
                f"{name} must be a PyTorch Subset"
            )

        raw_dataset = dataset.dataset

        indices = list(dataset.indices)

        if len(indices) != expected_size:

            raise DataValidationError(
                f"{name}: Expected {expected_size} "
                f"images, received {len(indices)}"
            )

        # Check index validity

        for idx in indices:

            if (
                isinstance(idx, bool)
                or not isinstance(idx, Integral)
                or idx < 0
                or idx >= len(raw_dataset)
            ):

                raise DataValidationError(
                    f"{name}: Invalid index {idx}"
                )

        if len(indices) != len(set(indices)):

            raise DataValidationError(
                f"{name}: Repeated dataset indices detected"
            )

        hashes = []

        labels = []

        expected_shape = (
            self.config.image_size,
            self.config.image_size
        )

        for idx in indices:

            image = raw_dataset.imgs[idx]

            # Check image dimensions

            if image.shape != expected_shape:

                raise DataValidationError(
                    f"{name}: Invalid image shape "
                    f"{image.shape} at index {idx}"
                )

            # Check image data type

            if image.dtype != np.dtype(
                self.config.expected_dtype
            ):

                raise DataValidationError(
                    f"{name}: Invalid dtype "
                    f"{image.dtype} at index {idx}"
                )

            # Check pixel values

            if not np.isfinite(image).all():

                raise DataValidationError(
                    f"{name}: Invalid pixel values "
                    f"at index {idx}"
                )

            # Check development labels

            if check_labels:

                label = raw_dataset.labels[idx].item()

                if label not in self.config.valid_labels:

                    raise DataValidationError(
                        f"{name}: Invalid label "
                        f"{label} at index {idx}"
                    )

                labels.append(int(label))

            hashes.append(
                self.generate_hash(image)
            )

        unique_hashes = set(hashes)

        duplicate_count = (
            len(hashes) - len(unique_hashes)
        )

        if duplicate_count > 0 and not allow_duplicates:

            raise DataValidationError(
                f"{name}: {duplicate_count} "
                f"duplicate images detected"
            )

        if check_labels:

            if set(labels) != set(self.config.valid_labels):

                raise DataValidationError(
                    f"{name}: One or more classes missing"
                )

        self.report[name] = {

            "total_images": len(indices),

            "unique_images": len(unique_hashes),

            "duplicate_images": duplicate_count,

            "image_size": list(expected_shape),

            "dtype": self.config.expected_dtype

        }

        if check_labels:

            self.report[name]["class_distribution"] = {
                str(key): int(value)
                for key, value in Counter(labels).items()
            }

        logger.info(
            f"{name}: {len(indices)} images validated"
        )

        logger.info(
            f"{name}: {duplicate_count} duplicates"
        )

        return unique_hashes

    def initiate_data_validation(self):

        self.report = {

            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "validation_status": False

        }

        try:

            logger.info(
                "Starting automated data validation"
            )

            artifact = self.ingestion_artifact

            # Validate training dataset

            train_hashes = self.validate_dataset(

                dataset=artifact.train_dataset,

                name="train",

                expected_size=(
                    self.config.expected_train_size
                )

            )

            # Validate validation dataset

            val_hashes = self.validate_dataset(

                dataset=artifact.val_dataset,

                name="validation",

                expected_size=(
                    self.config.expected_val_size
                )

            )

            # Validate official test structure
            # Preserve the three known duplicate copies

            test_hashes = self.validate_dataset(

                dataset=artifact.test_dataset,

                name="official_test",

                expected_size=(
                    self.config.expected_test_size
                ),

                allow_duplicates=True,

                check_labels=False

            )

            # Validate deduplicated test structure

            unique_test_hashes = self.validate_dataset(

                dataset=artifact.unique_test_dataset,

                name="unique_test",

                expected_size=(
                    self.config.expected_unique_test_size
                ),

                check_labels=False

            )

            # Ensure unique test set represents
            # every distinct official test image

            if unique_test_hashes != test_hashes:

                raise DataValidationError(
                    "Unique test images do not match "
                    "the official test image set"
                )

            # Check exact cross-split leakage

            overlap = {

                "train_val": len(
                    train_hashes & val_hashes
                ),

                "train_test": len(
                    train_hashes & test_hashes
                ),

                "val_test": len(
                    val_hashes & test_hashes
                )
            }

            self.report["cross_split_overlap"] = overlap

            logger.info(
                f"Cross-split overlap: {overlap}"
            )

            if any(overlap.values()):

                raise DataValidationError(
                    f"Exact data leakage detected: {overlap}"
                )

            self.report["validation_status"] = True

            save_json(
                self.config.report_file,
                self.report
            )

            logger.info(
                "Data validation completed successfully"
            )

            return DataValidationArtifact(

                validation_status=True,

                report_file=self.config.report_file,

                report=self.report

            )

        except Exception as e:

            self.report["validation_status"] = False

            self.report["error"] = str(e)

            logger.error(
                f"Data validation failed: {e}"
            )

            try:

                save_json(
                    self.config.report_file,
                    self.report
                )

            except OSError:

                logger.exception(
                    "Could not save validation report"
                )

            if isinstance(e, DataValidationError):

                raise

            raise DataValidationError(
                f"Data validation failed: {e}"
            ) from e