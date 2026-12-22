import torch

from pulmovision.config.configuration import (
    ConfigurationManager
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

from pulmovision.exception import DataTransformationError

from pulmovision.logger import logger

from pulmovision.utils.common import (
    set_seed,
    get_device
)


def main():

    config = ConfigurationManager()

    logger.info(
        "Starting PulmoVision pipeline"
    )

    set_seed(
        config.config["project"]["seed"]
    )

    device = get_device()

    # =====================================
    # STAGE 1: DATA INGESTION
    # =====================================

    logger.info("=" * 60)
    logger.info("STAGE 1: DATA INGESTION")
    logger.info("=" * 60)

    ingestion_config = (
        config.get_data_ingestion_config()
    )

    ingestion = DataIngestion(
        config=ingestion_config
    )

    ingestion_artifact = (
        ingestion.initiate_data_ingestion()
    )

    logger.info(
        "Stage 1 completed successfully"
    )

    # =====================================
    # STAGE 2: DATA VALIDATION
    # =====================================

    logger.info("=" * 60)
    logger.info("STAGE 2: DATA VALIDATION")
    logger.info("=" * 60)

    validation_config = (
        config.get_data_validation_config()
    )

    validation = DataValidation(

        config=validation_config,

        ingestion_artifact=ingestion_artifact

    )

    validation_artifact = (
        validation.initiate_data_validation()
    )

    logger.info(
        "Stage 2 completed successfully"
    )

    # =====================================
    # STAGE 3: DATA TRANSFORMATION
    # =====================================

    logger.info("=" * 60)
    logger.info("STAGE 3: DATA TRANSFORMATION")
    logger.info("=" * 60)

    transformation_config = (
        config.get_data_transformation_config()
    )

    transformation = DataTransformation(

        config=transformation_config,

        ingestion_artifact=ingestion_artifact,

        validation_artifact=validation_artifact

    )

    transformation_artifact = (
        transformation.initiate_data_transformation()
    )

    train_loader = transformation_artifact.train_loader

    val_loader = transformation_artifact.val_loader

    # Inspect a training batch

    images, labels = next(iter(train_loader))

    logger.info(
        f"Training image shape: {images.shape}"
    )

    logger.info(
        f"Training label shape: {labels.shape}"
    )

    logger.info(
        f"Image dtype: {images.dtype}"
    )

    logger.info(
        f"Label dtype: {labels.dtype}"
    )

    # Verify transformed tensor dimensions

    image_size = transformation_config.image_size

    expected_shape = (3, image_size, image_size)

    if tuple(images.shape[1:]) != expected_shape:

        raise DataTransformationError(
            f"Unexpected image shape: {images.shape}"
        )

    if labels.shape != (images.size(0), 1):

        raise DataTransformationError(
            f"Unexpected label shape: {labels.shape}"
        )

    if not torch.isfinite(images).all():

        raise DataTransformationError(
            "Non-finite image values detected"
        )

    if labels.dtype != torch.float32:

        raise DataTransformationError(
            "Labels must be float32"
        )

    # Inspect validation batch

    val_images, val_labels = next(
        iter(val_loader)
    )

    logger.info(
        f"Validation image shape: {val_images.shape}"
    )

    logger.info(
        f"Validation label shape: {val_labels.shape}"
    )

    # Test GPU transfer

    images = images.to(device)

    labels = labels.to(device)

    logger.info(
        f"Image device: {images.device}"
    )

    logger.info(
        f"Label device: {labels.device}"
    )

    logger.info(
        "Stage 3 completed successfully"
    )

    logger.info(
        "Data pipeline is ready for model training"
    )


if __name__ == "__main__":

    try:

        main()

    except Exception:

        logger.exception(
            "PulmoVision pipeline failed"
        )

        raise