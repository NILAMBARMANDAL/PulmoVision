from pulmovision.config.configuration import (
    ConfigurationManager
)

from pulmovision.logger import logger

from pulmovision.utils.common import (
    read_json,
    set_seed,
    get_device
)


def main():

    config = ConfigurationManager()

    logger.info(
        "PulmoVision training pipeline initialized"
    )

    set_seed(
        config.config["project"]["seed"]
    )

    device = get_device()

    data_config = config.get_data_config()

    training_params = config.get_training_params()

    models = config.get_models()

    split_path = (
        config.project_root
        / data_config["split_file"]
    )

    splits = read_json(split_path)

    logger.info(
        f"Dataset: {data_config['dataset_name']}"
    )

    logger.info(
        f"Training images: {len(splits['train_indices'])}"
    )

    logger.info(
        f"Validation images: {len(splits['val_indices'])}"
    )

    logger.info(
        f"Test images: {len(splits['official_test_indices'])}"
    )

    logger.info(
        f"Batch size: {training_params['batch_size']}"
    )

    logger.info(
        f"Epochs: {training_params['epochs']}"
    )

    logger.info(
        f"Models: {models}"
    )

    logger.info(
        f"Training device: {device}"
    )

    logger.info(
        "Pipeline configuration test successful"
    )


if __name__ == "__main__":

    try:

        main()

    except Exception:

        logger.exception(
            "Pipeline initialization failed"
        )

        raise