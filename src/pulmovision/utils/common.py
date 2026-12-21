import json
import random

from pathlib import Path

import numpy as np
import torch
import yaml

from pulmovision.logger import logger

from pulmovision.exception import ConfigurationError


def read_yaml(file_path):

    file_path = Path(file_path)

    try:

        with file_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            content = yaml.safe_load(file)

        if not isinstance(content, dict):

            raise ConfigurationError(
                f"Invalid YAML structure: {file_path}"
            )

        logger.info(
            f"YAML loaded: {file_path}"
        )

        return content

    except (OSError, yaml.YAMLError) as e:

        raise ConfigurationError(
            f"Could not load YAML: {file_path}"
        ) from e


def read_json(file_path):

    file_path = Path(file_path)

    try:

        with file_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            content = json.load(file)

        logger.info(
            f"JSON loaded: {file_path}"
        )

        return content

    except (OSError, json.JSONDecodeError) as e:

        raise ConfigurationError(
            f"Could not load JSON: {file_path}"
        ) from e


def save_json(file_path, data):

    file_path = Path(file_path)

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with file_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4
        )

    logger.info(
        f"JSON saved: {file_path}"
    )


def create_directories(paths):

    for path in paths:

        path = Path(path)

        path.mkdir(
            parents=True,
            exist_ok=True
        )

        logger.info(
            f"Directory ready: {path}"
        )


def set_seed(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    logger.info(
        f"Random seed set to {seed}"
    )


def get_device():

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    logger.info(
        f"Using device: {device}"
    )

    if device.type == "cuda":

        logger.info(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    return device