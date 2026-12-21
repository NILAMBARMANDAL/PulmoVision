import logging
import sys

from pathlib import Path
from logging.handlers import RotatingFileHandler


def setup_logger(
    log_dir="logs",
    level="INFO"
):

    log_dir = Path(log_dir)

    log_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    log_file = log_dir / "pulmovision.log"

    logger = logging.getLogger("pulmovision")

    logger.setLevel(level.upper())

    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s "
        "[%(filename)s:%(lineno)d] "
        "%(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8"
    )

    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(
        sys.stdout
    )

    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)

    logger.addHandler(console_handler)

    return logger


logger = logging.getLogger("pulmovision")