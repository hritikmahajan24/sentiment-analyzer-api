"""Application logging configuration."""

import logging

LOGGER_NAME = "sentimentai"


def configure_logging() -> logging.Logger:
    """Configure one named console logger without duplicate handlers."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s %(name)s %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
            )
        )
        logger.addHandler(handler)

    return logger


application_logger = configure_logging()
