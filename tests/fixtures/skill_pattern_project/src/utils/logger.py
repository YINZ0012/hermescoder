"""Structured logging utilities."""

import logging
from typing import Any


class AppLogger:
    def __init__(self, name: str, level: int = logging.INFO):
        self._logger = logging.getLogger(name)
        self._logger.setLevel(level)

    def info(self, message: str, **fields: Any) -> None:
        self._logger.info("%s %s", message, fields)

    def error(self, message: str, **fields: Any) -> None:
        self._logger.error("%s %s", message, fields)


def get_logger(name: str) -> AppLogger:
    return AppLogger(name)
