"""ORM-style model stubs."""

from dataclasses import dataclass
from datetime import datetime


@dataclass
class User:
    id: int
    email: str
    created_at: datetime


@dataclass
class Order:
    id: int
    user_id: int
    total: float


class ModelRegistry:
    def __init__(self):
        self._models = {"User": User, "Order": Order}

    def list_models(self) -> list[str]:
        return sorted(self._models.keys())
