"""Shared denoiser interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class BaseDenoiser(ABC):
    """Base class for all denoising methods."""

    name: str
    config: dict[str, Any] = field(default_factory=dict)

    def fit(self, audio: np.ndarray | None = None, sample_rate: int | None = None) -> "BaseDenoiser":
        """Optional preparation hook for methods with calibration steps."""

        return self

    @abstractmethod
    def process(self, audio: np.ndarray, sample_rate: int, **kwargs: Any) -> np.ndarray:
        """Return a restored version of the degraded input."""

    def describe(self) -> dict[str, Any]:
        """Return a serializable method description."""

        return {"name": self.name, "config": self.config}
