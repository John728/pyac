"""Explicit stochastic perturbations for neuronal input."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class NoiseModel(Protocol):
    def sample(self, size: int, rng: np.random.Generator) -> NDArray[np.float64]: ...


@dataclass(frozen=True, slots=True)
class GaussianNoise:
    """Independent Gaussian perturbations applied before winner selection."""

    std: float
    mean: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.std) or self.std < 0.0:
            raise ValueError("std must be finite and non-negative")
        if not np.isfinite(self.mean):
            raise ValueError("mean must be finite")

    def sample(self, size: int, rng: np.random.Generator) -> NDArray[np.float64]:
        return rng.normal(self.mean, self.std, size=size).astype(np.float64, copy=False)
