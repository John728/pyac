"""Generic binary neural encoders used by AC input areas."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pyac.types import IndexArray


@dataclass(frozen=True, slots=True)
class BernoulliEncoder:
    """Sample independent spikes from values interpreted as probabilities."""

    power: float = 1.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.power) or self.power <= 0.0:
            raise ValueError("power must be finite and positive")

    def encode(self, values: ArrayLike, rng: np.random.Generator) -> IndexArray:
        probabilities = np.asarray(values, dtype=np.float64)
        if probabilities.ndim != 1:
            raise ValueError("values must be one-dimensional")
        if np.any((probabilities < 0.0) | (probabilities > 1.0)):
            raise ValueError("values must lie in [0, 1]")
        probabilities = probabilities**self.power
        return np.flatnonzero(rng.random(probabilities.size) < probabilities).astype(
            np.int64, copy=False
        )


@dataclass(frozen=True, slots=True)
class GaussianPopulationEncoder:
    """Thresholded Gaussian population code for continuous feature vectors."""

    centers: NDArray[np.float64]
    widths: NDArray[np.float64]
    threshold: float = 0.5

    def __post_init__(self) -> None:
        centers = np.asarray(self.centers, dtype=np.float64).copy()
        widths = np.asarray(self.widths, dtype=np.float64).copy()
        if centers.ndim != 2:
            raise ValueError("centers must have shape (features, neurons_per_feature)")
        if widths.shape != (centers.shape[0],):
            raise ValueError("widths must contain one value per feature")
        if np.any(~np.isfinite(centers)) or np.any(~np.isfinite(widths)):
            raise ValueError("centers and widths must be finite")
        if np.any(widths <= 0.0):
            raise ValueError("widths must be positive")
        if not 0.0 < self.threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        centers.flags.writeable = False
        widths.flags.writeable = False
        object.__setattr__(self, "centers", centers)
        object.__setattr__(self, "widths", widths)

    @classmethod
    def fit(
        cls,
        samples: ArrayLike,
        neurons_per_feature: int,
        *,
        quantiles: tuple[float, float] = (0.01, 0.99),
        width_scale: float = 1.0,
        threshold: float = 0.5,
    ) -> GaussianPopulationEncoder:
        values = np.asarray(samples, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] < 1:
            raise ValueError("samples must have shape (examples, features)")
        if neurons_per_feature < 2:
            raise ValueError("neurons_per_feature must be at least 2")
        low_q, high_q = quantiles
        if not 0.0 <= low_q < high_q <= 1.0:
            raise ValueError("quantiles must satisfy 0 <= low < high <= 1")
        if not np.isfinite(width_scale) or width_scale <= 0.0:
            raise ValueError("width_scale must be finite and positive")
        low, high = np.quantile(values, (low_q, high_q), axis=0)
        span = high - low
        span = np.where(span > 0.0, span, 1.0)
        fractions = np.linspace(0.0, 1.0, neurons_per_feature)
        centers = low[:, None] + span[:, None] * fractions[None, :]
        widths = width_scale * span / (neurons_per_feature - 1)
        return cls(centers=centers, widths=widths, threshold=threshold)

    @property
    def output_size(self) -> int:
        return int(self.centers.size)

    def activations(self, values: ArrayLike) -> NDArray[np.float64]:
        vector = np.asarray(values, dtype=np.float64)
        if vector.shape != (self.centers.shape[0],):
            raise ValueError(f"values must have shape {(self.centers.shape[0],)}")
        distances = (vector[:, None] - self.centers) / self.widths[:, None]
        return np.exp(-0.5 * distances**2)

    def encode(self, values: ArrayLike) -> IndexArray:
        return np.flatnonzero(self.activations(values).ravel() >= self.threshold).astype(
            np.int64, copy=False
        )
