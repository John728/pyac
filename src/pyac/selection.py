"""Competitive activation rules for Assembly Calculus areas."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from pyac.types import IndexArray


class SelectionRule(Protocol):
    """Interface implemented by area-level winner-selection rules."""

    def select(
        self,
        inputs: NDArray[np.float64],
        k: int,
        rng: np.random.Generator,
    ) -> IndexArray: ...


def _validate_inputs(inputs: NDArray[np.float64]) -> NDArray[np.float64]:
    values = np.asarray(inputs, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("selection inputs must be a non-empty one-dimensional vector")
    if not np.all(np.isfinite(values)):
        raise ValueError("selection inputs must be finite")
    return values


@dataclass(frozen=True, slots=True)
class KCap:
    """Select exactly ``k`` largest inputs.

    The default fixed tie rule chooses lower neuron indices first.  ``random``
    chooses uniformly among neurons tied at the cutoff, using the network RNG.
    """

    ties: str = "fixed"

    def __post_init__(self) -> None:
        if self.ties not in {"fixed", "random"}:
            raise ValueError("ties must be 'fixed' or 'random'")

    def select(
        self,
        inputs: NDArray[np.float64],
        k: int,
        rng: np.random.Generator,
    ) -> IndexArray:
        values = _validate_inputs(inputs)
        if not isinstance(k, Integral) or isinstance(k, bool):
            raise TypeError("k must be an integer")
        if not 0 < k <= values.size:
            raise ValueError("k must satisfy 0 < k <= number of inputs")

        cutoff = np.partition(values, values.size - k)[values.size - k]
        above = np.flatnonzero(values > cutoff)
        tied = np.flatnonzero(values == cutoff)
        needed = k - above.size
        if self.ties == "fixed":
            selected_ties = tied[:needed]
        else:
            selected_ties = rng.choice(tied, size=needed, replace=False)
        return np.sort(np.concatenate((above, selected_ties))).astype(np.int64, copy=False)


@dataclass(frozen=True, slots=True)
class EpsilonWTA:
    """Variable-size epsilon-winners-take-all selection.

    Every neuron within ``epsilon`` of the largest positive input is selected:
    ``input >= (1 - epsilon) * max(input)``.  A non-positive maximum produces
    an empty firing set, matching the model's rest-state convention.
    """

    epsilon: float
    silence_at: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        if not np.isfinite(self.silence_at):
            raise ValueError("silence_at must be finite")

    def select(
        self,
        inputs: NDArray[np.float64],
        k: int,
        rng: np.random.Generator,
    ) -> IndexArray:
        del k, rng
        values = _validate_inputs(inputs)
        maximum = float(np.max(values, axis=None))
        if maximum <= self.silence_at:
            return np.empty(0, dtype=np.int64)
        return np.flatnonzero(values >= (1.0 - self.epsilon) * maximum).astype(np.int64)


@dataclass(frozen=True, slots=True)
class LRISelectionRule:
    """Local Recurrent Inhibition (LRI) tonotopic Mexican-Hat selection.

    Applies local spatial excitation and wider-range local inhibition to
    sharpen spectral formants before selecting winning assembly caps.
    """

    sigma_ex: float = 2.0
    sigma_inh: float = 8.0
    inh_gain: float = 0.5
    ties: str = "fixed"

    def __post_init__(self) -> None:
        for name in ("sigma_ex", "sigma_inh"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(self.inh_gain) or self.inh_gain < 0:
            raise ValueError("inh_gain must be finite and non-negative")
        KCap(self.ties)

    def select(
        self,
        inputs: NDArray[np.float64],
        k: int,
        rng: np.random.Generator,
    ) -> IndexArray:
        values = _validate_inputs(inputs)
        if not isinstance(k, Integral) or isinstance(k, bool):
            raise TypeError("k must be an integer")
        if not 0 < k <= values.size:
            raise ValueError("k must satisfy 0 < k <= number of inputs")

        radius = max(3, round(3 * self.sigma_inh))
        distances = np.arange(-radius, radius + 1, dtype=np.float64)
        kernel = np.exp(-0.5 * (distances / self.sigma_ex) ** 2) - self.inh_gain * np.exp(
            -0.5 * (distances / self.sigma_inh) ** 2
        )
        # Explicit cropping preserves the area size even when the kernel is
        # longer than the input (NumPy's 'same' returns the longer length).
        effective = np.convolve(values, kernel, mode="full")[radius : radius + values.size]
        return KCap(self.ties).select(effective, k, rng)
