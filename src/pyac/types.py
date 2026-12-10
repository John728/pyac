"""Public value types used by :mod:`pyac`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike, NDArray

IndexArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]


def as_indices(values: ArrayLike, *, size: int | None = None) -> IndexArray:
    """Return validated, sorted, unique neuron indices."""

    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError("neuron indices must be one-dimensional")
    if array.size and not np.issubdtype(array.dtype, np.integer):
        raise TypeError("neuron indices must have an integer dtype")
    indices = np.unique(array.astype(np.int64, copy=False))
    if np.any(indices < 0):
        raise IndexError("neuron indices must be non-negative")
    if size is not None and np.any(indices >= size):
        raise IndexError(f"neuron index is outside area of size {size}")
    return indices


@dataclass(frozen=True, slots=True)
class Assembly:
    """An immutable set of neuron indices belonging to one area."""

    area: str
    indices: IndexArray

    def __init__(self, area: str, indices: ArrayLike):
        if not isinstance(area, str) or not area:
            raise ValueError("area must be a non-empty string")
        clean = as_indices(indices).copy()
        clean.flags.writeable = False
        object.__setattr__(self, "area", area)
        object.__setattr__(self, "indices", clean)

    def __len__(self) -> int:
        return int(self.indices.size)

    def indicator(self, size: int) -> NDArray[np.bool_]:
        """Return a Boolean indicator vector for this assembly."""

        as_indices(self.indices, size=size)
        result = np.zeros(size, dtype=np.bool_)
        result[self.indices] = True
        return result


@dataclass(frozen=True, slots=True)
class StepResult:
    """A snapshot after one network sweep."""

    step: int
    assemblies: Mapping[str, Assembly]
    inputs: Mapping[str, FloatArray]

    @classmethod
    def create(
        cls,
        step: int,
        assemblies: Mapping[str, Assembly],
        inputs: Mapping[str, FloatArray],
    ) -> StepResult:
        frozen_inputs: dict[str, FloatArray] = {}
        for name, values in inputs.items():
            copy = np.asarray(values, dtype=np.float64).copy()
            copy.flags.writeable = False
            frozen_inputs[name] = copy
        return cls(
            step=step,
            assemblies=MappingProxyType(dict(assemblies)),
            inputs=MappingProxyType(frozen_inputs),
        )


@dataclass(frozen=True, slots=True)
class Trace:
    """An immutable sequence of network-step snapshots."""

    steps: tuple[StepResult, ...]

    def __len__(self) -> int:
        return len(self.steps)

    @property
    def final(self) -> StepResult:
        if not self.steps:
            raise ValueError("an empty trace has no final step")
        return self.steps[-1]
