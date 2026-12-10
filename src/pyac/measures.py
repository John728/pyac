"""Assembly, trajectory, and connectivity measurements."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_matrix

from pyac.types import Assembly


def _same_area(first: Assembly, second: Assembly) -> None:
    if first.area != second.area:
        raise ValueError(f"assemblies belong to different areas: {first.area!r}, {second.area!r}")


def intersection_size(first: Assembly, second: Assembly) -> int:
    _same_area(first, second)
    return int(np.intersect1d(first.indices, second.indices, assume_unique=True).size)


def overlap(first: Assembly, reference: Assembly) -> float:
    """Fraction of the reference assembly present in ``first``.

    This is the thesis quantity ``|K_A(r) intersect S_A,c| / |S_A,c|``.
    """

    _same_area(first, reference)
    if len(reference) == 0:
        return 0.0
    return intersection_size(first, reference) / len(reference)


def jaccard(first: Assembly, second: Assembly) -> float:
    _same_area(first, second)
    union = np.union1d(first.indices, second.indices)
    if union.size == 0:
        return 0.0
    return intersection_size(first, second) / int(union.size)


def change_fraction(
    previous: Assembly,
    current: Assembly,
    *,
    denominator: int | None = None,
) -> float:
    """Fraction of a nominal cap replaced between consecutive activations."""

    _same_area(previous, current)
    scale = denominator if denominator is not None else max(len(previous), len(current))
    if scale <= 0:
        return 0.0
    return 1.0 - intersection_size(previous, current) / scale


def overlap_vector(active: Assembly, references: Sequence[Assembly]) -> NDArray[np.float64]:
    return np.asarray([overlap(active, reference) for reference in references], dtype=np.float64)


def decode(active: Assembly, references: Mapping[object, Assembly]) -> object:
    """Return the label with the greatest reference-normalised overlap."""

    if not references:
        raise ValueError("references must not be empty")
    return max(references, key=lambda label: overlap(active, references[label]))


def assembly_core(assemblies: Sequence[Assembly]) -> Assembly:
    if not assemblies:
        raise ValueError("assemblies must not be empty")
    area = assemblies[0].area
    indices = assemblies[0].indices
    for assembly in assemblies[1:]:
        _same_area(assemblies[0], assembly)
        indices = np.intersect1d(indices, assembly.indices, assume_unique=True)
    return Assembly(area, indices)


def assembly_support(assemblies: Sequence[Assembly]) -> Assembly:
    if not assemblies:
        raise ValueError("assemblies must not be empty")
    area = assemblies[0].area
    indices = assemblies[0].indices
    for assembly in assemblies[1:]:
        _same_area(assemblies[0], assembly)
        indices = np.union1d(indices, assembly.indices)
    return Assembly(area, indices)


def top_k_sum(values: ArrayLike, k: int) -> float:
    """Sum the largest ``k`` inputs, used by resonance trajectory scoring."""

    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not 0 < k <= array.size:
        raise ValueError("values must be 1D and k must be within its size")
    return float(np.partition(array, array.size - k)[-k:].sum())


def resonance_score(inputs: Sequence[ArrayLike], k: int) -> float:
    if not inputs:
        raise ValueError("inputs must not be empty")
    return float(np.mean([top_k_sum(values, k) for values in inputs]))


def induced_density(matrix: csr_matrix, assembly: Assembly) -> float:
    """Directed structural density inside an assembly (excluding self pairs)."""

    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("induced density requires a square recurrent matrix")
    if assembly.indices.size and int(assembly.indices[-1]) >= matrix.shape[0]:
        raise IndexError("assembly index is outside the matrix")
    size = len(assembly)
    if size < 2:
        return 0.0
    subgraph = matrix[assembly.indices][:, assembly.indices]
    diagonal = np.count_nonzero(subgraph.diagonal())
    return float(subgraph.nnz - diagonal) / (size * (size - 1))
