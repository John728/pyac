"""Sparse graph construction for directed AC/NEMO connections."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from pyac.spec import Connection


def _bernoulli_pattern(
    n_source: int,
    n_target: int,
    probability: float,
    exclude_diagonal: bool,
    rng: np.random.Generator,
) -> csr_matrix:
    """Sample independent edges directly into CSR storage.

    A binomial row count followed by a uniform subset has exactly the same
    distribution as independent Bernoulli trials. Building one row at a time
    avoids the two graph-sized COO coordinate arrays that become costly for
    paper-scale areas.
    """

    available = n_target - int(exclude_diagonal)
    counts = np.asarray(rng.binomial(available, probability, size=n_source), dtype=np.int64)
    indptr = np.empty(n_source + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    indices = np.empty(int(indptr[-1]), dtype=np.int64)

    for source, count_value in enumerate(counts):
        count = int(count_value)
        if count == 0:
            continue
        if count == available:
            selected = np.arange(available, dtype=np.int64)
        else:
            selected = np.asarray(rng.choice(available, size=count, replace=False), dtype=np.int64)
            selected.sort()
        if exclude_diagonal:
            selected += selected >= source
        start = int(indptr[source])
        indices[start : start + count] = selected

    data = np.ones(indices.size, dtype=np.bool_)
    return csr_matrix((data, indices, indptr), shape=(n_source, n_target), copy=False)


def _fixed_indegree_positions(
    n_source: int,
    n_target: int,
    indegree: int,
    exclude_diagonal: bool,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if indegree == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    rows = np.empty(n_target * indegree, dtype=np.int64)
    columns = np.repeat(np.arange(n_target, dtype=np.int64), indegree)
    all_sources = np.arange(n_source, dtype=np.int64)
    for target in range(n_target):
        candidates = all_sources
        if exclude_diagonal:
            candidates = np.concatenate((all_sources[:target], all_sources[target + 1 :]))
        start = target * indegree
        rows[start : start + indegree] = rng.choice(candidates, size=indegree, replace=False)
    return rows, columns


def build_connection(
    spec: Connection,
    n_source: int,
    n_target: int,
    rng: np.random.Generator,
) -> tuple[csr_matrix, csr_matrix]:
    """Sample a structural mask and its initial weight matrix."""

    exclude_diagonal = spec.source == spec.target and not spec.allow_self_synapses
    if exclude_diagonal and n_source != n_target:
        raise ValueError("a recurrent connection must have a square shape")
    if spec.p is not None:
        mask = _bernoulli_pattern(n_source, n_target, spec.p, exclude_diagonal, rng)
    else:
        assert spec.indegree is not None
        rows, columns = _fixed_indegree_positions(
            n_source, n_target, spec.indegree, exclude_diagonal, rng
        )
        mask_data = np.ones(rows.size, dtype=np.bool_)
        mask = csr_matrix((mask_data, (rows, columns)), shape=(n_source, n_target))

    data = np.full(mask.nnz, spec.initial_weight, dtype=np.float64)
    if spec.inhibitory_fraction > 0.0 and mask.nnz:
        inhibitory = rng.random(mask.nnz) < spec.inhibitory_fraction
        data[inhibitory] = spec.inhibitory_weight
    weights = csr_matrix(
        (data, mask.indices.copy(), mask.indptr.copy()),
        shape=(n_source, n_target),
        copy=False,
    )
    return mask, weights
