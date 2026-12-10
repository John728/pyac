"""Synapse-local plasticity rules used across AC and NEMO variants."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.sparse import csr_matrix

from pyac.types import FloatArray, IndexArray


class PlasticityRule(Protocol):
    """A rule that updates one sparse source-to-target weight matrix in place."""

    def apply(
        self,
        weights: csr_matrix,
        pre_active: IndexArray,
        post_active: IndexArray,
        rng: np.random.Generator,
    ) -> None: ...


def _validate_rate(value: float, name: str = "rate") -> None:
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")


def _update_active_pairs(
    weights: csr_matrix,
    pre_active: IndexArray,
    post_active: IndexArray,
    transform: Callable[[FloatArray], FloatArray],
) -> None:
    if pre_active.size == 0 or post_active.size == 0 or weights.nnz == 0:
        return
    target_mask = np.zeros(weights.shape[1], dtype=np.bool_)
    target_mask[post_active] = True
    for row in pre_active:
        start, end = weights.indptr[row], weights.indptr[row + 1]
        local = target_mask[weights.indices[start:end]]
        if np.any(local):
            row_data = weights.data[start:end]
            row_data[local] = transform(row_data[local])


@dataclass(frozen=True, slots=True)
class NoPlasticity:
    def apply(
        self,
        weights: csr_matrix,
        pre_active: IndexArray,
        post_active: IndexArray,
        rng: np.random.Generator,
    ) -> None:
        del weights, pre_active, post_active, rng


@dataclass(frozen=True, slots=True)
class Hebbian:
    """Multiplicative Hebbian plasticity: ``w <- w * (1 + beta)``."""

    beta: float = 0.1

    def __post_init__(self) -> None:
        _validate_rate(self.beta, "beta")

    def apply(
        self,
        weights: csr_matrix,
        pre_active: IndexArray,
        post_active: IndexArray,
        rng: np.random.Generator,
    ) -> None:
        del rng
        factor = 1.0 + self.beta
        _update_active_pairs(weights, pre_active, post_active, lambda values: values * factor)


@dataclass(frozen=True, slots=True)
class Oja:
    """The paper variant ``w <- w + beta*w*(1 - alpha*w^2)``."""

    beta: float = 0.05
    alpha: float = 1.0

    def __post_init__(self) -> None:
        _validate_rate(self.beta, "beta")
        _validate_rate(self.alpha, "alpha")

    def apply(
        self,
        weights: csr_matrix,
        pre_active: IndexArray,
        post_active: IndexArray,
        rng: np.random.Generator,
    ) -> None:
        del rng

        def update(values: np.ndarray) -> np.ndarray:
            return values + self.beta * values * (1.0 - self.alpha * values**2)

        _update_active_pairs(weights, pre_active, post_active, update)


@dataclass(frozen=True, slots=True)
class SoftCapHebbian:
    """Additive, tapering plasticity from the assembly coin-flipping model.

    The increment is ``min(alpha, exp(rate * (1 + beta - w)))``.  The paper's
    main definition and experiments use the minimum; one displayed lemma has a
    contradictory ``max`` which is treated as a typographical error here.
    """

    alpha: float
    beta: float
    rate: float

    def __post_init__(self) -> None:
        _validate_rate(self.alpha, "alpha")
        _validate_rate(self.beta, "beta")
        _validate_rate(self.rate, "rate")

    def apply(
        self,
        weights: csr_matrix,
        pre_active: IndexArray,
        post_active: IndexArray,
        rng: np.random.Generator,
    ) -> None:
        del rng

        def update(values: np.ndarray) -> np.ndarray:
            exponent = np.clip(self.rate * (1.0 + self.beta - values), -745.0, 709.0)
            return values + np.minimum(self.alpha, np.exp(exponent))

        _update_active_pairs(weights, pre_active, post_active, update)


@dataclass(frozen=True, slots=True)
class ABS:
    """Hebbian LTP plus heterosynaptic LTD into active postsynaptic neurons."""

    beta: float = 0.1

    def __post_init__(self) -> None:
        if not np.isfinite(self.beta) or not 0.0 <= self.beta < 1.0:
            raise ValueError("beta must be finite and in [0, 1)")

    def apply(
        self,
        weights: csr_matrix,
        pre_active: IndexArray,
        post_active: IndexArray,
        rng: np.random.Generator,
    ) -> None:
        del rng
        if post_active.size == 0 or weights.nnz == 0:
            return
        post_mask = np.zeros(weights.shape[1], dtype=np.bool_)
        post_mask[post_active] = True
        into_active = post_mask[weights.indices]
        weights.data[into_active] *= 1.0 - self.beta
        correction = (1.0 + self.beta) / (1.0 - self.beta)
        _update_active_pairs(
            weights,
            pre_active,
            post_active,
            lambda values: values * correction,
        )
        np.maximum(weights.data, 0.0, out=weights.data)


@dataclass(frozen=True, slots=True)
class RandomSTDP:
    """Experimental random reward/punishment STDP approximation.

    A fraction of currently active presynaptic neurons is sampled once per
    update.  Their existing synapses into active postsynaptic neurons are
    multiplied by ``1 + reward``; the remaining active inputs are multiplied
    by ``1 - punishment``.  This corresponds to the random pseudo-arrival
    variant in *Effects of Plasticity Functions on Neural Assemblies*.
    """

    reward_fraction: float = 0.5
    reward: float = 0.1
    punishment: float = 0.1

    def __post_init__(self) -> None:
        if not 0.0 <= self.reward_fraction <= 1.0:
            raise ValueError("reward_fraction must be in [0, 1]")
        _validate_rate(self.reward, "reward")
        if not np.isfinite(self.punishment) or not 0.0 <= self.punishment <= 1.0:
            raise ValueError("punishment must be finite and in [0, 1]")

    def apply(
        self,
        weights: csr_matrix,
        pre_active: IndexArray,
        post_active: IndexArray,
        rng: np.random.Generator,
    ) -> None:
        if pre_active.size == 0 or post_active.size == 0:
            return
        reward_count = round(self.reward_fraction * pre_active.size)
        if reward_count:
            rewarded = np.sort(rng.choice(pre_active, size=reward_count, replace=False))
        else:
            rewarded = np.empty(0, dtype=np.int64)
        punished = np.setdiff1d(pre_active, rewarded, assume_unique=True)
        _update_active_pairs(
            weights,
            rewarded,
            post_active,
            lambda values: values * (1.0 + self.reward),
        )
        _update_active_pairs(
            weights,
            punished,
            post_active,
            lambda values: values * (1.0 - self.punishment),
        )
        np.maximum(weights.data, 0.0, out=weights.data)
