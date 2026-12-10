"""Validated, immutable network specifications."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral
from typing import Literal

import numpy as np

from pyac.noise import NoiseModel
from pyac.plasticity import Hebbian, PlasticityRule
from pyac.selection import KCap, SelectionRule


@dataclass(frozen=True, slots=True)
class Refractory:
    """Input-proportional refractory bias accumulated by firing neurons."""

    strength: float = 0.1
    decay: float = 1.0
    input_scaled: bool = True

    def __post_init__(self) -> None:
        if not np.isfinite(self.strength) or self.strength < 0.0:
            raise ValueError("refractory strength must be finite and non-negative")
        if not np.isfinite(self.decay) or not 0.0 <= self.decay <= 1.0:
            raise ValueError("refractory decay must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class Area:
    """A population of neurons sharing one competitive activation rule."""

    name: str
    n: int
    k: int
    kind: Literal["dynamic", "input"] = "dynamic"
    selection: SelectionRule = field(default_factory=KCap)
    noise: NoiseModel | None = None
    refractory: Refractory | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("area name must be a non-empty string")
        if not isinstance(self.n, Integral) or isinstance(self.n, bool):
            raise TypeError("area n must be an integer")
        if not isinstance(self.k, Integral) or isinstance(self.k, bool):
            raise TypeError("area k must be an integer")
        if self.n <= 0:
            raise ValueError("area n must be positive")
        if not 0 < self.k <= self.n:
            raise ValueError("area k must satisfy 0 < k <= n")
        if self.kind not in {"dynamic", "input"}:
            raise ValueError("area kind must be 'dynamic' or 'input'")
        if not callable(getattr(self.selection, "select", None)):
            raise TypeError("selection must implement select(inputs, k, rng)")
        if self.noise is not None and not callable(getattr(self.noise, "sample", None)):
            raise TypeError("noise must implement sample(size, rng)")


@dataclass(frozen=True, slots=True)
class Connection:
    """A directed recurrent connection or inter-area fibre.

    Exactly one of ``p`` (independent Bernoulli edges) and ``indegree`` (a
    fixed number of randomly chosen presynaptic neurons per target) is used.
    """

    source: str
    target: str
    p: float | None = None
    indegree: int | None = None
    initial_weight: float = 1.0
    inhibitory_fraction: float = 0.0
    inhibitory_weight: float = -0.2
    allow_self_synapses: bool = False
    plasticity: PlasticityRule | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("connection source must be a non-empty string")
        if not isinstance(self.target, str) or not self.target:
            raise ValueError("connection target must be a non-empty string")
        if (self.p is None) == (self.indegree is None):
            raise ValueError("specify exactly one of p or indegree")
        if self.p is not None and not 0.0 <= self.p <= 1.0:
            raise ValueError("connection p must be in [0, 1]")
        if self.indegree is not None:
            if not isinstance(self.indegree, Integral) or isinstance(self.indegree, bool):
                raise TypeError("connection indegree must be an integer")
            if self.indegree < 0:
                raise ValueError("connection indegree must be non-negative")
        if not np.isfinite(self.initial_weight) or self.initial_weight <= 0.0:
            raise ValueError("initial_weight must be finite and positive")
        if not 0.0 <= self.inhibitory_fraction <= 1.0:
            raise ValueError("inhibitory_fraction must be in [0, 1]")
        if not np.isfinite(self.inhibitory_weight) or self.inhibitory_weight >= 0.0:
            raise ValueError("inhibitory_weight must be finite and negative")
        if self.plasticity is not None and not callable(getattr(self.plasticity, "apply", None)):
            raise TypeError("plasticity must implement apply(weights, pre, post, rng)")

    @property
    def key(self) -> tuple[str, str]:
        return self.source, self.target


@dataclass(frozen=True, slots=True)
class Homeostasis:
    """Full incoming-weight normalisation schedule."""

    mode: Literal["none", "incoming_l1", "incoming_l2", "fiber_wise_l1"] = "incoming_l1"
    on_init: bool = True
    interval: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"none", "incoming_l1", "incoming_l2", "fiber_wise_l1"}:
            raise ValueError("unknown homeostasis mode")
        if self.interval is not None:
            if not isinstance(self.interval, Integral) or isinstance(self.interval, bool):
                raise TypeError("homeostasis interval must be an integer")
            if self.interval <= 0:
                raise ValueError("homeostasis interval must be positive")


@dataclass(frozen=True, slots=True)
class NetworkSpec:
    """A complete AC/NEMO architecture without mutable state."""

    areas: tuple[Area, ...]
    connections: tuple[Connection, ...]
    plasticity: PlasticityRule = field(default_factory=Hebbian)
    homeostasis: Homeostasis = field(default_factory=Homeostasis)
    update_mode: Literal["ordered", "synchronous"] = "ordered"
    update_order: tuple[str, ...] | None = None
    inhibition_mode: Literal["clear", "hold"] = "clear"

    def __post_init__(self) -> None:
        object.__setattr__(self, "areas", tuple(self.areas))
        object.__setattr__(self, "connections", tuple(self.connections))
        if not self.areas:
            raise ValueError("a network must contain at least one area")
        names = [area.name for area in self.areas]
        if len(names) != len(set(names)):
            raise ValueError("area names must be unique")
        known = set(names)
        keys: set[tuple[str, str]] = set()
        sizes = {area.name: area.n for area in self.areas}
        for connection in self.connections:
            if connection.source not in known or connection.target not in known:
                raise ValueError(f"connection {connection.key!r} references an unknown area")
            if connection.key in keys:
                raise ValueError(f"duplicate connection {connection.key!r}")
            keys.add(connection.key)
            if connection.indegree is not None:
                available = sizes[connection.source]
                if connection.source == connection.target and not connection.allow_self_synapses:
                    available -= 1
                if connection.indegree > available:
                    raise ValueError(
                        f"indegree for {connection.key!r} exceeds {available} available sources"
                    )
        if not callable(getattr(self.plasticity, "apply", None)):
            raise TypeError("plasticity must implement apply(weights, pre, post, rng)")
        if self.update_mode not in {"ordered", "synchronous"}:
            raise ValueError("update_mode must be 'ordered' or 'synchronous'")
        if self.inhibition_mode not in {"clear", "hold"}:
            raise ValueError("inhibition_mode must be 'clear' or 'hold'")

        dynamic = tuple(area.name for area in self.areas if area.kind == "dynamic")
        if self.update_order is None:
            object.__setattr__(self, "update_order", dynamic)
        else:
            order = tuple(self.update_order)
            if len(order) != len(set(order)):
                raise ValueError("update_order must not contain duplicates")
            if set(order) != set(dynamic):
                raise ValueError("update_order must contain every dynamic area exactly once")
            object.__setattr__(self, "update_order", order)
