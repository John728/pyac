"""Stateful sparse simulator for Assembly Calculus and NEMO networks."""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix

from pyac.connectivity import build_connection
from pyac.noise import NoiseModel
from pyac.spec import Area, Connection, NetworkSpec
from pyac.types import Assembly, FloatArray, IndexArray, StepResult, Trace, as_indices

ClampValue = Assembly | ArrayLike


@dataclass(slots=True)
class NetworkSnapshot:
    """A complete in-memory checkpoint, including RNG state."""

    connectivity: dict[tuple[str, str], csr_matrix]
    weights: dict[tuple[str, str], csr_matrix]
    activations: dict[str, IndexArray]
    refractory_bias: dict[str, FloatArray]
    area_inhibitors: dict[str, set[str]]
    connection_inhibitors: dict[tuple[str, str], set[str]]
    step: int
    rng_state: dict[str, Any]


class Network:
    """A sampled graph, mutable weights, and neuronal activity state."""

    def __init__(
        self,
        spec: NetworkSpec,
        *,
        seed: int | np.random.SeedSequence | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        if rng is not None and seed is not None:
            raise ValueError("provide seed or rng, not both")
        if rng is not None and not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        self.spec = spec
        self.rng = rng if rng is not None else np.random.default_rng(seed)
        self.areas: dict[str, Area] = {area.name: area for area in spec.areas}
        self.connections: dict[tuple[str, str], Connection] = {
            connection.key: connection for connection in spec.connections
        }
        self.incoming: dict[str, list[tuple[str, str]]] = {name: [] for name in self.areas}
        self.connectivity: dict[tuple[str, str], csr_matrix] = {}
        self.weights: dict[tuple[str, str], csr_matrix] = {}
        for connection in spec.connections:
            source_n = self.areas[connection.source].n
            target_n = self.areas[connection.target].n
            mask, weights = build_connection(connection, source_n, target_n, self.rng)
            self.connectivity[connection.key] = mask
            self.weights[connection.key] = weights
            self.incoming[connection.target].append(connection.key)

        self.activations: dict[str, IndexArray] = {
            name: np.empty(0, dtype=np.int64) for name in self.areas
        }
        self.refractory_bias: dict[str, FloatArray] = {
            name: np.zeros(area.n, dtype=np.float64)
            for name, area in self.areas.items()
            if area.refractory is not None
        }
        self._area_inhibitors: dict[str, set[str]] = {name: set() for name in self.areas}
        self._connection_inhibitors: dict[tuple[str, str], set[str]] = {
            key: set() for key in self.connections
        }
        self.step_count = 0
        if spec.homeostasis.on_init:
            self.normalize()
        self._initial_weights = {key: matrix.copy() for key, matrix in self.weights.items()}

    def _require_area(self, name: str) -> Area:
        try:
            return self.areas[name]
        except KeyError as exc:
            raise ValueError(f"unknown area {name!r}") from exc

    def _require_connection(self, source: str, target: str) -> tuple[str, str]:
        key = (source, target)
        if key not in self.connections:
            raise ValueError(f"unknown connection {key!r}")
        return key

    def assembly(self, area: str) -> Assembly:
        self._require_area(area)
        return Assembly(area, self.activations[area])

    def set_activity(self, area: str, value: ClampValue) -> None:
        area_spec = self._require_area(area)
        raw: ArrayLike
        if isinstance(value, Assembly):
            if value.area != area:
                raise ValueError(f"assembly belongs to {value.area!r}, not {area!r}")
            raw = value.indices
        else:
            raw = value
        self.activations[area] = as_indices(raw, size=area_spec.n).copy()

    def clear_activity(self, *areas: str) -> None:
        names = areas or tuple(self.areas)
        for name in names:
            self._require_area(name)
            self.activations[name] = np.empty(0, dtype=np.int64)

    def inhibit_area(self, area: str, gate: str = "default") -> None:
        self._require_area(area)
        if not gate:
            raise ValueError("gate must be non-empty")
        self._area_inhibitors[area].add(gate)
        if self.spec.inhibition_mode == "clear":
            self.activations[area] = np.empty(0, dtype=np.int64)

    def disinhibit_area(self, area: str, gate: str = "default") -> None:
        self._require_area(area)
        self._area_inhibitors[area].discard(gate)

    def area_is_inhibited(self, area: str) -> bool:
        self._require_area(area)
        return bool(self._area_inhibitors[area])

    def inhibit_connection(self, source: str, target: str, gate: str = "default") -> None:
        key = self._require_connection(source, target)
        if not gate:
            raise ValueError("gate must be non-empty")
        self._connection_inhibitors[key].add(gate)

    def disinhibit_connection(self, source: str, target: str, gate: str = "default") -> None:
        key = self._require_connection(source, target)
        self._connection_inhibitors[key].discard(gate)

    def connection_is_inhibited(self, source: str, target: str) -> bool:
        key = self._require_connection(source, target)
        return bool(self._connection_inhibitors[key])

    # Familiar AC terminology for inter-area connections.
    inhibit_fiber = inhibit_connection
    disinhibit_fiber = disinhibit_connection

    def _coerce_clamps(self, clamps: Mapping[str, ClampValue] | None) -> dict[str, IndexArray]:
        result: dict[str, IndexArray] = {}
        for name, value in (clamps or {}).items():
            area = self._require_area(name)
            raw: ArrayLike
            if isinstance(value, Assembly):
                if value.area != name:
                    raise ValueError(f"assembly belongs to {value.area!r}, not {name!r}")
                raw = value.indices
            else:
                raw = value
            result[name] = as_indices(raw, size=area.n).copy()
        return result

    def _coerce_external(
        self, external_inputs: Mapping[str, ArrayLike] | None
    ) -> dict[str, FloatArray]:
        result: dict[str, FloatArray] = {}
        for name, value in (external_inputs or {}).items():
            area = self._require_area(name)
            array = np.asarray(value, dtype=np.float64)
            if array.shape != (area.n,):
                raise ValueError(f"external input for {name!r} must have shape {(area.n,)}")
            if not np.all(np.isfinite(array)):
                raise ValueError("external inputs must be finite")
            result[name] = array
        return result

    def _resolve_targets(self, targets: Iterable[str] | None) -> tuple[str, ...]:
        if targets is None:
            assert self.spec.update_order is not None
            return self.spec.update_order
        if isinstance(targets, str):
            raise TypeError("targets must be an iterable of area names, not a string")
        names = tuple(targets)
        if len(names) != len(set(names)):
            raise ValueError("targets must not contain duplicates")
        for name in names:
            self._require_area(name)
        return names

    def _input_for(
        self,
        target: str,
        source_state: Mapping[str, IndexArray],
        external: Mapping[str, FloatArray],
        noise_overrides: Mapping[str, NoiseModel | None],
    ) -> FloatArray:
        area = self.areas[target]
        total = np.zeros(area.n, dtype=np.float64)
        for key in self.incoming[target]:
            if self._connection_inhibitors[key]:
                continue
            if self._area_inhibitors[key[0]]:
                continue
            active = source_state[key[0]]
            if active.size:
                total += np.asarray(self.weights[key][active].sum(axis=0)).ravel()
        if target in external:
            total += external[target]
        noise = noise_overrides.get(target, area.noise)
        if noise is not None:
            total += noise.sample(area.n, self.rng)
        if target in self.refractory_bias:
            total -= self.refractory_bias[target]
        return total

    def _apply_plasticity(
        self,
        target: str,
        source_state: Mapping[str, IndexArray],
        post: IndexArray,
    ) -> None:
        for key in self.incoming[target]:
            if self._connection_inhibitors[key]:
                continue
            if self._area_inhibitors[key[0]]:
                continue
            connection = self.connections[key]
            rule = connection.plasticity or self.spec.plasticity
            rule.apply(self.weights[key], source_state[key[0]], post, self.rng)

    def _update_refractory(self, target: str, firing: IndexArray, total: FloatArray) -> None:
        area = self.areas[target]
        refractory = area.refractory
        if refractory is None:
            return
        bias = self.refractory_bias[target]
        bias *= refractory.decay
        if firing.size == 0 or refractory.strength == 0.0:
            return
        if refractory.input_scaled:
            increment = refractory.strength * np.maximum(total[firing], 0.0)
        else:
            increment = np.full(firing.size, refractory.strength, dtype=np.float64)
        bias[firing] += increment

    def _inhibited_post(self, target: str) -> IndexArray:
        if self.spec.inhibition_mode == "hold":
            return self.activations[target]
        return np.empty(0, dtype=np.int64)

    def _coerce_noise_overrides(
        self,
        overrides: Mapping[str, NoiseModel | None] | None,
    ) -> dict[str, NoiseModel | None]:
        result: dict[str, NoiseModel | None] = {}
        for name, noise in (overrides or {}).items():
            self._require_area(name)
            if noise is not None and not callable(getattr(noise, "sample", None)):
                raise TypeError("noise overrides must implement sample(size, rng) or be None")
            result[name] = noise
        return result

    def _decay_refractory(self, target: str) -> None:
        area = self.areas[target]
        if area.refractory is not None:
            self.refractory_bias[target] *= area.refractory.decay

    def step(
        self,
        *,
        external_inputs: Mapping[str, ArrayLike] | None = None,
        clamps: Mapping[str, ClampValue] | None = None,
        forced_activations: Mapping[str, ClampValue] | None = None,
        noise_overrides: Mapping[str, NoiseModel | None] | None = None,
        targets: Iterable[str] | None = None,
        plasticity: bool = True,
        adaptation: bool = True,
        normalize: bool | None = None,
        mode: str | None = None,
    ) -> StepResult:
        """Advance one internal update (one sweep through the target areas)."""

        external = self._coerce_external(external_inputs)
        clamp_map = self._coerce_clamps(clamps)
        forced_map = self._coerce_clamps(forced_activations)
        noise_map = self._coerce_noise_overrides(noise_overrides)
        conflict = set(clamp_map).intersection(forced_map)
        if conflict:
            raise ValueError(f"areas cannot be both clamped and forced: {sorted(conflict)}")
        target_order = self._resolve_targets(targets)
        update_mode = mode or self.spec.update_mode
        if update_mode not in {"ordered", "synchronous"}:
            raise ValueError("mode must be 'ordered' or 'synchronous'")

        for name, indices in clamp_map.items():
            if not self.area_is_inhibited(name):
                self.activations[name] = indices.copy()
        self.step_count += 1
        input_record: dict[str, FloatArray] = {}

        if update_mode == "ordered":
            for target in target_order:
                if self.area_is_inhibited(target):
                    post = self._inhibited_post(target)
                    if adaptation and target in self.refractory_bias:
                        self._decay_refractory(target)
                    self.activations[target] = post.copy()
                    input_record[target] = np.zeros(self.areas[target].n, dtype=np.float64)
                    continue
                source_state = dict(self.activations)
                total = self._input_for(target, source_state, external, noise_map)
                input_record[target] = total
                requested_post = forced_map.get(target, clamp_map.get(target))
                if requested_post is None:
                    area = self.areas[target]
                    post = area.selection.select(total, area.k, self.rng)
                else:
                    post = requested_post
                if plasticity:
                    self._apply_plasticity(target, source_state, post)
                if adaptation:
                    self._update_refractory(target, post, total)
                self.activations[target] = post.copy()
        else:
            source_state = {name: values.copy() for name, values in self.activations.items()}
            next_state: dict[str, IndexArray] = {}
            for target in target_order:
                if self.area_is_inhibited(target):
                    next_state[target] = self._inhibited_post(target).copy()
                    input_record[target] = np.zeros(self.areas[target].n, dtype=np.float64)
                    continue
                total = self._input_for(target, source_state, external, noise_map)
                input_record[target] = total
                requested_post = forced_map.get(target, clamp_map.get(target))
                if requested_post is None:
                    area = self.areas[target]
                    post = area.selection.select(total, area.k, self.rng)
                else:
                    post = requested_post
                next_state[target] = post.copy()
            if plasticity:
                for target, post in next_state.items():
                    if not self.area_is_inhibited(target):
                        self._apply_plasticity(target, source_state, post)
            for target, post in next_state.items():
                if adaptation:
                    if self.area_is_inhibited(target):
                        self._decay_refractory(target)
                    else:
                        self._update_refractory(target, post, input_record[target])
                self.activations[target] = post

        should_normalize = normalize is True
        if normalize is None:
            interval = self.spec.homeostasis.interval
            should_normalize = interval is not None and self.step_count % interval == 0
        if should_normalize:
            self.normalize(target_order)

        assemblies = {name: self.assembly(name) for name in self.areas}
        return StepResult.create(self.step_count, assemblies, input_record)

    def run(self, steps: int, **step_options: Any) -> Trace:
        """Run a fixed configuration for several sweeps and record every step."""

        if not isinstance(steps, Integral) or isinstance(steps, bool):
            raise TypeError("steps must be an integer")
        if steps < 0:
            raise ValueError("steps must be non-negative")
        return Trace(tuple(self.step(**step_options) for _ in range(steps)))

    def normalize(self, targets: Iterable[str] | None = None) -> None:
        """Normalise each target neuron's weights across source areas."""

        mode = self.spec.homeostasis.mode
        if mode == "none":
            return
        if isinstance(targets, str):
            raise TypeError("targets must be an iterable of area names, not a string")
        names = tuple(targets) if targets is not None else tuple(self.areas)
        for target in names:
            area = self._require_area(target)
            keys = self.incoming[target]
            if not keys:
                continue
            if mode == "fiber_wise_l1":
                for key in keys:
                    matrix = self.weights[key]
                    sums = np.asarray(abs(matrix).sum(axis=0)).ravel()
                    safe = np.where(sums > 0.0, sums, 1.0)
                    matrix.data /= safe[matrix.indices]
            else:
                denominator = np.zeros(area.n, dtype=np.float64)
                for key in keys:
                    matrix = self.weights[key]
                    if mode == "incoming_l1":
                        denominator += np.asarray(abs(matrix).sum(axis=0)).ravel()
                    else:
                        squared = matrix.copy()
                        squared.data **= 2
                        denominator += np.asarray(squared.sum(axis=0)).ravel()
                if mode == "incoming_l2":
                    np.sqrt(denominator, out=denominator)
                safe = np.where(denominator > 0.0, denominator, 1.0)
                for key in keys:
                    matrix = self.weights[key]
                    matrix.data /= safe[matrix.indices]

    def reset_state(self, *, reset_step: bool = True) -> None:
        self.clear_activity()
        for bias in self.refractory_bias.values():
            bias.fill(0.0)
        for gates in self._area_inhibitors.values():
            gates.clear()
        for gates in self._connection_inhibitors.values():
            gates.clear()
        if reset_step:
            self.step_count = 0

    def reset_weights(self) -> None:
        self.weights = {key: matrix.copy() for key, matrix in self._initial_weights.items()}

    def snapshot(self) -> NetworkSnapshot:
        return NetworkSnapshot(
            connectivity={key: matrix.copy() for key, matrix in self.connectivity.items()},
            weights={key: matrix.copy() for key, matrix in self.weights.items()},
            activations={name: values.copy() for name, values in self.activations.items()},
            refractory_bias={name: values.copy() for name, values in self.refractory_bias.items()},
            area_inhibitors={name: set(gates) for name, gates in self._area_inhibitors.items()},
            connection_inhibitors={
                key: set(gates) for key, gates in self._connection_inhibitors.items()
            },
            step=self.step_count,
            rng_state=copy.deepcopy(dict(self.rng.bit_generator.state)),
        )

    def restore(self, snapshot: NetworkSnapshot) -> None:
        if set(snapshot.connectivity) != set(self.connectivity):
            raise ValueError("snapshot connection set does not match this network")
        if set(snapshot.weights) != set(self.weights):
            raise ValueError("snapshot connection set does not match this network")
        if set(snapshot.activations) != set(self.activations):
            raise ValueError("snapshot area set does not match this network")
        if set(snapshot.refractory_bias) != set(self.refractory_bias):
            raise ValueError("snapshot refractory areas do not match this network")
        if set(snapshot.area_inhibitors) != set(self._area_inhibitors):
            raise ValueError("snapshot inhibition areas do not match this network")
        if set(snapshot.connection_inhibitors) != set(self._connection_inhibitors):
            raise ValueError("snapshot inhibition connections do not match this network")
        for key, matrix in snapshot.connectivity.items():
            if matrix.shape != self.connectivity[key].shape:
                raise ValueError(f"snapshot shape mismatch for connection {key!r}")
        for key, matrix in snapshot.weights.items():
            if matrix.shape != self.weights[key].shape:
                raise ValueError(f"snapshot shape mismatch for connection {key!r}")
        self.connectivity = {key: matrix.copy() for key, matrix in snapshot.connectivity.items()}
        self.weights = {key: matrix.copy() for key, matrix in snapshot.weights.items()}
        self.activations = {name: values.copy() for name, values in snapshot.activations.items()}
        self.refractory_bias = {
            name: values.copy() for name, values in snapshot.refractory_bias.items()
        }
        self._area_inhibitors = {
            name: set(gates) for name, gates in snapshot.area_inhibitors.items()
        }
        self._connection_inhibitors = {
            key: set(gates) for key, gates in snapshot.connection_inhibitors.items()
        }
        self.step_count = snapshot.step
        self.rng.bit_generator.state = copy.deepcopy(snapshot.rng_state)
