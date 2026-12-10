"""High-level Assembly Calculus operations compiled to network sweeps."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral, Real

import numpy as np

from pyac.network import Network
from pyac.types import Assembly, Trace


def _positive_steps(steps: int) -> None:
    if not isinstance(steps, Integral) or isinstance(steps, bool):
        raise TypeError("steps must be an integer")
    if steps <= 0:
        raise ValueError("steps must be positive")


def _validate_assembly(network: Network, assembly: Assembly) -> None:
    area = network._require_area(assembly.area)
    if assembly.indices.size and int(assembly.indices[-1]) >= area.n:
        raise IndexError(f"assembly contains an index outside area {assembly.area!r}")


def project(
    network: Network,
    source: Assembly,
    target: str,
    *,
    steps: int = 10,
    plasticity: bool = True,
    normalize_each_step: bool = False,
) -> Assembly:
    """Repeatedly fire ``source`` while a target assembly forms."""

    _positive_steps(steps)
    _validate_assembly(network, source)
    network._require_area(target)
    network._require_connection(source.area, target)
    for _ in range(steps):
        network.step(
            clamps={source.area: source},
            targets=(target,),
            plasticity=plasticity,
            normalize=normalize_each_step,
        )
    return network.assembly(target)


def reciprocal_project(
    network: Network,
    source: Assembly,
    target: str,
    *,
    steps: int = 10,
    plasticity: bool = True,
    normalize_each_step: bool = False,
) -> tuple[Assembly, Assembly]:
    """Form a target assembly while strengthening both directions."""

    _positive_steps(steps)
    _validate_assembly(network, source)
    network._require_area(target)
    network._require_connection(source.area, target)
    network._require_connection(target, source.area)
    for _ in range(steps):
        # Updating target first lets its new cap train the return fibre into the
        # clamped source on the same ordered sweep.
        network.step(
            clamps={source.area: source},
            targets=(target, source.area),
            plasticity=plasticity,
            normalize=normalize_each_step,
            mode="ordered",
        )
    return network.assembly(source.area), network.assembly(target)


def merge(
    network: Network,
    sources: Sequence[Assembly],
    target: str,
    *,
    steps: int = 10,
    plasticity: bool = True,
    normalize_each_step: bool = False,
) -> Assembly:
    """Create one target representation jointly driven by several assemblies."""

    _positive_steps(steps)
    if len(sources) < 2:
        raise ValueError("merge requires at least two source assemblies")
    network._require_area(target)
    clamps: dict[str, Assembly] = {}
    for source in sources:
        _validate_assembly(network, source)
        if source.area in clamps:
            raise ValueError("merge sources must belong to distinct areas")
        network._require_connection(source.area, target)
        clamps[source.area] = source
    for _ in range(steps):
        network.step(
            clamps=clamps,
            targets=(target,),
            plasticity=plasticity,
            normalize=normalize_each_step,
        )
    return network.assembly(target)


def associate(
    network: Network,
    first: Assembly,
    second: Assembly,
    *,
    repetitions: int = 5,
    normalize_each_step: bool = False,
) -> None:
    """Strengthen successive recurrent links between two same-area assemblies."""

    if not isinstance(repetitions, Integral) or isinstance(repetitions, bool):
        raise TypeError("repetitions must be an integer")
    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    _validate_assembly(network, first)
    _validate_assembly(network, second)
    if first.area != second.area:
        raise ValueError("association requires two assemblies in the same area")
    network._require_connection(first.area, first.area)
    sequence = (first, second)
    network.set_activity(first.area, second)
    for index in range(repetitions * 2):
        current = sequence[index % 2]
        network.step(
            forced_activations={current.area: current},
            targets=(current.area,),
            plasticity=True,
            normalize=normalize_each_step,
        )


def scale_synapses(
    network: Network,
    source: Assembly,
    target: Assembly,
    factor: float,
) -> int:
    """Scale existing synapses between two assemblies.

    Missing structural edges remain missing. The return value is the number of
    realised synapses that were changed. This is useful for models, including
    the assembly coin flip, that begin with predefined strengthened assemblies.
    """

    _validate_assembly(network, source)
    _validate_assembly(network, target)
    key = network._require_connection(source.area, target.area)
    if not isinstance(factor, Real) or isinstance(factor, bool):
        raise TypeError("factor must be a real number")
    if not np.isfinite(factor) or factor < 0.0:
        raise ValueError("factor must be finite and non-negative")
    if source.indices.size == 0 or target.indices.size == 0:
        return 0

    matrix = network.weights[key]
    target_mask = np.zeros(matrix.shape[1], dtype=np.bool_)
    target_mask[target.indices] = True
    changed = 0
    for row in source.indices:
        start, end = matrix.indptr[row], matrix.indptr[row + 1]
        local = target_mask[matrix.indices[start:end]]
        if np.any(local):
            row_data = matrix.data[start:end]
            row_data[local] *= factor
            changed += int(np.count_nonzero(local))
    return changed


def pattern_complete(
    network: Network,
    cue: Assembly,
    *,
    steps: int = 1,
    plasticity: bool = False,
) -> Assembly:
    """Recall an assembly from a partial cue through recurrent dynamics."""

    _positive_steps(steps)
    _validate_assembly(network, cue)
    network._require_connection(cue.area, cue.area)
    network.set_activity(cue.area, cue)
    for _ in range(steps):
        network.step(targets=(cue.area,), plasticity=plasticity)
    return network.assembly(cue.area)


def project_star(
    network: Network,
    *,
    max_steps: int = 50,
    plasticity: bool = True,
    normalize_each_step: bool = False,
    stable_steps: int = 1,
) -> Trace:
    """Run all disinhibited areas and fibres until activity stabilises.

    This is the strong-projection operation used by AC parser models.  The
    caller configures the active graph with area and fibre inhibition gates.
    """

    _positive_steps(max_steps)
    _positive_steps(stable_steps)
    history = []
    stable = 0
    previous = {name: values.copy() for name, values in network.activations.items()}
    for _ in range(max_steps):
        result = network.step(plasticity=plasticity, normalize=normalize_each_step)
        history.append(result)
        unchanged = all(
            np.array_equal(previous[name], network.activations[name]) for name in network.areas
        )
        stable = stable + 1 if unchanged else 0
        if stable >= stable_steps:
            break
        previous = {name: values.copy() for name, values in network.activations.items()}
    return Trace(tuple(history))
