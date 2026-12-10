import numpy as np
from scipy.sparse import csr_matrix

from pyac import (
    Area,
    Assembly,
    Connection,
    Homeostasis,
    Network,
    NetworkSpec,
    associate,
    merge,
    pattern_complete,
    project,
    project_star,
    reciprocal_project,
    scale_synapses,
)

NO_NORM = Homeostasis(mode="none", on_init=False)


def test_project_forms_and_reinforces_a_target_cap() -> None:
    spec = NetworkSpec(
        areas=(Area("S", 4, 2, kind="input"), Area("A", 6, 2)),
        connections=(Connection("S", "A", p=1.0), Connection("A", "A", p=1.0)),
        homeostasis=NO_NORM,
    )
    network = Network(spec, seed=0)
    result = project(network, Assembly("S", [0, 1]), "A", steps=3)
    np.testing.assert_array_equal(result.indices, [0, 1])
    assert network.weights[("S", "A")][0, 0] > network.weights[("S", "A")][2, 0]


def test_reciprocal_project_reinforces_both_fibres() -> None:
    spec = NetworkSpec(
        areas=(Area("A", 4, 2, kind="input"), Area("B", 4, 2)),
        connections=(
            Connection("A", "B", p=1.0),
            Connection("B", "A", p=1.0),
        ),
        homeostasis=NO_NORM,
    )
    network = Network(spec, seed=0)
    source, target = reciprocal_project(network, Assembly("A", [0, 1]), "B", steps=2)
    np.testing.assert_array_equal(source.indices, [0, 1])
    np.testing.assert_array_equal(target.indices, [0, 1])
    assert network.weights[("A", "B")][0, 0] > 1.0
    assert network.weights[("B", "A")][0, 0] > 1.0


def test_merge_uses_all_source_areas() -> None:
    spec = NetworkSpec(
        areas=(
            Area("X", 3, 1, kind="input"),
            Area("Y", 3, 1, kind="input"),
            Area("Z", 4, 2),
        ),
        connections=(
            Connection("X", "Z", p=1.0),
            Connection("Y", "Z", p=1.0),
        ),
        homeostasis=NO_NORM,
    )
    network = Network(spec, seed=0)
    result = merge(network, [Assembly("X", [0]), Assembly("Y", [1])], "Z", steps=2)
    np.testing.assert_array_equal(result.indices, [0, 1])
    assert network.weights[("X", "Z")][0, 0] > 1.0
    assert network.weights[("Y", "Z")][1, 0] > 1.0


def test_associate_strengthens_both_successive_directions() -> None:
    spec = NetworkSpec(
        areas=(Area("A", 4, 2),),
        connections=(Connection("A", "A", p=1.0),),
        homeostasis=NO_NORM,
    )
    network = Network(spec, seed=0)
    associate(network, Assembly("A", [0, 1]), Assembly("A", [2, 3]), repetitions=2)
    assert network.weights[("A", "A")][0, 2] > 1.0
    assert network.weights[("A", "A")][2, 0] > 1.0


def test_scale_synapses_changes_only_realised_edges_between_assemblies() -> None:
    spec = NetworkSpec(
        areas=(Area("S", 2, 1, kind="input"), Area("A", 3, 1)),
        connections=(Connection("S", "A", p=1.0),),
        homeostasis=NO_NORM,
    )
    network = Network(spec, seed=0)
    network.weights[("S", "A")] = csr_matrix([[1.0, 0.0, 4.0], [0.0, 2.0, 5.0]])

    changed = scale_synapses(
        network,
        Assembly("S", [0, 1]),
        Assembly("A", [0, 1]),
        factor=2.0,
    )

    assert changed == 2
    np.testing.assert_allclose(
        network.weights[("S", "A")].toarray(),
        [[2.0, 0.0, 4.0], [0.0, 4.0, 5.0]],
    )


def test_scale_synapses_validates_the_factor() -> None:
    network = Network(
        NetworkSpec(
            areas=(Area("A", 2, 1),),
            connections=(Connection("A", "A", p=1.0),),
            homeostasis=NO_NORM,
        ),
        seed=0,
    )
    with np.testing.assert_raises(TypeError):
        scale_synapses(network, Assembly("A", [0]), Assembly("A", [1]), True)


def test_pattern_completion_uses_recurrent_support() -> None:
    spec = NetworkSpec(
        areas=(Area("A", 4, 2),),
        connections=(Connection("A", "A", p=1.0),),
        homeostasis=NO_NORM,
    )
    network = Network(spec, seed=0)
    network.weights[("A", "A")] = csr_matrix(
        [[5.0, 4.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    )
    completed = pattern_complete(network, Assembly("A", [0]), steps=1)
    np.testing.assert_array_equal(completed.indices, [0, 1])


def test_project_star_stops_after_stability() -> None:
    spec = NetworkSpec(
        areas=(Area("S", 2, 1, kind="input"), Area("A", 3, 1)),
        connections=(Connection("S", "A", p=1.0),),
        homeostasis=NO_NORM,
    )
    network = Network(spec, seed=0)
    network.set_activity("S", [0])
    trace = project_star(network, max_steps=10, plasticity=False)
    assert len(trace) < 10
    np.testing.assert_array_equal(trace.final.assemblies["A"].indices, [0])
