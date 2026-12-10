import numpy as np
from scipy.sparse import csr_matrix

from pyac import (
    Area,
    Assembly,
    Connection,
    GaussianNoise,
    Hebbian,
    Homeostasis,
    Network,
    NetworkSpec,
    Refractory,
)


def no_homeostasis() -> Homeostasis:
    return Homeostasis(mode="none", on_init=False)


def test_seed_reproduces_connectivity_and_recurrent_diagonal_is_empty() -> None:
    spec = NetworkSpec(
        areas=(Area("A", 20, 3),),
        connections=(Connection("A", "A", p=0.35),),
        homeostasis=no_homeostasis(),
    )
    first = Network(spec, seed=12)
    second = Network(spec, seed=12)
    np.testing.assert_array_equal(
        first.connectivity[("A", "A")].toarray(),
        second.connectivity[("A", "A")].toarray(),
    )
    assert np.count_nonzero(first.connectivity[("A", "A")].diagonal()) == 0


def test_fixed_indegree_is_exact_and_excludes_recurrent_self_edges() -> None:
    spec = NetworkSpec(
        areas=(Area("A", 12, 2),),
        connections=(Connection("A", "A", indegree=4),),
        homeostasis=no_homeostasis(),
    )
    network = Network(spec, seed=7)
    mask = network.connectivity[("A", "A")]
    np.testing.assert_array_equal(np.asarray(mask.sum(axis=0)).ravel(), np.full(12, 4))
    assert np.count_nonzero(mask.diagonal()) == 0


def test_homeostasis_uses_full_incoming_budget_across_sources() -> None:
    spec = NetworkSpec(
        areas=(Area("S", 3, 1, kind="input"), Area("A", 4, 1)),
        connections=(Connection("S", "A", p=1.0), Connection("A", "A", p=1.0)),
    )
    network = Network(spec, seed=0)
    column_sums = sum(
        np.asarray(abs(network.weights[key]).sum(axis=0)).ravel() for key in network.incoming["A"]
    )
    np.testing.assert_allclose(column_sums, np.ones(4))
    np.testing.assert_allclose(network.weights[("S", "A")].data, np.full(12, 1 / 6))


def _order_test_network() -> Network:
    spec = NetworkSpec(
        areas=(Area("A", 3, 1), Area("B", 2, 1)),
        connections=(Connection("A", "B", p=1.0),),
        homeostasis=no_homeostasis(),
        update_order=("A", "B"),
    )
    network = Network(spec, seed=0)
    network.weights[("A", "B")] = csr_matrix([[5.0, 0.0], [0.0, 0.0], [0.0, 5.0]])
    network.set_activity("A", [2])
    return network


def test_ordered_sweep_exposes_earlier_new_state() -> None:
    network = _order_test_network()
    network.step(plasticity=False, mode="ordered")
    np.testing.assert_array_equal(network.activations["A"], [0])
    np.testing.assert_array_equal(network.activations["B"], [0])


def test_synchronous_sweep_uses_one_shared_snapshot() -> None:
    network = _order_test_network()
    network.step(plasticity=False, mode="synchronous")
    np.testing.assert_array_equal(network.activations["A"], [0])
    np.testing.assert_array_equal(network.activations["B"], [1])


def test_multiple_inhibition_gates_require_matching_disinhibition() -> None:
    network = Network(NetworkSpec(areas=(Area("A", 4, 1),), connections=()), seed=0)
    network.set_activity("A", [3])
    network.inhibit_area("A", "grammar")
    network.inhibit_area("A", "attention")
    network.disinhibit_area("A", "grammar")
    assert network.area_is_inhibited("A")
    network.step(plasticity=False)
    assert network.activations["A"].size == 0
    network.disinhibit_area("A", "attention")
    assert not network.area_is_inhibited("A")


def test_hold_inhibition_mode_preserves_activity() -> None:
    spec = NetworkSpec(areas=(Area("A", 4, 1),), connections=(), inhibition_mode="hold")
    network = Network(spec, seed=0)
    network.set_activity("A", [3])
    network.inhibit_area("A")
    network.step(plasticity=False)
    np.testing.assert_array_equal(network.activations["A"], [3])


def test_held_activity_from_inhibited_source_does_not_reach_target() -> None:
    spec = NetworkSpec(
        areas=(Area("S", 2, 1, kind="input"), Area("A", 2, 1)),
        connections=(Connection("S", "A", p=1.0),),
        homeostasis=no_homeostasis(),
        inhibition_mode="hold",
    )
    network = Network(spec, seed=0)
    network.weights[("S", "A")] = csr_matrix([[0.0, 5.0], [0.0, 1.0]])
    network.set_activity("S", [0])
    network.inhibit_area("S")
    result = network.step(plasticity=True)
    np.testing.assert_array_equal(network.activations["S"], [0])
    np.testing.assert_array_equal(result.assemblies["A"].indices, [0])
    assert network.weights[("S", "A")][0, 1] == 5.0


def test_inhibited_fibre_contributes_no_input_or_plasticity() -> None:
    spec = NetworkSpec(
        areas=(Area("S", 2, 1, kind="input"), Area("A", 2, 1)),
        connections=(Connection("S", "A", p=1.0),),
        homeostasis=no_homeostasis(),
    )
    network = Network(spec, seed=0)
    network.weights[("S", "A")] = csr_matrix([[0.0, 5.0], [0.0, 1.0]])
    before = network.weights[("S", "A")].copy()
    network.inhibit_fiber("S", "A")
    result = network.step(clamps={"S": [0]}, plasticity=True)
    np.testing.assert_array_equal(result.assemblies["A"].indices, [0])
    np.testing.assert_allclose(network.weights[("S", "A")].toarray(), before.toarray())


def test_refractory_bias_changes_the_next_winner_without_plasticity() -> None:
    spec = NetworkSpec(
        areas=(Area("A", 3, 1, refractory=Refractory(strength=0.2)),),
        connections=(),
        homeostasis=no_homeostasis(),
    )
    network = Network(spec, seed=0)
    stimulus = {"A": np.array([10.0, 9.0, 0.0])}
    first = network.step(external_inputs=stimulus, plasticity=False)
    second = network.step(external_inputs=stimulus, plasticity=False)
    np.testing.assert_array_equal(first.assemblies["A"].indices, [0])
    np.testing.assert_array_equal(second.assemblies["A"].indices, [1])


def test_inhibited_held_activity_only_decays_refractory_bias() -> None:
    spec = NetworkSpec(
        areas=(
            Area(
                "A",
                2,
                1,
                refractory=Refractory(strength=1.0, decay=0.5, input_scaled=False),
            ),
        ),
        connections=(),
        homeostasis=no_homeostasis(),
        inhibition_mode="hold",
    )
    network = Network(spec, seed=0)
    network.step(external_inputs={"A": [2.0, 0.0]}, plasticity=False, mode="synchronous")
    assert network.refractory_bias["A"][0] == 1.0

    network.inhibit_area("A")
    network.step(plasticity=False, mode="synchronous")

    np.testing.assert_array_equal(network.activations["A"], [0])
    assert network.refractory_bias["A"][0] == 0.5


def test_step_noise_overrides_can_enable_or_disable_noise_per_round() -> None:
    spec = NetworkSpec(
        areas=(Area("A", 3, 1, noise=GaussianNoise(std=0.0, mean=2.0)),),
        connections=(),
        homeostasis=no_homeostasis(),
    )
    network = Network(spec, seed=0)

    default = network.step(plasticity=False)
    silent = network.step(noise_overrides={"A": None}, plasticity=False)
    overridden = network.step(
        noise_overrides={"A": GaussianNoise(std=0.0, mean=7.0)}, plasticity=False
    )

    np.testing.assert_allclose(default.inputs["A"], 2.0)
    np.testing.assert_allclose(silent.inputs["A"], 0.0)
    np.testing.assert_allclose(overridden.inputs["A"], 7.0)


def test_snapshot_restores_state_weights_gates_and_rng() -> None:
    spec = NetworkSpec(
        areas=(Area("A", 8, 2, noise=GaussianNoise(std=1.0)),),
        connections=(Connection("A", "A", p=0.5),),
        plasticity=Hebbian(0.1),
        homeostasis=no_homeostasis(),
    )
    network = Network(spec, seed=3)
    checkpoint = network.snapshot()
    first = network.step()
    network.connectivity[("A", "A")] = csr_matrix((8, 8), dtype=np.bool_)
    network.inhibit_area("A", "temporary")
    network.restore(checkpoint)
    second = network.step()
    np.testing.assert_array_equal(first.assemblies["A"].indices, second.assemblies["A"].indices)
    np.testing.assert_allclose(first.inputs["A"], second.inputs["A"])
    np.testing.assert_array_equal(
        network.connectivity[("A", "A")].toarray(),
        checkpoint.connectivity[("A", "A")].toarray(),
    )
    assert not network.area_is_inhibited("A")


def test_run_and_target_iterables_reject_non_integer_or_string_shortcuts() -> None:
    network = Network(NetworkSpec(areas=(Area("A", 3, 1),), connections=()), seed=0)
    with np.testing.assert_raises(TypeError):
        network.run(1.5)
    with np.testing.assert_raises(TypeError):
        network.step(targets="A")


def test_input_areas_are_only_changed_explicitly() -> None:
    spec = NetworkSpec(areas=(Area("S", 5, 2, kind="input"),), connections=())
    network = Network(spec, seed=0)
    network.set_activity("S", Assembly("S", [3, 4]))
    network.step(plasticity=False)
    np.testing.assert_array_equal(network.activations["S"], [3, 4])
