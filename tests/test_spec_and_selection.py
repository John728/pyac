import numpy as np
import pytest

from pyac import Area, Connection, EpsilonWTA, Homeostasis, KCap, LRISelectionRule, NetworkSpec


def test_kcap_fixed_ties_are_deterministic_and_exact() -> None:
    rule = KCap()
    selected = rule.select(np.array([2.0, 2.0, 2.0, 1.0]), 2, np.random.default_rng(9))
    np.testing.assert_array_equal(selected, [0, 1])


def test_kcap_random_ties_are_seed_reproducible() -> None:
    values = np.ones(20)
    first = KCap(ties="random").select(values, 5, np.random.default_rng(4))
    second = KCap(ties="random").select(values, 5, np.random.default_rng(4))
    np.testing.assert_array_equal(first, second)
    assert first.size == 5


def test_epsilon_wta_has_variable_size_and_silent_rest_state() -> None:
    rule = EpsilonWTA(epsilon=0.1)
    selected = rule.select(np.array([10.0, 9.0, 8.99, -2.0]), 1, np.random.default_rng(0))
    np.testing.assert_array_equal(selected, [0, 1])
    assert rule.select(np.zeros(4), 1, np.random.default_rng(0)).size == 0


def test_local_inhibition_preserves_small_area_bounds() -> None:
    selected = LRISelectionRule().select(np.array([0.0, 1.0, 0.0]), 2, np.random.default_rng(0))
    assert selected.size == 2
    assert len(set(selected)) == 2
    assert np.all((selected >= 0) & (selected < 3))


@pytest.mark.parametrize(
    "options",
    [{"sigma_ex": 0}, {"sigma_inh": np.nan}, {"inh_gain": -1}, {"ties": "invalid"}],
)
def test_local_inhibition_rejects_invalid_parameters(options: dict) -> None:
    with pytest.raises(ValueError):
        LRISelectionRule(**options)


@pytest.mark.parametrize(
    "area",
    [
        Area("valid", 5, 1),
        Area("input", 5, 5, kind="input"),
        Area("epsilon", 5, 1, selection=EpsilonWTA(0.2)),
    ],
)
def test_valid_area_specs(area: Area) -> None:
    assert area.n >= area.k


def test_network_spec_rejects_duplicate_areas_and_connections() -> None:
    with pytest.raises(ValueError, match="unique"):
        NetworkSpec(areas=(Area("A", 4, 1), Area("A", 4, 1)), connections=())
    with pytest.raises(ValueError, match="duplicate connection"):
        NetworkSpec(
            areas=(Area("A", 4, 1), Area("B", 4, 1)),
            connections=(Connection("A", "B", p=0.1), Connection("A", "B", p=0.2)),
        )


def test_connection_requires_one_sampling_scheme() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        Connection("A", "B")
    with pytest.raises(ValueError, match="exactly one"):
        Connection("A", "B", p=0.1, indegree=2)


def test_update_order_must_cover_dynamic_areas() -> None:
    with pytest.raises(ValueError, match="every dynamic area"):
        NetworkSpec(
            areas=(Area("A", 4, 1), Area("B", 4, 1)),
            connections=(),
            update_order=("A",),
        )


def test_integer_fields_reject_floats_and_booleans() -> None:
    with pytest.raises(TypeError, match="area n"):
        Area("A", 5.0, 1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="area k"):
        Area("A", 5, True)
    with pytest.raises(TypeError, match="indegree"):
        Connection("A", "B", indegree=2.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="interval"):
        Homeostasis(interval=True)
    with pytest.raises(TypeError, match="k must"):
        KCap().select(np.ones(3), 1.0, np.random.default_rng(0))  # type: ignore[arg-type]
