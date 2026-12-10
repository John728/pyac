import numpy as np
from scipy.sparse import csr_matrix

from pyac import ABS, Hebbian, Oja, RandomSTDP, SoftCapHebbian


def dense_weights() -> csr_matrix:
    return csr_matrix(np.ones((3, 3), dtype=float))


def test_hebbian_updates_only_existing_active_pairs() -> None:
    weights = csr_matrix(np.array([[1.0, 0.0], [1.0, 1.0]]))
    Hebbian(beta=0.25).apply(weights, np.array([0]), np.array([0, 1]), np.random.default_rng(0))
    np.testing.assert_allclose(weights.toarray(), [[1.25, 0.0], [1.0, 1.0]])


def test_oja_uses_documented_paper_update() -> None:
    weights = dense_weights()
    Oja(beta=0.1, alpha=0.5).apply(weights, np.array([1]), np.array([2]), np.random.default_rng(0))
    assert weights[1, 2] == 1.05
    assert weights[0, 2] == 1.0


def test_soft_cap_hebbian_tapers_increment() -> None:
    weights = csr_matrix(np.array([[1.0, 3.0]]))
    rule = SoftCapHebbian(alpha=0.5, beta=0.2, rate=2.0)
    rule.apply(weights, np.array([0]), np.array([0, 1]), np.random.default_rng(0))
    expected = np.array([[1.5, 3.0 + np.exp(2.0 * (1.2 - 3.0))]])
    np.testing.assert_allclose(weights.toarray(), expected)


def test_abs_strengthens_contributors_and_weakens_other_inputs() -> None:
    weights = dense_weights()
    ABS(beta=0.2).apply(weights, np.array([0]), np.array([1]), np.random.default_rng(0))
    assert weights[0, 1] == 1.2
    assert weights[1, 1] == 0.8
    assert weights[2, 1] == 0.8
    assert weights[1, 0] == 1.0


def test_random_stdp_samples_presynaptic_winners_reproducibly() -> None:
    first = dense_weights()
    second = dense_weights()
    rule = RandomSTDP(reward_fraction=1 / 3, reward=0.2, punishment=0.1)
    for weights in (first, second):
        rule.apply(
            weights,
            np.array([0, 1, 2]),
            np.array([1]),
            np.random.default_rng(5),
        )
    np.testing.assert_allclose(first.toarray(), second.toarray())
    changed = first.toarray()[:, 1]
    assert np.count_nonzero(changed == 1.2) == 1
    assert np.count_nonzero(changed == 0.9) == 2
