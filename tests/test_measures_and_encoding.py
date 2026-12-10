import numpy as np
import pytest
from scipy.sparse import csr_matrix

from pyac import (
    Assembly,
    BernoulliEncoder,
    GaussianPopulationEncoder,
    assembly_core,
    assembly_support,
    change_fraction,
    decode,
    induced_density,
    jaccard,
    overlap,
    resonance_score,
)


def test_thesis_overlap_is_reference_normalized_not_jaccard() -> None:
    active = Assembly("A", [0, 1, 2])
    reference = Assembly("A", [1, 2, 3, 4])
    assert overlap(active, reference) == 0.5
    assert jaccard(active, reference) == 2 / 5


def test_core_support_decode_and_change() -> None:
    assemblies = [Assembly("A", [0, 1, 2]), Assembly("A", [1, 2, 3])]
    np.testing.assert_array_equal(assembly_core(assemblies).indices, [1, 2])
    np.testing.assert_array_equal(assembly_support(assemblies).indices, [0, 1, 2, 3])
    assert decode(Assembly("A", [1, 2]), {"x": assemblies[0], "y": Assembly("A", [4, 5])}) == "x"
    assert change_fraction(assemblies[0], assemblies[1]) == pytest.approx(1 / 3)


def test_resonance_score_is_mean_top_k_input_sum() -> None:
    assert resonance_score([np.array([1.0, 3.0, 2.0]), np.array([2.0, 5.0, 1.0])], 2) == 6.0


def test_induced_density_excludes_diagonal() -> None:
    matrix = csr_matrix(np.array([[1, 1, 0], [1, 1, 0], [0, 0, 0]], dtype=bool))
    assert induced_density(matrix, Assembly("A", [0, 1])) == 1.0


def test_bernoulli_encoder_is_reproducible_and_validates_probabilities() -> None:
    encoder = BernoulliEncoder(power=0.5)
    first = encoder.encode([0.0, 0.25, 1.0], np.random.default_rng(8))
    second = encoder.encode([0.0, 0.25, 1.0], np.random.default_rng(8))
    np.testing.assert_array_equal(first, second)
    assert 0 not in first and 2 in first
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        encoder.encode([1.2], np.random.default_rng(0))


def test_gaussian_population_encoder_fit_and_encode() -> None:
    samples = np.array([[0.0, 10.0], [0.5, 11.0], [1.0, 12.0]])
    encoder = GaussianPopulationEncoder.fit(samples, 3, quantiles=(0.0, 1.0), threshold=0.9)
    assert encoder.output_size == 6
    encoded = encoder.encode([0.5, 11.0])
    np.testing.assert_array_equal(encoded, [1, 4])
