import numpy as np

from examples.coin_flip import build_coin_model, sample_outcomes, train_observations


def test_small_coin_protocol_trains_and_returns_one_result_per_trial() -> None:
    network, context, outcomes = build_coin_model(n=180, k=10, p=0.2, seed=4)
    before = network.weights[("context", "memory")].copy()

    train_observations(network, context, outcomes, (2, 1, 1))
    samples = sample_outcomes(network, context, outcomes, trials=6, rounds=4)

    assert sum(samples.values()) == 6
    assert not np.array_equal(before.data, network.weights[("context", "memory")].data)
    assert network.activations["context"].size == 0
    assert network.activations["memory"].size == 0
