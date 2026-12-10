"""Small, runnable assembly coin-flipping protocol.

The defaults are intentionally much smaller than the paper's experiment so
the example runs on a laptop. Use ``--paper-scale`` only on a machine with
enough memory for tens of millions of synapses.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from collections.abc import Sequence

from pyac import (
    Area,
    Assembly,
    Connection,
    GaussianNoise,
    Homeostasis,
    Network,
    NetworkSpec,
    NoPlasticity,
    SoftCapHebbian,
    overlap,
    scale_synapses,
)


def build_coin_model(
    *,
    n: int = 1_500,
    k: int = 50,
    p: float = 0.1,
    outcomes: int = 3,
    seed: int = 1,
) -> tuple[Network, Assembly, tuple[Assembly, ...]]:
    """Build one fixed random graph with predefined outcome attractors."""

    if outcomes < 2:
        raise ValueError("outcomes must be at least two")
    if outcomes * k > n:
        raise ValueError("n must contain outcomes * k disjoint memory neurons")

    spec = NetworkSpec(
        areas=(
            # Only the k-neuron context assembly is used, so the example does
            # not allocate unused context neurons from a full n-neuron area.
            Area("context", n=k, k=k, kind="input"),
            Area("memory", n=n, k=k),
        ),
        connections=(
            Connection("context", "memory", p=p),
            Connection("memory", "memory", p=p, plasticity=NoPlasticity()),
        ),
        plasticity=SoftCapHebbian(alpha=0.63, beta=0.5, rate=26.0),
        homeostasis=Homeostasis(mode="none", on_init=False),
    )
    network = Network(spec, seed=seed)
    context = Assembly("context", range(k))
    choices = tuple(
        Assembly("memory", range(index * k, (index + 1) * k)) for index in range(outcomes)
    )
    for choice in choices:
        scale_synapses(network, choice, choice, factor=2.0)
    return network, context, choices


def train_observations(
    network: Network,
    context: Assembly,
    outcomes: Sequence[Assembly],
    counts: Sequence[int],
) -> None:
    """Present context-then-outcome observations using the paper's rule."""

    if len(outcomes) != len(counts):
        raise ValueError("counts must provide one value per outcome")
    invalid_count = any(
        isinstance(count, bool) or not isinstance(count, int) or count < 0 for count in counts
    )
    if invalid_count:
        raise ValueError("training counts must be non-negative integers")

    for outcome, count in zip(outcomes, counts, strict=True):
        for _ in range(count):
            network.clear_activity()
            network.step(
                clamps={context.area: context},
                forced_activations={outcome.area: outcome},
                targets=(outcome.area,),
                noise_overrides={outcome.area: None},
                plasticity=True,
            )
    network.clear_activity()


def sample_outcomes(
    network: Network,
    context: Assembly,
    outcomes: Sequence[Assembly],
    *,
    trials: int = 100,
    rounds: int = 8,
    noise_std: float | None = None,
) -> Counter[int]:
    """Sample repeatedly with a fixed graph/weights and fresh initial noise."""

    if trials <= 0 or rounds <= 0:
        raise ValueError("trials and rounds must be positive")
    memory = network.areas[outcomes[0].area]
    context_connection = network.connections[(context.area, memory.name)]
    assert context_connection.p is not None
    std = noise_std
    if std is None:
        std = 5.0 * math.sqrt(memory.k * context_connection.p)

    result: Counter[int] = Counter()
    initial_noise = GaussianNoise(std=std)
    for _ in range(trials):
        network.clear_activity()
        network.step(
            clamps={context.area: context},
            targets=(memory.name,),
            noise_overrides={memory.name: initial_noise},
            plasticity=False,
        )
        network.clear_activity(context.area)
        for _ in range(rounds - 1):
            network.step(
                targets=(memory.name,),
                noise_overrides={memory.name: None},
                plasticity=False,
            )
        final = network.assembly(memory.name)
        winner = max(
            range(len(outcomes)),
            key=lambda index: overlap(final, outcomes[index]),
        )
        result[winner] += 1
    network.clear_activity()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--paper-scale",
        action="store_true",
        help="use n=25,000 and k=500; requires substantial memory",
    )
    args = parser.parse_args()

    n, k = (25_000, 500) if args.paper_scale else (1_500, 50)
    network, context, choices = build_coin_model(n=n, k=k, seed=args.seed)
    training_counts = (10, 5, 5)
    train_observations(network, context, choices, training_counts)
    samples = sample_outcomes(
        network,
        context,
        choices,
        trials=args.trials,
        rounds=args.rounds,
    )

    total_training = sum(training_counts)
    print("outcome  training frequency  sampled frequency")
    for index, count in enumerate(training_counts):
        print(
            f"A{index + 1:<7} {count / total_training:>8.3f}"
            f"            {samples[index] / args.trials:>8.3f}"
        )


if __name__ == "__main__":
    main()
