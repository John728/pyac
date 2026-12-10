"""Examples of opt-in paper-specific mechanisms."""

from pyac import (
    ABS,
    Area,
    Connection,
    EpsilonWTA,
    GaussianNoise,
    Homeostasis,
    Network,
    NetworkSpec,
    Refractory,
    SoftCapHebbian,
)


def noisy_coin_model() -> Network:
    return Network(
        NetworkSpec(
            areas=(
                Area("context", 100, 10, kind="input"),
                Area("memory", 1_000, 50, noise=GaussianNoise(std=5.0)),
            ),
            connections=(
                Connection("context", "memory", p=0.1),
                Connection("memory", "memory", p=0.1),
            ),
            plasticity=SoftCapHebbian(alpha=0.63, beta=0.5, rate=26.0),
            homeostasis=Homeostasis(mode="none", on_init=False),
        ),
        seed=1,
    )


def refractory_speech_area() -> Network:
    return Network(
        NetworkSpec(
            areas=(
                Area("frames", 80, 10, kind="input"),
                Area("phone", 500, 25, refractory=Refractory(0.1, decay=0.95)),
            ),
            connections=(
                Connection("frames", "phone", indegree=12, plasticity=ABS(0.05)),
                Connection("phone", "phone", indegree=20, plasticity=ABS(0.05)),
            ),
        ),
        seed=2,
    )


def epsilon_wta_model() -> Network:
    return Network(
        NetworkSpec(
            areas=(Area("memory", 1_000, 25, selection=EpsilonWTA(0.1)),),
            connections=(
                Connection(
                    "memory",
                    "memory",
                    p=0.5,
                    inhibitory_fraction=0.2,
                    inhibitory_weight=-0.2,
                ),
            ),
            homeostasis=Homeostasis(mode="none", on_init=False),
        ),
        seed=3,
    )


if __name__ == "__main__":
    print(noisy_coin_model().spec)
    print(refractory_speech_area().spec)
    print(epsilon_wta_model().spec)
