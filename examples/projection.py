"""Small deterministic-seed projection example."""

from pyac import Area, Assembly, Connection, Network, NetworkSpec, overlap, project


def main() -> None:
    spec = NetworkSpec(
        areas=(
            Area("sensory", n=100, k=10, kind="input"),
            Area("memory", n=500, k=25),
        ),
        connections=(
            Connection("sensory", "memory", p=0.1),
            Connection("memory", "memory", p=0.1),
        ),
    )
    brain = Network(spec, seed=7)
    stimulus = Assembly("sensory", range(10))
    learned = project(brain, stimulus, "memory", steps=10)

    brain.clear_activity("memory")
    recalled = project(brain, stimulus, "memory", steps=1, plasticity=False)
    print(f"learned size: {len(learned)}")
    print(f"one-step recall: {overlap(recalled, learned):.3f}")


if __name__ == "__main__":
    main()
