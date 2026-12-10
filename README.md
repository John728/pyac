# PYAC

PYAC is a small, explicit simulator for Assembly Calculus (AC) and NEMO-style
models. It provides reusable neuronal dynamics rather than hard-coding one
experiment: areas, directed recurrent connections and fibres, competitive
selection, local plasticity, homeostasis, inhibition, assembly operations,
input encoders, measurements, and reproducible stochastic state.

The default model uses:

- sparse directed Bernoulli connectivity, with no recurrent self-synapses;
- ordered area sweeps and fixed tie-breaking;
- exactly `k` winners in active dynamic areas;
- multiplicative Hebbian plasticity;
- normalisation over each neuron's **full incoming weight budget**, across all
  recurrent and inter-area sources;
- explicit seeded randomness, with no module-level random state.

Paper-specific variants are opt-in. See [Model coverage](docs/model-coverage.md)
for the overall mapping and [coin flipping](docs/coin-flipping.md) for an exact
paper-to-API protocol and its scaling limits.

## Install

PYAC requires Python 3.11 or newer.

```bash
python -m pip install -e .
```

For development:

```bash
python -m pip install -e '.[dev]'
pytest
```

## Quick start

The graph is a separate immutable specification; `Network` samples that graph
and owns its mutable activity and weights.

```python
from pyac import Area, Assembly, Connection, Network, NetworkSpec, project

spec = NetworkSpec(
    areas=(
        Area("sensory", n=100, k=10, kind="input"),
        Area("memory", n=1_000, k=50),
    ),
    connections=(
        Connection("sensory", "memory", p=0.1),
        Connection("memory", "memory", p=0.1),
    ),
)

brain = Network(spec, seed=7)
stimulus = Assembly("sensory", range(10))
memory = project(brain, stimulus, "memory", steps=10)

print(memory.indices)
```

Recurrent connections are written explicitly as `Connection("A", "A", ...)`.
Inter-area fibres use the same directed connection type, which mirrors the
thesis's unified incoming-source notation. A bidirectional fibre is two
connections.

## Dynamics

One call to `step()` is one update sweep. Ordered updates are the default: a
later target sees an earlier target's newly selected cap. Select synchronous
dynamics either in `NetworkSpec(update_mode="synchronous")` or per call.

```python
result = brain.step(
    clamps={"sensory": stimulus},  # held as a source during this sweep
    targets=("memory",),
    plasticity=False,  # frozen-weight evaluation
)

active = result.assemblies["memory"]
precompetition_input = result.inputs["memory"]
```

`forced_activations` is deliberately distinct from `clamps`: it forces the
*next* firing set while preserving the area's previous firing set for the
Hebbian pre/post update. This matters for sequence training and association.

Homeostasis is scheduled explicitly with `normalize=True`, automatically with
`Homeostasis(interval=...)`, or called directly with `brain.normalize()`.
During a frozen evaluation, use `plasticity=False` and do not normalise.

## Included model mechanisms

- deterministic or random-tie `KCap`;
- variable-size `EpsilonWTA`;
- optional spatial `LRISelectionRule` (an experimental feedforward filter, not simulated inhibitory neurons);
- Bernoulli or fixed-in-degree sparse connections;
- optional signed inhibitory edges;
- `Hebbian`, `ABS`, `Oja`, `SoftCapHebbian`, and experimental `RandomSTDP`;
- Gaussian neuronal noise, including per-step enable/disable overrides, and
  input-proportional refractory adaptation;
- token-based area and fibre inhibition (several gates can act at once);
- `project`, `reciprocal_project`, `associate`, `merge`, `pattern_complete`,
  parser-style `project_star`, and structural-edge-preserving weight scaling;
- thesis-normalised overlap, Jaccard overlap, support/core, decoding, assembly
  change, recurrent density, and trajectory resonance;
- Bernoulli and Gaussian population input encoders;
- complete in-memory snapshots, including weights, firing state, gates,
  refractory state, update count, and RNG state.

Custom selection, noise, and plasticity objects can be supplied through the
small public protocols in `pyac.SelectionRule`, `pyac.NoiseModel`, and
`pyac.PlasticityRule`.

## Reproducible evaluation

Snapshots make update-budget comparisons start from exactly the same state,
including the random stream:

```python
checkpoint = brain.snapshot()

short = brain.run(steps=3, plasticity=False)
brain.restore(checkpoint)
long = brain.run(steps=10, plasticity=False)
```

This simulator implements the specified stochastic models; it does not make
their asymptotic convergence guarantees hold at arbitrary finite `n`, `k`,
`p`, or plasticity. In particular, a recurrent network can oscillate rather
than settle for some graphs and parameter choices. Measure the trace instead
of assuming convergence.

## Repository layout

```text
src/pyac/       library code
tests/          focused behavioural and equation-level tests
examples/       runnable small models
docs/           model-to-implementation mapping and design notes
```

Run the laptop-sized coin-flipping protocol with:

```bash
python examples/coin_flip.py --trials 100
```

The source tree is buildable and typed, but a public PyPI publication still
requires the maintainer to choose a license and final publication identity.
See the [release checklist](docs/releasing.md).
