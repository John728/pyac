# Model coverage

PYAC separates the common neuronal substrate from task protocols. Parser word
actions, MNIST training loops, finite-state-machine transition schedules, and
speech-corpus loading belong in experiment packages; the mechanisms they drive
belong here.

| Model or context | PYAC mechanism |
|---|---|
| Thesis model and evaluation setting | Directed areas/connections, recurrent self-edge exclusion, ordered sweeps, fixed-tie `KCap`, multiplicative `Hebbian`, full incoming L1 homeostasis, immutable assemblies, reference-normalised overlap, frozen snapshots |
| Foundational AC operations | `project`, `reciprocal_project`, `associate`, `merge`, and `pattern_complete` |
| Biologically plausible parsers and planning | Multiple named area/fibre inhibition gates and `project_star`; word/action programs remain task-level schedules |
| Learning well-separated distributions | Repeated clamped or forced stimuli, recurrent learning, support/core and overlap decoding, Bernoulli input encoding |
| Computation with sequences | Ordered or synchronous dynamics, forced next caps, recurrent/inter-area plasticity, per-round homeostasis, explicit rest resets and recorded traces |
| Coin-flipping/statistical learning | First-round `GaussianNoise` override, additive tapering `SoftCapHebbian`, structural `scale_synapses`, and the runnable [coin protocol](coin-flipping.md) |
| Speech segmentation/classification | Fixed in-degree connections, `Refractory`, `ABS`, Bernoulli/Gaussian population encoders, change fraction, and resonance score |
| Plasticity-function comparisons | Multiplicative `Hebbian`, `Oja`, `RandomSTDP`, plus the `PlasticityRule` extension point |
| Epsilon-WTA inhibition model | Variable-size `EpsilonWTA` and signed edges sampled with an inhibitory fraction |

## Choices made where sources differ

The thesis is canonical for defaults. Earlier papers sometimes use random tie
breaking, simultaneous updates, weights initialised to one without immediate
normalisation, or per-source normalisation. These are configured explicitly:

```python
from pyac import Homeostasis, KCap, NetworkSpec

paper_variant = NetworkSpec(
    areas=(...),
    connections=(...),
    update_mode="synchronous",
    homeostasis=Homeostasis(mode="none", on_init=False),
)
```

Use `KCap(ties="random")` on the relevant area when the paper calls for random
ties. Homeostasis modes are full incoming L1/L2 norms; the old research
prototype's separate normalisation of each source matrix is intentionally not
carried forward because it gives each additional source another full unit of
incoming weight.

The coin-flipping paper states its tapering increment with `min` in the model,
caption, and experiments, but one displayed lemma uses `max`. PYAC implements
the repeated `min` definition.

## Current scientific boundaries

- Long-range interneurons are represented at the control boundary by named
  inhibition gates. Their detailed spiking microcircuits are not simulated.
- `RandomSTDP` covers the paper's random pseudo-arrival experiment. The other
  pseudo-arrival variant depends on an underspecified within-step arrival
  ordering and is left to a custom `PlasticityRule` rather than assigning it an
  unjustified canonical implementation.
- Epsilon-WTA can produce empty or variable-size caps, so operations whose
  proofs assume exactly `k` winners need to be revalidated for that selector.
- PYAC is an exact sparse simulator at the configured finite size. It does not
  substitute for the high-probability/asymptotic assumptions in the papers.
- Sparse matrices still scale with the realised synapse count. Biological
  values such as millions of neurons generally require a distributed or
  implicit-connectivity backend, which is outside this initial implementation.
