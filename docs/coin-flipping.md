# Coin flipping in PYAC

PYAC supports the neuronal mechanism and experiment protocol in *Coin-Flipping
in the Brain: Statistical Learning with Neuronal Assemblies*. The executable
mapping is [`examples/coin_flip.py`](../examples/coin_flip.py).

| Paper ingredient | PYAC representation |
|---|---|
| $n$ neurons per area and independent probability-$p$ synapses | `Area` and `Connection(p=...)` |
| Exactly $k$ winners with fixed tie-breaking | `KCap(ties="fixed")`, the default |
| Context assembly $I$ and disjoint outcomes $A_i$ | immutable `Assembly` values |
| Strengthened $I \to A_i$ and $A_i \to A_i$ existing edges | `scale_synapses` |
| Independent Gaussian perturbation on the first memory update | `noise_overrides={"memory": GaussianNoise(...)}` |
| Noise-free recurrent rounds after the context stops | clear the context activity and override memory noise with `None` |
| Additive tapering plasticity | `SoftCapHebbian(alpha=0.63, beta=0.5, rate=26)` |
| One graph and trained weights, many fresh-noise samples | reuse a `Network`, clearing only activity between trials |
| Alternating areas in the Markov-chain construction | ordered targets plus named area/fibre inhibition gates |

The paper uses $n=25{,}000$, $k=500$, $p=0.1$, internal outcome weight
factor 2, and initial noise standard deviation $5\sqrt{kp}$. Pass
`--paper-scale` to select the first two values; the other values are already
the example defaults. The ordinary defaults are deliberately smaller and are
only a smoke test of the mechanism, not a reproduction of the figures.

```bash
python examples/coin_flip.py --trials 100
python examples/coin_flip.py --paper-scale --trials 1000
```

## What “support” does and does not mean

At the model and protocol level, all ingredients of the assembly coin flip,
frequency learning, binary-outdegree Markov construction, and alternating-area
schedule are expressible without changing PYAC internals. The paper's trigram
experiment can use the same primitives, but its corpus/token schedule remains
experiment code rather than a library primitive.

This is not yet a claim that PYAC reproduces the published curves. That needs a
tracked experiment which runs the paper's graph trials, fits or compares the
softmax, records confidence intervals, and checks the Markov/trigram outputs.
The supplied example establishes executability and semantic coverage only.

Paper scale is also substantial. At $n=25{,}000$ and $p=0.1$, one recurrent
area has about 62.5 million realised edges in expectation. With float64 weights
and a separate Boolean structural CSR mask, retained storage is roughly 1.1 GB
before Python/SciPy overhead and other fibres; construction and trials need
additional memory. The $n=100{,}000$ trigram setting is therefore not a
practical single-process target for this initial sparse backend. Exact
row-wise Bernoulli construction reduces peak temporary storage, but it does not
remove the fundamental $O(pn^2)$ edge cost.

Finally, the source is internally inconsistent once: its main definition,
figure caption, and experiment use

\[
\pi(w)=\min\{\alpha,\exp(\lambda(1+\beta-w))\},
\]

while one displayed lemma uses `max`. PYAC implements `min`, following the
repeated experimental definition.
