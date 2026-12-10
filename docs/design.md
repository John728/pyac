# Design notes

## Matrix orientation

For a connection `B -> A`, weights have shape `(n_B, n_A)`: rows are
presynaptic neurons and columns are postsynaptic neurons. This is the thesis
quantity `W^{B->A}_{ji}`. Selecting active source rows and summing columns
computes the target input directly.

Structural masks are retained separately in `Network.connectivity`; sparse
weight updates never create missing edges. Recurrent diagonal entries are
excluded during sampling unless `allow_self_synapses=True` is explicitly set.

## Time

An ordered `step` visits each target once. Immediately before target `A` is
updated, its current sources are the `x_B^[A]` values for that sweep. Hebbian
plasticity then uses those source caps and the newly selected target cap.

Synchronous mode takes one shared activity snapshot, computes every target
from that snapshot, performs plasticity with the same pre-update sources, and
only then commits all new caps.

`clamps` establish a source firing state before a sweep and hold that area if
it is also updated. `forced_activations` only overrides the next cap. The
distinction prevents an intended previous-to-next association from becoming a
same-cap recurrent update.

## Inhibition

Every area and connection owns a set of named gates. It is inhibited while at
least one gate remains. Disinhibiting one gate therefore cannot accidentally
cancel a different inhibitory population. The thesis default clears an
inhibited area's firing state; `inhibition_mode="hold"` supports parser variants
that retain the last active assembly while an area is gated off.

## Homeostasis

For target `A`, PYAC constructs one denominator per postsynaptic neuron from
all connection matrices whose target is `A`. L1 uses absolute values so the
operation remains defined for signed experimental networks; for the canonical
nonnegative model this is exactly the incoming sum in the thesis.
