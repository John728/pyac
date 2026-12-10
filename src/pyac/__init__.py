"""PYAC: Assembly Calculus and NEMO simulation primitives."""

from pyac.encoding import BernoulliEncoder, GaussianPopulationEncoder
from pyac.measures import (
    assembly_core,
    assembly_support,
    change_fraction,
    decode,
    induced_density,
    intersection_size,
    jaccard,
    overlap,
    overlap_vector,
    resonance_score,
    top_k_sum,
)
from pyac.network import Network, NetworkSnapshot
from pyac.noise import GaussianNoise, NoiseModel
from pyac.operations import (
    associate,
    merge,
    pattern_complete,
    project,
    project_star,
    reciprocal_project,
    scale_synapses,
)
from pyac.plasticity import (
    ABS,
    Hebbian,
    NoPlasticity,
    Oja,
    PlasticityRule,
    RandomSTDP,
    SoftCapHebbian,
)
from pyac.selection import EpsilonWTA, KCap, LRISelectionRule, SelectionRule
from pyac.spec import Area, Connection, Homeostasis, NetworkSpec, Refractory
from pyac.types import Assembly, StepResult, Trace

__version__ = "0.1.0"

__all__ = [
    "ABS",
    "Area",
    "Assembly",
    "BernoulliEncoder",
    "Connection",
    "EpsilonWTA",
    "GaussianNoise",
    "GaussianPopulationEncoder",
    "Hebbian",
    "Homeostasis",
    "KCap",
    "LRISelectionRule",
    "Network",
    "NetworkSnapshot",
    "NetworkSpec",
    "NoPlasticity",
    "NoiseModel",
    "Oja",
    "PlasticityRule",
    "RandomSTDP",
    "Refractory",
    "SelectionRule",
    "SoftCapHebbian",
    "StepResult",
    "Trace",
    "__version__",
    "assembly_core",
    "assembly_support",
    "associate",
    "change_fraction",
    "decode",
    "induced_density",
    "intersection_size",
    "jaccard",
    "merge",
    "overlap",
    "overlap_vector",
    "pattern_complete",
    "project",
    "project_star",
    "reciprocal_project",
    "resonance_score",
    "scale_synapses",
    "top_k_sum",
]
