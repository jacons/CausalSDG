"""Tabular synthetic data from structural causal models."""

from .causal_mechanisms import (
    ConditionalMechanismFromDict,
    CustomMechanism,
    List2NominalMechanism,
    StochasticMechanismFromDict,
)
from .cpt import CPTData, PTData
from .evaluation import fidelity_report, two_sample_test
from .fairness import demographic_parity, normalized_discounted_difference
from .functions import exponential_tilting, make_dist_from_dataframe, make_dist_from_dataframe2, move_dist_mass
from .generator import CausalGenerator
from .post_processing import (
    AgeProcessing,
    ProcessingCompose,
    RandomProficiency,
    ReplacementProcessing,
    Str2ListProcessing,
    YearExpProcessing,
)
from .pre_processing import ShrinkFeatureProcessing
from .processing import FunctionApplying, ProcessingFunction

__version__ = "0.2.0"

__all__ = [
    "CausalGenerator",
    "CPTData", "PTData",
    "CustomMechanism", "StochasticMechanismFromDict", "ConditionalMechanismFromDict", "List2NominalMechanism",
    "make_dist_from_dataframe", "make_dist_from_dataframe2", "exponential_tilting", "move_dist_mass",
    "fidelity_report", "two_sample_test",
    "demographic_parity", "normalized_discounted_difference",
    "FunctionApplying", "ProcessingFunction", "ProcessingCompose",
    "ShrinkFeatureProcessing", "YearExpProcessing", "AgeProcessing", "ReplacementProcessing",
    "Str2ListProcessing", "RandomProficiency",
]
