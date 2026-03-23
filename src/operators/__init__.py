"""
Operators module for evolutionary algorithms.

This module provides selection, mutation, and crossover operators
for use with the Evox framework.
"""

__all__ = [
    "selection",
    "mutation", 
    "crossover",
    "crowding_distance",
    "non_dominate_rank",
    "bitflip",
    "Bitflip",
    "uniform_rand",
    "UniformRand",
    "UniformRandHalf",
    "simulated_binary",
    "SimulatedBinary",
    "simulated_binary_half",
    "SimulatedBinaryHalf",
    "polynomial_mutation",
    "PolynomialMutation",
]

# Submodules
from . import selection
from . import mutation
from . import crossover

# Selection operators
from .selection import crowding_distance, non_dominate_rank

# Mutation operators
from .mutation import bitflip, Bitflip, polynomial_mutation, PolynomialMutation

# Crossover operators
from .crossover import (
    uniform_rand, UniformRand, UniformRandHalf,
    simulated_binary, SimulatedBinary,
    simulated_binary_half, SimulatedBinaryHalf,
)
