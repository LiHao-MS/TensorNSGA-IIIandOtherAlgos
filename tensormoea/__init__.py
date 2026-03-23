"""
TensorMOEA: GPU-Accelerated Tensorized Multi-Objective Evolutionary Algorithms

A PyTorch/EvoX-based library for multi-objective optimization with GPU acceleration.
Provides tensorized implementations of NSGA-III, MOEA/D, RVEA, and HypE algorithms.
"""

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from tensormoea import algorithms, operators, problems, metrics, utils

__all__ = ["algorithms", "operators", "problems", "metrics", "utils"]
