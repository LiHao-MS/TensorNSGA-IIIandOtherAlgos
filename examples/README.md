# TensorMOEA Examples

This directory contains example scripts demonstrating how to use the TensorMOEA library.

## Quick Start

Make sure you have installed the package:
```bash
cd ..
pip install -e .
```

## Available Examples

### 1. `example_tensor_nsga3.py` - Basic Usage

Demonstrates the core TensorNSGA-III algorithm on the DTLZ2 benchmark problem.

```bash
python example_tensor_nsga3.py
```

**Output:**
- Progress logging every 20 generations
- Final IGD (Inverted Generational Distance) metric
- Best/worst objective values

### 2. `example_compare_algos.py` - Algorithm Comparison

Compares TensorNSGA-III, TensorMOEAD, and HypE on the DTLZ3 problem.

```bash
python example_compare_algos.py
```

**Output:**
- Performance comparison table
- Time and IGD for each algorithm
- Demonstrates different algorithm characteristics

### 3. `example_large_scale.py` - Large-Scale Optimization

Demonstrates TensorNSGA-III with a large population (6,400 individuals) on LSMOP5.

```bash
python example_large_scale.py
```

**Output:**
- Optimization progress
- Total time and average time per generation
- Shows GPU acceleration benefits for large populations

**Note:** This example benefits significantly from GPU acceleration.

### 4. `example_discrete.py` - Discrete Optimization

Demonstrates discrete optimization on Knapsack and MNK Landscape problems.

```bash
python example_discrete.py
```

**Output:**
- Hypervolume metrics for Knapsack
- Objective values for MNK Landscape
- Shows boolean data type handling

## Customization

You can modify the examples to suit your needs:

### Change Problem
```python
# From
from tensormoea.problems.numerical import DTLZ2
problem = DTLZ2(n_objs=3, n_vars=12)

# To
from tensormoea.problems.numerical import DTLZ3
problem = DTLZ3(n_objs=5, n_vars=500)
```

### Change Algorithm Parameters
```python
algorithm = TensorNSGA3(
    pop_size=400,      # Increase population
    n_objs=5,
    lb=lb,
    ub=ub,
    device=device
)
```

### Run for More Generations
```python
n_generations = 500  # Default is typically 100
```

## Troubleshooting

### CUDA Out of Memory
If you encounter OOM errors on large populations:
- Reduce `pop_size`
- Reduce `n_vars`
- Use CPU: `device = torch.device("cpu")`

### Missing Dependencies
```bash
pip install torch evox numpy matplotlib
```

### Import Errors
Make sure you installed the package in editable mode:
```bash
pip install -e ..
```
