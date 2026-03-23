# TensorMOEA: GPU-Accelerated Tensorized Multi-Objective Evolutionary Algorithms

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

TensorMOEA is a high-performance library for multi-objective optimization that leverages GPU acceleration through PyTorch tensorization. It provides tensorized implementations of state-of-the-art evolutionary algorithms with significant speedups on large-scale problems.

## 🚀 Key Features

- **GPU Acceleration**: Full tensorization enables massive parallelization on GPUs
- **Multiple Algorithms**: TensorNSGA-III, TensorMOEA/D, RVEA, RVEAa, HypE, and baseline implementations
- **Scalability**: Tested with populations up to 12,800 individuals
- **Unified Interface**: Built on [EvoX](https://github.com/EMI-Group/evox) framework for seamless integration
- **Comprehensive Problems**: DTLZ and LSMOP benchmark suites, plus discrete problems

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/tensormoea.git
cd tensormoea

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

### Optional: CUDA Extension for Faster Non-Dominated Sorting

For the best GPU performance with TensorNSGA-III, you can optionally install the CUDA-accelerated non-dominated sorting:

```bash
# The CUDA extension is not included in this repository
# Please refer to the original ndsort-tilewise documentation for installation
# https://github.com/yourusername/ndsort-tilewise

# If not installed, TensorNSGA-III will automatically fall back to CPU implementation
```

## 🎯 Quick Start

### Example 1: Basic TensorNSGA-III on DTLZ2

```python
import torch
from tensormoea.algorithms import TensorNSGA3
from tensormoea.problems.numerical import DTLZ2

# Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pop_size = 200
n_objs = 3
n_vars = 12

# Initialize algorithm
lb = torch.zeros(n_vars, device=device)
ub = torch.ones(n_vars, device=device)

algorithm = TensorNSGA3(
    pop_size=pop_size,
    n_objs=n_objs,
    lb=lb,
    ub=ub,
    device=device
)

# Initialize problem
problem = DTLZ2(n_objs=n_objs, n_vars=n_vars)

# Run optimization
population = algorithm.init()
for gen in range(100):
    fitness = problem.evaluate(population)
    population = algorithm.step(fitness)
    if gen % 10 == 0:
        print(f"Generation {gen}: Best fitness = {fitness.min(dim=0).values}")

print("Optimization completed!")
```

### Example 2: Algorithm Comparison

```python
import torch
from tensormoea.algorithms import TensorNSGA3, TensorMOEAD, HypE
from tensormoea.problems.numerical import DTLZ3
from tensormoea.metrics import igd

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
problem = DTLZ3(n_objs=5, n_vars=500)

algorithms = {
    "TensorNSGA3": TensorNSGA3(pop_size=400, n_objs=5, 
                               lb=torch.zeros(500, device=device),
                               ub=torch.ones(500, device=device)),
    "TensorMOEAD": TensorMOEAD(pop_size=400, n_objs=5,
                               lb=torch.zeros(500, device=device),
                               ub=torch.ones(500, device=device)),
}

results = {}
for name, algo in algorithms.items():
    population = algo.init()
    for _ in range(50):
        fitness = problem.evaluate(population)
        population = algo.step(fitness)
    results[name] = fitness
    print(f"{name}: Final IGD = {igd(fitness, problem.pareto_front())}")
```

## 📊 Performance Highlights

| Population Size | CPU (pymoo) | GPU (TensorNSGA-III) | Speedup |
|-----------------|-------------|----------------------|---------|
| 1,600           | 1.42s       | 0.014s               | ~100×   |
| 3,200           | 5.69s       | 0.018s               | ~300×   |
| 6,400           | 34.2s       | 0.037s               | ~900×   |
| 12,800          | 168s        | 0.090s               | ~1860×  |

*Results on DTLZ3 (9 objectives, 500 dimensions) with NVIDIA V100 GPU*

## 📚 Available Algorithms

| Algorithm      | Type              | GPU Support | Description                           |
|----------------|-------------------|-------------|---------------------------------------|
| TensorNSGA3    | Pareto-based      | ✅          | Fully tensorized NSGA-III             |
| TensorMOEAD    | Decomposition     | ✅          | Tensorized MOEA/D                     |
| HypE           | Indicator-based   | ✅          | Hypervolume-based algorithm           |
| RVEA           | Reference vector  | ✅          | Reference Vector Guided EA            |
| RVEAa          | Reference vector  | ✅          | Adaptive RVEA                         |
| NSGA3          | Pareto-based      | ⚡ (via EvoX)| Baseline NSGA-III implementation     |
| MOEAD          | Decomposition     | ⚡ (via EvoX)| Baseline MOEA/D implementation       |

## 🧪 Test Problems

### Continuous Problems
- **DTLZ1-DTLZ7**: Deb-Thiele-Laumanns-Zitzler benchmark suite
- **LSMOP1-LSMOP9**: Large-Scale Multi-objective Problems

### Discrete Problems
- **Knapsack**: Multi-objective 0/1 knapsack
- **MNKLandscape**: Multi-objective NK landscape

## 📖 Documentation

- [Algorithm Details](docs/algorithm_details.md)
- [API Reference](docs/api_reference.md)
- [CUDA Extension Guide](docs/cuda_extension.md)

## 🔬 Citation

If you use TensorMOEA in your research, please cite:

```bibtex
@inproceedings{liang2025tensormoea,
  title={GPU-accelerated Evolutionary Many-objective Optimization Using Tensorized NSGA-III},
  author={Liang, Zhenyu and Li, Hao and Yu, Nan and Sun, Ke and Cheng, Ran},
  booktitle={2025 IEEE Congress on Evolutionary Computation (CEC)},
  year={2025},
  organization={IEEE}
}

@article{liang2024tensorRVEA,
  title={Bridging Evolutionary Multiobjective Optimization and GPU Acceleration via Tensorization},
  author={Liang, Zhenyu and Jiang, Tingting and Sun, Ke and Cheng, Ran},
  journal={IEEE Transactions on Evolutionary Computation},
  year={2025},
  publisher={IEEE}
}
```

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built on [EvoX](https://github.com/EMI-Group/evox) framework
- Inspired by [PlatEMO](https://github.com/BIMK/PlatEMO) and [pymoo](https://github.com/anyoptimization/pymoo)
