"""
Example: Algorithm Comparison

This example compares TensorNSGA-III, TensorMOEAD, and HypE on the DTLZ3
problem, demonstrating how to use different algorithms from the library.
"""

import time
import torch
from tensormoea.algorithms import TensorNSGA3, TensorMOEAD, HypE
from tensormoea.problems.numerical import DTLZ3
from tensormoea.metrics import igd


def run_algorithm(name, algorithm, problem, n_generations, device):
    """Run a single algorithm and return results."""
    print(f"\n{name}:")
    print(f"  Running on {device}...")

    # Initialize
    population = algorithm.init()
    true_pf = problem.pareto_front()

    # Warmup (for JIT compilation)
    for _ in range(5):
        fitness = problem.evaluate(population)
        population = algorithm.step(fitness)

    # Timed run
    torch.cuda.synchronize() if device.type == "cuda" else None
    start_time = time.time()

    for gen in range(n_generations):
        fitness = problem.evaluate(population)
        population = algorithm.step(fitness)

    torch.cuda.synchronize() if device.type == "cuda" else None
    elapsed = time.time() - start_time

    # Final evaluation
    final_fitness = problem.evaluate(population)
    final_igd = igd(final_fitness, true_pf).item()

    print(f"  Time: {elapsed:.3f}s")
    print(f"  Final IGD: {final_igd:.6f}")

    return {
        "name": name,
        "time": elapsed,
        "igd": final_igd,
    }


def main():
    # Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    n_objs = 5
    n_vars = 500
    pop_size = 200
    n_generations = 50

    print(f"\nProblem: DTLZ3")
    print(f"  Objectives: {n_objs}")
    print(f"  Decision variables: {n_vars}")
    print(f"  Population size: {pop_size}")
    print(f"  Generations: {n_generations}")

    # Initialize problem
    problem = DTLZ3(n_objs=n_objs, n_vars=n_vars)

    # Initialize bounds
    lb = torch.zeros(n_vars, device=device)
    ub = torch.ones(n_vars, device=device)

    # Initialize algorithms
    algorithms = {
        "TensorNSGA3": TensorNSGA3(
            pop_size=pop_size,
            n_objs=n_objs,
            lb=lb,
            ub=ub,
            device=device
        ),
        "TensorMOEAD": TensorMOEAD(
            pop_size=pop_size,
            n_objs=n_objs,
            lb=lb,
            ub=ub,
            device=device
        ),
        "HypE": HypE(
            pop_size=pop_size,
            n_objs=n_objs,
            lb=lb,
            ub=ub,
            device=device
        ),
    }

    # Run comparison
    results = []
    for name, algo in algorithms.items():
        result = run_algorithm(name, algo, problem, n_generations, device)
        results.append(result)

    # Summary
    print("\n" + "=" * 50)
    print("Summary:")
    print("=" * 50)
    print(f"{'Algorithm':<15} {'Time (s)':<12} {'IGD':<10}")
    print("-" * 50)
    for r in results:
        print(f"{r['name']:<15} {r['time']:<12.3f} {r['igd']:<10.6f}")


if __name__ == "__main__":
    main()
