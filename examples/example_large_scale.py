"""
Example: Large-Scale Optimization

This example demonstrates TensorNSGA-III on a large-scale problem with
high population size (6,400), showcasing the GPU acceleration benefits.
"""

import time
import torch
from tensormoea.algorithms import TensorNSGA3
from tensormoea.problems.numerical import LSMOP5
from tensormoea.metrics import igd


def main():
    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("Warning: Running on CPU. Large-scale problems benefit significantly from GPU acceleration.")
        print("Consider using a CUDA-enabled GPU for this example.\n")

    # Large-scale configuration
    n_objs = 9
    n_vars = 500
    pop_size = 6400  # Large population
    n_generations = 30

    print(f"Using device: {device}")
    print(f"\nLarge-Scale Configuration:")
    print(f"  Problem: LSMOP5")
    print(f"  Objectives: {n_objs}")
    print(f"  Decision variables: {n_vars}")
    print(f"  Population size: {pop_size}")
    print(f"  Generations: {n_generations}")

    # Initialize bounds
    lb = torch.zeros(n_vars, device=device)
    ub = torch.ones(n_vars, device=device)

    # Initialize algorithm
    print("\nInitializing TensorNSGA-III...")
    algorithm = TensorNSGA3(
        pop_size=pop_size,
        n_objs=n_objs,
        lb=lb,
        ub=ub,
        device=device
    )

    # Initialize problem
    problem = LSMOP5(n_objs=n_objs, n_vars=n_vars)
    true_pf = problem.pareto_front()

    # Run optimization
    print("Starting optimization...")
    population = algorithm.init()

    # Warmup
    print("  Warming up...")
    for _ in range(3):
        fitness = problem.evaluate(population)
        population = algorithm.step(fitness)

    # Timed run
    torch.cuda.synchronize() if device.type == "cuda" else None
    start_time = time.time()

    for gen in range(n_generations):
        fitness = problem.evaluate(population)
        population = algorithm.step(fitness)

        if gen % 10 == 0:
            current_igd = igd(fitness, true_pf).item()
            print(f"  Generation {gen:2d}: IGD = {current_igd:.6f}")

    torch.cuda.synchronize() if device.type == "cuda" else None
    elapsed = time.time() - start_time

    # Final evaluation
    final_fitness = problem.evaluate(population)
    final_igd = igd(final_fitness, true_pf).item()

    print(f"\nOptimization completed!")
    print(f"  Total time: {elapsed:.3f}s")
    print(f"  Avg time per generation: {elapsed/n_generations:.3f}s")
    print(f"  Final IGD: {final_igd:.6f}")
    print(f"\nNote: With GPU acceleration, large populations (6400+) can")
    print(f"      achieve 1000x+ speedup compared to CPU implementations.")


if __name__ == "__main__":
    main()
