"""
Example: TensorNSGA-III on DTLZ2

This example demonstrates the core TensorNSGA-III algorithm on the DTLZ2
benchmark problem, showcasing GPU acceleration capabilities.
"""

import torch
from tensormoea.algorithms import TensorNSGA3
from tensormoea.problems.numerical import DTLZ2
from tensormoea.metrics import igd


def main():
    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Problem configuration
    n_objs = 3
    n_vars = 12
    pop_size = 200
    n_generations = 100

    # Initialize bounds
    lb = torch.zeros(n_vars, device=device)
    ub = torch.ones(n_vars, device=device)

    # Initialize algorithm
    print(f"\nInitializing TensorNSGA-III...")
    print(f"  Population size: {pop_size}")
    print(f"  Objectives: {n_objs}")
    print(f"  Decision variables: {n_vars}")
    print(f"  Generations: {n_generations}")

    algorithm = TensorNSGA3(
        pop_size=pop_size,
        n_objs=n_objs,
        lb=lb,
        ub=ub,
        device=device
    )

    # Initialize problem
    problem = DTLZ2(n_objs=n_objs, n_vars=n_vars)

    # Get true Pareto front for IGD calculation
    true_pf = problem.pareto_front()

    # Run optimization
    print("\nStarting optimization...")
    population = algorithm.init()

    for gen in range(n_generations):
        # Evaluate population
        fitness = problem.evaluate(population)

        # Update population
        population = algorithm.step(fitness)

        # Log progress every 20 generations
        if gen % 20 == 0 or gen == n_generations - 1:
            # Calculate IGD
            current_igd = igd(fitness, true_pf).item()
            print(f"  Generation {gen:3d}: IGD = {current_igd:.6f}")

    # Final evaluation
    final_fitness = problem.evaluate(population)
    final_igd = igd(final_fitness, true_pf).item()

    print(f"\nOptimization completed!")
    print(f"  Final IGD: {final_igd:.6f}")
    print(f"  Best objectives: {final_fitness.min(dim=0).values}")
    print(f"  Worst objectives: {final_fitness.max(dim=0).values}")


if __name__ == "__main__":
    main()
