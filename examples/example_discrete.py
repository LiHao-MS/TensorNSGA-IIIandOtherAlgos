"""
Example: Discrete Optimization

This example demonstrates using TensorNSGA-III on discrete optimization
problems (Knapsack and MNKLandscape).
"""

import torch
from tensormoea.algorithms import TensorNSGA3
from tensormoea.problems.discrete import Knapsack, MNKLandscape
from tensormoea.metrics import hv


def knapsack_example(device):
    """Run TensorNSGA-III on multi-objective knapsack problem."""
    print("\n" + "=" * 50)
    print("Multi-Objective Knapsack Problem")
    print("=" * 50)

    n_items = 100
    n_objs = 5
    pop_size = 200
    n_generations = 100

    print(f"Configuration:")
    print(f"  Items: {n_items}")
    print(f"  Objectives: {n_objs}")
    print(f"  Population: {pop_size}")

    # Initialize problem
    problem = Knapsack(n_items=n_items, n_objs=n_objs)

    # Initialize algorithm with boolean data type
    algorithm = TensorNSGA3(
        pop_size=pop_size,
        n_objs=n_objs,
        lb=torch.zeros(n_items, dtype=torch.bool, device=device),
        ub=torch.ones(n_items, dtype=torch.bool, device=device),
        device=device,
        data_type=torch.bool
    )

    # Run optimization
    population = algorithm.init()

    for gen in range(n_generations):
        fitness = problem.evaluate(population)
        population = algorithm.step(fitness)

        if gen % 20 == 0:
            # Calculate hypervolume (using approximate reference point)
            ref_point = torch.ones(n_objs, device=device) * fitness.max()
            ref_point = ref_point * 1.1  # 10% above max
            current_hv = hv(fitness, ref_point).item()
            print(f"  Generation {gen:3d}: HV = {current_hv:.6f}")

    final_fitness = problem.evaluate(population)
    print(f"  Final HV: {hv(final_fitness, ref_point).item():.6f}")


def mnk_example(device):
    """Run TensorNSGA-III on MNK Landscape problem."""
    print("\n" + "=" * 50)
    print("MNK Landscape Problem")
    print("=" * 50)

    n_bits = 100
    n_objs = 3
    k = 5  # Epistasis degree
    pop_size = 200
    n_generations = 100

    print(f"Configuration:")
    print(f"  Bits: {n_bits}")
    print(f"  Objectives: {n_objs}")
    print(f"  K (epistasis): {k}")
    print(f"  Population: {pop_size}")

    # Initialize problem
    problem = MNKLandscape(n_bits=n_bits, n_objs=n_objs, k=k)

    # Initialize algorithm
    algorithm = TensorNSGA3(
        pop_size=pop_size,
        n_objs=n_objs,
        lb=torch.zeros(n_bits, dtype=torch.bool, device=device),
        ub=torch.ones(n_bits, dtype=torch.bool, device=device),
        device=device,
        data_type=torch.bool
    )

    # Run optimization
    population = algorithm.init()

    for gen in range(n_generations):
        fitness = problem.evaluate(population)
        population = algorithm.step(fitness)

        if gen % 20 == 0:
            print(f"  Generation {gen:3d}: Best = {fitness.min().item():.4f}, "
                  f"Mean = {fitness.mean().item():.4f}")

    final_fitness = problem.evaluate(population)
    print(f"  Final best: {final_fitness.min(dim=0).values}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Run discrete optimization examples
    knapsack_example(device)
    mnk_example(device)

    print("\n" + "=" * 50)
    print("Discrete optimization examples completed!")
    print("=" * 50)


if __name__ == "__main__":
    main()
