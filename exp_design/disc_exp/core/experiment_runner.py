"""
Discrete Experiment Runner
==========================

This module provides experiment running logic for discrete optimization problems.
Uses discrete operators and supports boolean/integer solution representations.
"""

import sys
import os
import time
import warnings
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

# Get project root
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), '../../..')
PROJECT_ROOT = os.path.abspath(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

from evox import workflows
from problems.discrete import MOKnapsack, MNKLandscape
from metrics import igd, hv, new_hv
from operators import Bitflip, UniformRand, UniformRandHalf
from algorithms import TensorNSGA3, HypE, TensorMOEAD

warnings.filterwarnings('ignore')


@dataclass
class DiscreteConfig:
    """Configuration for discrete experiments."""
    algorithm: str              # 'discrete_nsga3', 'discrete_moead'
    problem_name: str           # 'MOKnapsack', 'MNKLandscape'
    n_var: int                  # Number of decision variables (items/bits)
    n_obj: int                  # Number of objectives
    pop_size: int
    n_gen: int
    n_runs: int = 1
    n_warmup: int = 0
    run_mode: str = 'log'       # 'time' or 'log'
    seed: int = 42
    device: str = 'cpu'
    data_type: str = 'bool'     # 'bool' or 'int'
    mutation_prob: Optional[float] = None  # None = 1/n_var
    output_dir: str = 'data/disc_exp/results'
    record_intervals: List = field(default_factory=lambda: [(0, 10), (200, 50), (1000, 100)])
    compute_igd: bool = False   # Discrete problems usually don't have true PF
    compute_hv: bool = False
    quiet: bool = False
    name: Optional[str] = None  # Optional name for the configuration variant


def create_discrete_problem(name: str, n_var: int, n_obj: int, seed: int = 42):
    """Create discrete problem instance."""
    if name == 'MOKnapsack':
        return MOKnapsack(m=n_obj, d=n_var, seed=seed)
    elif name == 'MNKLandscape':
        # k defaults to 10 or min(10, n_var-1) to prevent memory overflow
        k = min(10, n_var - 1) if n_var > 1 else 0
        return MNKLandscape(d=n_var, m=n_obj, k=k, seed=seed)
    else:
        raise ValueError(f"Unknown discrete problem: {name}")


def get_record_generations(n_gen: int, intervals: List = None) -> List[int]:
    """Generate list of generations to record."""
    if intervals is None:
        intervals = [(0, 10), (200, 50), (1000, 100)]
    
    record_gens = []
    for i, (threshold, interval) in enumerate(intervals):
        if i + 1 < len(intervals):
            next_threshold = intervals[i + 1][0]
        else:
            next_threshold = n_gen
        
        gen = threshold
        while gen < n_gen and gen < next_threshold:
            record_gens.append(gen)
            gen += interval
    
    if n_gen - 1 not in record_gens:
        record_gens.append(n_gen - 1)
    
    return sorted(set(record_gens))


def create_discrete_algorithm(
    algorithm_name: str,
    pop_size: int,
    n_objs: int,
    dim: int,
    mutation_prob: float = None,
    data_type: torch.dtype = torch.bool,
    device: torch.device | None = None,
):
    """
    Create discrete algorithm instance with appropriate operators.
    
    :param algorithm_name: 'discrete_nsga3', 'discrete_hype', or 'discrete_moead'
    :param pop_size: Population size
    :param n_objs: Number of objectives
    :param dim: Number of decision variables
    :param mutation_prob: Mutation probability (default: 0.1)
    :param data_type: torch.bool or torch.int8
    :param device: Computation device
    :return: Algorithm instance
    """
    if mutation_prob is None:
        mutation_prob = 0.1
    
    if device is None:
        device = torch.get_default_device()
    
    # Create bounds (discrete problems use 0/1)
    lb = torch.zeros(dim, device=device)
    ub = torch.ones(dim, device=device)
    
    # Create discrete operators for bool type
    if data_type == torch.bool:
        mutation_op = Bitflip(prob=mutation_prob, bool_input=True)
        # MOEAD expects pop_size offspring, NSGA3/HypE expect pop_size*2
        if 'moead' in algorithm_name:
            crossover_op = UniformRandHalf()
        else:
            crossover_op = UniformRand()
    else:
        mutation_op = None
        crossover_op = None
    
    # Map algorithm names to classes
    if algorithm_name == 'discrete_nsga3':
        return TensorNSGA3(
            pop_size=pop_size, n_objs=n_objs, lb=lb, ub=ub,
            selection_op=None, mutation_op=mutation_op, crossover_op=crossover_op,
            data_type=data_type, device=device,
        )
    elif algorithm_name == 'discrete_hype':
        return HypE(
            pop_size=pop_size, n_objs=n_objs, lb=lb, ub=ub,
            selection_op=None, mutation_op=mutation_op, crossover_op=crossover_op,
            data_type=data_type, device=device,
        )
    elif algorithm_name == 'discrete_moead':
        return TensorMOEAD(
            pop_size=pop_size, n_objs=n_objs, lb=lb, ub=ub,
            aggregate_op=("pbi", "pbi"),
            selection_op=None, mutation_op=mutation_op, crossover_op=crossover_op,
            data_type=data_type, device=device,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm_name}. "
                        f"Available: discrete_nsga3, discrete_hype, discrete_moead")


def run_discrete_algorithm(cfg: DiscreteConfig, problem, run_idx: int = 0):
    """
    Run discrete algorithm experiment.
    
    :param cfg: Experiment configuration
    :param problem: Problem instance
    :param run_idx: Run index for multiple runs
    :return: Results dictionary
    """
    device = torch.device(cfg.device if torch.cuda.is_available() else 'cpu')
    torch.set_default_device(device)
    
    # Set data type
    if cfg.data_type == 'bool':
        data_type = torch.bool
    elif cfg.data_type == 'int':
        data_type = torch.int8
    else:
        raise ValueError(f"Unknown data_type: {cfg.data_type}")
    
    # Set seed
    torch.manual_seed(cfg.seed + run_idx * 100)
    np.random.seed(cfg.seed + run_idx * 100)
    
    # Create algorithm
    algorithm = create_discrete_algorithm(
        algorithm_name=cfg.algorithm,
        pop_size=cfg.pop_size,
        n_objs=cfg.n_obj,
        dim=cfg.n_var,
        mutation_prob=cfg.mutation_prob,
        data_type=data_type,
        device=device,
    )
    
    # Move problem to device
    problem.to(device)
    
    # Create workflow
    workflow = workflows.StdWorkflow(algorithm, problem, device=device)
    workflow.init_step()
    step_func = workflow.step
    
    # Prepare recording
    hv_history = [] if cfg.run_mode != 'time' and cfg.compute_hv else None
    ref_point = torch.ones(cfg.n_obj, device=device, dtype=torch.float32) * 1.1 \
                if cfg.run_mode != 'time' and cfg.compute_hv else None
    
    all_generations_data = []
    recorded_generations = []
    
    # GPU synchronization
    is_cuda = device.type == 'cuda'
    if is_cuda:
        torch.cuda.synchronize(device)
    
    # Determine warmup
    n_warmup = cfg.n_warmup if cfg.run_mode != 'time' else 0
    total_gens = n_warmup + cfg.n_gen
    
    # Get record generations
    record_gens = get_record_generations(cfg.n_gen, cfg.record_intervals)
    
    if not cfg.quiet:
        print(f"Run {run_idx + 1}/{cfg.n_runs}: {cfg.algorithm} on {cfg.problem_name}")
        print(f"  Pop: {cfg.pop_size}, Gen: {cfg.n_gen}, DataType: {cfg.data_type}")
    
    start = time.time()
    
    for gen in range(total_gens):
        step_func()
        
        actual_gen = gen - n_warmup
        is_formal_run = actual_gen >= 0
        
        if cfg.run_mode != 'time':
            if is_cuda:
                torch.cuda.synchronize(device)
            
            fit = algorithm.fit
            fit = fit[~torch.any(torch.isnan(fit), dim=1)]
            
            if len(fit) > 0:
                if cfg.compute_hv:
                    hv_history.append(new_hv(fit, ref_point).item())
                
                if is_formal_run and actual_gen in record_gens:
                    all_generations_data.append(fit.cpu())
                    recorded_generations.append(actual_gen)
    
    if is_cuda:
        torch.cuda.synchronize(device)
    
    elapsed = time.time() - start
    
    # Save tensor data
    tensor_file_path = None
    if cfg.run_mode != 'time' and all_generations_data:
        output_path = Path(cfg.output_dir)
        tensors_dir = output_path.parent / 'tensors'
        tensors_dir.mkdir(parents=True, exist_ok=True)
        
        exp_id = f"{cfg.algorithm}_{cfg.problem_name}_M{cfg.n_obj}_D{cfg.n_var}_P{cfg.pop_size}_G{cfg.n_gen}_{cfg.data_type}"
        tensor_file_path = tensors_dir / f"{exp_id}_run{run_idx}.pt"
        
        torch.save({
            'algorithm': cfg.algorithm,
            'problem': cfg.problem_name,
            'n_var': cfg.n_var,
            'n_obj': cfg.n_obj,
            'pop_size': cfg.pop_size,
            'n_gen': cfg.n_gen,
            'run_idx': run_idx,
            'seed': cfg.seed + run_idx * 100,
            'data_type': cfg.data_type,
            'recorded_generations': recorded_generations,
            'generations': torch.stack(all_generations_data),
        }, tensor_file_path)
    
    # Final results
    if cfg.run_mode == 'time':
        return {
            'hv_history': [],
            'final_hv': float('nan'),
            'time': elapsed,
            'tensor_file': None,
        }
    
    final_fit = algorithm.fit
    final_fit = final_fit[~torch.any(torch.isnan(final_fit), dim=1)]
    
    if len(final_fit) > 0 and cfg.compute_hv:
        final_hv = new_hv(final_fit, ref_point).item()
    else:
        final_hv = float('nan')
    
    return {
        'hv_history': hv_history,
        'final_hv': final_hv,
        'time': elapsed,
        'tensor_file': str(tensor_file_path) if tensor_file_path else None,
    }


def run_single_experiment(config: Dict) -> Dict:
    """Run a single experiment from config dictionary."""
    cfg = DiscreteConfig(**config)
    
    # Create problem
    problem = create_discrete_problem(
        cfg.problem_name,
        cfg.n_var,
        cfg.n_obj,
        cfg.seed
    )
    
    # Run all repetitions
    results = []
    print(f"Starting {cfg.n_runs} runs for {cfg.algorithm} on {cfg.problem_name}...")
    for run_idx in range(cfg.n_runs):
        result = run_discrete_algorithm(cfg, problem, run_idx)
        results.append(result)
        print(f"  Run {run_idx + 1}/{cfg.n_runs} completed in {result['time']:.4f}s")
    print(f"All {cfg.n_runs} runs completed.")
    
    # Aggregate results
    times = [r['time'] for r in results]
    final_hvs = [r['final_hv'] for r in results if not np.isnan(r['final_hv'])]
    
    aggregated = {
        'algorithm': cfg.algorithm,
        'problem': cfg.problem_name,
        'n_var': cfg.n_var,
        'n_obj': cfg.n_obj,
        'pop_size': cfg.pop_size,
        'n_gen': cfg.n_gen,
        'data_type': cfg.data_type,
        'time_mean': np.mean(times),
        'time_std': np.std(times),
        'time_min': np.min(times),
        'time_max': np.max(times),
        'final_hv_mean': np.mean(final_hvs) if final_hvs else float('nan'),
        'final_hv_std': np.std(final_hvs) if final_hvs else float('nan'),
        'individual_results': results,
    }
    
    return aggregated


if __name__ == "__main__":
    # Quick test
    cfg = DiscreteConfig(
        algorithm='discrete_nsga3',
        problem_name='MOKnapsack',
        n_var=50,
        n_obj=2,
        pop_size=20,
        n_gen=10,
        data_type='bool',
        device='cpu',
        quiet=False,
    )
    
    result = run_single_experiment(cfg.__dict__)
    print("\nResults:")
    print(f"  Time: {result['time_mean']:.4f}s")
    print(f"  Final HV: {result['final_hv_mean']:.4f}")
