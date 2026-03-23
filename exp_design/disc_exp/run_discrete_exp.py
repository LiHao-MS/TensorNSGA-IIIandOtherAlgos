#!/usr/bin/env python3
"""
Discrete Experiment Runner - Main Entry Point
=============================================

Run discrete optimization experiments comparing different algorithms
data types (bool vs int), and problem configurations.

Usage:
    # Run quick test
    python run_discrete_exp.py quick_test

    # Run full comparison
    python run_discrete_exp.py full_compare

    # List available configs
    python run_discrete_exp.py --list

    # Run with custom config
    python run_discrete_exp.py --config path/to/config.yaml
"""

import sys
import os
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any

# Get project root
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), '../..')
PROJECT_ROOT = os.path.abspath(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

from exp_design.disc_exp.utils import (
    load_yaml_config,
    expand_matrix_config,
    ExperimentState,
    TaskStatus,
    setup_disc_exp_paths,
)
from exp_design.disc_exp.core.experiment_runner import run_single_experiment


# Config directory
CONFIG_DIR = Path(__file__).parent / 'config'


def list_available_configs():
    """List available configuration files."""
    print("Available configurations:")
    print("-" * 40)
    
    if not CONFIG_DIR.exists():
        print("  No config directory found")
        return
    
    for config_file in sorted(CONFIG_DIR.glob('*.yaml')):
        try:
            config = load_yaml_config(config_file)
            print(f"  {config_file.stem}")
            print(f"    {config.get('description', 'No description')}")
        except Exception as e:
            print(f"  {config_file.stem} (Error: {e})")


def run_experiments(expanded_configs: List[Dict[str, Any]], 
                    state: ExperimentState = None,
                    verbose: bool = True) -> List[Dict]:
    """Run all experiment configurations."""
    results = []
    total = len(expanded_configs)
    
    for i, config in enumerate(expanded_configs, 1):
        exp_id = state.get_experiment_id(config) if state else f"exp_{i}"
        
        if verbose:
            print(f"\n[{i}/{total}] Running: {exp_id}")
            print(f"  Algorithm: {config.get('algorithm')}")
            print(f"  Problem: {config.get('problem_name')}")
            print(f"  DataType: {config.get('data_type', 'bool')}")
        
        # Check if already completed
        if state and state.get_task_status(exp_id) == TaskStatus.COMPLETED:
            if verbose:
                print(f"  Skipping (already completed)")
            continue
        
        # Update status
        if state:
            state.update_task_status(exp_id, TaskStatus.RUNNING)
        
        try:
            # Run experiment
            start_time = time.time()
            result = run_single_experiment(config)
            elapsed = time.time() - start_time
            
            result['exp_id'] = exp_id
            result['config'] = config
            results.append(result)
            
            if state:
                state.update_task_status(exp_id, TaskStatus.COMPLETED)
            
            if verbose:
                print(f"  Completed in {elapsed:.2f}s")
                print(f"  Time: {result['time_mean']:.4f}s, HV: {result.get('final_hv_mean', float('nan')):.4f}")
        
        except Exception as e:
            if verbose:
                print(f"  Error: {e}")
            
            if state:
                state.update_task_status(exp_id, TaskStatus.FAILED)
            
            # Add error result
            results.append({
                'exp_id': exp_id,
                'config': config,
                'error': str(e),
            })
    
    return results


def save_results(results: List[Dict], output_dir: str):
    """Save experiment results to JSON."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    results_file = output_path / f'results_{timestamp}.json'
    
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\nResults saved to: {results_file}")
    return results_file


def main():
    parser = argparse.ArgumentParser(
        description='Run discrete optimization experiments',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run quick test
  python run_discrete_exp.py quick_test

  # Run full comparison
  python run_discrete_exp.py full_compare

  # List configs
  python run_discrete_exp.py --list

  # Custom config
  python run_discrete_exp.py --config my_config.yaml
        """
    )
    
    parser.add_argument('config_name', nargs='?', 
                       help='Configuration name (e.g., quick_test, full_compare)')
    parser.add_argument('--config', '-c', type=str,
                       help='Path to custom config file')
    parser.add_argument('--list', '-l', action='store_true',
                       help='List available configurations')
    parser.add_argument('--output', '-o', type=str, default='data/disc_exp/results',
                       help='Output directory for results')
    parser.add_argument('--resume', '-r', action='store_true',
                       help='Resume from previous state')
    parser.add_argument('--quiet', '-q', action='store_true',
                       help='Reduce output verbosity')
    
    args = parser.parse_args()
    
    # List configs
    if args.list:
        list_available_configs()
        return 0
    
    # Determine config file
    if args.config:
        config_file = Path(args.config)
    elif args.config_name:
        config_file = CONFIG_DIR / f'{args.config_name}.yaml'
    else:
        parser.print_help()
        return 1
    
    if not config_file.exists():
        print(f"Error: Config file not found: {config_file}")
        return 1
    
    print(f"Loading config: {config_file}")
    config = load_yaml_config(config_file)
    
    # Expand configurations
    expanded = expand_matrix_config(config)
    print(f"Total experiments: {len(expanded)}")
    
    # Setup paths
    paths = setup_disc_exp_paths(__file__)
    os.makedirs(paths['disc_exp_results'], exist_ok=True)
    
    # Setup state manager
    state = None
    if args.resume:
        state_file = Path(paths['disc_exp_data']) / 'experiment_state.json'
        state = ExperimentState(str(state_file))
    
    # Run experiments
    print("\n" + "=" * 60)
    print("Running Discrete Optimization Experiments")
    print("=" * 60)
    
    results = run_experiments(expanded, state, verbose=not args.quiet)
    
    # Save results
    results_file = save_results(results, args.output)
    
    # Print summary
    print("\n" + "=" * 60)
    print("Experiment Summary")
    print("=" * 60)
    
    completed = sum(1 for r in results if 'error' not in r)
    failed = len(results) - completed
    
    print(f"Completed: {completed}/{len(results)}")
    print(f"Failed: {failed}/{len(results)}")
    
    if completed > 0:
        times = [r['time_mean'] for r in results if 'error' not in r]
        print(f"\nTime Statistics:")
        print(f"  Mean: {sum(times)/len(times):.4f}s")
        print(f"  Min: {min(times):.4f}s")
        print(f"  Max: {max(times):.4f}s")
    
    print(f"\nResults saved to: {results_file}")
    
    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
