#!/usr/bin/env python3
"""
运行单个离散优化实验任务

被 SLURM 脚本调用，接收命令行参数，运行单个实验并保存结果。

用法:
    python run_single_task.py \\
        --algorithm discrete_nsga3 \\
        --problem MOKnapsack \\
        --n-var 100 \\
        --n-obj 3 \\
        --pop-size 100 \\
        --n-gen 500 \\
        --data-type bool \\
        --device cpu \\
        --output-dir ./results
"""

import sys
import os
import json
import argparse
from pathlib import Path
from datetime import datetime

# 设置项目路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))

sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
sys.path.insert(0, EXP_DIR)
sys.path.insert(0, CURRENT_DIR)

from experiment_runner import DiscreteConfig, run_single_experiment


def parse_args():
    parser = argparse.ArgumentParser(description='Run a single discrete optimization experiment task')
    parser.add_argument('--algorithm', '-a', type=str, required=True,
                       help='Algorithm name (discrete_nsga3, discrete_hype, discrete_moead)')
    parser.add_argument('--problem', '-p', type=str, required=True,
                       help='Problem name (MOKnapsack, MNKLandscape)')
    parser.add_argument('--n-var', type=int, required=True,
                       help='Number of decision variables')
    parser.add_argument('--n-obj', type=int, required=True,
                       help='Number of objectives')
    parser.add_argument('--pop-size', type=int, required=True,
                       help='Population size')
    parser.add_argument('--n-gen', type=int, required=True,
                       help='Number of generations')
    parser.add_argument('--data-type', type=str, default='bool',
                       help='Data type: bool or int (default: bool)')
    parser.add_argument('--device', '-d', type=str, default='cpu',
                       help='Device: cpu or cuda (default: cpu)')
    parser.add_argument('--n-runs', '-r', type=int, default=10,
                       help='Number of runs (default: 10)')
    parser.add_argument('--n-warmup', '-w', type=int, default=1,
                       help='Number of warmup runs (default: 1)')
    parser.add_argument('--seed', '-s', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--output-dir', '-o', type=str, default='./results',
                       help='Output directory for results')
    parser.add_argument('--quiet', '-q', action='store_true',
                       help='Quiet mode (default: False)')
    return parser.parse_args()


def main():
    args = parse_args()
    
    cfg = DiscreteConfig(
        algorithm=args.algorithm,
        problem_name=args.problem,
        n_var=args.n_var,
        n_obj=args.n_obj,
        pop_size=args.pop_size,
        n_gen=args.n_gen,
        n_runs=args.n_runs,
        n_warmup=args.n_warmup,
        seed=args.seed,
        device=args.device,
        data_type=args.data_type,
        output_dir=args.output_dir,
        quiet=args.quiet,
    )
    
    print(f"SLURM Task: {args.algorithm} on {args.problem} M={args.n_obj}")
    print(f"  Data type: {args.data_type}, Device: {args.device}")
    
    try:
        result = run_single_experiment(cfg.__dict__)
        
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        result_file = output_dir / f"{args.algorithm}_{args.problem}_M{args.n_obj}_D{args.n_var}_P{args.pop_size}_G{args.n_gen}_{args.data_type}_{args.device}.json"
        
        result['slurm_job_id'] = os.environ.get('SLURM_JOB_ID')
        result['timestamp'] = datetime.now().isoformat()
        
        with open(result_file, 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"Task completed: {result_file}")
        print(f"  Time: {result['time_mean']:.4f}s ± {result['time_std']:.4f}s")
        return 0
        
    except Exception as e:
        print(f"Task failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
