#!/usr/bin/env python3
"""
运行单个 NSGA3 对比实验任务

被 SLURM 脚本调用，接收命令行参数，运行单个实验并保存结果。

用法:
    python run_single_task.py \\
        --algorithm tensor_nsga3 \\
        --problem DTLZ2 \\
        --n-var 12 \\
        --n-obj 3 \\
        --pop-size 100 \\
        --n-gen 500 \\
        --device cuda \\
        --enable-warmup \\
        --record-intervals 0 10 200 50 1000 100 \\
        --output-dir ./results
"""

import sys
import os
import json
import argparse
from pathlib import Path
from datetime import datetime

# 设置项目路径
# 获取当前文件所在目录 (core/)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# 获取实验目录 (nsga3_compare/)
EXP_DIR = os.path.dirname(CURRENT_DIR)
# 获取项目根目录 (graduation/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))

sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
sys.path.insert(0, EXP_DIR)  # nsga3_compare/
sys.path.insert(0, CURRENT_DIR)  # core/

from experiment_runner import Config, run_experiment


def parse_args():
    parser = argparse.ArgumentParser(description='Run a single NSGA3 experiment task')
    parser.add_argument('--algorithm', '-a', type=str, required=True)
    parser.add_argument('--problem', '-p', type=str, required=True)
    parser.add_argument('--n-var', type=int, required=True)
    parser.add_argument('--n-obj', type=int, required=True)
    parser.add_argument('--pop-size', type=int, required=True)
    parser.add_argument('--n-gen', type=int, required=True)
    parser.add_argument('--device', '-d', type=str, default='cpu')
    parser.add_argument('--n-runs', '-r', type=int, default=32)
    parser.add_argument('--n-warmup', '-w', type=int, default=1)
    parser.add_argument('--enable-warmup', action='store_true',
                       help='Enable warmup phase (default: False)')
    parser.add_argument('--record-intervals', type=int, nargs='+', default=None,
                       help='Record intervals, format: gen1 interval1 gen2 interval2 ... '
                            '(default: 0 10 200 50 1000 100)')
    parser.add_argument('--igd', action='store_true', default=False,
                       help='Enable IGD calculation (default: disabled)')
    parser.add_argument('--hv', action='store_true', default=False,
                       help='Enable HV calculation (default: disabled)')
    parser.add_argument('--seed', '-s', type=int, default=42)
    parser.add_argument('--output-dir', '-o', type=str, default='./results')
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 解析记录间隔
    record_intervals = None
    if args.record_intervals:
        # 格式: gen1 interval1 gen2 interval2 ...
        if len(args.record_intervals) % 2 != 0:
            raise ValueError("--record-intervals must have even number of values (gen, interval pairs)")
        record_intervals = [
            (args.record_intervals[i], args.record_intervals[i+1])
            for i in range(0, len(args.record_intervals), 2)
        ]
    
    cfg = Config(
        algorithm=args.algorithm,
        problem_name=args.problem,
        n_var=args.n_var,
        n_obj=args.n_obj,
        pop_size=args.pop_size,
        n_gen=args.n_gen,
        n_runs=args.n_runs,
        n_warmup=args.n_warmup,
        enable_warmup=args.enable_warmup,
        record_intervals=record_intervals,
        seed=args.seed,
        device=args.device,
        output_dir=args.output_dir,
        compute_igd=args.igd,
        compute_hv=args.hv,
    )
    
    print(f"SLURM Task: {args.algorithm} on {args.problem} M={args.n_obj}")
    print(f"  Warmup: {'enabled' if args.enable_warmup else 'disabled'} (n_warmup={args.n_warmup})")
    print(f"  Record intervals: {record_intervals if record_intervals else 'default'}")
    print(f"  Compute IGD: {args.igd}, Compute HV: {args.hv}")
    
    try:
        result = run_experiment(cfg)
        
        # 确保输出目录存在
        output_path = Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        result_file = output_path / f"{args.algorithm}_{args.problem}_M{args.n_obj}_D{args.n_var}_P{args.pop_size}_G{args.n_gen}_{args.device}.json"
        
        result['slurm_job_id'] = os.environ.get('SLURM_JOB_ID')
        result['timestamp'] = datetime.now().isoformat()
        
        with open(result_file, 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"Task completed: {result_file}")
        print(f"  Tensor files: {len(result.get('tensor_files', []))}")
        return 0
        
    except Exception as e:
        print(f"Task failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
