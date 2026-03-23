#!/usr/bin/env python3
"""
运行单个非支配排序实验任务

被 SLURM 脚本调用，接收命令行参数，运行单个实验并保存结果。

用法:
    python run_single_task.py \\
        --algorithm platemo \\
        --n-obj 3 \\
        --pop-size 100 \\
        --device cuda \\
        --n-runs 50 \\
        --n-warmup 5 \\
        --seed 42 \\
        --output-dir ./results
"""

import sys
import os
import json
import argparse
from pathlib import Path
from datetime import datetime

# 设置项目路径
# 获取当前文件所在目录 (ndsort_compare/)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录 (graduation/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))

sys.path.insert(0, CURRENT_DIR)  # ndsort_compare/
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))  # src/
sys.path.insert(0, PROJECT_ROOT)  # graduation/

from ndsort_runner import NDSortConfig, run_ndsort_experiment


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='Run a single non-dominated sorting experiment task'
    )
    parser.add_argument('--algorithm', '-a', type=str, required=True,
                       help='Algorithm name (pymoo, platemo, ens_ss, t_ens, evox, cuda_bisplit, cuda_tilewise)')
    parser.add_argument('--n-obj', '-m', type=int, required=True,
                       help='Number of objectives')
    parser.add_argument('--pop-size', '-n', type=int, required=True,
                       help='Population size')
    parser.add_argument('--device', '-d', type=str, default='cpu',
                       choices=['cpu', 'cuda'],
                       help='Device (cpu or cuda)')
    parser.add_argument('--n-runs', '-r', type=int, default=50,
                       help='Number of runs (default: 50)')
    parser.add_argument('--n-warmup', '-w', type=int, default=5,
                       help='Number of warmup runs (default: 5)')
    parser.add_argument('--seed', '-s', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--output-dir', '-o', type=str, default='./results',
                       help='Output directory (default: ./results)')
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 创建配置
    config = NDSortConfig(
        algorithm=args.algorithm,
        n_obj=args.n_obj,
        pop_size=args.pop_size,
        n_runs=args.n_runs,
        n_warmup=args.n_warmup,
        seed=args.seed,
        device=args.device,
    )
    
    print(f"Running task: {args.algorithm} M={args.n_obj} N={args.pop_size} device={args.device}")
    print(f"  n_runs={args.n_runs}, n_warmup={args.n_warmup}, seed={args.seed}")
    
    try:
        # 运行实验
        result = run_ndsort_experiment(config)
        
        # 确保输出目录存在
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 生成结果文件名
        result_file = output_dir / f"{args.algorithm}_M{args.n_obj}_N{args.pop_size}_{args.device}.json"
        
        # 添加元数据
        result['slurm_job_id'] = os.environ.get('SLURM_JOB_ID')
        result['slurm_array_task_id'] = os.environ.get('SLURM_ARRAY_TASK_ID')
        result['timestamp'] = datetime.now().isoformat()
        
        # 保存结果
        with open(result_file, 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"Task completed: {result_file}")
        print(f"  Mean time: {result.get('mean_time_ms', 0):.2f} ms")
        print(f"  Std time: {result.get('std_time_ms', 0):.2f} ms")
        return 0
        
    except Exception as e:
        print(f"Task failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
