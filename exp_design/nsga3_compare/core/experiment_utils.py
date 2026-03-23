"""
NSGA3 对比实验工具模块（简化版）
=============================

使用 exp_design.utils 公共模块，只保留实验特定的配置转换。
"""

import sys
import os
from pathlib import Path
from typing import List, Dict, Any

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

from experiment_runner import Config


def is_gpu_task(variant: Dict[str, Any]) -> bool:
    """判断是否为 GPU 任务"""
    device = variant.get('device', 'cpu')
    algorithm = variant.get('algorithm', 'pymoo_nsga3')
    
    evox_gpu_algorithms = ('tensor_nsga3', 'tensor_rvea', 'tensor_moead', 'tensor_hype')
    return (device == 'cuda' or 
            (algorithm in evox_gpu_algorithms and device != 'cpu'))


def variant_to_config(variant: Dict[str, Any]) -> Config:
    """将变体字典转换为 Config 对象"""
    device = variant.get('device', 'cpu')
    algorithm = variant.get('algorithm', 'pymoo_nsga3')
    
    evox_algorithms = ('tensor_nsga3', 'tensor_rvea', 'tensor_moead', 'tensor_hype', 'nsga3')
    if algorithm in evox_algorithms and device == 'cuda':
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    return Config(
        algorithm=algorithm,
        problem_name=variant.get('problem_name', 'DTLZ2'),
        n_var=variant.get('n_var', 12),
        n_obj=variant.get('n_obj', 3),
        pop_size=variant.get('pop_size', 100),
        n_gen=variant.get('n_gen', 500),
        n_runs=variant.get('n_runs', 32),
        n_warmup=variant.get('n_warmup', 1),
        seed=variant.get('seed', 42),
        device=device,
        run_mode=variant.get('run_mode', 'log'),
        convergence_threshold=variant.get('convergence_threshold', 0.01),
    )


def generate_task_id(variant: Dict[str, Any]) -> str:
    """为任务变体生成唯一标识符"""
    algorithm = variant.get('algorithm', 'unknown')
    problem = variant.get('problem_name', 'unknown')
    n_var = variant.get('n_var', 0)
    n_obj = variant.get('n_obj', 0)
    pop_size = variant.get('pop_size', 0)
    n_gen = variant.get('n_gen', 0)
    device = variant.get('device', 'cpu')
    
    return f"{algorithm}_{problem}_M{n_obj}_D{n_var}_P{pop_size}_G{n_gen}_{device}"
