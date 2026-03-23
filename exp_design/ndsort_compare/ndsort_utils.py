"""
非支配排序实验工具模块（简化版）
=============================

使用 exp_design.utils 公共模块，只保留实验特定的配置转换。
"""

import sys
import os
from pathlib import Path
from typing import List, Dict, Any

# 设置项目路径
# 获取当前文件所在目录 (ndsort_compare/)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录 (graduation/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))

sys.path.insert(0, CURRENT_DIR)  # ndsort_compare/
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))  # src/
sys.path.insert(0, PROJECT_ROOT)  # graduation/

# 从公共模块导入通用功能
from exp_design.utils import (
    load_yaml_config,
    expand_matrix_config,
    get_cpu_core_groups,
    list_available_configs,
)
from ndsort_runner import NDSortConfig


def is_gpu_task(variant: Dict[str, Any]) -> bool:
    """判断是否为 GPU 任务"""
    device = variant.get('device', 'cpu')
    algorithm = variant.get('algorithm', '').lower()
    
    # PyTorch 算法支持 GPU: platemo, ens_ss, t_ens, evox
    # 纯 CPU 算法: pymoo
    # 纯 CUDA 算法: cuda_bisplit, cuda_tilewise
    pytorch_algorithms = ('platemo', 'ens_ss', 't_ens', 'evox', 'cuda_bisplit', 'cuda_tilewise')
    cuda_only = ('cuda_bisplit', 'cuda_tilewise')
    
    return (device == 'cuda' or 
            (algorithm in pytorch_algorithms and device != 'cpu') or
            algorithm in cuda_only)


def variant_to_config(variant: Dict[str, Any]) -> NDSortConfig:
    """将变体字典转换为 Config 对象"""
    device = variant.get('device', 'cpu')
    algorithm = variant.get('algorithm', 'platemo')
    
    # CUDA 算法强制使用 cuda 设备
    cuda_algorithms = ('cuda_bisplit', 'cuda_tilewise')
    if algorithm.lower() in cuda_algorithms:
        device = 'cuda'
    
    return NDSortConfig(
        algorithm=algorithm,
        n_obj=variant.get('n_obj', 3),
        pop_size=variant.get('pop_size', 100),
        n_runs=variant.get('n_runs', 50),
        n_warmup=variant.get('n_warmup', 5),
        seed=variant.get('seed', 42),
        device=device,
    )


def generate_task_id(variant: Dict[str, Any]) -> str:
    """
    为任务变体生成唯一标识符
    
    用于断点续跑时识别已完成的任务
    """
    algorithm = variant.get('algorithm', 'unknown')
    n_obj = variant.get('n_obj', 0)
    pop_size = variant.get('pop_size', 0)
    device = variant.get('device', 'cpu')
    
    return f"{algorithm}_M{n_obj}_N{pop_size}_{device}"
