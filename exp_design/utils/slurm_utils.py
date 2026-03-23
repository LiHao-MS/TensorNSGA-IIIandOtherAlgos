"""
SLURM 工具模块
=============

提供 SLURM 批量任务管理功能：
- 生成任务 ID
- 判断是否为 GPU 任务

用法:
    from exp_design.utils import generate_task_id, is_gpu_task
    
    # 生成 task_id
    task_id = generate_task_id(variant, experiment_type='nsga3')
    
    # 判断是否需要 GPU
    if is_gpu_task(variant, experiment_type='ndsort'):
        request_gpu()
"""

from typing import Dict, Any


def generate_task_id(variant: Dict[str, Any], experiment_type: str = 'generic') -> str:
    """
    为任务变体生成唯一标识符
    
    Args:
        variant: 任务配置字典
        experiment_type: 实验类型 ('nsga3', 'ndsort', 'generic')
    Returns:
        任务唯一标识符字符串
    """
    algorithm = variant.get('algorithm', 'unknown')
    n_obj = variant.get('n_obj', 0)
    pop_size = variant.get('pop_size', 0)
    device = variant.get('device', 'cpu')
    
    if experiment_type == 'nsga3':
        problem = variant.get('problem_name', 'unknown')
        n_var = variant.get('n_var', 0)
        n_gen = variant.get('n_gen', 0)
        return f"{algorithm}_{problem}_M{n_obj}_D{n_var}_P{pop_size}_G{n_gen}_{device}"
    
    elif experiment_type == 'ndsort':
        return f"{algorithm}_M{n_obj}_N{pop_size}_{device}"
    
    else:
        # 通用格式
        return f"{algorithm}_M{n_obj}_P{pop_size}_{device}"


def is_gpu_task(variant: Dict[str, Any], experiment_type: str = 'generic') -> bool:
    """
    判断是否为 GPU 任务
    
    Args:
        variant: 任务配置字典
        experiment_type: 实验类型 ('nsga3', 'ndsort', 'generic')
    Returns:
        是否需要 GPU
    """
    device = variant.get('device', 'cpu')
    algorithm = variant.get('algorithm', '').lower()
    
    if experiment_type == 'nsga3':
        evox_gpu_algorithms = ('tensor_nsga3', 'tensor_rvea', 'tensor_moead', 'tensor_hype')
        return (device == 'cuda' or 
                (algorithm in evox_gpu_algorithms and device != 'cpu'))
    
    elif experiment_type == 'ndsort':
        pytorch_algorithms = ('platemo', 'ens_ss', 't_ens', 'evox', 'cuda_bisplit', 'cuda_tilewise')
        cuda_only = ('cuda_bisplit', 'cuda_tilewise')
        return (device == 'cuda' or 
                (algorithm in pytorch_algorithms and device != 'cpu') or
                algorithm in cuda_only)
    
    else:
        # 通用判断
        return device == 'cuda'


def get_slurm_resource_config(variant: Dict[str, Any]) -> Dict[str, Any]:
    """
    根据任务配置获取 SLURM 资源需求
    
    Args:
        variant: 任务配置字典
    Returns:
        SLURM 资源配置字典
    """
    device = variant.get('device', 'cpu')
    algorithm = variant.get('algorithm', '').lower()
    pop_size = variant.get('pop_size', 100)
    
    # 判断是否需要 GPU
    needs_gpu = device == 'cuda' or algorithm in ('cuda_bisplit', 'cuda_tilewise')
    
    # 根据种群规模估算内存需求（经验值）
    if pop_size <= 200:
        mem_mb = 4096
    elif pop_size <= 1000:
        mem_mb = 8192
    elif pop_size <= 5000:
        mem_mb = 16384
    else:
        mem_mb = 32768
    
    if needs_gpu:
        return {
            'gres': 'gpu:1',
            'cpus_per_task': 4,
            'mem': f'{mem_mb}M',
        }
    else:
        return {
            'gres': 'gpu:0',
            'cpus_per_task': 2,
            'mem': f'{mem_mb // 2}M',
        }
