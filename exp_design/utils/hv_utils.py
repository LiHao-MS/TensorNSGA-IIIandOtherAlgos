"""
自适应 HV 计算工具
===============

功能：
1. 从 tensor 文件加载所有代的结果
2. 统计每个目标上的全局最大值/最小值
3. 对每一代进行归一化
4. 使用 new_hv 计算 HV 值

用法:
    from exp_design.utils.hv_utils import compute_adaptive_hv
    
    # 计算单个 tensor 文件的自适应 HV
    hv_values = compute_adaptive_hv(
        tensor_path="path/to/tensor.pt",
        ref_point=1.1,  # 归一化后的参考点
        num_samples=100000
    )
"""

import torch
from pathlib import Path
from typing import Union, Optional
import sys

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.metrics.hv import new_hv


def load_tensor_data(tensor_path: Union[str, Path]) -> dict:
    """
    加载 tensor 文件数据
    
    Returns:
        dict with keys: algorithm, problem, n_var, n_obj, pop_size, n_gen,
                       run_idx, seed, recorded_generations, generations
    """
    tensor_path = Path(tensor_path)
    if not tensor_path.exists():
        raise FileNotFoundError(f"Tensor file not found: {tensor_path}")
    
    data = torch.load(tensor_path, map_location='cpu', weights_only=True)
    return data


def compute_global_bounds(generations: torch.Tensor) -> tuple:
    """
    计算所有代在所有目标上的全局最小值和最大值
    
    Args:
        generations: (n_recorded, pop_size, n_obj) 所有代的种群目标值
    
    Returns:
        (min_vals, max_vals): 每个目标上的全局最小值和最大值，shape: (n_obj,)
    """
    # 合并所有代的所有解: (n_recorded * pop_size, n_obj)
    all_solutions = generations.reshape(-1, generations.shape[-1])
    
    # 计算每个目标上的最小值和最大值
    min_vals = torch.min(all_solutions, dim=0).values
    max_vals = torch.max(all_solutions, dim=0).values
    
    return min_vals, max_vals


def normalize_generation(generation: torch.Tensor, min_vals: torch.Tensor, 
                        max_vals: torch.Tensor, epsilon: float = 1e-8) -> torch.Tensor:
    """
    对单代种群进行归一化
    
    Args:
        generation: (pop_size, n_obj) 单代种群目标值
        min_vals: (n_obj,) 每个目标上的全局最小值
        max_vals: (n_obj,) 每个目标上的全局最大值
        epsilon: 防止除零的小值
    
    Returns:
        normalized: (pop_size, n_obj) 归一化后的目标值，范围 [0, 1]
    """
    ranges = max_vals - min_vals
    ranges = torch.where(ranges < epsilon, torch.ones_like(ranges), ranges)
    
    normalized = (generation - min_vals) / ranges
    return normalized


def compute_adaptive_hv(tensor_path: Union[str, Path],
                       ref_point: float = 1.1,
                       num_samples: int = 100000,
                       return_details: bool = False) -> Union[torch.Tensor, dict]:
    """
    计算自适应 HV 值
    
    步骤:
    1. 加载 tensor 文件
    2. 计算所有代的全局最小值/最大值
    3. 对每一代归一化
    4. 使用 new_hv 计算 HV
    
    Args:
        tensor_path: tensor 文件路径
        ref_point: 归一化后的参考点值（默认1.1，即比归一化范围稍大）
        num_samples: Monte Carlo 采样数
        return_details: 是否返回详细信息
    
    Returns:
        如果 return_details=False: HV 值列表 (n_recorded,)
        如果 return_details=True: dict 包含 hv_values, metadata, normalization_info
    
    Example:
        >>> hv_values = compute_adaptive_hv("path/to/tensor.pt")
        >>> print(f"Final HV: {hv_values[-1]:.4f}")
    """
    # 加载数据
    data = load_tensor_data(tensor_path)
    generations = data['generations']  # (n_recorded, pop_size, n_obj)
    recorded_gens = data['recorded_generations']
    
    n_recorded, pop_size, n_obj = generations.shape
    
    # 计算全局最小值和最大值
    min_vals, max_vals = compute_global_bounds(generations)
    
    # 创建参考点
    ref = torch.full((n_obj,), ref_point, dtype=generations.dtype)
    
    # 计算每代的 HV
    hv_values = []
    for i in range(n_recorded):
        gen_data = generations[i]  # (pop_size, n_obj)
        
        # 归一化
        normalized = normalize_generation(gen_data, min_vals, max_vals)
        
        # 过滤掉包含 nan 的解
        valid_mask = ~torch.any(torch.isnan(normalized), dim=1)
        valid_solutions = normalized[valid_mask]
        
        if len(valid_solutions) == 0:
            hv_values.append(torch.tensor(0.0))
            continue
        
        # 计算 HV
        hv = new_hv(valid_solutions, ref, num_samples)
        hv_values.append(hv)
    
    hv_tensor = torch.stack(hv_values)
    
    if return_details:
        return {
            'hv_values': hv_tensor,
            'metadata': {
                'algorithm': data['algorithm'],
                'problem': data['problem'],
                'n_var': data['n_var'],
                'n_obj': data['n_obj'],
                'pop_size': data['pop_size'],
                'n_gen': data['n_gen'],
                'run_idx': data['run_idx'],
                'seed': data['seed'],
            },
            'normalization_info': {
                'recorded_generations': recorded_gens,
                'min_vals': min_vals,
                'max_vals': max_vals,
                'ref_point': ref_point,
            }
        }
    
    return hv_tensor


def compute_adaptive_hv_from_data(generations: torch.Tensor,
                                  ref_point: float = 1.1,
                                  num_samples: int = 100000) -> torch.Tensor:
    """
    直接从 generations tensor 计算自适应 HV（不加载文件）
    
    Args:
        generations: (n_recorded, pop_size, n_obj) 所有代的种群目标值
        ref_point: 归一化后的参考点值
        num_samples: Monte Carlo 采样数
    
    Returns:
        hv_values: (n_recorded,) 每代的 HV 值
    """
    n_recorded, pop_size, n_obj = generations.shape
    
    # 计算全局最小值和最大值
    min_vals, max_vals = compute_global_bounds(generations)
    
    # 创建参考点
    ref = torch.full((n_obj,), ref_point, dtype=generations.dtype)
    
    # 计算每代的 HV
    hv_values = []
    for i in range(n_recorded):
        gen_data = generations[i]
        
        # 归一化
        normalized = normalize_generation(gen_data, min_vals, max_vals)
        
        # 过滤掉包含 nan 的解
        valid_mask = ~torch.any(torch.isnan(normalized), dim=1)
        valid_solutions = normalized[valid_mask]
        
        if len(valid_solutions) == 0:
            hv_values.append(torch.tensor(0.0))
            continue
        
        # 计算 HV
        hv = new_hv(valid_solutions, ref, num_samples)
        hv_values.append(hv)
    
    return torch.stack(hv_values)


def batch_compute_adaptive_hv(tensor_paths: list,
                             ref_point: float = 1.1,
                             num_samples: int = 100000) -> dict:
    """
    批量计算多个 tensor 文件的自适应 HV
    
    Args:
        tensor_paths: tensor 文件路径列表
        ref_point: 归一化后的参考点值
        num_samples: Monte Carlo 采样数
    
    Returns:
        dict: {tensor_path: hv_tensor}
    """
    results = {}
    for path in tensor_paths:
        try:
            hv_values = compute_adaptive_hv(path, ref_point, num_samples)
            results[str(path)] = hv_values
        except Exception as e:
            print(f"Error processing {path}: {e}")
            results[str(path)] = None
    
    return results


# ========== 测试代码 ==========
if __name__ == "__main__":
    import tempfile
    
    # 创建测试数据
    n_recorded = 5
    pop_size = 100
    n_obj = 3
    
    # 模拟数据：每代 HV 应该递增（收敛）
    generations = []
    for i in range(n_recorded):
        # 创建逐渐收敛的数据
        base = torch.rand(pop_size, n_obj) * (1.0 - i * 0.15)
        noise = torch.rand(pop_size, n_obj) * 0.1
        gen = base + noise
        generations.append(gen)
    
    generations = torch.stack(generations)
    
    # 保存临时文件
    with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
        temp_path = f.name
    
    torch.save({
        'algorithm': 'tensor_nsga3',
        'problem': 'DTLZ2',
        'n_var': 12,
        'n_obj': n_obj,
        'pop_size': pop_size,
        'n_gen': 500,
        'run_idx': 0,
        'seed': 42,
        'recorded_generations': [0, 50, 100, 200, 499],
        'generations': generations,
    }, temp_path)
    
    # 测试计算
    print(f"Testing with {temp_path}")
    print(f"Generations shape: {generations.shape}")
    
    result = compute_adaptive_hv(temp_path, return_details=True)
    
    print(f"\nMetadata:")
    for k, v in result['metadata'].items():
        print(f"  {k}: {v}")
    
    print(f"\nNormalization info:")
    print(f"  Min vals: {result['normalization_info']['min_vals']}")
    print(f"  Max vals: {result['normalization_info']['max_vals']}")
    print(f"  Recorded generations: {result['normalization_info']['recorded_generations']}")
    
    print(f"\nHV values:")
    for i, (gen, hv) in enumerate(zip(result['normalization_info']['recorded_generations'], 
                                       result['hv_values'])):
        print(f"  Gen {gen}: {hv:.6f}")
    
    # 清理
    import os
    os.unlink(temp_path)
    
    print("\nTest passed!")
