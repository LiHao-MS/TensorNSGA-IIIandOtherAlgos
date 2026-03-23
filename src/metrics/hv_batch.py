"""
Batch GPU-accelerated Hypervolume computation.

Provides optimized batch HV calculation for multiple generation data.
"""

import torch
import torch.jit as jit
from typing import Union


@jit.script
def _hv_mc_sample_batch(objs: torch.Tensor, ref: torch.Tensor, 
                         lower_bound: torch.Tensor, num_sample: int) -> torch.Tensor:
    """
    JIT-compiled Monte Carlo HV computation for single generation.
    
    Args:
        objs: (n_points, n_obj) valid objective points
        ref: (n_obj,) reference point
        lower_bound: (n_obj,) lower bound for sampling
        num_sample: number of MC samples
    
    Returns:
        hv_value: scalar tensor
    """
    # Box volume
    box_vol = torch.prod(ref - lower_bound)
    
    if box_vol <= 0:
        return torch.tensor(0.0, device=objs.device, dtype=objs.dtype)
    
    n_obj = objs.shape[1]
    
    # Generate random samples
    samples = lower_bound + torch.rand(
        num_sample, n_obj, device=objs.device, dtype=objs.dtype
    ) * (ref - lower_bound)
    
    # Check domination: (num_sample, 1, n_obj) <= (1, n_points, n_obj)
    # -> (num_sample, n_points, n_obj) -> all(dim=2) -> (num_sample, n_points)
    expanded_samples = samples.unsqueeze(1)
    expanded_objs = objs.unsqueeze(0)
    
    is_dominated = torch.all(expanded_objs <= expanded_samples, dim=2)
    is_dominated_by_any = torch.any(is_dominated, dim=1)
    
    # HV estimation
    hv_value = (is_dominated_by_any.sum().float() / num_sample) * box_vol
    
    return hv_value


def batch_hv_mc(objs_batch: torch.Tensor, ref: torch.Tensor, 
                num_sample: int = 100000) -> torch.Tensor:
    """
    Compute HV for a batch of generation data using GPU efficiently.
    
    This function processes multiple generations sequentially but keeps
    all computation on GPU to minimize CPU-GPU transfer overhead.
    
    Args:
        objs_batch: (n_generations, max_pop_size, n_obj) - may contain NaN
                    Note: different generations may have different valid pop sizes
        ref: (n_obj,) reference point
        num_sample: number of Monte Carlo samples
    
    Returns:
        hv_values: (n_generations,) HV values for each generation
    """
    n_gen, max_pop_size, n_obj = objs_batch.shape
    device = objs_batch.device
    dtype = objs_batch.dtype
    
    hv_values = torch.empty(n_gen, device=device, dtype=dtype)
    
    for i in range(n_gen):
        objs = objs_batch[i]
        
        # Filter NaN values
        valid_mask = ~torch.any(torch.isnan(objs), dim=1)
        objs_valid = objs[valid_mask]
        
        if objs_valid.shape[0] == 0:
            hv_values[i] = 0.0
            continue
        
        # Filter points dominated by ref
        dominated_by_ref = torch.all(objs_valid <= ref.unsqueeze(0), dim=1)
        objs_valid = objs_valid[dominated_by_ref]
        
        if objs_valid.shape[0] == 0:
            hv_values[i] = 0.0
            continue
        
        # Compute lower bound
        lower_bound = torch.min(objs_valid, dim=0).values
        
        # Compute HV using JIT-compiled function
        hv_values[i] = _hv_mc_sample_batch(objs_valid, ref, lower_bound, num_sample)
    
    return hv_values


def fast_batch_hv(gen_data: torch.Tensor, obj_min: torch.Tensor, obj_max: torch.Tensor,
                  n_obj: int, num_sample: int = 100000, 
                  ref_scale: float = 1.1) -> torch.Tensor:
    """
    Fast batch HV computation with normalization.
    
    This is the optimized version for prepare_disc_data that combines
    normalization and HV computation in one go on GPU.
    
    Args:
        gen_data: (n_generations, pop_size, n_obj) objective values
        obj_min: (n_obj,) min values for normalization
        obj_max: (n_obj,) max values for normalization
        n_obj: number of objectives
        num_sample: number of MC samples
        ref_scale: reference point = ref_scale * ones(n_obj)
    
    Returns:
        hv_values: (n_generations,) HV values
    """
    device = gen_data.device
    
    # Normalize to [0, 1]
    obj_range = obj_max - obj_min
    obj_range = torch.where(obj_range < 1e-10, torch.ones_like(obj_range), obj_range)
    
    gen_data_norm = (gen_data - obj_min) / obj_range
    gen_data_norm = torch.clamp(gen_data_norm, 0.0, 1.0)
    
    # Reference point
    ref_point = torch.ones(n_obj, device=device, dtype=gen_data.dtype) * ref_scale
    
    # Compute batch HV
    return batch_hv_mc(gen_data_norm, ref_point, num_sample)



