"""
NSGA3 算法对比实验 - 简化版
基于 src/experiment/numExample.py 结构

对比三种实现：
  - pymoo_nsga3: pymoo 原生实现
  - tensor_nsga3: evox + CUDA 非支配排序
  - nsga3: evox 标准实现
"""

import sys
import os
import time
import warnings
from typing import Dict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# 获取项目根目录 (graduation/)
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), '../..')
PROJECT_ROOT = os.path.abspath(PROJECT_ROOT)

# 添加关键路径
sys.path.insert(0, PROJECT_ROOT)  # graduation/
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))  # graduation/src/

# pymoo
from pymoo.algorithms.moo.nsga3 import NSGA3 as PymooNSGA3
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.core.problem import Problem as PymooProblem
# 不再使用 pymoo 的指标，统一使用 src/metrics

# evox
from evox import workflows

# 统一使用 src/metrics 中的指标实现
from metrics import igd
from metrics import hv, new_hv
from algorithms import (
    TensorNSGA3,
    NSGA3,
    RVEA,
    TensorMOEAD,
    HypE,
    TensorNSGA3_FULL,
)
from problems.numerical import (
    DTLZ1, DTLZ2, DTLZ3, DTLZ4, DTLZ5, DTLZ6, DTLZ7,
    LSMOP1, LSMOP2, LSMOP3, LSMOP4, LSMOP5, LSMOP6, LSMOP7, LSMOP8, LSMOP9,
    MAF1, MAF2, MAF3, MAF4, MAF5, MAF6, MAF7, MAF8, MAF9, MAF10, MAF11, MAF12, MAF13, MAF14, MAF15,
    ZDT1, ZDT2, ZDT3, ZDT4, ZDT6,
)
from problems.discrete import MOKnapsack, MNKLandscape

warnings.filterwarnings('ignore')


# ==================== 配置 ====================

@dataclass
class Config:
    """实验配置"""
    algorithm: str      # 'pymoo_nsga3', 'tensor_nsga3', 'nsga3', 'tensor_rvea', 'tensor_moead', 'tensor_hype'
    problem_name: str
    n_var: int
    n_obj: int
    pop_size: int
    n_gen: int
    n_runs: int = 1             # 正式运行次数
    n_warmup: int = 0           # 预热次数（0表示不预热）
    enable_warmup: bool = False # 是否启用预热（默认不预热）
    run_mode: str = 'log'       # 'time': 只测时间, 'log': 记录IGD/HV+判断收敛
    convergence_threshold: float = 0.01  # 收敛阈值（相对变化）
    seed: int = 42
    device: str = 'cpu'
    quiet: bool = False         # 安静模式：减少终端输出
    log_file: str = None        # 日志文件路径（quiet=True时有效）
    output_dir: str = 'data/nsga3-metric/results'  # 输出目录
    # 记录间隔配置 (gen, interval)
    record_intervals: list = None  # 默认: [(0, 10), (200, 50), (1000, 100)]
    compute_igd: bool = True    # 是否计算 IGD（对于没有真实 PF 的问题可设为 False）
    compute_hv: bool = True     # 是否计算 HV


# ==================== 问题包装器（仅 pymoo 需要） ====================

class PymooProblemWrapper(PymooProblem):
    """将 evox 问题包装为 pymoo 格式 - 简单适配"""
    
    def __init__(self, evox_problem, n_var, n_obj):
        self.evox_problem = evox_problem
        super().__init__(n_var=n_var, n_obj=n_obj, xl=0.0, xu=1.0)
    
    def _evaluate(self, x, out, *args, **kwargs):
        # numpy -> torch -> 评估 -> numpy
        x_torch = torch.from_numpy(x).float()
        with torch.no_grad():
            f_torch = self.evox_problem.evaluate(x_torch)
        out["F"] = f_torch.numpy()
    
    def _calc_pareto_front(self, *args, **kwargs):
        return self.evox_problem.pf().float().numpy()


# ==================== 问题创建 ====================

def create_problem(name: str, n_var: int, n_obj: int):
    """创建 evox 问题（支持数值问题和离散问题）"""
    # 数值问题
    problem_map = {
        'DTLZ1': DTLZ1, 'DTLZ2': DTLZ2, 'DTLZ3': DTLZ3, 'DTLZ4': DTLZ4,
        'DTLZ5': DTLZ5, 'DTLZ6': DTLZ6, 'DTLZ7': DTLZ7,
        'LSMOP1': LSMOP1, 'LSMOP2': LSMOP2, 'LSMOP3': LSMOP3,
        'LSMOP4': LSMOP4, 'LSMOP5': LSMOP5, 'LSMOP6': LSMOP6,
        'LSMOP7': LSMOP7, 'LSMOP8': LSMOP8, 'LSMOP9': LSMOP9,
        'MAF1': MAF1, 'MAF2': MAF2, 'MAF3': MAF3, 'MAF4': MAF4, 'MAF5': MAF5,
        'MAF6': MAF6, 'MAF7': MAF7, 'MAF8': MAF8, 'MAF9': MAF9, 'MAF10': MAF10,
        'MAF11': MAF11, 'MAF12': MAF12, 'MAF13': MAF13, 'MAF14': MAF14, 'MAF15': MAF15,
        'ZDT1': ZDT1, 'ZDT2': ZDT2, 'ZDT3': ZDT3, 'ZDT4': ZDT4, 'ZDT6': ZDT6,
        # 注意: ZDT5 未实现（它是二进制编码问题，与其他 ZDT 系列不同）
    }
    
    # 离散问题
    discrete_map = {
        'MOKnapsack': MOKnapsack,
        'MNKLandscape': MNKLandscape,
    }
    
    # 检查是否为离散问题
    if name in discrete_map:
        cls = discrete_map[name]
        if name == 'MOKnapsack':
            return cls(m=n_obj, d=n_var, seed=42)
        elif name == 'MNKLandscape':
            # k defaults to 10 in MNKLandscape to prevent memory overflow
            return cls(d=n_var, m=n_obj, k=None, seed=42)
    
    cls = problem_map[name]
    
    if name.startswith('DTLZ'):
        return cls(d=n_var, m=n_obj)
    elif name.startswith('LSMOP'):
        return cls(d=n_var, m=n_obj)
    elif name.startswith('MAF'):
        # MAF问题有固定的维度限制
        # 参考: src/problems/numerical/maf.py
        fixed_dim_map = {
            'MAF1': lambda m: m + 9,
            'MAF2': lambda m: m + 9,
            'MAF3': lambda m: m + 9,
            'MAF4': lambda m: m + 9,
            'MAF6': lambda m: m + 9,
            'MAF7': lambda m: m + 19,
            'MAF8': lambda m: 2,  # 固定d=2, 但要求m >= 3
            'MAF9': lambda m: 2,  # 固定d=2, 但要求m >= 3
            'MAF10': lambda m: m + 9,
            'MAF12': lambda m: m + 9,
            'MAF14': lambda m: 20 * m,
            'MAF15': lambda m: 20 * m,
        }
        
        if name in fixed_dim_map:
            required_d = fixed_dim_map[name](n_obj)
            if n_var != required_d:
                print(f"Warning: {name} requires d={required_d}, but got d={n_var}. Using d={required_d}")
                n_var = required_d
        # MAF5, MAF11, MAF13没有固定维度限制，使用传入的n_var
        return cls(d=n_var, m=n_obj)
    elif name.startswith('ZDT'):
        # ZDT 问题系列特性：
        # 1. 固定为 2 目标问题 (ZDT1-6 都是双目标)
        # 2. 维度 n >= 2
        if n_obj != 2:
            print(f"Warning: {name} is a bi-objective problem (M=2), but got M={n_obj}. Using M=2")
            n_obj = 2
        if n_var < 2:
            print(f"Warning: {name} requires at least 2 variables, but got d={n_var}. Using d=30")
            n_var = 30
        return cls(n=n_var)
    else:
        return cls(n_var=n_var, n_obj=n_obj)


def find_best_partitions(n_obj: int, target_points: int) -> int:
    """
    找到最接近目标点数的 Das-Dennis 分区数 H
    C(H+M-1, M-1) ≈ target_points
    
    uniform_sampling 的逻辑：找最大 H 使得 C(H+M-1, M-1) <= target_points
    """
    from math import comb
    
    # 从 H=1 开始递增，找满足 C(H+M-1, M-1) <= target_points 的最大 H
    H = 1
    while True:
        n_points = comb(H + n_obj - 1, n_obj - 1)
        if n_points > target_points:
            break
        H += 1
    
    # 返回 H-1（最后一个满足条件的）
    return max(1, H - 1)


def get_ref_dirs(n_obj: int, pop_size: int):
    """
    获取参考方向 - 使用 Das-Dennis 方法，点数与 uniform_sampling 一致
    
    uniform_sampling(pop_size, n_obj) 的行为：
    - 找 H 使得 C(H+M-1, M-1) <= pop_size 且最大
    - 对于 M=3, pop_size=100: H=12 → 91 个点
    """
    # 找到最接近 pop_size 的分区数
    H = find_best_partitions(n_obj, pop_size)
    
    # 使用 Das-Dennis 方法
    ref_dirs = get_reference_directions("das-dennis", n_obj, n_partitions=H)
    
    return ref_dirs


# ==================== 算法运行（三个简洁函数） ====================

def run_pymoo_nsga3(cfg: Config, problem, pf):
    """运行 pymoo NSGA3"""
    # 包装问题
    pymoo_problem = PymooProblemWrapper(problem, cfg.n_var, cfg.n_obj)
    
    # 参考方向和算法
    ref_dirs = get_ref_dirs(cfg.n_obj, cfg.pop_size)
    algorithm = PymooNSGA3(pop_size=cfg.pop_size, ref_dirs=ref_dirs)
    
    # 根据运行模式准备指标
    if cfg.run_mode == 'time':
        # time模式：不计算任何指标，但需要一个空callback
        def callback(alg):
            pass
    else:
        # log模式：计算IGD、HV，并判断收敛，记录每代时间
        # 统一使用 src/metrics 中的指标实现
        # 检查是否有真实 PF 和是否需要计算指标
        has_pf = len(pf) > 0 and cfg.compute_igd
        pf_tensor = pf.to('cpu', dtype=torch.float32) if has_pf else None
        ref_point = torch.ones(cfg.n_obj, dtype=torch.float32) * 1.1 if cfg.compute_hv else None
        
        igd_history = [] if cfg.compute_igd else None
        hv_history = [] if cfg.compute_hv else None
        # gen_times = []  # 记录每代时间 (暂时不用)
        # last_gen_time = None  # 上一代结束时间
        
        def callback(alg):
            # nonlocal last_gen_time
            
            # 记录本代开始时间（用于计算本代耗时，不包含指标计算）
            # current_time = time.time()
            
            F = alg.pop.get("F")
            if F is not None and len(F) > 0:
                # 转换为 tensor 并使用 src/metrics 计算指标
                F_tensor = torch.from_numpy(F).float()
                # 根据配置计算 IGD
                if cfg.compute_igd:
                    if has_pf:
                        igd_val = igd(F_tensor, pf_tensor).item()
                    else:
                        igd_val = float('nan')
                    igd_history.append(igd_val)
                # 根据配置计算 HV
                if cfg.compute_hv:
                    hv_val = new_hv(F_tensor, ref_point).item()
                    hv_history.append(hv_val)
            
            # 更新时间（指标计算完成后，为下一代计时做准备）
            # if last_gen_time is not None:
            #     gen_times.append(current_time - last_gen_time)
            # last_gen_time = time.time()
    
    # 运行
    start = time.time()
    res = minimize(pymoo_problem, algorithm, ("n_gen", cfg.n_gen), 
                   seed=cfg.seed, verbose=False, callback=callback)
    elapsed = time.time() - start
    
    # 根据模式返回结果
    if cfg.run_mode == 'time':
        return {
            'igd_history': [],
            'hv_history': [],
            'final_igd': float('nan'),
            'final_hv': float('nan'),
            'time': elapsed,
            'gen_times': [],  # time模式不记录每代时间
            'tensor_file': None,
        }
    
    # log模式：返回IGD、HV和每代时间
    # 最终结果也使用 src/metrics 计算
    if res.F is not None and len(res.F) > 0:
        F_final = torch.from_numpy(res.F).float()
        # 根据配置计算最终 IGD
        if cfg.compute_igd:
            if has_pf:
                final_igd_val = igd(F_final, pf_tensor).item()
            else:
                final_igd_val = float('nan')
        else:
            final_igd_val = float('nan')
        # 根据配置计算最终 HV
        if cfg.compute_hv:
            final_hv_val = new_hv(F_final, ref_point).item()
        else:
            final_hv_val = float('nan')
    else:
        final_igd_val = float('inf')
        final_hv_val = 0.0
    
    return {
        'igd_history': igd_history,
        'hv_history': hv_history,
        'final_igd': final_igd_val,
        'final_hv': final_hv_val,
        'time': elapsed,
        # 'gen_times': gen_times,
        'tensor_file': None,
    }


def get_record_generations(n_gen: int, intervals: list = None) -> list:
    """
    根据动态间隔生成需要记录的代数列表
    
    默认间隔:
    - 0-200代: 每10代记录一次
    - 200-1000代: 每50代记录一次  
    - 1000代以上: 每100代记录一次
    
    Args:
        n_gen: 总代数
        intervals: 自定义间隔列表，如 [(0, 10), (200, 50), (1000, 100)]
    
    Returns:
        需要记录的代数列表（0-indexed）
    """
    if intervals is None:
        intervals = [(0, 10), (200, 50), (1000, 100)]
    
    record_gens = []
    
    for i, (threshold, interval) in enumerate(intervals):
        # 确定当前区间的结束位置（下一个threshold或n_gen）
        if i + 1 < len(intervals):
            next_threshold = intervals[i + 1][0]
        else:
            next_threshold = n_gen
        
        # 从threshold开始，每隔interval记录一次
        gen = threshold
        while gen < n_gen and gen < next_threshold:
            record_gens.append(gen)
            gen += interval
    
    # 确保最后一代被记录
    if n_gen - 1 not in record_gens:
        record_gens.append(n_gen - 1)
    
    return sorted(set(record_gens))


def run_evox_algorithm(algorithm, cfg: Config, problem, pf, run_idx: int = 0):
    """
    通用 evox 算法运行器（支持动态记录间隔和tensor存储）
    
    所有 evox-based 算法（tensor_nsga3, nsga3, tensor_rvea, tensor_moead, tensor_hype）
    共用此函数，只需传入不同的 algorithm 实例。
    
    预热机制：如果 cfg.enable_warmup 为 True 且 cfg.n_warmup > 0，
    会先跑 n_warmup 代作为 JIT 预热，然后丢弃这些数据，再跑 n_gen 代记录正式结果。
    
    存储模式:
    - 结果tensor保存到 {output_dir}/tensors/{experiment_id}_run{run_idx}.pt
    - JSON中只存储路径引用
    """
    device = torch.device(cfg.device if torch.cuda.is_available() else 'cpu')
    torch.set_default_device(device)
    problem.to(device)
    pf = pf.to(device=device, dtype=torch.float32)
    algorithm.to(device)
    
    # 工作流
    workflow = workflows.StdWorkflow(algorithm, problem, device=device)
    workflow.init_step()
    step_func = workflow.step
    
    # 根据模式准备记录
    igd_history = [] if cfg.run_mode != 'time' and cfg.compute_igd else None
    hv_history = [] if cfg.run_mode != 'time' and cfg.compute_hv else None
    # gen_times = [] if cfg.run_mode != 'time' else None  # 记录每代时间 (暂时不用)
    ref_point = torch.ones(cfg.n_obj, device=device, dtype=torch.float32) * 1.1 if cfg.run_mode != 'time' and cfg.compute_hv else None
    # last_gen_time = None  # 上一代结束时间（用于计算每代时间）
    
    # 用于存储所有代的结果
    all_generations_data = []
    recorded_generations = []
    
    # GPU 计时需要同步确保准确性
    is_cuda = device.type == 'cuda'
    if is_cuda:
        torch.cuda.synchronize(device)
    
    # 确定预热代数
    n_warmup = cfg.n_warmup if cfg.enable_warmup else 0
    
    # 总迭代次数 = 预热代 + 正式代
    total_gens = n_warmup + cfg.n_gen
    
    # 获取需要记录的代数列表（相对于正式运行的0-indexed）
    record_gens = get_record_generations(cfg.n_gen, cfg.record_intervals)
    
    start = time.time()
    # last_gen_time = start  # 初始化第一代开始时间 (暂时不用)
    
    for gen in range(total_gens):
        step_func()
        
        # 计算实际代数（相对于正式运行的0-indexed）
        actual_gen = gen - n_warmup
        is_formal_run = actual_gen >= 0
        
        if cfg.run_mode != 'time':
            # 计算指标前需要同步 GPU，确保 fit 数据已准备好
            if is_cuda:
                torch.cuda.synchronize(device)
            
            # 记录本代结束时间（用于计算本代耗时，不包含指标计算）
            # gen_time = time.time()
            
            fit = algorithm.fit
            fit = fit[~torch.any(torch.isnan(fit), dim=1)]
            
            if len(fit) > 0:
                # 统一使用 src/metrics 中的指标实现
                # 根据配置计算 IGD
                if cfg.compute_igd:
                    # 如果没有真实 PF，IGD 返回 NaN（无法计算）
                    if len(pf) > 0:
                        igd_val = igd(fit, pf).item()
                    else:
                        igd_val = float('nan')
                    igd_history.append(igd_val)
                # 根据配置计算 HV
                if cfg.compute_hv:
                    hv_history.append(new_hv(fit, ref_point).item())
                
                # 正式运行阶段，按间隔记录结果（转到CPU）
                if is_formal_run and actual_gen in record_gens:
                    all_generations_data.append(fit.cpu())
                    recorded_generations.append(actual_gen)
            
            # 更新时间和计时器（指标计算完成后）
            # 只记录正式迭代的时间（跳过预热）
            # if is_formal_run:
            #     gen_times.append(gen_time - last_gen_time)
            # last_gen_time = time.time()
    
    # 计时结束前同步 GPU，确保所有操作完成
    if is_cuda:
        torch.cuda.synchronize(device)
    
    elapsed = time.time() - start
    
    # 保存 tensor 数据到文件
    tensor_file_path = None
    if cfg.run_mode != 'time' and all_generations_data:
        # 构建 tensor 保存路径
        output_path = Path(cfg.output_dir)
        tensors_dir = output_path.parent / 'tensors'
        tensors_dir.mkdir(parents=True, exist_ok=True)
        
        # 生成实验ID
        exp_id = f"{cfg.algorithm}_{cfg.problem_name}_M{cfg.n_obj}_D{cfg.n_var}_P{cfg.pop_size}_G{cfg.n_gen}_{cfg.device}"
        tensor_file_path = tensors_dir / f"{exp_id}_run{run_idx}.pt"
        
        # 保存为字典格式
        torch.save({
            'algorithm': cfg.algorithm,
            'problem': cfg.problem_name,
            'n_var': cfg.n_var,
            'n_obj': cfg.n_obj,
            'pop_size': cfg.pop_size,
            'n_gen': cfg.n_gen,
            'run_idx': run_idx,
            'seed': cfg.seed + run_idx * 100,
            'recorded_generations': recorded_generations,
            'generations': torch.stack(all_generations_data),  # (n_recorded, pop_size, n_obj)
        }, tensor_file_path)
    
    # 根据模式返回结果
    if cfg.run_mode == 'time':
        return {
            'igd_history': [],
            'hv_history': [],
            'final_igd': float('nan'),
            'final_hv': float('nan'),
            'time': elapsed,
            # 'gen_times': [],
            'tensor_file': None,
        }
    
    # 最终结果
    final_fit = algorithm.fit
    final_fit = final_fit[~torch.any(torch.isnan(final_fit), dim=1)]
    
    # 计算最终指标
    if len(final_fit) > 0:
        # 根据配置计算最终 IGD
        if cfg.compute_igd:
            # 如果没有真实 PF，final_igd 返回 NaN
            if len(pf) > 0:
                final_igd = igd(final_fit, pf).item()
            else:
                final_igd = float('nan')
        else:
            final_igd = float('nan')
        # 根据配置计算最终 HV
        if cfg.compute_hv:
            final_hv = new_hv(final_fit, ref_point).item()
        else:
            final_hv = float('nan')
    else:
        final_igd = float('inf')
        final_hv = float('nan')
    
    return {
        'igd_history': igd_history,
        'hv_history': hv_history,
        'final_igd': final_igd,
        'final_hv': final_hv,
        'time': elapsed,
        # 'gen_times': gen_times,
        'tensor_file': str(tensor_file_path) if tensor_file_path else None,
    }


def run_tensor_nsga3(cfg: Config, problem, pf):
    """运行 TensorNSGA3（evox + CUDA）"""
    device = torch.device(cfg.device if torch.cuda.is_available() else 'cpu')
    torch.set_default_device(device)
    lb = torch.zeros(cfg.n_var, device=device)
    ub = torch.ones(cfg.n_var, device=device)
    algorithm = TensorNSGA3(pop_size=cfg.pop_size, n_objs=cfg.n_obj, lb=lb, ub=ub, device=device)
    return run_evox_algorithm(algorithm, cfg, problem, pf)


def run_nsga3(cfg: Config, problem, pf):
    """运行标准 NSGA3（evox，支持 CPU/GPU）"""
    device = torch.device(cfg.device if torch.cuda.is_available() else 'cpu')
    torch.set_default_device(device)
    lb = torch.zeros(cfg.n_var, device=device)
    ub = torch.ones(cfg.n_var, device=device)
    algorithm = NSGA3(pop_size=cfg.pop_size, n_objs=cfg.n_obj, lb=lb, ub=ub, device=device)
    return run_evox_algorithm(algorithm, cfg, problem, pf)


def run_tensor_rvea(cfg: Config, problem, pf):
    """运行 Tensor RVEA（evox GPU）"""
    device = torch.device(cfg.device if torch.cuda.is_available() else 'cpu')
    torch.set_default_device(device)
    lb = torch.zeros(cfg.n_var, device=device)
    ub = torch.ones(cfg.n_var, device=device)
    algorithm = RVEA(
        pop_size=cfg.pop_size, 
        n_objs=cfg.n_obj, 
        lb=lb, 
        ub=ub, 
        max_gen=cfg.n_gen,
        device=device
    )
    return run_evox_algorithm(algorithm, cfg, problem, pf)


def run_tensor_moead(cfg: Config, problem, pf):
    """运行 Tensor MOEA/D（evox GPU）"""
    device = torch.device(cfg.device if torch.cuda.is_available() else 'cpu')
    torch.set_default_device(device)
    lb = torch.zeros(cfg.n_var, device=device)
    ub = torch.ones(cfg.n_var, device=device)
    algorithm = TensorMOEAD(
        pop_size=cfg.pop_size, 
        n_objs=cfg.n_obj, 
        lb=lb, 
        ub=ub,
        device=device
    )
    return run_evox_algorithm(algorithm, cfg, problem, pf)


def run_tensor_hype(cfg: Config, problem, pf):
    """运行 Tensor HypE（evox GPU）"""
    device = torch.device(cfg.device if torch.cuda.is_available() else 'cpu')
    torch.set_default_device(device)
    lb = torch.zeros(cfg.n_var, device=device)
    ub = torch.ones(cfg.n_var, device=device)
    algorithm = HypE(
        pop_size=cfg.pop_size, 
        n_objs=cfg.n_obj, 
        lb=lb, 
        ub=ub,
        device=device
    )
    return run_evox_algorithm(algorithm, cfg, problem, pf)

def run_tensor_nsga3_full(cfg: Config, problem, pf):
    """运行 Tensor NSGA-3（evox GPU）"""
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    torch.set_default_device(device)
    lb = torch.zeros(cfg.n_var, device=device)
    ub = torch.ones(cfg.n_var, device=device)
    algorithm = TensorNSGA3_FULL(
        pop_size=cfg.pop_size, n_objs=cfg.n_obj, lb=lb, ub=ub, device=device
    )
    return run_evox_algorithm(algorithm, cfg, problem, pf)


def create_evox_algorithm(cfg: Config):
    """
    创建 evox 算法实例（类似 create_problem 的统一工厂函数）
    
    返回: (algorithm, device) 元组
    """
    device = torch.device(cfg.device if torch.cuda.is_available() else 'cpu')
    torch.set_default_device(device)
    lb = torch.zeros(cfg.n_var, device=device)
    ub = torch.ones(cfg.n_var, device=device)
    
    algo_map = {
        'tensor_nsga3': lambda: TensorNSGA3(
            pop_size=cfg.pop_size, n_objs=cfg.n_obj, lb=lb, ub=ub, device=device
        ),
        'nsga3': lambda: NSGA3(
            pop_size=cfg.pop_size, n_objs=cfg.n_obj, lb=lb, ub=ub, device=device
        ),
        'tensor_rvea': lambda: RVEA(
            pop_size=cfg.pop_size, n_objs=cfg.n_obj, lb=lb, ub=ub,
            max_gen=cfg.n_gen, device=device
        ),
        'tensor_moead': lambda: TensorMOEAD(
            pop_size=cfg.pop_size, n_objs=cfg.n_obj, lb=lb, ub=ub, device=device
        ),
        'tensor_hype': lambda: HypE(
            pop_size=cfg.pop_size, n_objs=cfg.n_obj, lb=lb, ub=ub, device=device
        ),
        'tensor_nsga3_full': lambda: TensorNSGA3_FULL(
            pop_size=cfg.pop_size, n_objs=cfg.n_obj, lb=lb, ub=ub, device=device
        ),
    }
    
    if cfg.algorithm not in algo_map:
        raise ValueError(f"Unknown evox algorithm: {cfg.algorithm}")
    
    algorithm = algo_map[cfg.algorithm]()
    
    # 除 nsga3 外，其他算法启用 PyTorch JIT 编译
    # nsga3 使用标准非支配排序，compile 收益不大且可能增加调试复杂度
    if cfg.algorithm != 'nsga3':
        algorithm.compile()
    
    return algorithm


def run_algorithm(cfg: Config, problem, pf, run_idx: int = 0) -> dict:
    """
    根据 cfg.algorithm 运行对应的算法
    
    统一入口，避免在多处重复 if-elif 判断
    """
    if cfg.algorithm == 'pymoo_nsga3':
        return run_pymoo_nsga3(cfg, problem, pf)
    else:
        # evox 算法统一使用 create_evox_algorithm + run_evox_algorithm
        algorithm = create_evox_algorithm(cfg)
        return run_evox_algorithm(algorithm, cfg, problem, pf, run_idx)


# ==================== 主实验逻辑 ====================

def run_experiment(cfg: Config) -> Dict:
    """
    完整实验：预热（可选）+ 正式运行，问题实例复用
    """
    # 设置日志输出
    log_fp = None
    if cfg.quiet and cfg.log_file:
        log_fp = open(cfg.log_file, 'w')
        def log_print(*args, **kwargs):
            print(*args, file=log_fp, **kwargs)
    else:
        def log_print(*args, **kwargs):
            if not cfg.quiet:
                print(*args, **kwargs)
    
    try:
        log_print(f"\n{'='*60}")
        log_print(f"Algorithm: {cfg.algorithm}, Problem: {cfg.problem_name}")
        log_print(f"Var: {cfg.n_var}, Obj: {cfg.n_obj}, Pop: {cfg.pop_size}, Gen: {cfg.n_gen}")
        log_print(f"Mode: {cfg.run_mode}, Warmup: {cfg.n_warmup} (enabled={cfg.enable_warmup}), Runs: {cfg.n_runs}")
        log_print(f"{'='*60}")
        
        # 创建问题实例（复用，问题无状态）
        problem = create_problem(cfg.problem_name, cfg.n_var, cfg.n_obj)
        pf = problem.pf()
        
        # 检查是否有真实 Pareto 前沿
        if pf is None:
            log_print("  Warning: No true Pareto front available for this problem.")
            log_print("  IGD will be calculated against the final population (approximation).")
            # 对于没有真实 PF 的问题，使用一个空张量作为占位符
            # 实际计算时会使用最终种群作为参考
            pf = torch.empty(0, cfg.n_obj)
        
        # 运行
        runs = []
        tensor_files = []
        for i in range(cfg.n_runs):
            log_print(f"  Run {i + 1}/{cfg.n_runs}...", end=' ', flush=True)
            
            # 每次运行使用不同种子
            cfg.seed = cfg.seed + i * 100
            
            # 运行算法（传递 run_idx）
            result = run_algorithm(cfg, problem, pf, run_idx=i)
            
            # 根据模式输出不同信息
            if cfg.run_mode == 'time':
                log_print(f"Time={result['time']:.2f}s")
            else:
                log_print(f"IGD={result['final_igd']:.4f}, Time={result['time']:.2f}s")
            
            run_data = {
                'run_id': i,
                'igd_history': result['igd_history'],
                'hv_history': result['hv_history'],
                'final_igd': result['final_igd'],
                'final_hv': result['final_hv'],
                'time': result['time'],
                'tensor_file': result.get('tensor_file'),  # 记录 tensor 文件路径
            }
            
            if result.get('tensor_file'):
                tensor_files.append(result['tensor_file'])
            
            # log模式记录每代时间 (暂时不用)
            # if cfg.run_mode == 'log':
            #     run_data['gen_times'] = result.get('gen_times', [])
            
            runs.append(run_data)
        
        # 汇总（根据模式返回不同统计）
        summary = {
            'algorithm': cfg.algorithm,
            'problem': cfg.problem_name,
            'n_var': cfg.n_var,
            'n_obj': cfg.n_obj,
            'pop_size': cfg.pop_size,
            'n_gen': cfg.n_gen,
            'n_runs': cfg.n_runs,
            'n_warmup': cfg.n_warmup,
            'enable_warmup': cfg.enable_warmup,
            'run_mode': cfg.run_mode,
            'time_mean': float(np.mean([r['time'] for r in runs])),
            'time_std': float(np.std([r['time'] for r in runs])),
            'runs': runs,
            'tensor_files': tensor_files,  # tensor 文件路径列表
        }
        
        if cfg.run_mode != 'time':
            # 只在计算了 IGD 时才包含 IGD 统计
            if cfg.compute_igd:
                summary['igd_mean'] = float(np.mean([r['final_igd'] for r in runs]))
                summary['igd_std'] = float(np.std([r['final_igd'] for r in runs]))
            # 只在计算了 HV 时才包含 HV 统计
            if cfg.compute_hv:
                summary['hv_mean'] = float(np.mean([r['final_hv'] for r in runs]))
                summary['hv_std'] = float(np.std([r['final_hv'] for r in runs]))
            
            # 统计每代时间 (暂时不用)
            # all_gen_times = []
            # for r in runs:
            #     if r.get('gen_times'):
            #         all_gen_times.extend(r['gen_times'])
            # if all_gen_times:
            #     summary['gen_time_mean'] = float(np.mean(all_gen_times))
            #     summary['gen_time_std'] = float(np.std(all_gen_times))
        
        return summary
        
    finally:
        # 确保日志文件被关闭
        if log_fp is not None:
            log_fp.close()


# ==================== 模块接口 ====================
# 此文件作为模块被调用，主入口在 run_comparison.py
# 
# 使用示例:
#   from experiment_runner import Config, run_experiment
#   cfg = Config('pymoo_nsga3', 'DTLZ2', 12, 3, 100, 500, 32)
#   result = run_experiment(cfg)
