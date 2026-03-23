"""
非支配排序算法对比实验 - 核心运行器

对比以下非支配排序算法：
  - platemo: PlatEMO NDSort (自动选择 ENS-SS 或 T-ENS)
  - ens_ss: ENS-SS (Efficient Non-dominated Sorting - Sequential Search)
  - t_ens: T-ENS (Tree-based Efficient Non-dominated Sorting)
  - evox: evox 默认非支配排序
  - pymoo: pymoo NonDominatedSorting
  - cuda_bisplit: CUDA bisplit 实现 (Linux only)
  - cuda_tilewise: CUDA tilewise 实现 (Linux only)
"""

import sys
import os
import time
import warnings
from typing import Dict, Callable
from dataclasses import dataclass

import numpy as np
import torch

# 设置项目路径
# 获取当前文件所在目录 (ndsort_compare/)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录 (graduation/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))

sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))  # src/
sys.path.insert(0, PROJECT_ROOT)  # graduation/

# 导入各种非支配排序实现
from operators.selection import (
    non_dominate_rank_platemo,
    non_dominate_rank_ens_ss,
    non_dominate_rank_t_ens,
)
from operators.selection.non_dominate import non_dominate_rank as evox_non_dominate_rank

# 可选导入
try:
    from evox.operators.selection import non_dominate_rank as evox_lib_non_dominate_rank
except ImportError:
    evox_lib_non_dominate_rank = None

try:
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
except ImportError:
    NonDominatedSorting = None

try:
    import ndsort_bisplit
    import ndsort_tilewise
    CUDA_AVAILABLE = True
except ImportError:
    CUDA_AVAILABLE = False

warnings.filterwarnings('ignore')


# ==================== 配置 ====================

@dataclass
class NDSortConfig:
    """非支配排序实验配置"""
    algorithm: str  # 排序算法名称
    n_obj: int  # 目标数
    pop_size: int  # 种群大小
    n_runs: int = 50  # 运行次数
    n_warmup: int = 5  # 预热次数
    seed: int = 42  # 随机种子
    device: str = 'cpu'  # 运行设备


# ==================== 算法包装器 ====================

def create_platemo_sorter(device: str = 'cpu'):
    """PlatEMO NDSort (自动选择 ENS-SS 或 T-ENS)"""
    def sort(fit: np.ndarray) -> np.ndarray:
        # 转换为 torch tensor
        fit_tensor = torch.from_numpy(fit).to(device=device, dtype=torch.float32)
        # 调用 platemo 实现
        ranks = non_dominate_rank_platemo(fit_tensor)
        return ranks.cpu().numpy()
    return sort


def create_ens_ss_sorter(device: str = 'cpu'):
    """ENS-SS (Efficient Non-dominated Sorting - Sequential Search)"""
    def sort(fit: np.ndarray) -> np.ndarray:
        fit_tensor = torch.from_numpy(fit).to(device=device, dtype=torch.float32)
        ranks = non_dominate_rank_ens_ss(fit_tensor)
        return ranks.cpu().numpy()
    return sort


def create_t_ens_sorter(device: str = 'cpu'):
    """T-ENS (Tree-based Efficient Non-dominated Sorting)"""
    def sort(fit: np.ndarray) -> np.ndarray:
        fit_tensor = torch.from_numpy(fit).to(device=device, dtype=torch.float32)
        ranks = non_dominate_rank_t_ens(fit_tensor)
        return ranks.cpu().numpy()
    return sort


def create_evox_sorter(device: str = 'cpu'):
    """evox 默认非支配排序"""
    def sort(fit: np.ndarray) -> np.ndarray:
        fit_tensor = torch.from_numpy(fit).to(device=device, dtype=torch.float32)
        ranks = evox_non_dominate_rank(fit_tensor)
        return ranks.cpu().numpy()
    return sort


def create_pymoo_sorter(device: str = 'cpu'):
    """pymoo NonDominatedSorting"""
    if NonDominatedSorting is None:
        raise ImportError("pymoo not available")
    
    sorter = NonDominatedSorting()
    
    def sort(fit: np.ndarray) -> np.ndarray:
        # pymoo 只接受 CPU numpy 数组
        if device != 'cpu':
            fit = np.array(fit, dtype=np.float64)
        ranks = sorter.do(fit)
        return ranks
    return sort


def create_cuda_bisplit_sorter(device: str = 'cuda'):
    """CUDA bisplit 实现"""
    if not CUDA_AVAILABLE:
        raise ImportError("CUDA extensions not available")
    
    def sort(fit: np.ndarray) -> np.ndarray:
        # CUDA 实现需要转置输入
        fit_tensor = torch.from_numpy(fit).to(device='cuda', dtype=torch.float32)
        ranks = ndsort_bisplit.ndsort_cuda(fit_tensor.T.contiguous())
        return ranks.cpu().numpy()
    return sort


def create_cuda_tilewise_sorter(device: str = 'cuda'):
    """CUDA tilewise 实现"""
    if not CUDA_AVAILABLE:
        raise ImportError("CUDA extensions not available")
    
    def sort(fit: np.ndarray) -> np.ndarray:
        fit_tensor = torch.from_numpy(fit).to(device='cuda', dtype=torch.float32)
        ranks = ndsort_tilewise.ndsort_cuda(fit_tensor.T.contiguous())
        return ranks.cpu().numpy()
    return sort


# ==================== 算法工厂 ====================

ALGORITHM_MAP: Dict[str, Callable] = {
    'platemo': create_platemo_sorter,
    'ens_ss': create_ens_ss_sorter,
    't_ens': create_t_ens_sorter,
    'evox': create_evox_sorter,
    'pymoo': create_pymoo_sorter,
    'cuda_bisplit': create_cuda_bisplit_sorter,
    'cuda_tilewise': create_cuda_tilewise_sorter,
}


def get_sorter(algorithm: str, device: str = 'cpu'):
    """获取排序器函数"""
    algorithm = algorithm.lower()
    if algorithm not in ALGORITHM_MAP:
        raise ValueError(f"Unknown algorithm: {algorithm}. Available: {list(ALGORITHM_MAP.keys())}")
    
    factory = ALGORITHM_MAP[algorithm]
    return factory(device)


# ==================== 实验运行 ====================

def generate_random_population(n_pop: int, n_obj: int, seed: int) -> np.ndarray:
    """生成随机种群目标值"""
    rng = np.random.RandomState(seed)
    return rng.rand(n_pop, n_obj).astype(np.float32)


def run_single_sort(sorter, fit: np.ndarray) -> float:
    """运行单次排序，返回耗时（毫秒）"""
    # 同步 GPU（如果使用）
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    start = time.perf_counter()
    ranks = sorter(fit)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    elapsed_ms = (time.perf_counter() - start) * 1000
    return elapsed_ms


def run_ndsort_experiment(config: NDSortConfig) -> Dict:
    """
    运行非支配排序对比实验
    
    Returns:
        包含实验结果的字典
    """
    algorithm = config.algorithm.lower()
    device = config.device
    
    # CUDA 算法强制使用 cuda 设备
    cuda_algorithms = ('cuda_bisplit', 'cuda_tilewise')
    if algorithm in cuda_algorithms:
        device = 'cuda'
    
    # 创建排序器
    sorter = get_sorter(algorithm, device)
    
    # 预热运行
    warmup_times = []
    for i in range(config.n_warmup):
        seed = config.seed + i
        fit = generate_random_population(config.pop_size, config.n_obj, seed)
        elapsed = run_single_sort(sorter, fit)
        warmup_times.append(elapsed)
    
    # 正式运行
    run_times = []
    for i in range(config.n_runs):
        seed = config.seed + config.n_warmup + i
        fit = generate_random_population(config.pop_size, config.n_obj, seed)
        elapsed = run_single_sort(sorter, fit)
        run_times.append(elapsed)
    
    # 计算统计信息
    mean_time = np.mean(run_times)
    std_time = np.std(run_times)
    min_time = np.min(run_times)
    max_time = np.max(run_times)
    median_time = np.median(run_times)
    
    return {
        'algorithm': algorithm,
        'n_obj': config.n_obj,
        'pop_size': config.pop_size,
        'device': device,
        'n_runs': config.n_runs,
        'n_warmup': config.n_warmup,
        'seed': config.seed,
        'mean_time_ms': float(mean_time),
        'std_time_ms': float(std_time),
        'min_time_ms': float(min_time),
        'max_time_ms': float(max_time),
        'median_time_ms': float(median_time),
        'warmup_times_ms': warmup_times,
        'run_times_ms': run_times,
    }
