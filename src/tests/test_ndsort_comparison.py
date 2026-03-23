"""
对比测试：non_dominate_rank_platemo vs non_dominate_rank

测试目标：
1. 验证两种实现结果一致性
2. 对比运行时间
3. 测试不同规模的数据

参考论文：
[1] X. Zhang et al., An efficient approach to nondominated sorting for 
    evolutionary multiobjective optimization. IEEE TEC, 2015.
"""

import torch
import numpy as np
import time
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.operators.selection import non_dominate_rank_platemo, non_dominate_rank

# 尝试导入 pymoo
try:
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
    PYMOO_AVAILABLE = True
except ImportError:
    PYMOO_AVAILABLE = False
    print("Warning: pymoo not installed, skipping pymoo comparison")


def generate_test_data(n: int, m: int, seed: int = 42) -> torch.Tensor:
    """生成测试数据"""
    torch.manual_seed(seed)
    return torch.rand(n, m, dtype=torch.float32)


def verify_correctness(pop_obj: torch.Tensor, ranks: torch.Tensor) -> bool:
    """验证非支配排序结果的正确性
    
    检查：同一前沿内的解不应相互支配
    """
    n = pop_obj.shape[0]
    max_rank = ranks.max().item()
    
    for k in range(max_rank + 1):
        front_k = (ranks == k).nonzero(as_tuple=True)[0]
        for i in front_k:
            for j in front_k:
                if i != j:
                    # 检查 i 是否支配 j
                    if (pop_obj[i] <= pop_obj[j]).all() and (pop_obj[i] < pop_obj[j]).any():
                        return False
    return True


def run_pymoo_test(pop_np: np.ndarray, n_runs: int = 5, warmup: int = 1) -> list:
    """运行 pymoo NonDominatedSorting 测试"""
    if not PYMOO_AVAILABLE:
        return []
    
    # 预热
    for _ in range(warmup):
        NonDominatedSorting().do(pop_np)
    
    times = []
    for i in range(n_runs):
        start = time.perf_counter()
        fronts = NonDominatedSorting().do(pop_np)
        elapsed = time.perf_counter() - start
        times.append(elapsed * 1000)  # 转换为 ms
        print(f"  运行 {i+1}/{n_runs}: {times[-1]:.2f} ms")
    
    return times


def run_comparison(n: int, m: int, n_runs: int = 5, warmup: int = 1):
    """运行对比测试
    
    Args:
        n: 种群大小
        m: 目标数
        n_runs: 正式测试运行次数
        warmup: 预热运行次数
    """
    print(f"\n{'='*60}")
    print(f"测试规模: n={n}, m={m}")
    print(f"{'='*60}")
    
    # 生成测试数据
    pop_obj = generate_test_data(n, m)
    pop_np = pop_obj.numpy()  # 为 pymoo 准备 numpy 数据
    
    # 预热
    print(f"\n[预热 {warmup} 次...]")
    for _ in range(warmup):
        _ = non_dominate_rank(pop_obj)
        _ = non_dominate_rank_platemo(pop_obj)
        if PYMOO_AVAILABLE:
            NonDominatedSorting().do(pop_np)
    
    # 测试 non_dominate_rank
    print(f"\n[测试 non_dominate_rank (张量化)]")
    times_orig = []
    for i in range(n_runs):
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start = time.perf_counter()
        ranks_orig = non_dominate_rank(pop_obj)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        elapsed = time.perf_counter() - start
        times_orig.append(elapsed)
        print(f"  运行 {i+1}/{n_runs}: {elapsed*1000:.2f} ms")
    
    # 测试 non_dominate_rank_platemo
    print(f"\n[测试 non_dominate_rank_platemo (ENS-SS/T-ENS)]")
    times_platemo = []
    for i in range(n_runs):
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start = time.perf_counter()
        ranks_platemo = non_dominate_rank_platemo(pop_obj)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        elapsed = time.perf_counter() - start
        times_platemo.append(elapsed)
        print(f"  运行 {i+1}/{n_runs}: {elapsed*1000:.2f} ms")
    
    # 测试 pymoo
    times_pymoo = []
    if PYMOO_AVAILABLE:
        print(f"\n[测试 pymoo NonDominatedSorting (fast NDS)]")
        times_pymoo = run_pymoo_test(pop_np, n_runs, warmup)
    
    # 计算统计信息
    avg_orig = sum(times_orig) / len(times_orig) * 1000
    avg_platemo = sum(times_platemo) / len(times_platemo) * 1000
    min_orig = min(times_orig) * 1000
    min_platemo = min(times_platemo) * 1000
    avg_pymoo = sum(times_pymoo) / len(times_pymoo) if times_pymoo else 0
    min_pymoo = min(times_pymoo) if times_pymoo else 0
    
    # 验证结果正确性
    correct_orig = verify_correctness(pop_obj, ranks_orig)
    correct_platemo = verify_correctness(pop_obj, ranks_platemo)
    
    # 验证结果一致性
    results_match = torch.equal(ranks_orig, ranks_platemo)
    
    # 打印结果
    print(f"\n{'='*60}")
    print("结果汇总")
    print(f"{'='*60}")
    print(f"non_dominate_rank (张量化):")
    print(f"  平均时间: {avg_orig:.2f} ms")
    print(f"  最小时间: {min_orig:.2f} ms")
    print(f"  结果正确: {'✓' if correct_orig else '✗'}")
    
    print(f"\nnon_dominate_rank_platemo (ENS-SS/T-ENS):")
    print(f"  平均时间: {avg_platemo:.2f} ms")
    print(f"  最小时间: {min_platemo:.2f} ms")
    print(f"  结果正确: {'✓' if correct_platemo else '✗'}")
    
    if PYMOO_AVAILABLE:
        print(f"\npymoo NonDominatedSorting (fast NDS):")
        print(f"  平均时间: {avg_pymoo:.2f} ms")
        print(f"  最小时间: {min_pymoo:.2f} ms")
    
    print(f"\n对比:")
    print(f"  结果一致性: {'✓ 匹配' if results_match else '✗ 不匹配'}")
    if avg_orig > 0 and avg_platemo > 0:
        speedup = avg_orig / avg_platemo
        print(f"  张量化 vs PlatEMO: {speedup:.2f}x ({'PlatEMO更快' if speedup > 1 else '张量化更快'})")
    if PYMOO_AVAILABLE and avg_pymoo > 0:
        speedup_pymoo_vs_orig = avg_pymoo / avg_orig
        speedup_pymoo_vs_platemo = avg_pymoo / avg_platemo
        print(f"  pymoo vs 张量化: {speedup_pymoo_vs_orig:.2f}x ({'张量化更快' if speedup_pymoo_vs_orig > 1 else 'pymoo更快'})")
        print(f"  pymoo vs PlatEMO: {speedup_pymoo_vs_platemo:.2f}x ({'PlatEMO更快' if speedup_pymoo_vs_platemo > 1 else 'pymoo更快'})")
    
    # 统计前沿分布
    print(f"\n前沿分布:")
    max_rank = ranks_orig.max().item()
    print(f"  最大前沿号: {max_rank}")
    for k in range(min(max_rank + 1, 5)):  # 只显示前5个前沿
        count = (ranks_orig == k).sum().item()
        print(f"    Front {k}: {count} 个解")
    if max_rank >= 5:
        print(f"    ... (共 {max_rank + 1} 个前沿)")
    
    return {
        'n': n,
        'm': m,
        'avg_orig': avg_orig,
        'avg_platemo': avg_platemo,
        'avg_pymoo': avg_pymoo,
        'results_match': results_match,
        'correct_orig': correct_orig,
        'correct_platemo': correct_platemo,
    }


def main():
    """主函数"""
    print("="*60)
    print("非支配排序算法对比测试")
    print("="*60)
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA 设备: {torch.cuda.get_device_name(0)}")
    
    # 主要测试：用户指定的 1000 x 5
    results = []
    
    # 测试 1: 1000 x 5 (用户指定)
    r = run_comparison(n=1000, m=5, n_runs=5, warmup=2)
    results.append(r)
    
    # 测试 2: 1000 x 3 (触发 T-ENS)
    r = run_comparison(n=1000, m=3, n_runs=5, warmup=2)
    results.append(r)
    
    # 测试 3: 500 x 2 (触发 ENS-SS)
    r = run_comparison(n=500, m=2, n_runs=5, warmup=2)
    results.append(r)
    
    # 打印总体对比
    print("\n" + "="*60)
    print("总体对比表")
    print("="*60)
    
    if PYMOO_AVAILABLE and any(r['avg_pymoo'] > 0 for r in results):
        print(f"{'规模':<12} {'张量化':<12} {'PlatEMO':<12} {'pymoo':<12} {'张量/Plat':<12} {'张量/pymoo':<12} {'一致':<6}")
        print("-"*78)
        for r in results:
            scale = f"{r['n']}x{r['m']}"
            speedup_p = r['avg_orig'] / r['avg_platemo'] if r['avg_platemo'] > 0 else 0
            speedup_m = r['avg_orig'] / r['avg_pymoo'] if r['avg_pymoo'] > 0 else 0
            match = "✓" if r['results_match'] else "✗"
            pymoo_str = f"{r['avg_pymoo']:.2f}" if r['avg_pymoo'] > 0 else "N/A"
            print(f"{scale:<12} {r['avg_orig']:<12.2f} {r['avg_platemo']:<12.2f} {pymoo_str:<12} {speedup_p:<12.2f} {speedup_m:<12.2f} {match:<6}")
    else:
        print(f"{'规模':<15} {'张量化 (ms)':<15} {'PlatEMO (ms)':<15} {'速度比':<12} {'一致性':<8}")
        print("-"*65)
        for r in results:
            scale = f"{r['n']}x{r['m']}"
            speedup = r['avg_orig'] / r['avg_platemo'] if r['avg_platemo'] > 0 else 0
            match = "✓" if r['results_match'] else "✗"
            print(f"{scale:<15} {r['avg_orig']:<15.2f} {r['avg_platemo']:<15.2f} {speedup:<12.2f} {match:<8}")
    
    print("\n" + "="*60)
    print("测试完成!")
    print("="*60)


if __name__ == "__main__":
    main()
