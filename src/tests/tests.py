import torch
import time
import numpy as np
from typing import Tuple
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# 同时导入两种实现
try:
    import ndsort_cuda_v1
    CUDA_AVAILABLE = True
    print("✅ CUDA扩展可用")
except ImportError:
    CUDA_AVAILABLE = False
    print("⚠️ CUDA扩展不可用")

try:
    from operators.selection.non_dominate import non_dominate_rank as pytorch_ndsort
    PYTORCH_AVAILABLE = True
    print("✅ PyTorch实现可用")
except ImportError:
    PYTORCH_AVAILABLE = False
    print("⚠️ PyTorch实现不可用")


def generate_test_data(n_solutions: int, n_objectives: int, seed: int = 42) -> torch.Tensor:
    """生成标准化测试数据"""
    torch.manual_seed(seed)
    return torch.rand(n_solutions, n_objectives)


def test_interface_compatibility():
    """测试接口一致性"""
    print("\n=== 接口一致性测试 ===")
    
    if not (CUDA_AVAILABLE and PYTORCH_AVAILABLE):
        print("❌ 需要两种实现都可用")
        return
    
    # 测试不同规模
    test_cases = [
        (50, 3, "小规模"),
        (200, 5, "中等规模"), 
        (1000, 8, "大规模")
    ]
    
    for n_solutions, n_objectives, description in test_cases:
        print(f"\n测试 {description} ({n_solutions}解, {n_objectives}目标):")
        
        # 生成数据
        data = generate_test_data(n_solutions, n_objectives)
        data_cuda = data.cuda()
        
        # CUDA实现
        torch.cuda.synchronize()
        cuda_ranks = ndsort_cuda_v1.ndsort_cuda(data_cuda.T.contiguous()).cpu()
        
        # PyTorch实现
        pytorch_ranks = pytorch_ndsort(data)
        
        # 检查一致性（允许小的数值差异）
        if torch.allclose(cuda_ranks.float(), pytorch_ranks.float(), rtol=1e-5):
            print(f"  ✅ 结果一致")
        else:
            print(f"  ❌ 结果不一致")
            print(f"     CUDA结果: {cuda_ranks[:5].tolist()}")
            print(f"     PyTorch结果: {pytorch_ranks[:5].tolist()}")


def test_performance_comparison():
    """性能对比测试"""
    print("\n=== 性能对比测试 ===")
    
    if not (CUDA_AVAILABLE and PYTORCH_AVAILABLE):
        print("❌ 需要两种实现都可用")
        return
    
    test_cases = [
        (100, 3, "小测试"),
        (1000, 5, "中等测试"),
        (5000, 8, "大测试")
    ]
    
    for n_solutions, n_objectives, description in test_cases:
        data = generate_test_data(n_solutions, n_objectives)
        data_cuda = data.cuda()
        
        # CUDA性能
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(10):
            cuda_ranks = ndsort_cuda_v1.ndsort_cuda(data_cuda.T.contiguous())
        torch.cuda.synchronize()
        cuda_time = (time.time() - start) / 10
        
        # PyTorch性能
        start = time.time()
        for _ in range(10):
            pytorch_ranks = pytorch_ndsort(data)
        pytorch_time = (time.time() - start) / 10
        
        speedup = pytorch_time / cuda_time
        print(f"{description}: CUDA={cuda_time:.4f}s, PyTorch={pytorch_time:.4f}s, 加速={speedup:.1f}x")


def test_edge_cases():
    """边界情况测试"""
    print("\n=== 边界情况测试 ===")
    
    if not (CUDA_AVAILABLE and PYTORCH_AVAILABLE):
        print("❌ 需要两种实现都可用")
        return
      
    # 测试2：全相同值
    identical = torch.ones(20, 3)
    cuda_result = ndsort_cuda_v1.ndsort_cuda(identical.cuda().T.contiguous()).cpu()
    pytorch_result = pytorch_ndsort(identical)
    print(f"全相同值: {'✅' if torch.allclose(cuda_result.float(), pytorch_result.float()) else '❌'}")


if __name__ == "__main__":
    print("开始非支配排序接口一致性测试...")
    
    # 运行所有测试
    test_interface_compatibility()
    test_performance_comparison()
    test_edge_cases()
    
    print("\n=== 测试完成 ===")
    print("建议：")
    print("1. 如果接口不一致，检查CUDA扩展的数据类型处理")
    print("2. 如果性能差异很大，考虑数据规模对GPU效率的影响")
    print("3. 定期运行此测试确保修改不会破坏兼容性")