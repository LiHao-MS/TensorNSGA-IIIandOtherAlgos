"""
使用 pymoo 的 NSGA3 求解 evox 库中的 DTLZ2 问题

这是 pymooExample.py 的对比版本：
- pymooExample.py: pymoo NSGA3 + pymoo DTLZ2
- 本文件: pymoo NSGA3 + evox DTLZ2 (通过适配器包装)

核心区别：本文件使用 ProblemAdapter 将 evox 问题包装为 pymoo 问题格式
"""

import numpy as np
import torch
import time
import sys
import os

# 添加项目源目录到 Python 路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.core.problem import Problem as PymooProblem
from pymoo.indicators.igd import IGD

# 导入 evox 的 DTLZ2
from evox.problems.numerical import DTLZ2


class EvoxProblemAdapter(PymooProblem):
    """
    将 evox 问题适配为 pymoo 问题的包装器
    
    pymoo 期望的问题接口:
    - n_var: 决策变量数
    - n_obj: 目标数
    - xl, xu: 下界和上界
    - _evaluate(X): 评估函数，X 是 numpy 数组，返回 numpy 数组
    
    evox 的问题接口:
    - evaluate(X): X 是 torch.Tensor，返回 torch.Tensor
    """
    
    def __init__(self, evox_problem, device="cpu"):
        self.evox_problem = evox_problem
        self.device = device
        
        # 从 evox 问题获取维度信息
        # evox DTLZ 问题存储为 d (变量数), m (目标数)
        n_var = evox_problem.d
        n_obj = evox_problem.m
        
        # DTLZ2 的标准边界是 [0, 1]
        xl = np.zeros(n_var)
        xu = np.ones(n_var)
        
        super().__init__(
            n_var=n_var,
            n_obj=n_obj,
            xl=xl,
            xu=xu,
            vtype=float
        )
    
    def _evaluate(self, x, out, *args, **kwargs):
        """
        pymoo 调用此函数评估解
        
        Args:
            x: numpy array, shape (n_samples, n_var)
        Returns:
            通过 out["F"] 返回目标值
        """
        # 将 numpy 转换为 torch tensor
        x_torch = torch.from_numpy(x).float().to(self.device)
        
        # 使用 evox 问题评估 (不需要梯度)
        with torch.no_grad():
            f_torch = self.evox_problem.evaluate(x_torch)
        
        # 将结果转换回 numpy
        f = f_torch.cpu().numpy()
        
        out["F"] = f
    
    def _calc_pareto_front(self, *args, **kwargs):
        """
        返回真实 Pareto 前沿 (用于计算 IGD)
        """
        pf_torch = self.evox_problem.pf()
        return pf_torch.cpu().numpy()


if __name__ == "__main__":
    # ==================== 配置参数 (与 numExample.py 严格对应) ====================
    N_OBJ = 3          # 目标数
    N_VAR = 12         # 决策变量数 (DTLZ2 默认 d=12)
    POP_SIZE = 100     # 种群大小
    N_GEN = 100        # 迭代次数
    SEED = 42          # 随机种子
    DEVICE = "cpu"  # pymoo 算法只能在 CPU 上运行
    
    print(f"设备: {DEVICE} (pymoo 只支持 CPU)")
    print(f"配置: DTLZ2({N_VAR} vars, {N_OBJ} objs), pop={POP_SIZE}, gen={N_GEN}\n")

    # ==================== 1. 创建 evox DTLZ2 问题 ====================
    # 与 numExample.py 中: prob = DTLZ2(m=3) 完全对应
    evox_problem = DTLZ2(m=N_OBJ)  # 默认 d=12
    
    # 包装为 pymoo 问题
    pymoo_problem = EvoxProblemAdapter(evox_problem, device=DEVICE)
    
    # 获取真实 Pareto 前沿用于计算 IGD
    pf = pymoo_problem.pareto_front()
    igd_indicator = IGD(pf)

    # ==================== 2. 定义参考方向 ====================
    # NSGA3 需要参考方向，与 pymooExample.py 一致
    # n_partitions=13 产生 105 个参考点，与 pop_size=100 接近
    ref_dirs = get_reference_directions("das-dennis", N_OBJ, n_partitions=13)
    print(f"参考点数量: {len(ref_dirs)}, 种群大小: {POP_SIZE}")

    # ==================== 3. 初始化 pymoo NSGA-III ====================
    algorithm = NSGA3(
        pop_size=POP_SIZE,
        ref_dirs=ref_dirs,
    )

    # ==================== 4. 执行优化 ====================
    print(f"\n开始优化 (pymoo NSGA3 + evox DTLZ2)...\n")
    
    start_time = time.time()
    
    res = minimize(
        pymoo_problem,
        algorithm,
        ("n_gen", N_GEN),
        seed=SEED,
        verbose=True,
    )
    
    elapsed_time = time.time() - start_time

    # ==================== 5. 输出结果 ====================
    print(f"\n{'='*60}")
    print("优化完成!")
    print(f"{'='*60}")
    print(f"总耗时: {elapsed_time:.4f} 秒")
    print(f"最优解数量: {len(res.X)}")
    
    # 计算最终 IGD
    final_igd = igd_indicator.do(res.F)
    print(f"最终 IGD: {final_igd:.6f}")
    
    print(f"\n部分决策变量 (X):")
    print(res.X[:3])
    print(f"\n部分目标函数值 (F):")
    print(res.F[:3])

    # ==================== 6. 与 numExample.py 对比说明 ====================
    print(f"\n{'='*60}")
    print("对比说明:")
    print(f"{'='*60}")
    print("本文件 vs numExample.py:")
    print("  - 本文件: pymoo NSGA3 + evox DTLZ2 (通过适配器)")
    print("  - numExample.py: evox TensorNSGA3/NSGA3 + evox DTLZ2")
    print("")
    print("本文件 vs pymooExample.py:")
    print("  - 本文件: pymoo NSGA3 + evox DTLZ2 (适配器包装)")
    print("  - pymooExample.py: pymoo NSGA3 + pymoo DTLZ2 (原生)")
    print("")
    print("主要区别:")
    print("  - 问题评估使用 evox 的 PyTorch 实现 (CPU 模式)")
    print("  - 算法优化过程使用 pymoo 的 numpy 实现 (CPU)")
    print("  - 注意: pymoo 算法只支持 CPU，故 evox 也使用 CPU 评估")
