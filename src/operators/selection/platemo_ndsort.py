"""
PlatEMO NDSort - PyTorch implementation of efficient non-dominated sorting.

Translation of matlab_ndsort.m to Python+PyTorch.
Based on:
[1] X. Zhang et al., An efficient approach to nondominated sorting for 
    evolutionary multiobjective optimization. IEEE TEC, 2015.
[2] X. Zhang et al., A decision variable clustering based evolutionary 
    algorithm for large-scale many-objective optimization. IEEE TEC, 2018.
"""

import torch
from typing import Tuple


def platemo_ndsort(
    pop_obj: torch.Tensor,
    n_sort: int,
) -> Tuple[torch.Tensor, int]:
    """
    执行非支配排序（基于 PlatEMO 逻辑）。
    """
    n, m = pop_obj.shape
    
    # 转换 n_sort 为实际数值
    n_sort_val = n if n_sort == float('inf') else int(n_sort)
    
    # 根据规模选择算法：M < 3 或 N < 500 使用 ENS-SS，否则使用 T-ENS
    if m < 3 or n < 500:
        front_no, max_fno = _ens_ss(pop_obj, n_sort_val)
    else:
        front_no, max_fno = _t_ens(pop_obj, n_sort_val)
    
    return front_no, max_fno


def _ens_ss(pop_obj: torch.Tensor, n_sort: int) -> Tuple[torch.Tensor, int]:
    """高效非支配排序 - 顺序搜索法 (ENS-SS)"""
    pop_obj_unique, inverse_indices = torch.unique(pop_obj, dim=0, return_inverse=True)
    n_unique, m = pop_obj_unique.shape
    
    # 统计每个唯一行出现的次数 (对应 MATLAB 的 hist)
    table = torch.bincount(inverse_indices)
    
    front_no = torch.full((n_unique,), float('inf'), dtype=torch.float32, device=pop_obj.device)
    max_fno = 0
    
    # 已经归入 Front 的总个体数（计入重复项）
    sorted_count = 0
    n_total = len(inverse_indices)
    target_sort = min(n_sort, n_total)
    
    while sorted_count < target_sort:
        max_fno += 1
        for i in range(n_unique):
            if front_no[i] == float('inf'):
                dominated = False
                # 检查是否被当前 Front 中的个体支配
                for j in range(i - 1, -1, -1):
                    if front_no[j] == max_fno:
                        # 检查 j 是否支配 i
                        m_idx = 1 # 从第2个目标开始看 (0-indexed: 1)
                        while m_idx < m and pop_obj_unique[i, m_idx] >= pop_obj_unique[j, m_idx]:
                            m_idx += 1
                        dominated = (m_idx == m)
                        if dominated or m == 2:
                            break
                if not dominated:
                    front_no[i] = max_fno
                    sorted_count += table[i].item()
                    if sorted_count >= target_sort:
                        break
    
    return front_no[inverse_indices], max_fno


def _t_ens(pop_obj: torch.Tensor, n_sort: int) -> Tuple[torch.Tensor, int]:
    """基于树的高效非支配排序 (T-ENS)"""
    pop_obj_unique, inverse_indices = torch.unique(pop_obj, dim=0, return_inverse=True)
    n_unique, m = pop_obj_unique.shape
    
    table = torch.bincount(inverse_indices)
    front_no = torch.full((n_unique,), float('inf'), dtype=torch.float32, device=pop_obj.device)
    max_fno = 0
    
    # 树结构初始化
    # MATLAB 0 对应 Python -1
    forest = torch.full((n_unique,), -1, dtype=torch.long, device=pop_obj.device)
    children = torch.full((n_unique, m - 1), -1, dtype=torch.long, device=pop_obj.device)
    left_child = torch.full((n_unique,), m - 1, dtype=torch.long, device=pop_obj.device)
    father = torch.full((n_unique,), -1, dtype=torch.long, device=pop_obj.device)
    brother = torch.full((n_unique,), m - 1, dtype=torch.long, device=pop_obj.device)
    
    # 对除第一个目标外的其他目标进行排序，获取秩
    # MATLAB: [~,ORank] = sort(PopObj(:,2:M),2,'descend'); ORank = ORank + 1;
    _, o_rank = torch.sort(pop_obj_unique[:, 1:], dim=1, descending=True)
    o_rank = o_rank + 1 # 映射到 pop_obj_unique 的列索引 [1, M-1]
    
    sorted_count = 0
    n_total = len(inverse_indices)
    target_sort = min(n_sort, n_total)
    
    while sorted_count < target_sort:
        max_fno += 1
        # 找到第一个尚未分配 Front 的个体作为根
        unassigned = (front_no == float('inf')).nonzero(as_tuple=True)[0]
        if len(unassigned) == 0: break
        
        root = unassigned[0].item()
        forest[max_fno - 1] = root
        front_no[root] = max_fno
        sorted_count += table[root].item()
        
        for p in range(n_unique):
            if front_no[p] == float('inf'):
                pruning = torch.zeros(n_unique, dtype=torch.long, device=pop_obj.device)
                q = forest[max_fno - 1].item()
                
                while True:
                    m_idx = 0
                    # 比较支配关系
                    while m_idx < m - 1:
                        obj_col = o_rank[q, m_idx]
                        if pop_obj_unique[p, obj_col] < pop_obj_unique[q, obj_col]:
                            break
                        m_idx += 1
                    
                    if m_idx == m - 1: # p 被 q 支配
                        break
                    else:
                        pruning[q] = m_idx
                        if left_child[q] <= pruning[q]:
                            q = children[q, left_child[q]].item()
                        else:
                            while father[q] != -1 and brother[q] > pruning[father[q]]:
                                q = father[q].item()
                            if father[q] != -1:
                                q = children[father[q], brother[q]].item()
                            else:
                                break
                
                if m_idx < m - 1: # p 不被当前 Front 任何个体支配
                    front_no[p] = max_fno
                    sorted_count += table[p].item()
                    
                    # 更新树结构
                    q = forest[max_fno - 1].item()
                    while children[q, pruning[q]] != -1:
                        q = children[q, pruning[q]].item()
                    
                    children[q, pruning[q]] = p
                    father[p] = q
                    if left_child[q] > pruning[q]:
                        brother[p] = left_child[q]
                        left_child[q] = pruning[q].item()
                    else:
                        bro = children[q, left_child[q]].item()
                        while brother[bro] < pruning[q]:
                            bro = children[q, brother[bro]].item()
                        brother[p] = brother[bro]
                        brother[bro] = pruning[q].item()
            
            if sorted_count >= target_sort:
                break
                
    return front_no[inverse_indices], max_fno


# --- 辅助接口保持一致 ---
def non_dominate_rank_platemo(x: torch.Tensor) -> torch.Tensor:
    n = x.size(0)
    if n == 0: 
        return torch.empty(0, dtype=torch.int32, device=x.device)
    front_no, _ = platemo_ndsort(x, float('inf'))
    rank = torch.where(torch.isinf(front_no), torch.full_like(front_no, n + 1), front_no)
    return rank.to(torch.int32) - 1


def non_dominate_rank_ens_ss(x: torch.Tensor) -> torch.Tensor:
    """
    ENS-SS (Efficient Non-dominated Sorting - Sequential Search) 非支配排序。
    
    适用于：目标数 < 3 或 种群规模 < 500 的情况
    
    Args:
        x: 输入张量，形状为 (n, m)，其中 n 是个体数，m 是目标数
        
    Returns:
        rank: 每个个体的非支配等级（从0开始），形状为 (n,)
    """
    n = x.size(0)
    if n == 0:
        return torch.empty(0, dtype=torch.int32, device=x.device)
    front_no, _ = _ens_ss(x, float('inf'))
    rank = torch.where(torch.isinf(front_no), torch.full_like(front_no, n + 1), front_no)
    return rank.to(torch.int32) - 1


def non_dominate_rank_t_ens(x: torch.Tensor) -> torch.Tensor:
    """
    T-ENS (Tree-based Efficient Non-dominated Sorting) 非支配排序。
    
    适用于：目标数 >= 3 且 种群规模 >= 500 的大规模多目标优化问题
    
    Args:
        x: 输入张量，形状为 (n, m)，其中 n 是个体数，m 是目标数
        
    Returns:
        rank: 每个个体的非支配等级（从0开始），形状为 (n,)
    """
    n = x.size(0)
    if n == 0:
        return torch.empty(0, dtype=torch.int32, device=x.device)
    front_no, _ = _t_ens(x, float('inf'))
    rank = torch.where(torch.isinf(front_no), torch.full_like(front_no, n + 1), front_no)
    return rank.to(torch.int32) - 1
