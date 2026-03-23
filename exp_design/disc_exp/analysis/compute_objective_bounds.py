"""
计算每个问题类别在所有算法上的目标值边界（最大/最小值）

用于分析：对每一类问题（聚合三个算法的结果）计算在每个目标上的最大和最小值
"""

import sys
import os
from pathlib import Path
from typing import Dict, List, Tuple, Set
from collections import defaultdict
import torch
import numpy as np

# 设置路径
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent.resolve()  # 项目根目录
sys.path.insert(0, str(PROJECT_ROOT))

def parse_tensor_filename(filename: str) -> dict:
    """
    解析 tensor 文件名，提取关键信息
    
    文件名格式: {algorithm}_{problem}_M{n_obj}_D{n_var}_P{pop_size}_G{n_gen}_{device}_run{run_idx}.pt
    示例: tensor_moead_MNKLandscape_M5_D100_P800_G2000_cuda_run12.pt
    
    注意: algorithm 可能是 'tensor_moead', 'tensor_nsga3', 'tensor_hype'
          需要通过查找 M{n_obj} 模式来确定各部分边界
    """
    parts = filename.replace('.pt', '').split('_')
    
    # 找到 M{n_obj} 的位置（这是一个关键锚点）
    m_idx = None
    for i, part in enumerate(parts):
        if part.startswith('M') and len(part) > 1 and part[1:].isdigit():
            m_idx = i
            break
    
    if m_idx is None:
        return None
    
    # 从 M{n_obj} 位置向前推，找到 problem 和 algorithm
    # 问题名通常是单个词（MNKLandscape, MOKnapsack）
    # 所以 problem 是 M{n_obj} 前面一个部分
    # algorithm 是 M{n_obj} 前面剩下的所有部分
    
    if m_idx < 2:
        return None  # 至少需要 algorithm 和 problem
    
    problem = parts[m_idx - 1]
    algorithm = '_'.join(parts[:m_idx - 1])
    
    # n_obj: M{n_obj}
    n_obj = int(parts[m_idx][1:])
    
    # n_var: D{n_var}
    n_var = int(parts[m_idx + 1][1:])
    
    # pop_size: P{pop_size}
    pop_size = int(parts[m_idx + 2][1:])
    
    # n_gen: G{n_gen}
    n_gen = int(parts[m_idx + 3][1:])
    
    # device: cuda 或 cpu
    device = parts[m_idx + 4]
    
    # run_idx: run{idx}
    run_idx = int(parts[m_idx + 5][3:])
    
    return {
        'algorithm': algorithm,
        'problem': problem,
        'n_obj': n_obj,
        'n_var': n_var,
        'pop_size': pop_size,
        'n_gen': n_gen,
        'device': device,
        'run_idx': run_idx,
    }


def get_problem_category(info: dict) -> str:
    """
    获取问题类别标识（用于分组）
    
    返回格式: {problem}_M{n_obj}_D{n_var}
    问题定义仅由问题名称、目标数和决策变量数决定
    不同 pop_size 和 n_gen 属于同一问题的不同配置
    """
    return f"{info['problem']}_M{info['n_obj']}_D{info['n_var']}"


def load_tensor_file(filepath: Path) -> torch.Tensor:
    """加载 tensor 文件并返回 generations 数据"""
    try:
        data = torch.load(filepath, map_location='cpu', weights_only=False)
        return data['generations']  # shape: (n_recorded, pop_size, n_obj)
    except Exception as e:
        print(f"  Error loading {filepath}: {e}")
        return None


def compute_objective_bounds(tensor_dir: Path, algorithms: List[str] = None) -> Dict:
    """
    计算每个问题类别在所有算法上的目标值边界
    
    Args:
        tensor_dir: tensor 文件所在目录
        algorithms: 要包含的算法列表，默认为 ['tensor_moead', 'tensor_nsga3', 'tensor_hype']
    
    Returns:
        字典：{problem_category: {'min': [...], 'max': [...], 'algorithms': set(), 'n_obj': int}}
    """
    if algorithms is None:
        algorithms = ['discrete_moead', 'discrete_nsga3', 'discrete_hype'] #  ['tensor_moead', 'tensor_nsga3', 'tensor_hype']
    
    # 按问题类别分组收集所有 tensor 文件
    problem_files = defaultdict(list)  # {problem_category: [(algorithm, filepath), ...]}
    
    print(f"扫描目录: {tensor_dir}")
    print(f"目标算法: {algorithms}")
    print("-" * 60)
    
    for filepath in tensor_dir.glob('*.pt'):
        info = parse_tensor_filename(filepath.name)
        if info is None:
            continue
        
        # 只处理指定的算法
        if info['algorithm'] not in algorithms:
            continue
        
        category = get_problem_category(info)
        problem_files[category].append((info['algorithm'], filepath, info['n_obj']))
    
    print(f"找到 {len(problem_files)} 个问题类别")
    
    # 计算每个问题类别的边界
    results = {}
    
    for category, file_list in sorted(problem_files.items()):
        print(f"\n处理: {category}")
        
        # 收集该类别下所有算法的所有运行数据
        all_objectives = []  # 列表 of (n_total_solutions, n_obj) 的张量
        found_algorithms = set()
        n_obj = None
        
        for algo, filepath, obj_count in file_list:
            found_algorithms.add(algo)
            if n_obj is None:
                n_obj = obj_count
            
            generations = load_tensor_file(filepath)
            if generations is not None:
                # generations shape: (n_recorded, pop_size, n_obj)
                # 重塑为 (n_recorded * pop_size, n_obj)
                flattened = generations.reshape(-1, generations.shape[-1])
                all_objectives.append(flattened)
                print(f"  [{algo}] {filepath.name}: {generations.shape} -> {flattened.shape[0]} 个解")
        
        if not all_objectives or n_obj is None:
            print(f"  警告: 没有有效数据")
            continue
        
        # 合并所有数据
        all_data = torch.cat(all_objectives, dim=0)  # (n_total, n_obj)
        
        # 计算每个目标的最大/最小值
        min_values = all_data.min(dim=0)[0].numpy()  # (n_obj,)
        max_values = all_data.max(dim=0)[0].numpy()  # (n_obj,)
        
        # 从 category 解析 problem, n_obj, n_var
        # category format: {problem}_M{n_obj}_D{n_var}
        parts = category.split('_')
        problem_name = '_'.join(parts[:-2])  # 问题名可能包含下划线
        n_obj_from_cat = int(parts[-2][1:])  # M{n_obj}
        n_var_from_cat = int(parts[-1][1:])  # D{n_var}
        
        results[category] = {
            'problem': problem_name,
            'n_obj': n_obj_from_cat,
            'n_var': n_var_from_cat,
            'min': min_values,
            'max': max_values,
            'algorithms': found_algorithms,
            'n_runs': len(file_list),
            'n_solutions': all_data.shape[0],
        }
        
        print(f"  汇总: {len(found_algorithms)} 个算法, {len(file_list)} 次运行, {all_data.shape[0]} 个解")
        for i in range(n_obj):
            print(f"    目标 {i+1}: [{min_values[i]:.6f}, {max_values[i]:.6f}]")
    
    return results


def print_summary_table(results: Dict):
    """打印汇总表格"""
    print("\n" + "=" * 80)
    print("目标值边界汇总表")
    print("=" * 80)
    
    for category, data in sorted(results.items()):
        print(f"\n【{category}】")
        print(f"  算法: {', '.join(sorted(data['algorithms']))}")
        print(f"  运行次数: {data['n_runs']}, 总解数: {data['n_solutions']}")
        print(f"  {'目标':<8} {'最小值':<18} {'最大值':<18} {'范围':<18}")
        print(f"  {'-'*8} {'-'*18} {'-'*18} {'-'*18}")
        
        for i in range(data['n_obj']):
            min_val = data['min'][i]
            max_val = data['max'][i]
            range_val = max_val - min_val
            print(f"  f{i+1:<7} {min_val:<18.6f} {max_val:<18.6f} {range_val:<18.6f}")


def save_bounds_to_file(results: Dict, output_path: Path):
    """将边界结果保存到文件"""
    import json
    
    # 转换为可序列化的格式
    output_data = {}
    for category, data in results.items():
        output_data[category] = {
            'problem': data['problem'],
            'n_obj': data['n_obj'],
            'n_var': data['n_var'],
            'min': data['min'].tolist(),
            'max': data['max'].tolist(),
            'algorithms': list(data['algorithms']),
            'n_runs': data['n_runs'],
            'n_solutions': data['n_solutions'],
        }
    
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n结果已保存到: {output_path}")


def main():
    # 默认数据目录
    default_tensor_dir = PROJECT_ROOT / 'data' / 'disc_exp' / 'tensors'
    
    # 可以通过命令行参数指定目录
    if len(sys.argv) > 1:
        tensor_dir = Path(sys.argv[1])
    else:
        tensor_dir = default_tensor_dir
    
    if not tensor_dir.exists():
        print(f"错误: 目录不存在: {tensor_dir}")
        print(f"用法: python compute_objective_bounds.py [tensor_dir]")
        sys.exit(1)
    
    # 计算边界
    results = compute_objective_bounds(tensor_dir)
    
    # 打印汇总表
    print_summary_table(results)
    
    # 保存结果
    output_path = tensor_dir.parent / 'objective_bounds.json'
    save_bounds_to_file(results, output_path)
    
    # 同时输出 CSV 格式便于后续处理
    output_csv = tensor_dir.parent / 'objective_bounds.csv'
    with open(output_csv, 'w') as f:
        f.write("category,problem,n_obj,n_var,target_idx,min,max,range\n")
        for category, data in sorted(results.items()):
            for i in range(data['n_obj']):
                min_val = data['min'][i]
                max_val = data['max'][i]
                range_val = max_val - min_val
                f.write(f"{category},{data['problem']},{data['n_obj']},{data['n_var']},"
                       f"{i+1},{min_val:.10f},{max_val:.10f},{range_val:.10f}\n")
    
    print(f"CSV 格式已保存到: {output_csv}")


if __name__ == '__main__':
    main()
