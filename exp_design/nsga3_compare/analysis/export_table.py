"""
导出实验数据表格（Typst格式）
===========================

功能：
1. 加载指定配置（problem, n_obj, n_var）的实验数据
2. 按种群规模分组，整理各算法的均值±标准差
3. 标记每行最小值（用 table.cell 高亮）
4. 输出为 Typst 表格格式的 txt 文件

用法：
    python export_table.py
    python export_table.py --problem LSMOP5 --n-obj 9 --n-var 500
    python export_table.py --show-std --mean-sf 3 --std-sf 2
    python export_table.py --algorithms algo1,algo2,algo3
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到路径
SCRIPT_DIR = Path(__file__).parent.resolve()
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import json
import numpy as np
import pandas as pd
from scipy import stats
import argparse

# 从主脚本导入必要的函数
from plot_nsga3_results import (
    parse_filename,
    get_display_name,
    load_config_data,
    CUSTOM_GROUPS,
)


# ============================================================================
# 配置：算法显示名称映射（用于输出）
# ============================================================================
# 可以在这里配置算法在表格中的显示名称
ALGO_TABLE_NAMES = {
    # "原始显示名": "表格显示名"
    "tensor_nsga3_cuda": "TensorNSGA-III_GPU",
    "nsga3_cuda": "PlatEMO-NSGA-III_GPU",
    "nsga3_cpu": "PlatEMO-NSGA-III_CPU",
    "pymoo_nsga3_cpu": "pymoo-NSGA-III_CPU",
    "tensor_nsga3_full_cuda": "TensorNSGA-III-C_GPU",
    "tensor_nsga3_full_cpu": "TensorNSGA-III-C_CPU",
}


def format_scientific(value: float, significant_figures: int = 3) -> str:
    """
    将数值格式化为科学计数法字符串
    
    Args:
        value: 数值
        significant_figures: 有效数字位数
    
    Returns:
        格式化字符串，如 "4.257e^(-2)"
    """
    if value == 0:
        return "0"
    
    # 计算指数
    exponent = int(np.floor(np.log10(abs(value))))
    mantissa = value / (10 ** exponent)
    
    # 格式化尾数
    format_str = f"{{:.{significant_figures-1}f}}"
    mantissa_str = format_str.format(mantissa)
    
    # 格式化指数: 负指数用括号包裹，如 (-3)
    exp_str = f"({exponent})"
    
    return f"{mantissa_str}e^{exp_str}"


def format_value_with_std(mean: float, std: float, 
                          mean_sf: int = 3, std_sf: int = 2,
                          show_std: bool = True) -> str:
    """
    格式化均值±标准差字符串
    
    Args:
        mean: 均值
        std: 标准差
        mean_sf: 均值有效数字位数
        std_sf: 标准差有效数字位数
        show_std: 是否显示标准差
    
    Returns:
        格式化字符串，如 "$4.257e^(-2) ± 1.25e^(-3)$"
    """
    mean_str = format_scientific(mean, mean_sf)
    
    if show_std and std > 0:
        std_str = format_scientific(std, std_sf)
        return f"${mean_str} ± {std_str}$"
    else:
        return f"${mean_str}$"


def load_raw_data(data_dir: Path, metric: str = 'gen_time') -> pd.DataFrame:
    """
    加载原始数据（包含每次运行的详细信息，用于计算统计量）
    
    Args:
        data_dir: 数据目录
        metric: 'gen_time' 或 'total_time'
    
    Returns:
        DataFrame，每行包含单次运行的统计信息
    """
    data_dir = Path(data_dir)
    
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    results = []
    
    for json_file in sorted(data_dir.glob('*.json')):
        params = parse_filename(json_file.name)
        if params is None:
            continue
        
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError):
            continue
        
        if data.get('status') == 'failed':
            continue
        
        display_name = get_display_name(params['algorithm'], params['device'])
        runs = data.get('runs', [])
        
        for run_idx, run in enumerate(runs):
            if metric == 'gen_time':
                gen_times = run.get('gen_times', [])
                if len(gen_times) > 5:
                    # 丢弃前5代
                    values = gen_times[5:]
                    for val in values:
                        results.append({
                            'algorithm': params['algorithm'],
                            'display_name': display_name,
                            'problem': params['problem'],
                            'n_obj': params['n_obj'],
                            'n_var': params['n_var'],
                            'pop_size': params['pop_size'],
                            'device': params['device'],
                            'run_idx': run_idx,
                            'value': val,
                        })
            
            elif metric == 'total_time':
                total_time = run.get('time', 0)
                if total_time > 0:
                    results.append({
                        'algorithm': params['algorithm'],
                        'display_name': display_name,
                        'problem': params['problem'],
                        'n_obj': params['n_obj'],
                        'n_var': params['n_var'],
                        'pop_size': params['pop_size'],
                        'device': params['device'],
                        'run_idx': run_idx,
                        'value': total_time,
                    })
    
    if not results:
        raise ValueError(f"No valid {metric} data found")
    
    return pd.DataFrame(results)


def aggregate_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    按算法和种群规模聚合数据，计算均值和标准差
    
    Args:
        df: 原始数据框
    
    Returns:
        聚合后的数据框，包含 mean 和 std 列
    """
    grouped = df.groupby(['display_name', 'pop_size'])['value'].agg(['mean', 'std', 'count']).reset_index()
    grouped.columns = ['display_name', 'pop_size', 'mean', 'std', 'count']
    return grouped


def generate_typst_table(df_agg: pd.DataFrame, 
                         algorithms: list[str],
                         show_std: bool = True,
                         mean_sf: int = 3,
                         std_sf: int = 2) -> str:
    """
    生成 Typst 表格代码
    
    Args:
        df_agg: 聚合后的数据框
        algorithms: 算法列表（按此顺序排列列）
        show_std: 是否显示标准差
        mean_sf: 均值有效数字位数
        std_sf: 标准差有效数字位数
    
    Returns:
        Typst 表格代码字符串
    """
    lines = []
    
    # 获取所有种群规模
    pop_sizes = sorted(df_agg['pop_size'].unique())
    
    # 表头
    header_cols = ["[*种群*]"]
    for algo in algorithms:
        table_name = ALGO_TABLE_NAMES.get(algo, algo)
        header_cols.append(f"[*{table_name}*]")
    
    lines.append(", ".join(header_cols) + ",")
    lines.append("    table.hline(stroke: .5pt),")
    
    # 数据行
    for pop_size in pop_sizes:
        row_values = []
        row_data = {}
        
        # 收集该行各算法的值
        for algo in algorithms:
            df_cell = df_agg[(df_agg['display_name'] == algo) & (df_agg['pop_size'] == pop_size)]
            if not df_cell.empty:
                mean = df_cell['mean'].values[0]
                std = df_cell['std'].values[0]
                row_data[algo] = (mean, std)
            else:
                row_data[algo] = (None, None)
        
        # 找出最小值
        valid_means = {algo: mean for algo, (mean, _) in row_data.items() if mean is not None}
        min_algo = min(valid_means, key=valid_means.get) if valid_means else None
        
        # 格式化每个单元格
        row_cols = [f"[{pop_size}]"]
        for algo in algorithms:
            mean, std = row_data[algo]
            if mean is not None:
                formatted = format_value_with_std(mean, std, mean_sf, std_sf, show_std)
                
                # 如果是最小值，添加高亮
                if algo == min_algo:
                    row_cols.append(f"table.cell(fill: gray.lighten(10%), [{formatted}])")
                else:
                    row_cols.append(f"[{formatted}]")
            else:
                row_cols.append("[-]")
        
        lines.append("    " + ", ".join(row_cols) + ",")
        lines.append("    table.hline(stroke: .5pt),")
    
    lines.append("    table.hline(),")
    
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description='Export experiment data to Typst table format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python export_table.py
  python export_table.py --problem LSMOP5 --n-obj 9 --n-var 500
  python export_table.py --show-std --mean-sf 3 --std-sf 2
  python export_table.py --algorithms "algo1,algo2,algo3"
        """
    )
    parser.add_argument('--data-dir', type=str,
                       default=str(PROJECT_ROOT / 'data/nsga3-3/results'),
                       help='Path to experiment result directory')
    parser.add_argument('--output', '-o', type=str,
                       default=str(PROJECT_ROOT / 'data/nsga3-3/figs/table.txt'),
                       help='Output file path')
    parser.add_argument('--metric', type=str, default='gen_time',
                       choices=['gen_time', 'total_time'],
                       help='Metric to export (default: gen_time)')
    parser.add_argument('--problem', type=str, default='LSMOP5',
                       help='Problem name (default: LSMOP5)')
    parser.add_argument('--n-obj', type=int, default=9,
                       help='Number of objectives (default: 9)')
    parser.add_argument('--n-var', type=int, default=500,
                       help='Number of variables (default: 500)')
    parser.add_argument('--algorithms', type=str, default=None,
                       help='Comma-separated list of algorithms to include')
    parser.add_argument('--show-std', action='store_true', default=True,
                       help='Show standard deviation (default: True)')
    parser.add_argument('--hide-std', action='store_true',
                       help='Hide standard deviation')
    parser.add_argument('--mean-sf', type=int, default=3,
                       help='Significant figures for mean (default: 3)')
    parser.add_argument('--std-sf', type=int, default=2,
                       help='Significant figures for std (default: 2)')
    
    args = parser.parse_args()
    
    # 处理 --hide-std 参数
    show_std = not args.hide_std
    
    data_dir = Path(args.data_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if not data_dir.exists():
        print(f"Error: Data directory not found: {data_dir}")
        sys.exit(1)
    
    print(f"Loading {args.metric} data from: {data_dir}")
    print(f"Filter: problem={args.problem}, n_obj={args.n_obj}, n_var={args.n_var}")
    
    try:
        # 加载原始数据
        df_raw = load_raw_data(data_dir, metric=args.metric)
        
        # 过滤指定配置
        df_filtered = df_raw[
            (df_raw['problem'] == args.problem) &
            (df_raw['n_obj'] == args.n_obj) &
            (df_raw['n_var'] == args.n_var)
        ].copy()
        
        if df_filtered.empty:
            print(f"Error: No data found for the specified configuration")
            print(f"Available configurations:")
            print(f"  Problems: {df_raw['problem'].unique().tolist()}")
            print(f"  Objectives: {sorted(df_raw['n_obj'].unique())}")
            print(f"  Variables: {sorted(df_raw['n_var'].unique())}")
            sys.exit(1)
        
        print(f"Loaded {len(df_filtered)} raw data points")
        
        # 聚合数据
        df_agg = aggregate_data(df_filtered)
        
        # 确定算法列表
        if args.algorithms:
            algorithms = [a.strip() for a in args.algorithms.split(',')]
        else:
            algorithms = sorted(df_agg['display_name'].unique())
        
        # 过滤掉没有数据的算法
        available_algos = set(df_agg['display_name'].unique())
        algorithms = [a for a in algorithms if a in available_algos]
        
        if not algorithms:
            print(f"Error: None of the specified algorithms found in data")
            print(f"Available algorithms: {sorted(available_algos)}")
            sys.exit(1)
        
        print(f"Algorithms: {algorithms}")
        print(f"Pop sizes: {sorted(df_agg['pop_size'].unique())}")
        
        # 生成表格
        table_code = generate_typst_table(
            df_agg, algorithms, 
            show_std=show_std,
            mean_sf=args.mean_sf,
            std_sf=args.std_sf
        )
        
        # 写入文件
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(table_code)
        
        print(f"\nTable exported to: {output_path}")
        print(f"Options: show_std={show_std}, mean_sf={args.mean_sf}, std_sf={args.std_sf}")
        
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
