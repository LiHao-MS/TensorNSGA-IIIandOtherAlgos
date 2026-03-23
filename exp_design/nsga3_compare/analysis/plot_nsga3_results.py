"""
NSGA3 对比实验结果可视化
=======================

功能:
1. 加载每个配置 (algorithm, problem, n_obj, n_var, pop_size, device) 的数据
2. 对每个 run 的 gen_times 去离群点，求平均，得到该 run 的平均每代时间
3. 按 (problem, n_obj, n_var) 分组，绘制 pop_size vs 平均每代时间 曲线
4. 支持自定义算法分组 - 每个组可以指定只展示特定的算法
5. 全局统一配色方案 - 不同组的 legend 保持一致
6. 学术风格图表：实线、配色专业、95%置信区间

数据格式: data/nsga3/results/*.json

用法:
    python plot_nsga3_results.py
    python plot_nsga3_results.py --data-dir ./data/nsga3/results -o ./figs
    python plot_nsga3_results.py --metric total_time  # 绘制总时间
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from exp_design.utils import (
    set_plot_style,
    remove_outliers_iqr,
    create_academic_palette,
    create_academic_markers,
)


# ============================================================================
# 1. 算法名称映射配置
# ============================================================================
ALGO_DISPLAY_MAP = {
    # 三个主要算法 (带 device 后缀的 full_key 映射，确保一致性)
    "tensor_hype_cuda": "Tensor-HypE",
    "tensor_moead_cuda": "Tensor-MOEA/D",
    "tensor_nsga3_cuda": "Tensor-NSGA-III",
    # 保留旧映射以备后用
    "nsga3_cuda": "PlatEMO-NSGA-III_GPU",
    "nsga3_cpu": "PlatEMO-NSGA-III_CPU",
    "pymoo_nsga3_cpu": "pymoo-NSGA-III_CPU",
    "tensor_nsga3_full_cuda": "TensorNSGA-III-C_GPU",
    "tensor_nsga3_full_cpu": "TensorNSGA-III-C_CPU",
}

AUTO_NAME_CONFIG = {
    "algo_base_map": {
        "tensor_hype": "Tensor-HypE",
        "tensor_moead": "Tensor-MOEA/D",
        "tensor_nsga3": "Tensor-NSGA-III",
        "pymoo_nsga3": "Pymoo-NSGA-III",
        "nsga3": "NSGA-III",
        "tensor_nsga3_full": "Tensor-NSGA-III-C",
    },
    "device_suffix_map": {
        "cuda": "GPU",
        "cpu": "CPU",
    },
    "suffix_separator": "_",
}


# ============================================================================
# 2. 自定义算法分组配置
# ============================================================================
# 三个算法统一分组，确保legend一致
CUSTOM_GROUPS = {
    "all_algorithms": {
        "name": "All Algorithms",
        "algorithms": ["Tensor-HypE", "Tensor-MOEA/D", "Tensor-NSGA-III"],
    },
    # 保留旧配置以备后用
    "cpu_group": {
        "name": "CPU Algorithms",
        "algorithms": ["PlatEMO-NSGA-III_CPU", "pymoo-NSGA-III_CPU", "TensorNSGA-III-C_CPU"],
    },
    "gpu_group": {
        "name": "GPU Algorithms",
        "algorithms": ["PlatEMO-NSGA-III_GPU", "TensorNSGA-III_GPU", "TensorNSGA-III-C_GPU"],
    },
}


def get_display_name(algorithm: str, device: str) -> str:
    """获取算法的显示名称"""
    full_key = f"{algorithm}_{device}"
    if full_key in ALGO_DISPLAY_MAP:
        return ALGO_DISPLAY_MAP[full_key]
    
    if algorithm in ALGO_DISPLAY_MAP:
        base_name = ALGO_DISPLAY_MAP[algorithm]
    else:
        base_name = AUTO_NAME_CONFIG["algo_base_map"].get(
            algorithm, 
            algorithm.replace('_', '-').title()
        )
    
    device_suffix = AUTO_NAME_CONFIG["device_suffix_map"].get(device, device.upper())
    separator = AUTO_NAME_CONFIG["suffix_separator"]
    return f"{base_name}{separator}{device_suffix}"


# ============================================================================
# 3. 文件名解析和数据加载
# ============================================================================
def parse_filename(filename: str) -> dict | None:
    """从文件名解析实验参数"""
    if not filename.endswith('.json'):
        return None
    
    parts = filename.replace('.json', '').split('_')
    
    try:
        m_idx = next(i for i, p in enumerate(parts) if p.startswith('M') and p[1:].isdigit())
        d_idx = next(i for i, p in enumerate(parts) if p.startswith('D') and p[1:].isdigit())
        p_idx = next(i for i, p in enumerate(parts) if p.startswith('P') and p[1:].isdigit())
        g_idx = next(i for i, p in enumerate(parts) if p.startswith('G') and p[1:].isdigit())
        
        problem = parts[m_idx - 1] if m_idx > 0 else "Unknown"
        algo_parts = parts[:m_idx - 1]
        algorithm = '_'.join(algo_parts) if algo_parts else "unknown"
        
        return {
            'algorithm': algorithm,
            'problem': problem,
            'n_obj': int(parts[m_idx][1:]),
            'n_var': int(parts[d_idx][1:]),
            'pop_size': int(parts[p_idx][1:]),
            'device': parts[g_idx + 1] if g_idx + 1 < len(parts) else 'unknown',
        }
    except (IndexError, ValueError, StopIteration):
        return None


def load_config_data(data_dir: Path, metric: str = 'gen_time') -> pd.DataFrame:
    """加载所有配置文件"""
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
        if not runs:
            continue
        
        if metric == 'gen_time':
            all_gen_times = []
            for run in runs:
                gen_times = run.get('gen_times', [])
                if len(gen_times) > 5:
                    all_gen_times.extend(gen_times[5:])
            
            if not all_gen_times:
                continue
            
            n_original = len(all_gen_times)
            filtered_values = remove_outliers_iqr(all_gen_times) if n_original >= 4 else all_gen_times
            n_filtered = len(filtered_values)
            
            if not filtered_values:
                continue
            
            mean_val = np.mean(filtered_values)
            std_val = np.std(filtered_values, ddof=1) if n_filtered > 1 else 0
            ci_95 = stats.t.ppf(0.975, n_filtered - 1) * std_val / np.sqrt(n_filtered) if n_filtered > 1 else 0
        
        elif metric == 'total_time':
            run_times = [run.get('time', 0) for run in runs if run.get('time', 0) > 0]
            
            if not run_times:
                continue
            
            n_original = len(run_times)
            filtered_values = remove_outliers_iqr(run_times) if n_original >= 4 else run_times
            n_filtered = len(filtered_values)
            
            if not filtered_values:
                continue
            
            mean_val = np.mean(filtered_values)
            std_val = np.std(filtered_values, ddof=1) if n_filtered > 1 else 0
            ci_95 = stats.t.ppf(0.975, n_filtered - 1) * std_val / np.sqrt(n_filtered) if n_filtered > 1 else 0
        
        results.append({
            'algorithm': params['algorithm'],
            'display_name': display_name,
            'problem': params['problem'],
            'n_obj': params['n_obj'],
            'n_var': params['n_var'],
            'pop_size': params['pop_size'],
            'device': params['device'],
            'mean': mean_val,
            'std': std_val,
            'ci_95': ci_95,
        })
    
    if not results:
        raise ValueError(f"No valid {metric} data found")
    
    return pd.DataFrame(results)


# ============================================================================
# 4. 绘图函数
# ============================================================================
def create_group_key(row: pd.Series, group_dims: list[str]) -> str:
    """根据分组维度创建组键"""
    parts = []
    for dim in group_dims:
        if dim in row:
            val = row[dim]
            if dim == 'n_obj':
                parts.append(f"M{val}")
            elif dim == 'n_var':
                parts.append(f"D{val}")
            else:
                parts.append(str(val))
    return "_".join(parts)


def plot_group(df: pd.DataFrame, metric: str, output_dir: Path,
               palette: dict, markers: dict, figsize: tuple,
               group_config: dict | None = None):
    """绘制一个组的图表和legend"""
    set_plot_style()
    
    # 过滤算法
    if group_config is not None:
        algo_list = group_config.get("algorithms", [])
        if "*" not in algo_list:
            df = df[df['display_name'].isin(algo_list)].copy()
        group_suffix = group_config.get("name", "custom").replace(" ", "_").lower()
    else:
        group_suffix = None
    
    if df.empty:
        return
    
    # 获取该组的所有算法（用于绘制legend）
    group_algos = sorted(df['display_name'].unique())
    
    # 默认分组维度
    group_dims = ['problem', 'n_obj', 'n_var']
    available_dims = [d for d in group_dims if d in df.columns]
    if not available_dims:
        return
    
    configs = df[available_dims].drop_duplicates().sort_values(available_dims)
    
    ylabel = '每代运行时间（秒）' if metric == 'gen_time' else '总运行时间（秒）'
    metric_name = 'gen_time' if metric == 'gen_time' else 'total_time'
    
    # 绘制每个配置的图表
    for _, config in configs.iterrows():
        mask = pd.Series(True, index=df.index)
        for dim in available_dims:
            mask = mask & (df[dim] == config[dim])
        
        df_config = df[mask].copy()
        if df_config.empty:
            continue
        
        group_key = create_group_key(config, available_dims)
        filename = f'{metric_name}_{group_key}_{group_suffix}.svg' if group_suffix else f'{metric_name}_{group_key}.svg'
        
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        for algo in sorted(df_config['display_name'].unique()):
            df_algo = df_config[df_config['display_name'] == algo].sort_values('pop_size')
            
            color = palette.get(algo, 'gray')
            marker = markers.get(algo, 'o')
            
            ax.plot(df_algo['pop_size'], df_algo['mean'],
                   label=algo, color=color,
                   linestyle='-', linewidth=4, marker=marker, markersize=9, 
                   markerfacecolor=color, markeredgecolor='white', markeredgewidth=1.2,
                   alpha=0.75)
            
            if 'ci_95' in df_algo.columns and not df_algo['ci_95'].isna().all():
                ax.fill_between(df_algo['pop_size'],
                               df_algo['mean'] - df_algo['ci_95'],
                               df_algo['mean'] + df_algo['ci_95'],
                               color=color, alpha=0.15)
        
        # 设置坐标轴
        ax.set_xlabel('种群规模', fontsize=24)
        ax.set_ylabel(ylabel, fontsize=24)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # 设置 X 轴刻度为实际的 pop_size 值
        pop_sizes = sorted(df_config['pop_size'].unique())
        ax.set_xticks(pop_sizes)
        ax.set_xticklabels([str(p) for p in pop_sizes], rotation=45, ha='right')
        
        plt.tight_layout()
        
        output_path = output_dir / filename
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close()
    
    # 绘制该组的legend（列数等于算法数量，即单行显示）
    legend_filename = f'{metric_name}_legend_{group_suffix}.svg' if group_suffix else f'{metric_name}_legend.svg'
    plot_legend(group_algos, palette, markers, output_dir,
                filename=legend_filename, ncols=len(group_algos))


def plot_legend(algorithms: list, palette: dict, markers: dict, output_dir: Path,
                filename: str = 'legend.svg', ncols: int = 3):
    """绘制图例"""
    legend_elements = []
    for algo in sorted(algorithms):
        color = palette.get(algo, 'gray')
        marker = markers.get(algo, 'o')
        legend_elements.append(
            plt.Line2D([0], [0], color=color,
                      label=algo, linewidth=4, linestyle='-',
                      marker=marker, markersize=9, 
                      markerfacecolor=color, markeredgecolor='white', markeredgewidth=1.2)
        )
    
    n_algos = len(algorithms)
    n_rows = (n_algos + ncols - 1) // ncols
    width = max(1.5 * ncols, 4.0)
    height = max(0.4 * n_rows, 0.5)
    
    fig, ax = plt.subplots(figsize=(width, height))
    ax.axis('off')
    
    legend = ax.legend(handles=legend_elements, loc='center',
                      ncol=ncols, frameon=False, fontsize=10,
                      columnspacing=1.5, handletextpad=0.5)
    
    output_path = output_dir / filename
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                pad_inches=0.01, facecolor='white', edgecolor='none')
    print(f"Saved: {output_path}")
    plt.close()


def generate_summary(df: pd.DataFrame, output_dir: Path, suffix: str = ""):
    """生成汇总表格"""
    pivot = df.pivot_table(
        index='display_name',
        columns=['problem', 'n_obj', 'n_var', 'pop_size'],
        values='mean',
        aggfunc='first'
    )
    
    filename = f'summary_{suffix}.csv' if suffix else 'summary.csv'
    output_path = output_dir / filename
    pivot.to_csv(output_path)
    print(f"Saved: {output_path}")


# ============================================================================
# 5. 主函数
# ============================================================================
def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Visualize NSGA3 comparison results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python plot_nsga3_results.py
  python plot_nsga3_results.py --data-dir ./data/nsga3/results -o ./figs
  python plot_nsga3_results.py --metric total_time
        """
    )
    parser.add_argument('--data-dir', type=str,
                       default=str(PROJECT_ROOT / 'data/nsga3-metric/results'),
                       help='Path to experiment result directory')
    parser.add_argument('--output', '-o', type=str,
                       default=str(PROJECT_ROOT / 'data/nsga3-metric/figs'),
                       help='Output directory for figures')
    parser.add_argument('--metric', type=str, default='gen_time',
                       choices=['gen_time', 'total_time'],
                       help='Metric to plot (default: gen_time)')
    parser.add_argument('--figsize', type=float, nargs=2, default=[8, 6],
                       help='Figure size: width height')
    parser.add_argument('--legend-cols', type=int, default=3,
                       help='Number of columns in legend')
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not data_dir.exists():
        print(f"Error: Data directory not found: {data_dir}")
        sys.exit(1)
    
    print(f"Loading {args.metric} data from: {data_dir}")
    
    try:
        df = load_config_data(data_dir, metric=args.metric)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    all_algorithms = sorted(df['display_name'].unique())
    print(f"Loaded {len(df)} configurations:")
    print(f"  Algorithms: {all_algorithms}")
    print(f"  Problems: {df['problem'].unique().tolist()}")
    print(f"  Objectives: {sorted(df['n_obj'].unique())}")
    print(f"  Variables: {sorted(df['n_var'].unique())}")
    
    # 创建输出目录
    groups_dir = output_dir / 'groups'
    groups_dir.mkdir(parents=True, exist_ok=True)
    legends_dir = output_dir / 'legends'
    legends_dir.mkdir(parents=True, exist_ok=True)
    
    # 确定需要使用的所有算法（用于全局配色）
    if CUSTOM_GROUPS:
        # 收集所有组中涉及的算法
        all_group_algos = set()
        for group_config in CUSTOM_GROUPS.values():
            algos = group_config.get("algorithms", [])
            if "*" in algos:
                all_group_algos.update(all_algorithms)
            else:
                all_group_algos.update(algos)
        # 只保留数据中存在的算法
        algo_for_palette = sorted([a for a in all_group_algos if a in all_algorithms])
        if not algo_for_palette:
            algo_for_palette = all_algorithms
    else:
        algo_for_palette = all_algorithms
        print("\nWarning: CUSTOM_GROUPS is empty")
        print("Available algorithms (add to CUSTOM_GROUPS to use):")
        for algo in all_algorithms:
            print(f"  - {algo}")
    
    # 全局统一创建配色方案（保证所有组颜色一致）
    print(f"\nUsing global palette for algorithms: {algo_for_palette}")
    global_palette = create_academic_palette(algo_for_palette)
    global_markers = create_academic_markers(algo_for_palette)
    
    # 绘制完整 legend（所有算法）- 三种列数版本
    print("\nGenerating full legends...")
    legend_configs = [
        (6, f'{args.metric}_legend_full_6col.svg'),
        (1, f'{args.metric}_legend_full_1col.svg'),
        (3, f'{args.metric}_legend_full_3col.svg'),
    ]
    for ncols, filename in legend_configs:
        plot_legend(algo_for_palette, global_palette, global_markers, 
                    legends_dir, filename=filename, ncols=ncols)
    
    # 处理自定义分组
    if CUSTOM_GROUPS:
        print(f"\nProcessing {len(CUSTOM_GROUPS)} custom groups...")
        
        for group_id, group_config in CUSTOM_GROUPS.items():
            group_name = group_config.get('name', group_id)
            print(f"\n  Group: {group_name}")
            
            # 绘制该组的图表和legend（使用全局配色）
            plot_group(df, args.metric, groups_dir, 
                      global_palette, global_markers,
                      figsize=tuple(args.figsize),
                      group_config=group_config)
            
            # 生成该组的汇总表
            group_algos = group_config.get("algorithms", [])
            if "*" not in group_algos:
                df_group = df[df['display_name'].isin(group_algos)]
            else:
                df_group = df
            
            if not df_group.empty:
                suffix = group_name.replace(" ", "_").lower()
                generate_summary(df_group, groups_dir, suffix=suffix)
    else:
        print("\nWarning: CUSTOM_GROUPS is empty, no groups to plot")
    
    print(f"\nAll done!")
    print(f"  Plots saved to: {groups_dir}")
    print(f"  Legends saved to: {legends_dir}")


if __name__ == '__main__':
    main()
