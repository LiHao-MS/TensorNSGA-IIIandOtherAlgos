"""
非支配排序对比实验结果可视化
学术风格图表

数据格式: data/ndsort/results/*.json

用法:
    python plot_ndsort_results.py
    python plot_ndsort_results.py --data-dir ./data/ndsort/results -o ./figs
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到路径（支持从任意目录运行）
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 从公共模块导入
from exp_design.utils import (
    set_plot_style,
    ALGO_PALETTE,
    ALGO_MARKERS,
)

# 扩展配色和标记（NDSort 特定）
NDSORT_ALGO_MAP = {
    'pymoo': 'Pymoo-NDS',
    'platemo': 'PlatEMO-NDS',
    'platemo_cpu': 'PlatEMO-NDS-CPU',
    'platemo_cuda': 'PlatEMO-NDS-GPU',
    'ens_ss': 'ENS-SS',
    'ens_ss_cpu': 'ENS-SS-CPU',
    'ens_ss_cuda': 'ENS-SS-GPU',
    't_ens': 'T-ENS',
    't_ens_cpu': 'T-ENS-CPU',
    't_ens_cuda': 'T-ENS-GPU',
    'evox': 'Evox-NDS',
    'evox_cpu': 'Evox-NDS-CPU',
    'evox_cuda': 'Evox-NDS-GPU',
    'cuda_bisplit': 'CUDA-BiSplit',
    'cuda_tilewise': 'CUDA-TileWise',
}


def parse_filename(filename: str):
    """
    从文件名解析实验参数
    
    文件名格式: {algorithm}_M{n_obj}_N{pop_size}_{device}.json
    """
    parts = filename.replace('.json', '').split('_')
    
    try:
        # 找到 M 和 N 的位置
        m_idx = next(i for i, p in enumerate(parts) if p.startswith('M'))
        n_idx = next(i for i, p in enumerate(parts) if p.startswith('N'))
        device_idx = next(i for i, p in enumerate(parts) if p in ['cpu', 'cuda'])
        
        # 提取算法名（从开始到 M 之前）
        algo_parts = parts[:m_idx]
        algorithm = '_'.join(algo_parts)
        
        n_obj = int(parts[m_idx][1:])  # 去掉 'M' 前缀
        pop_size = int(parts[n_idx][1:])  # 去掉 'N' 前缀
        device = parts[device_idx]
        
        return {
            'algorithm': algorithm,
            'n_obj': n_obj,
            'pop_size': pop_size,
            'device': device,
        }
    except (IndexError, ValueError, StopIteration):
        return None


def load_results(data_dir: Path):
    """加载所有实验结果"""
    data_dir = Path(data_dir)
    
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    results = []
    
    for json_file in sorted(data_dir.glob('*.json')):
        # 解析文件名获取参数
        params = parse_filename(json_file.name)
        if params is None:
            continue
        
        # 读取结果
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        if data.get('status') == 'failed':
            continue
        
        # 构建显示名称
        algo_key = params['algorithm']
        if params['device'] == 'cpu' and algo_key not in ['pymoo', 'cuda_bisplit', 'cuda_tilewise']:
            algo_key = f"{algo_key}_cpu"
        elif params['device'] == 'cuda' and algo_key not in ['pymoo', 'cuda_bisplit', 'cuda_tilewise']:
            algo_key = f"{algo_key}_cuda"
        
        display_name = NDSORT_ALGO_MAP.get(algo_key, algo_key)
        
        results.append({
            'algorithm': params['algorithm'],
            'device': params['device'],
            'n_obj': params['n_obj'],
            'pop_size': params['pop_size'],
            'display_name': display_name,
            'time_mean_ms': data.get('time_mean_ms', np.nan),
            'time_std_ms': data.get('time_std_ms', np.nan),
            'time_median_ms': data.get('time_median_ms', np.nan),
        })
    
    if not results:
        raise ValueError("No valid results found")
    
    return pd.DataFrame(results)


def plot_time_vs_popsize(df, output_dir: Path):
    """绘制运行时间随种群规模变化的图表"""
    set_plot_style()
    
    n_objs = sorted(df['n_obj'].unique())
    n_plots = len(n_objs)
    
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5), sharey=False)
    if n_plots == 1:
        axes = [axes]
    
    for idx, n_obj in enumerate(n_objs):
        ax = axes[idx]
        df_obj = df[df['n_obj'] == n_obj].sort_values('pop_size')
        
        for algo in sorted(df_obj['display_name'].unique()):
            df_algo = df_obj[df_obj['display_name'] == algo]
            color = ALGO_PALETTE.get(algo, 'gray')
            marker = ALGO_MARKERS.get(algo, 'o')
            
            ax.plot(df_algo['pop_size'], df_algo['time_mean_ms'], 
                   marker=marker, label=algo, color=color,
                   markersize=8, linewidth=2)
            
            # 添加误差线（如果std不太大）
            if not df_algo['time_std_ms'].isna().all():
                ax.fill_between(df_algo['pop_size'], 
                               df_algo['time_mean_ms'] - df_algo['time_std_ms'],
                               df_algo['time_mean_ms'] + df_algo['time_std_ms'],
                               alpha=0.2, color=color)
        
        ax.set_xlabel('Population Size')
        ax.set_ylabel('Time (ms)')
        ax.set_title(f'M={n_obj} Objectives')
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left', framealpha=0.9)
    
    plt.tight_layout()
    output_path = output_dir / 'time_vs_popsize.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_speedup(df, output_dir: Path, baseline: str = 'platemo'):
    """绘制加速比图表（相对于 baseline）"""
    set_plot_style()
    
    # 获取 baseline 的显示名称
    baseline_display = NDSORT_ALGO_MAP.get(baseline, baseline)
    if baseline == 'platemo':
        # 尝试匹配 PlaEMO-NDS-GPU 或 PlaEMO-NDS
        baseline_display = 'PlatEMO-NDS-GPU'
    
    n_objs = sorted(df['n_obj'].unique())
    n_plots = len(n_objs)
    
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5), sharey=False)
    if n_plots == 1:
        axes = [axes]
    
    for idx, n_obj in enumerate(n_objs):
        ax = axes[idx]
        df_obj = df[df['n_obj'] == n_obj].sort_values('pop_size')
        
        # 获取 baseline 时间
        baseline_df = df_obj[df_obj['display_name'] == baseline_display]
        if baseline_df.empty:
            # 尝试其他 baseline 名称
            baseline_alt = NDSORT_ALGO_MAP.get(baseline, baseline)
            baseline_df = df_obj[df_obj['display_name'] == baseline_alt]
            if baseline_df.empty:
                print(f"Warning: No baseline data for M={n_obj}")
                continue
        
        baseline_times = dict(zip(baseline_df['pop_size'], baseline_df['time_mean_ms']))
        
        for algo in sorted(df_obj['display_name'].unique()):
            if algo == baseline_display:
                continue
            
            df_algo = df_obj[df_obj['display_name'] == algo]
            speedups = []
            pop_sizes = []
            
            for _, row in df_algo.iterrows():
                pop = row['pop_size']
                if pop in baseline_times and baseline_times[pop] > 0:
                    speedup = baseline_times[pop] / row['time_mean_ms']
                    speedups.append(speedup)
                    pop_sizes.append(pop)
            
            if speedups:
                color = ALGO_PALETTE.get(algo, 'gray')
                marker = ALGO_MARKERS.get(algo, 'o')
                ax.plot(pop_sizes, speedups, marker=marker, label=algo, 
                       color=color, markersize=8, linewidth=2)
        
        ax.axhline(y=1, color='gray', linestyle='--', linewidth=1, alpha=0.5)
        ax.set_xlabel('Population Size')
        ax.set_ylabel(f'Speedup (vs {baseline_display})')
        ax.set_title(f'M={n_obj} Objectives')
        ax.set_xscale('log', base=2)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left', framealpha=0.9)
    
    plt.tight_layout()
    output_path = output_dir / 'speedup.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def generate_summary_table(df, output_dir: Path):
    """生成汇总表格（CSV格式）"""
    # 透视表：行=算法，列=(目标数, 种群规模)，值=平均时间
    pivot = df.pivot_table(
        index='display_name',
        columns=['n_obj', 'pop_size'],
        values='time_mean_ms',
        aggfunc='first'
    )
    
    output_path = output_dir / 'summary_table.csv'
    pivot.to_csv(output_path)
    print(f"Saved: {output_path}")
    
    return pivot


# 项目根目录（用于默认路径）
PROJECT_ROOT = Path(__file__).parent.parent.parent


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Visualize non-dominated sorting comparison results'
    )
    parser.add_argument('--data-dir', type=str, default=str(PROJECT_ROOT / 'data/ndsort/results'),
                       help='Path to experiment result directory (default: data/ndsort/results)')
    parser.add_argument('--output', '-o', type=str, default=str(PROJECT_ROOT / 'data/ndsort/fig'),
                       help='Output directory for figures (default: data/ndsort)')
    parser.add_argument('--baseline', '-b', type=str, default='platemo',
                       help='Baseline algorithm for speedup calculation (default: platemo)')
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not data_dir.exists():
        print(f"Error: Data directory not found: {data_dir}")
        sys.exit(1)
    
    print(f"Loading results from: {data_dir}")
    df = load_results(data_dir)
    
    print(f"\nLoaded {len(df)} results:")
    print(f"  Algorithms: {df['display_name'].unique()}")
    print(f"  Objectives: {sorted(df['n_obj'].unique())}")
    print(f"  Pop sizes: {sorted(df['pop_size'].unique())}")
    
    print(f"\nGenerating plots in: {output_dir}")
    
    # 生成图表
    plot_time_vs_popsize(df, output_dir)
    
    # 如果有 baseline 数据，生成加速比图
    baseline_display = NDSORT_ALGO_MAP.get(args.baseline, args.baseline)
    if args.baseline == 'platemo':
        baseline_display = 'PlatEMO-NDS-GPU'
    
    if baseline_display in df['display_name'].values:
        plot_speedup(df, output_dir, args.baseline)
    else:
        print(f"Warning: Baseline '{baseline_display}' not found, skipping speedup plot")
    
    # 生成汇总表
    generate_summary_table(df, output_dir)
    
    print(f"\nAll done!")


if __name__ == '__main__':
    main()
