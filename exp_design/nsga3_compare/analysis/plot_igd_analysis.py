"""
Tensor-NSGA-III GPU 版本 IGD 分析可视化（支持多算法对比）
======================================================

功能：
1. 支持多算法对比（tensor_nsga3, tensor_moead, tensor_hype 等）
2. 按 run_idx 分组：相同 run_idx 的 9 个 pop_size 构成一组，
   只要该组有一个最终 metric < 0.1，保留整组
3. 按 pop_size 聚合：对每个 pop_size 的所有 runs 求均值和 95% 置信区间
4. 支持种群规模筛选：默认只绘制标准种群规模，支持自定义

两种处理方式都绘制：
- 图1：不同种群规模下，IGD 随代数的变化曲线（按算法分色）
- 图2：不同迭代次数下，IGD 随种群规模的变化曲线（按算法分色）

用法：
    python plot_igd_analysis.py
    python plot_igd_analysis.py --problems LSMOP5 --n-objs 9 --n-var 500
    python plot_igd_analysis.py --problems DTLZ2 DTLZ3 --n-objs 3 5 7
    python plot_igd_analysis.py --output ./figs/igd_analysis
    python plot_igd_analysis.py --pop-sizes 4000 5000 6000 6400 7000 8000
    python plot_igd_analysis.py --pop-sizes all  # 绘制所有可用的种群规模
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import argparse

from plot_nsga3_results import parse_filename, set_plot_style, get_display_name
from exp_design.utils import create_academic_palette, create_academic_markers, remove_outliers_iqr
import matplotlib.patches as mpatches


# 默认种群规模列表
DEFAULT_POP_SIZES = [50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]
CUSTOM_POP_SIZES = [3200, 4000, 5000, 6000, 6400, 7000, 8000, 9000, 10000, 11000, 12000, 12800]

# 可用的marker形状列表（循环使用）
MARKER_CYCLE = ['o', 's', '^', 'D', 'v', 'p', 'h', '<', '>', '*', 'X', 'd']

# ============================================================================
# 1. 数据加载
# ============================================================================

def load_metric_data(data_dir: Path, metric: str = 'igd',
                     problems: list = None, n_objs: list = None, n_var: int = None,
                     pop_sizes: list = None, algorithms: list = None) -> pd.DataFrame:
    """
    加载所有算法的指标历史数据
    
    Args:
        problems: 问题名称列表，如 ['DTLZ2', 'DTLZ3']，None 表示不过滤
        n_objs: 目标数列表，如 [3, 5, 7]，None 表示不过滤
        n_var: 变量数，None 表示不过滤
        pop_sizes: 种群规模列表，'all' 表示不过滤，None 使用默认值
        algorithms: 算法名称列表，如 ['nsga3', 'moead', 'hype']，None 表示不过滤
    
    Returns:
        DataFrame，每行包含一个配置的一次运行的指标历史
    """
    data_dir = Path(data_dir)
    
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    results = []
    
    for json_file in sorted(data_dir.glob('*.json')):
        filename = json_file.name
        
        params = parse_filename(filename)
        if params is None:
            continue
        
        # 过滤条件
        if problems is not None and problems != ['all'] and params['problem'] not in problems:
            continue
        if n_objs is not None and n_objs != ['all'] and params['n_obj'] not in n_objs:
            continue
        if n_var and params['n_var'] != n_var:
            continue
        if algorithms is not None and algorithms != ['all'] and params['algorithm'] not in algorithms:
            continue
        
        # 种群规模过滤
        if pop_sizes is not None and pop_sizes != 'all':
            if params['pop_size'] not in pop_sizes:
                continue
        
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError):
            continue
        
        if data.get('status') == 'failed':
            continue
        
        n_gen = params.get('n_gen', data.get('n_gen', 100))
        display_name = get_display_name(params['algorithm'], params['device'])
        
        runs = data.get('runs', [])
        for run_idx, run in enumerate(runs):
            metric_key = f'{metric}_history'
            metric_history = run.get(metric_key, [])
            if metric_history:
                results.append({
                    'algorithm': params['algorithm'],
                    'display_name': display_name,
                    'problem': params['problem'],
                    'n_obj': params['n_obj'],
                    'n_var': params['n_var'],
                    'pop_size': params['pop_size'],
                    'n_gen': n_gen,
                    'run_idx': run_idx,
                    'metric_history': metric_history,
                    'device': params['device'],
                })
    
    if not results:
        raise ValueError("No valid IGD data found")
    
    return pd.DataFrame(results)


def expand_metric_data(df: pd.DataFrame) -> pd.DataFrame:
    """展开指标数据，每行是一个 (algorithm, pop_size, generation, run_idx) 的指标值"""
    rows = []
    
    for _, row in df.iterrows():
        pop_size = row['pop_size']
        run_idx = row['run_idx']
        display_name = row['display_name']
        
        for gen_idx, metric_value in enumerate(row['metric_history']):
            rows.append({
                'display_name': display_name,
                'pop_size': pop_size,
                'generation': gen_idx,
                'run_idx': run_idx,
                'metric': metric_value,
            })
    
    return pd.DataFrame(rows)


def get_valid_run_indices(df_expanded: pd.DataFrame, threshold: float = 0.1) -> set:
    """
    获取有效的 run_idx：只要该 run_idx 在所有 (display_name, pop_size) 中
    至少有一个的最终 metric < threshold，则该 run_idx 有效
    
    Returns:
        有效的 run_idx 集合
    """
    # 找到每个 (display_name, pop_size, run_idx) 的最后一个 metric 值
    last_metrics = df_expanded.groupby(['display_name', 'pop_size', 'run_idx'])['metric'].last().reset_index()
    
    # 找到每个 run_idx 的最小最后 metric 值（跨所有 display_name 和 pop_size）
    min_final_by_run = last_metrics.groupby('run_idx')['metric'].min().reset_index()
    
    # 返回至少有一个满足条件的 run_idx
    valid_runs = set(min_final_by_run[min_final_by_run['metric'] < threshold]['run_idx'])
    
    n_total_runs = df_expanded['run_idx'].nunique()
    n_kept_runs = len(valid_runs)
    
    print(f"  Valid runs: {n_kept_runs}/{n_total_runs} (runs with any final metric < {threshold})")
    
    return valid_runs


def compute_mean_and_ci(df: pd.DataFrame, confidence: float = 0.95, 
                        remove_outliers: bool = True) -> pd.DataFrame:
    """
    按 display_name, pop_size 和 generation 计算均值和 95% 置信区间
    
    Args:
        df: 展开后的 DataFrame
        confidence: 置信水平（默认 0.95）
        remove_outliers: 是否对每个 (algo, pop_size, gen) 组合使用 IQR 去离群值（默认 True）
    
    Returns:
        DataFrame with mean, std, ci_lower, ci_upper, count_original, count_filtered
    """
    from scipy import stats as scipy_stats
    
    results = []
    
    # 按 display_name, pop_size 和 generation 分组
    grouped = df.groupby(['display_name', 'pop_size', 'generation'])
    
    for (display_name, pop_size, generation), group in grouped:
        values = group['metric'].values
        count_original = len(values)
        
        # 第二层：逐点去离群（可选）
        if remove_outliers and count_original >= 4:
            filtered_values = remove_outliers_iqr(values.tolist())
        else:
            filtered_values = values.tolist()
        
        count_filtered = len(filtered_values)
        
        if not filtered_values:
            continue
        
        mean_val = np.mean(filtered_values)
        std_val = np.std(filtered_values, ddof=1) if count_filtered > 1 else 0
        
        # 计算 95% 置信区间
        if count_filtered > 1:
            t_value = scipy_stats.t.ppf((1 + confidence) / 2, count_filtered - 1)
            ci_lower = mean_val - t_value * std_val / np.sqrt(count_filtered)
            ci_upper = mean_val + t_value * std_val / np.sqrt(count_filtered)
        else:
            ci_lower = ci_upper = mean_val
        
        results.append({
            'display_name': display_name,
            'pop_size': pop_size,
            'generation': generation,
            'mean': mean_val,
            'std': std_val,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'count_original': count_original,
            'count_filtered': count_filtered,
        })
    
    return pd.DataFrame(results)


# ============================================================================
# 2. 绘图函数
# ============================================================================

def plot_legend(algorithms: list, palette: dict, markers: dict, output_dir: Path,
                filename: str = 'legend.svg', ncols: int = 3):
    """绘制独立的图例（算法对比用）"""
    set_plot_style()
    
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
    print(f"Saved legend: {output_path}")
    plt.close()


def plot_popsize_legend(pop_sizes: list, output_dir: Path, config_name: str, metric: str):
    """绘制种群规模（pop size）的独立图例，输出1行和2行版本，带不同marker形状"""
    set_plot_style()
    
    n_pops = len(pop_sizes)
    pop_cmap = plt.get_cmap('plasma')
    pop_colors = [pop_cmap(i / (n_pops - 1)) if n_pops > 1 else pop_cmap(0.5) for i in range(n_pops)]
    
    # 为每个pop_size分配不同形状
    legend_elements = []
    for i, pop_size in enumerate(pop_sizes):
        color = pop_colors[i]
        marker = MARKER_CYCLE[i % len(MARKER_CYCLE)]
        legend_elements.append(
            plt.Line2D([0], [0], color=color,
                      label=f'种群规模={pop_size}', linewidth=2.5, linestyle='-',
                      marker=marker, markersize=7, markerfacecolor=color, markeredgecolor='white')
        )
    
    # 输出版本1: 单行（所有元素一行）
    ncols_1row = n_pops
    width_1row = max(1.0 * ncols_1row, 6.0)
    height_1row = 0.6
    
    fig, ax = plt.subplots(figsize=(width_1row, height_1row))
    ax.axis('off')
    ax.legend(handles=legend_elements, loc='center',
              ncol=ncols_1row, frameon=False, fontsize=11,
              columnspacing=1.2, handletextpad=0.4)
    
    output_path = output_dir / f'{config_name}_{metric}_legend_popsize_1row.svg'
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                pad_inches=0.02, facecolor='white', edgecolor='none')
    print(f"Saved popsize legend (1 row): {output_path}")
    plt.close()
    
    # 输出版本2: 双行
    ncols_2row = (n_pops + 1) // 2
    width_2row = max(1.0 * ncols_2row, 4.0)
    height_2row = 1.0
    
    fig, ax = plt.subplots(figsize=(width_2row, height_2row))
    ax.axis('off')
    ax.legend(handles=legend_elements, loc='center',
              ncol=ncols_2row, frameon=False, fontsize=11,
              columnspacing=1.2, handletextpad=0.4)
    
    output_path = output_dir / f'{config_name}_{metric}_legend_popsize_2row.svg'
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                pad_inches=0.02, facecolor='white', edgecolor='none')
    print(f"Saved popsize legend (2 rows): {output_path}")
    plt.close()


def plot_generation_legend(generations: list, output_dir: Path, config_name: str, metric: str):
    """绘制迭代次数（generation）的独立图例，输出1行和2行版本，带不同marker形状"""
    set_plot_style()
    
    n_gens = len(generations)
    gen_cmap = plt.get_cmap('viridis')
    gen_colors = [gen_cmap(i / (n_gens - 1)) if n_gens > 1 else gen_cmap(0.5) for i in range(n_gens)]
    
    # 为每个generation分配不同形状
    legend_elements = []
    for i, gen in enumerate(generations):
        color = gen_colors[i]
        marker = MARKER_CYCLE[i % len(MARKER_CYCLE)]
        legend_elements.append(
            plt.Line2D([0], [0], color=color,
                      label=f'迭代次数={gen}', linewidth=2.5, linestyle='-',
                      marker=marker, markersize=7, markerfacecolor=color, markeredgecolor='white')
        )
    
    # 输出版本1: 单行
    ncols_1row = n_gens
    width_1row = max(1.0 * ncols_1row, 6.0)
    height_1row = 0.6
    
    fig, ax = plt.subplots(figsize=(width_1row, height_1row))
    ax.axis('off')
    ax.legend(handles=legend_elements, loc='center',
              ncol=ncols_1row, frameon=False, fontsize=11,
              columnspacing=1.2, handletextpad=0.4)
    
    output_path = output_dir / f'{config_name}_{metric}_legend_generation_1row.svg'
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                pad_inches=0.02, facecolor='white', edgecolor='none')
    print(f"Saved generation legend (1 row): {output_path}")
    plt.close()
    
    # 输出版本2: 双行
    ncols_2row = (n_gens + 1) // 2
    width_2row = max(1.0 * ncols_2row, 4.0)
    height_2row = 1.0
    
    fig, ax = plt.subplots(figsize=(width_2row, height_2row))
    ax.axis('off')
    ax.legend(handles=legend_elements, loc='center',
              ncol=ncols_2row, frameon=False, fontsize=11,
              columnspacing=1.2, handletextpad=0.4)
    
    output_path = output_dir / f'{config_name}_{metric}_legend_generation_2row.svg'
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                pad_inches=0.02, facecolor='white', edgecolor='none')
    print(f"Saved generation legend (2 rows): {output_path}")
    plt.close()


def plot_runs_generation_curves(df_expanded: pd.DataFrame, output_dir: Path,
                                 config_name: str, valid_runs: set,
                                 palette: dict, markers: dict,
                                 metric: str = 'igd', figsize: tuple = (10, 6)):
    """
    方式1：每个 (run, algorithm) 一张图，不同 pop_size 作为曲线
    只绘制有效的 runs，每个算法单独出图
    """
    set_plot_style()
    
    df_filtered = df_expanded[df_expanded['run_idx'].isin(valid_runs)].copy()
    
    run_indices = sorted(df_filtered['run_idx'].unique())
    algorithms = sorted(df_filtered['display_name'].unique())
    pop_sizes = sorted(df_filtered['pop_size'].unique())
    
    # 为每个 pop_size 创建一个颜色渐变
    n_pops = len(pop_sizes)
    pop_cmap = plt.get_cmap('plasma')
    pop_colors = [pop_cmap(i / (n_pops - 1)) if n_pops > 1 else pop_cmap(0.5) for i in range(n_pops)]
    
    for run_idx in run_indices:
        for algo in algorithms:
            fig, ax = plt.subplots(1, 1, figsize=figsize)
            
            df_run_algo = df_filtered[
                (df_filtered['run_idx'] == run_idx) & 
                (df_filtered['display_name'] == algo)
            ]
            
            for i, pop_size in enumerate(pop_sizes):
                df_pop = df_run_algo[df_run_algo['pop_size'] == pop_size].sort_values('generation')
                
                if df_pop.empty:
                    continue
                
                color = pop_colors[i]
                
                ax.plot(df_pop['generation'], df_pop['metric'],
                       label=f'种群规模={pop_size}',
                       color=color,
                       linestyle='-', linewidth=2,
                       alpha=0.85)
            
            ax.set_xlabel('迭代次数', fontsize=12)
            ax.set_ylabel(metric.upper(), fontsize=12)
            ax.set_yscale('log')
            ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
            # 移除图例和标题
            
            plt.tight_layout()
            
            # 文件名中包含算法名，便于区分
            safe_algo_name = algo.replace(' ', '_').replace('-', '_').replace('/', '_')
            output_path = output_dir / f'{config_name}_{safe_algo_name}_run_{run_idx}_vs_generation.svg'
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {output_path}")
            plt.close()


def plot_runs_popsize_curves(df_expanded: pd.DataFrame, output_dir: Path,
                              config_name: str, valid_runs: set,
                              palette: dict, markers: dict,
                              metric: str = 'igd', figsize: tuple = (10, 6)):
    """
    方式1：每个 (run, algorithm) 一张图，不同 generation 作为曲线
    只绘制有效的 runs，每个算法单独出图
    """
    set_plot_style()
    
    df_filtered = df_expanded[df_expanded['run_idx'].isin(valid_runs)].copy()
    
    # 指定的迭代次数
    selected_gens = [50, 100, 200, 400, 800, 1600, 2000]
    
    all_generations = sorted(df_filtered['generation'].unique())
    max_gen = max(all_generations) + 1 if all_generations else 0
    selected_gens = [g for g in selected_gens if g <= max_gen]
    
    if not selected_gens:
        return
    
    algorithms = sorted(df_filtered['display_name'].unique())
    
    # 为每个 generation 创建颜色渐变
    n_gens = len(selected_gens)
    gen_cmap = plt.get_cmap('viridis')
    gen_colors = [gen_cmap(i / (n_gens - 1)) if n_gens > 1 else gen_cmap(0.5) for i in range(n_gens)]
    
    run_indices = sorted(df_filtered['run_idx'].unique())
    
    for run_idx in run_indices:
        for algo in algorithms:
            fig, ax = plt.subplots(1, 1, figsize=figsize)
            
            df_run_algo = df_filtered[
                (df_filtered['run_idx'] == run_idx) & 
                (df_filtered['display_name'] == algo)
            ]
            
            for i, gen in enumerate(selected_gens):
                df_gen = df_run_algo[df_run_algo['generation'] == gen - 1].sort_values('pop_size')
                
                if df_gen.empty:
                    continue
                
                color = gen_colors[i]
                
                ax.plot(df_gen['pop_size'], df_gen['metric'],
                       label=f'迭代次数={gen}',
                       color=color,
                       linestyle='-', linewidth=2,
                       marker='o', markersize=5,
                       alpha=0.85)
            
            ax.set_xlabel('种群规模', fontsize=12)
            ax.set_ylabel(metric.upper(), fontsize=12)
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
            
            pop_sizes = sorted(df_filtered['pop_size'].unique())
            ax.set_xticks(pop_sizes)
            ax.set_xticklabels([str(p) for p in pop_sizes], rotation=45, ha='right')
            
            # 移除图例和标题
            
            plt.tight_layout()
            
            safe_algo_name = algo.replace(' ', '_').replace('-', '_').replace('/', '_')
            output_path = output_dir / f'{config_name}_{safe_algo_name}_run_{run_idx}_vs_popsize.svg'
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {output_path}")
            plt.close()


def plot_agg_generation_curves(df_stats: pd.DataFrame, output_dir: Path,
                                config_name: str, palette: dict, markers: dict,
                                metric: str = 'igd', figsize: tuple = (10, 6)):
    """
    方式2：每个算法一张图，不同 pop_size 的均值曲线，带 95% 置信区间阴影
    每个算法单独出图，不拼接
    在特定generation（0, 250, 500...）显示不同形状的marker
    """
    set_plot_style()
    
    algorithms = sorted(df_stats['display_name'].unique())
    pop_sizes = sorted(df_stats['pop_size'].unique())
    n_pops = len(pop_sizes)
    
    pop_cmap = plt.get_cmap('plasma')
    pop_colors = [pop_cmap(i / (n_pops - 1)) if n_pops > 1 else pop_cmap(0.5) for i in range(n_pops)]
    
    # 选择要显示marker的generation索引（每隔250代）
    marker_gen_interval = 250
    
    for algo in algorithms:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        df_algo = df_stats[df_stats['display_name'] == algo]
        
        for i, pop_size in enumerate(pop_sizes):
            df_pop = df_algo[df_algo['pop_size'] == pop_size].sort_values('generation')
            
            if df_pop.empty:
                continue
            
            color = pop_colors[i]
            marker = MARKER_CYCLE[i % len(MARKER_CYCLE)]
            
            # 获取数据
            generations = df_pop['generation'].values
            means = df_pop['mean'].values
            
            # 绘制均值曲线（实线）
            ax.plot(generations, means,
                   color=color,
                   linestyle='-', linewidth=2.5,
                   alpha=0.85)
            
            # 只在特定的generation显示marker（每隔250代）
            marker_indices = [idx for idx, g in enumerate(generations) if g % marker_gen_interval == 0]
            if marker_indices:
                ax.scatter(generations[marker_indices], means[marker_indices],
                          color=color, marker=marker, s=60, zorder=5,
                          edgecolors='white', linewidths=1.2)
            
            # 绘制 95% 置信区间阴影
            ax.fill_between(df_pop['generation'],
                            df_pop['ci_lower'],
                            df_pop['ci_upper'],
                            color=color, alpha=0.2)
        
        ax.set_xlabel('迭代次数', fontsize=13)
        ax.set_ylabel(metric.upper(), fontsize=13)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        # 移除图例和标题
        
        plt.tight_layout()
        
        safe_algo_name = algo.replace(' ', '_').replace('-', '_').replace('/', '_')
        output_path = output_dir / f'{config_name}_{safe_algo_name}_{metric}_mean_vs_generation.svg'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close()
    
    # 为该配置生成 pop size 的独立 legend（1行和2行版本）
    plot_popsize_legend(pop_sizes, output_dir, config_name, metric)


def plot_agg_popsize_curves(df_stats: pd.DataFrame, output_dir: Path,
                            config_name: str, palette: dict, markers: dict,
                            metric: str = 'igd', figsize: tuple = (10, 6)):
    """
    方式2：每个算法一张图，不同 generation 的均值曲线，带 95% 置信区间阴影
    每个算法单独出图，不拼接
    """
    set_plot_style()
    
    selected_gens = [50, 100, 200, 400, 800, 1600, 2000]
    
    all_generations = sorted(df_stats['generation'].unique())
    max_gen = max(all_generations) + 1 if all_generations else 0
    selected_gens = [g for g in selected_gens if g <= max_gen]
    
    if not selected_gens:
        return
    
    algorithms = sorted(df_stats['display_name'].unique())
    n_gens = len(selected_gens)
    
    gen_cmap = plt.get_cmap('viridis')
    gen_colors = [gen_cmap(i / (n_gens - 1)) if n_gens > 1 else gen_cmap(0.5) for i in range(n_gens)]
    
    for algo in algorithms:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        df_algo = df_stats[df_stats['display_name'] == algo]
        
        for i, gen in enumerate(selected_gens):
            df_gen = df_algo[df_algo['generation'] == gen - 1].sort_values('pop_size')
            
            if df_gen.empty:
                continue
            
            color = gen_colors[i]
            
            # 绘制均值曲线，每条线使用不同形状的marker
            marker = MARKER_CYCLE[i % len(MARKER_CYCLE)]
            ax.plot(df_gen['pop_size'], df_gen['mean'],
                   color=color,
                   linestyle='-', linewidth=2.5,
                   marker=marker, markersize=7,
                   markerfacecolor=color, markeredgecolor='white', markeredgewidth=1.2,
                   alpha=0.85)
            
            # 绘制 95% 置信区间阴影
            ax.fill_between(df_gen['pop_size'],
                            df_gen['ci_lower'],
                            df_gen['ci_upper'],
                            color=color, alpha=0.2)
        
        ax.set_xlabel('种群规模', fontsize=13)
        ax.set_ylabel(metric.upper(), fontsize=13)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        pop_sizes = sorted(df_stats['pop_size'].unique())
        ax.set_xticks(pop_sizes)
        ax.set_xticklabels([str(p) for p in pop_sizes], rotation=45, ha='right')
        
        # 移除图例和标题
        
        plt.tight_layout()
        
        safe_algo_name = algo.replace(' ', '_').replace('-', '_').replace('/', '_')
        output_path = output_dir / f'{config_name}_{safe_algo_name}_{metric}_mean_vs_popsize.svg'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close()
    
    # 为该配置生成 generation 的独立 legend（1行和2行版本）
    plot_generation_legend(selected_gens, output_dir, config_name, metric)


def plot_algorithm_comparison(df_stats: pd.DataFrame, output_dir: Path,
                              config_name: str, palette: dict, markers: dict,
                              metric: str = 'igd', figsize: tuple = (10, 6)):
    """
    绘制算法对比图：相同 pop_size 和 generation 下，不同算法的性能对比
    """
    set_plot_style()
    
    algorithms = sorted(df_stats['display_name'].unique())
    pop_sizes = sorted(df_stats['pop_size'].unique())
    
    # 选择特定的 generation 进行对比
    selected_gens = [50, 100, 200, 400, 800, 1600, 2000]
    all_generations = sorted(df_stats['generation'].unique())
    max_gen = max(all_generations) + 1 if all_generations else 0
    selected_gens = [g for g in selected_gens if g <= max_gen]
    
    if not selected_gens or len(algorithms) < 2:
        return
    
    # 图1: 固定 generation，对比不同 pop_size 下的算法性能
    for gen in selected_gens:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        df_gen = df_stats[df_stats['generation'] == gen - 1]
        if df_gen.empty:
            continue
        
        for algo in algorithms:
            df_algo = df_gen[df_gen['display_name'] == algo].sort_values('pop_size')
            if df_algo.empty:
                continue
            
            color = palette.get(algo, 'gray')
            marker = markers.get(algo, 'o')
            
            ax.plot(df_algo['pop_size'], df_algo['mean'],
                   label=algo,
                   color=color,
                   linestyle='-', linewidth=2.5,
                   marker=marker, markersize=7,
                   markerfacecolor=color,
                   alpha=0.85)
            
            ax.fill_between(df_algo['pop_size'],
                            df_algo['ci_lower'],
                            df_algo['ci_upper'],
                            color=color, alpha=0.15)
        
        ax.set_xlabel('种群规模', fontsize=13)
        ax.set_ylabel(f'{metric.upper()} (迭代次数={gen})', fontsize=13)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        ax.set_xticks(pop_sizes)
        ax.set_xticklabels([str(p) for p in pop_sizes], rotation=45, ha='right')
        
        # 移除图例和标题
        
        plt.tight_layout()
        
        output_path = output_dir / f'{config_name}_{metric}_algo_compare_gen{gen}.svg'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close()
    
    # 图2: 固定 pop_size，对比不同 generation 下的算法性能
    for pop_size in pop_sizes:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        df_pop = df_stats[df_stats['pop_size'] == pop_size]
        if df_pop.empty:
            continue
        
        for algo in algorithms:
            df_algo = df_pop[df_pop['display_name'] == algo].sort_values('generation')
            if df_algo.empty:
                continue
            
            color = palette.get(algo, 'gray')
            marker = markers.get(algo, 'o')
            
            ax.plot(df_algo['generation'], df_algo['mean'],
                   label=algo,
                   color=color,
                   linestyle='-', linewidth=2.5,
                   marker=marker, markersize=5,
                   markerfacecolor=color, markeredgecolor='white', markeredgewidth=1.2,
                   alpha=0.85)
            
            ax.fill_between(df_algo['generation'],
                            df_algo['ci_lower'],
                            df_algo['ci_upper'],
                            color=color, alpha=0.15)
        
        ax.set_xlabel('迭代次数', fontsize=13)
        ax.set_ylabel(f'{metric.upper()} (种群规模={pop_size})', fontsize=13)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # 移除图例和标题
        
        plt.tight_layout()
        
        output_path = output_dir / f'{config_name}_{metric}_algo_compare_pop{pop_size}.svg'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close()


# ============================================================================
# 3. 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Plot IGD analysis with multi-algorithm comparison',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python plot_igd_analysis.py
  python plot_igd_analysis.py --problems DTLZ2 --n-objs 3 --n-var 100
  python plot_igd_analysis.py --problems DTLZ2 DTLZ3 --n-objs 3 5 7
  python plot_igd_analysis.py --output ./figs/igd_analysis
  python plot_igd_analysis.py --metric hv
        """
    )
    parser.add_argument('--data-dir', type=str,
                       default=str(PROJECT_ROOT / 'data/nsga3-metric/results'),
                       help='Path to experiment result directory')
    parser.add_argument('--output', '-o', type=str,
                       default=str(PROJECT_ROOT / 'data/nsga3-metric/figs/final_fig'),
                       help='Output directory for figures')
    parser.add_argument('--problems', type=str, nargs='+', default=['DTLZ4', 'DTLZ5', 'DTLZ6', 'DTLZ7'],
                       help='Filter by problem names (e.g., --problems DTLZ2 DTLZ3). '
                            'Default: DTLZ2 DTLZ3. Use --problems all to plot all problems.')
    parser.add_argument('--n-objs', type=int, nargs='+', default=None,
                       help='Filter by number of objectives (e.g., --n-objs 3 5 7). '
                            'If not specified, all n_objs will be plotted.')
    parser.add_argument('--algorithms', type=str, nargs='+', default=None,
                       help='Filter by algorithms (e.g., --algorithms tensor_nsga3 tensor_moead tensor_hype). '
                            'Default: all algorithms. Use --algorithms all to include all.')
    parser.add_argument('--n-var', type=int, default=None,
                       help='Filter by number of variables')
    parser.add_argument('--metric', type=str, default='igd',
                       choices=['igd', 'hv'],
                       help='Metric to plot: igd or hv (default: igd)')
    parser.add_argument('--figsize', type=float, nargs=2, default=[5, 4],
                       help='Figure size: width height (default: 5 4 for 3x3 grid layout)')
    
    # 种群规模控制参数
    parser.add_argument('--pop-sizes', type=int, nargs='+', default=None,
                       help=f'Population sizes to plot (default: {DEFAULT_POP_SIZES}). '
                            f'Use "all" to include all available pop sizes.')
    
    # 第一层去离群：整试验过滤参数
    parser.add_argument('--filter-runs', type=lambda x: x.lower() in ('true', '1', 'yes'),
                       default=False, metavar='BOOL',
                       help='Enable/disable first-layer run filtering (default: True)')
    parser.add_argument('--filter-threshold', type=float, default=0.3,
                       help='Threshold for filtering runs by final metric (default: 0.3)')
    
    # 第二层去离群：逐点去离群参数
    parser.add_argument('--remove-outliers', type=lambda x: x.lower() in ('true', '1', 'yes'),
                       default=True, metavar='BOOL',
                       help='Enable/disable second-layer per-point outlier removal (default: True)')
    
    # 绘图控制参数
    parser.add_argument('--plot-runs', type=lambda x: x.lower() in ('true', '1', 'yes'),
                       default=False, metavar='BOOL',
                       help='Enable/disable plotting individual runs (Method 1) (default: False)')
    parser.add_argument('--plot-agg', type=lambda x: x.lower() in ('true', '1', 'yes'),
                       default=True, metavar='BOOL',
                       help='Enable/disable plotting aggregated curves (Method 2) (default: True)')
    parser.add_argument('--plot-algo-compare', type=lambda x: x.lower() in ('true', '1', 'yes'),
                       default=False, metavar='BOOL',
                       help='Enable/disable plotting algorithm comparison (Method 3) (default: False)')
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not data_dir.exists():
        print(f"Error: Data directory not found: {data_dir}")
        sys.exit(1)
    
    print(f"Loading data from: {data_dir}")
    print(f"  First-layer filtering (runs): {'enabled' if args.filter_runs else 'disabled'}")
    if args.filter_runs:
        print(f"    Filter threshold: {args.filter_threshold}")
    print(f"  Second-layer outlier removal (per-point): {'enabled' if args.remove_outliers else 'disabled'}")
    print(f"  Plot individual runs (Method 1): {'enabled' if args.plot_runs else 'disabled'}")
    print(f"  Plot aggregated curves (Method 2): {'enabled' if args.plot_agg else 'disabled'}")
    print(f"  Plot algorithm comparison (Method 3): {'enabled' if args.plot_algo_compare else 'disabled'}")
    if args.problems:
        print(f"  Problems: {args.problems}")
    else:
        print(f"  Problems: all")
    if args.n_objs:
        print(f"  Objectives: {args.n_objs}")
    else:
        print(f"  Objectives: all")
    if args.algorithms:
        print(f"  Algorithms: {args.algorithms}")
    else:
        print(f"  Algorithms: all")
    if args.n_var:
        print(f"  Variables: {args.n_var}")
    
    # 处理种群规模参数
    pop_sizes_arg = args.pop_sizes
    if pop_sizes_arg is None:
        pop_sizes_filter = DEFAULT_POP_SIZES  # CUSTOM_POP_SIZES DEFAULT_POP_SIZES
        print(f"Using default pop sizes: {pop_sizes_filter}")
    elif pop_sizes_arg == ['all']:
        pop_sizes_filter = 'all'
        print("Using all available pop sizes")
    else:
        pop_sizes_filter = pop_sizes_arg
        print(f"Using custom pop sizes: {pop_sizes_filter}")
    
    try:
        df = load_metric_data(data_dir, metric=args.metric,
                              problems=args.problems, n_objs=args.n_objs, n_var=args.n_var,
                              pop_sizes=pop_sizes_filter, algorithms=args.algorithms)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    all_algorithms = sorted(df['display_name'].unique())
    print(f"\nLoaded {len(df)} runs for metric: {args.metric.upper()}")
    print(f"  Algorithms: {all_algorithms}")
    print(f"  Problems: {df['problem'].unique().tolist()}")
    print(f"  Objectives: {sorted(df['n_obj'].unique())}")
    print(f"  Variables: {sorted(df['n_var'].unique())}")
    print(f"  Pop sizes: {sorted(df['pop_size'].unique())}")
    
    # 检查是否有请求的种群规模不在数据中
    if pop_sizes_filter != 'all':
        available_pop_sizes = set(df['pop_size'].unique())
        requested_pop_sizes = set(pop_sizes_filter)
        missing = requested_pop_sizes - available_pop_sizes
        if missing:
            print(f"  Warning: Requested pop sizes not found in data: {sorted(missing)}")
    
    # 创建全局配色方案（所有算法统一）
    palette = create_academic_palette(all_algorithms)
    markers = create_academic_markers(all_algorithms)
    
    # 创建输出目录
    legends_dir = output_dir / 'legends'
    legends_dir.mkdir(parents=True, exist_ok=True)
    
    # 绘制全局 legend（所有算法一致）
    print("\nGenerating legends...")
    for ncols, filename in [(3, f'{args.metric}_legend_3col.svg'), 
                            (1, f'{args.metric}_legend_1col.svg')]:
        plot_legend(all_algorithms, palette, markers, legends_dir, filename=filename, ncols=ncols)
    
    # 按 (problem, n_obj, n_var) 分组处理
    configs = df[['problem', 'n_obj', 'n_var']].drop_duplicates()
    
    for _, config in configs.iterrows():
        problem = config['problem']
        n_obj = config['n_obj']
        n_var = config['n_var']
        
        config_name = f"{problem}_M{n_obj}_D{n_var}"
        print(f"\n{'='*60}")
        print(f"Processing: {config_name}")
        print(f"{'='*60}")
        
        # 为当前配置创建子文件夹
        config_output_dir = output_dir / config_name
        config_output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Output directory: {config_output_dir}")
        
        # 筛选当前配置的数据
        df_config = df[
            (df['problem'] == problem) &
            (df['n_obj'] == n_obj) &
            (df['n_var'] == n_var)
        ].copy()
        
        if df_config.empty:
            continue
        
        # 展开数据
        df_expanded = expand_metric_data(df_config)
        
        # ==================== 方式1：按 run_idx 分组（可选） ====================
        if args.plot_runs:
            print("\n--- Method 1: Group by run_idx ---")
            
            if args.filter_runs:
                valid_runs = get_valid_run_indices(df_expanded, threshold=args.filter_threshold)
            else:
                # 第一层去离群禁用：使用所有 runs
                valid_runs = set(df_expanded['run_idx'].unique())
                n_total_runs = len(valid_runs)
                print(f"  First-layer filtering disabled. Using all {n_total_runs} runs.")
            
            if valid_runs:
                # 图1：每个 run 一张图，不同 pop_size 和算法作为曲线
                print("  Plotting: metric vs generation (by run)")
                plot_runs_generation_curves(df_expanded, config_output_dir, config_name,
                                            valid_runs, palette, markers,
                                            metric=args.metric,
                                            figsize=tuple(args.figsize))
                
                # 图2：每个 run 一张图，不同 generation 和算法作为曲线
                print("  Plotting: metric vs pop_size (by run)")
                plot_runs_popsize_curves(df_expanded, config_output_dir, config_name,
                                         valid_runs, palette, markers,
                                         metric=args.metric,
                                         figsize=tuple(args.figsize))
            else:
                print(f"  Warning: No valid runs (all final {args.metric.upper()} >= {args.filter_threshold})")
        
        # ==================== 方式2：按 pop_size 聚合 ====================
        if args.plot_agg:
            print("\n--- Method 2: Aggregate by pop_size ---")
            df_stats = compute_mean_and_ci(df_expanded, remove_outliers=args.remove_outliers)
            
            # 统计去离群情况
            if args.remove_outliers and 'count_original' in df_stats.columns:
                total_original = df_stats['count_original'].sum()
                total_filtered = df_stats['count_filtered'].sum()
                removed = total_original - total_filtered
                if removed > 0:
                    print(f"  Outliers removed: {removed}/{total_original} ({100*removed/total_original:.1f}%)")
            
            # 图1：单张图（或多子图），不同 pop_size 的均值曲线
            print("  Plotting: mean metric vs generation")
            plot_agg_generation_curves(df_stats, config_output_dir, config_name,
                                       palette, markers,
                                       metric=args.metric, figsize=tuple(args.figsize))
            
            # 图2：单张图（或多子图），不同 generation 的均值曲线
            print("  Plotting: mean metric vs pop_size")
            plot_agg_popsize_curves(df_stats, config_output_dir, config_name,
                                    palette, markers,
                                    metric=args.metric, figsize=tuple(args.figsize))
        
        # ==================== 方式3：算法对比 ====================
        if args.plot_algo_compare and len(all_algorithms) > 1:
            print("\n--- Method 3: Algorithm comparison ---")
            df_stats = compute_mean_and_ci(df_expanded, remove_outliers=args.remove_outliers)
            print("  Plotting: algorithm comparison curves")
            plot_algorithm_comparison(df_stats, config_output_dir, config_name,
                                      palette, markers,
                                      metric=args.metric, figsize=tuple(args.figsize))
    
    print(f"\nAll done! Plots saved to: {output_dir}")


if __name__ == '__main__':
    main()
