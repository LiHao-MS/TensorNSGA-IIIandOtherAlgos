"""
DISC 问题分析可视化（支持归一化 HV）
==============================

功能：
1. 支持多算法对比（tensor_nsga3, tensor_moead, tensor_hype）
2. 支持 IGD 和归一化 HV 两种指标
3. 按 run_idx 分组：相同 run_idx 的多个 pop_size 构成一组
4. 按 pop_size 聚合：对每个 pop_size 的所有 runs 求均值和 95% 置信区间

绘制两种图（仅保留）：
- 图1：_generation.svg - 不同种群规模下，指标随代数的变化曲线（每个算法一张图）
- 图2：_popsize.svg - 不同迭代次数下，指标随种群规模的变化曲线（每个算法一张图）

注意：已禁用 per-gen 和 per-pop 的算法对比图

用法：
    python plot_disc_analysis.py
    python plot_disc_analysis.py --problems MNKLandscape --n-objs 3 5
    python plot_disc_analysis.py --metric hv_normalized
    python plot_disc_analysis.py --output ./figs/disc_analysis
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

# 从 plot_nsga3_results 导入辅助函数
from plot_nsga3_results import parse_filename, set_plot_style, get_display_name
from exp_design.utils import create_academic_palette, create_academic_markers, remove_outliers_iqr


# 默认种群规模列表
DEFAULT_POP_SIZES = [50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]


def parse_disc_filename(filename: str) -> dict:
    """
    解析 DISC 问题的 JSON 文件名（简化格式或完整格式）
    格式: {algorithm}_{problem}_M{n_obj}_D{n_var}_P{pop_size}_G{n_gen}_{device}_run{run_idx}.json
    或: {algorithm}_{problem}_M{n_obj}_D{n_var}_P{pop_size}_G{n_gen}_{device}.json
    示例: tensor_hype_MNKLandscape_M3_D100_P100_G2000_cuda_run0.json
    """
    if not filename.endswith('.json'):
        return None
    
    name = filename[:-5]  # 去掉 .json
    parts = name.split('_')
    
    # 找到 M{n_obj} 的位置
    m_idx = None
    for i, part in enumerate(parts):
        if part.startswith('M') and len(part) > 1 and part[1:].isdigit():
            m_idx = i
            break
    
    if m_idx is None or m_idx < 2:
        return None
    
    # problem: M{n_obj} 前面一个部分
    problem = parts[m_idx - 1]
    
    # algorithm: M{n_obj} 之前的所有部分（除了 problem）
    algorithm = '_'.join(parts[:m_idx - 1])
    
    # 解析参数
    try:
        n_obj = int(parts[m_idx][1:])
        n_var = int(parts[m_idx + 1][1:])
        pop_size = int(parts[m_idx + 2][1:])
        n_gen = int(parts[m_idx + 3][1:])
        device = parts[m_idx + 4]
        # Check if there's a run_idx
        run_idx = None
        if len(parts) > m_idx + 5 and parts[m_idx + 5].startswith('run'):
            run_idx = int(parts[m_idx + 5][3:])
    except (IndexError, ValueError):
        return None
    
    result = {
        'algorithm': algorithm,
        'problem': problem,
        'n_obj': n_obj,
        'n_var': n_var,
        'pop_size': pop_size,
        'n_gen': n_gen,
        'device': device,
    }
    if run_idx is not None:
        result['run_idx'] = run_idx
    
    return result


def load_metric_data(data_dir: Path, metric: str = 'hv_normalized',
                     problems: list = None, n_objs: list = None, n_var: int = None,
                     pop_sizes: list = None, algorithms: list = None) -> pd.DataFrame:
    """
    加载所有算法的指标历史数据
    
    支持两种格式:
    1. 简化格式: 包含 'hv_normalized' 字段的单个运行结果
    2. 完整格式: 包含 'runs' 列表，每个 run 有 'hv_normalized_history'
    
    Args:
        data_dir: 数据目录
        metric: 指标名称，默认 'hv_normalized'
        problems: 问题名称列表
        n_objs: 目标数列表
        n_var: 变量数
        pop_sizes: 种群规模列表
        algorithms: 算法名称列表
    
    Returns:
        DataFrame，每行包含一个配置的一次运行的指标历史
    """
    data_dir = Path(data_dir)
    
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    results = []
    
    for json_file in sorted(data_dir.glob('*.json')):
        if json_file.name == 'hv_normalized_stats.csv':
            continue
            
        filename = json_file.name
        
        params = parse_disc_filename(filename)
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
        except (json.JSONDecodeError, IOError) as e:
            print(f"Warning: Failed to load {filename}: {e}")
            continue
        
        n_gen = params.get('n_gen', data.get('n_gen', 100))
        display_name = get_display_name(params['algorithm'], params['device'])
        
        # 检查是否为简化格式（直接包含 hv_normalized）
        if 'hv_normalized' in data:
            # 简化格式
            metric_history = data['hv_normalized']
            generations = data.get('generations', list(range(len(metric_history))))
            run_idx = params.get('run_idx', 0)
            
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
                    'generations': generations,
                    'device': params['device'],
                })
        elif 'runs' in data:
            # 完整格式（包含 runs 列表）
            runs = data.get('runs', [])
            for run_idx, run in enumerate(runs):
                if metric == 'hv_normalized':
                    metric_history = run.get('hv_normalized_history', [])
                elif metric == 'hv':
                    metric_history = run.get('hv_history', [])
                else:  # igd
                    metric_history = run.get('igd_history', [])
                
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
        available_files = list(data_dir.glob('*.json'))
        raise ValueError(f"No valid {metric} data found in {data_dir}. Found {len(available_files)} JSON files.")
    
    return pd.DataFrame(results)


def expand_metric_data(df: pd.DataFrame) -> pd.DataFrame:
    """展开指标数据，每行是一个 (algorithm, pop_size, generation, run_idx) 的指标值"""
    rows = []
    
    for _, row in df.iterrows():
        pop_size = row['pop_size']
        run_idx = row['run_idx']
        display_name = row['display_name']
        
        # Use actual generation numbers if available, otherwise use indices
        if 'generations' in row and row['generations']:
            generations = row['generations']
        else:
            generations = list(range(len(row['metric_history'])))
        
        for gen, metric_value in zip(generations, row['metric_history']):
            rows.append({
                'display_name': display_name,
                'pop_size': pop_size,
                'generation': gen,
                'run_idx': run_idx,
                'metric': metric_value,
            })
    
    return pd.DataFrame(rows)


def compute_mean_and_ci(df: pd.DataFrame, confidence: float = 0.95, 
                        remove_outliers: bool = True) -> pd.DataFrame:
    """
    按 display_name, pop_size 和 generation 计算均值和 95% 置信区间
    """
    from scipy import stats as scipy_stats
    
    results = []
    
    # 按 display_name, pop_size 和 generation 分组
    grouped = df.groupby(['display_name', 'pop_size', 'generation'])
    
    for (display_name, pop_size, generation), group in grouped:
        values = group['metric'].values
        count_original = len(values)
        
        # 逐点去离群（可选）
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


def plot_generation_curves(df_stats: pd.DataFrame, output_dir: Path,
                            config_name: str, palette: dict, markers: dict,
                            metric: str = 'igd', figsize: tuple = (10, 6)):
    """
    绘制指标随代数的变化曲线
    每个算法一张图，不同 pop_size 的均值曲线，带 95% 置信区间阴影
    """
    set_plot_style()
    
    algorithms = sorted(df_stats['display_name'].unique())
    pop_sizes = sorted(df_stats['pop_size'].unique())
    n_pops = len(pop_sizes)
    
    # 为 pop_size 创建颜色渐变
    pop_cmap = plt.get_cmap('plasma')
    pop_colors = [pop_cmap(i / (n_pops - 1)) if n_pops > 1 else pop_cmap(0.5) for i in range(n_pops)]
    
    for algo in algorithms:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        df_algo = df_stats[df_stats['display_name'] == algo]
        
        for i, pop_size in enumerate(pop_sizes):
            df_pop = df_algo[df_algo['pop_size'] == pop_size].sort_values('generation')
            
            if df_pop.empty:
                continue
            
            color = pop_colors[i]
            
            # 绘制均值曲线
            ax.plot(df_pop['generation'], df_pop['mean'],
                   label=f'P={pop_size}',
                   color=color,
                   linestyle='-', linewidth=2.5,
                   alpha=0.85)
            
            # 绘制 95% 置信区间阴影
            ax.fill_between(df_pop['generation'],
                            df_pop['ci_lower'],
                            df_pop['ci_upper'],
                            color=color, alpha=0.2)
        
        ax.set_xlabel('Generation', fontsize=16)
        
        # 根据指标设置 y 轴标签和刻度
        if metric == 'hv_normalized':
            ax.set_ylabel('Normalized HV', fontsize=16)
            ax.set_ylim([0, 1.4])
        elif metric == 'hv':
            ax.set_ylabel('HV', fontsize=16)
        else:
            ax.set_ylabel('IGD', fontsize=16)
            ax.set_yscale('log')
        
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.legend(loc='best', fontsize=10, framealpha=0.9, ncol=2, title='Pop Size')
        ax.set_title(f'{config_name} - {algo}', fontsize=14)
        
        plt.tight_layout()
        
        safe_algo_name = algo.replace(' ', '_').replace('-', '_')
        output_path = output_dir / f'{config_name}_{safe_algo_name}_{metric}_vs_generation.svg'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {output_path.name}")
        plt.close()


def plot_popsize_curves(df_stats: pd.DataFrame, output_dir: Path,
                        config_name: str, palette: dict, markers: dict,
                        metric: str = 'igd', figsize: tuple = (10, 6)):
    """
    绘制指标随种群规模的变化曲线
    每个算法一张图，不同 generation 的均值曲线
    """
    set_plot_style()
    
    # 选择特定的 generation 进行绘制
    selected_gens = [1, 50, 100, 200, 400, 800, 1600, 2000]
    
    all_generations = sorted(df_stats['generation'].unique())
    max_gen = max(all_generations) + 1 if all_generations else 0
    selected_gens = [g for g in selected_gens if g <= max_gen]
    
    if not selected_gens:
        return
    
    algorithms = sorted(df_stats['display_name'].unique())
    n_gens = len(selected_gens)
    
    # 为 generation 创建颜色渐变
    gen_cmap = plt.get_cmap('viridis')
    gen_colors = [gen_cmap(i / (n_gens - 1)) if n_gens > 1 else gen_cmap(0.5) for i in range(n_gens)]
    
    for algo in algorithms:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        df_algo = df_stats[df_stats['display_name'] == algo]
        
        for i, gen in enumerate(selected_gens):
            df_gen = df_algo[df_algo['generation'] == gen].sort_values('pop_size')
            
            if df_gen.empty:
                continue
            
            color = gen_colors[i]
            
            # 绘制均值曲线
            ax.plot(df_gen['pop_size'], df_gen['mean'],
                   label=f'Gen={gen}',
                   color=color,
                   linestyle='-', linewidth=2.5,
                   marker='o', markersize=6,
                   alpha=0.85)
            
            # 绘制 95% 置信区间阴影
            ax.fill_between(df_gen['pop_size'],
                            df_gen['ci_lower'],
                            df_gen['ci_upper'],
                            color=color, alpha=0.2)
        
        ax.set_xlabel('Population Size', fontsize=16)
        
        # 根据指标设置 y 轴标签和刻度
        if metric == 'hv_normalized':
            ax.set_ylabel('Normalized HV', fontsize=16)
            ax.set_ylim([0, 1.4])
        elif metric == 'hv':
            ax.set_ylabel('HV', fontsize=16)
        else:
            ax.set_ylabel('IGD', fontsize=16)
            ax.set_yscale('log')
        
        ax.set_xscale('log')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        pop_sizes = sorted(df_stats['pop_size'].unique())
        ax.set_xticks(pop_sizes)
        ax.set_xticklabels([str(p) for p in pop_sizes], rotation=45, ha='right')
        
        ax.legend(loc='best', fontsize=9, framealpha=0.9, ncol=2, title='Generation')
        ax.set_title(f'{config_name} - {algo}', fontsize=14)
        
        plt.tight_layout()
        
        safe_algo_name = algo.replace(' ', '_').replace('-', '_')
        output_path = output_dir / f'{config_name}_{safe_algo_name}_{metric}_vs_popsize.svg'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {output_path.name}")
        plt.close()


# def plot_algorithm_comparison(df_stats: pd.DataFrame, output_dir: Path,
#                               config_name: str, palette: dict, markers: dict,
#                               metric: str = 'igd', figsize: tuple = (10, 6)):
#     """
#     绘制算法对比图：相同 pop_size 和 generation 下，不同算法的性能对比
#     注意：此函数已禁用，不再生成 per-gen 和 per-pop 的对比图
#     """
#     pass


def main():
    parser = argparse.ArgumentParser(
        description='Plot DISC problem analysis with normalized HV support',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python plot_disc_analysis.py
  python plot_disc_analysis.py --problems MNKLandscape --n-objs 3
  python plot_disc_analysis.py --metric hv_normalized
  python plot_disc_analysis.py --data-dir data/disc/results_normalized
        """
    )
    
    parser.add_argument('--data-dir', type=str,
                       default=str(PROJECT_ROOT / 'data/disc/results_hv_gpu'),
                       help='Path to experiment result directory (default: data/disc/results_hv_gpu)')
    parser.add_argument('--output', '-o', type=str,
                       default=str(PROJECT_ROOT / 'data/disc/figs/analysis'),
                       help='Output directory for figures')
    parser.add_argument('--problems', type=str, nargs='+', default=None,
                       help='Filter by problem names (e.g., --problems MNKLandscape MOKnapsack). '
                            'Default: all problems.')
    parser.add_argument('--n-objs', type=int, nargs='+', default=None,
                       help='Filter by number of objectives (e.g., --n-objs 3 5 7)')
    parser.add_argument('--algorithms', type=str, nargs='+', default=None,
                       help='Filter by algorithms (e.g., --algorithms tensor_nsga3 tensor_moead)')
    parser.add_argument('--n-var', type=int, default=None,
                       help='Filter by number of variables')
    parser.add_argument('--metric', type=str, default='igd',
                       choices=['igd', 'hv', 'hv_normalized'],
                       help='Metric to plot: igd, hv, or hv_normalized (default: igd)')
    parser.add_argument('--figsize', type=float, nargs=2, default=[10, 6],
                       help='Figure size: width height')
    parser.add_argument('--pop-sizes', type=int, nargs='+', default=None,
                       help=f'Population sizes to plot (default: {DEFAULT_POP_SIZES})')
    parser.add_argument('--remove-outliers', type=lambda x: x.lower() in ('true', '1', 'yes'),
                       default=True, metavar='BOOL',
                       help='Enable/disable outlier removal (default: True)')
    # 已禁用 per-gen 和 per-pop 的算法对比图
    # parser.add_argument('--plot-algo-compare', type=lambda x: x.lower() in ('true', '1', 'yes'),
    #                    default=True, metavar='BOOL',
    #                    help='Enable/disable algorithm comparison plots (default: True)')
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not data_dir.exists():
        print(f"Error: Data directory not found: {data_dir}")
        sys.exit(1)
    
    print(f"Loading data from: {data_dir}")
    print(f"  Metric: {args.metric}")
    print(f"  Outlier removal: {'enabled' if args.remove_outliers else 'disabled'}")
    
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
    
    # 处理种群规模参数
    pop_sizes_arg = args.pop_sizes
    if pop_sizes_arg is None:
        pop_sizes_filter = DEFAULT_POP_SIZES
        print(f"  Pop sizes: {pop_sizes_filter}")
    else:
        pop_sizes_filter = pop_sizes_arg
        print(f"  Pop sizes: {pop_sizes_filter}")
    
    # 加载数据
    try:
        df = load_metric_data(data_dir, metric=args.metric,
                              problems=args.problems, n_objs=args.n_objs, n_var=args.n_var,
                              pop_sizes=pop_sizes_filter, algorithms=args.algorithms)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    all_algorithms = sorted(df['display_name'].unique())
    print(f"\nLoaded {len(df)} runs")
    print(f"  Algorithms: {all_algorithms}")
    print(f"  Problems: {df['problem'].unique().tolist()}")
    print(f"  Objectives: {sorted(df['n_obj'].unique())}")
    print(f"  Variables: {sorted(df['n_var'].unique())}")
    print(f"  Pop sizes: {sorted(df['pop_size'].unique())}")
    
    # 创建全局配色方案
    palette = create_academic_palette(all_algorithms)
    markers = create_academic_markers(all_algorithms)
    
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
        
        # 计算统计信息
        print("\nComputing statistics...")
        df_stats = compute_mean_and_ci(df_expanded, remove_outliers=args.remove_outliers)
        
        # 统计去离群情况
        if args.remove_outliers and 'count_original' in df_stats.columns:
            total_original = df_stats['count_original'].sum()
            total_filtered = df_stats['count_filtered'].sum()
            removed = total_original - total_filtered
            if removed > 0:
                print(f"  Outliers removed: {removed}/{total_original} ({100*removed/total_original:.1f}%)")
        
        # 绘制图1：指标随代数的变化
        print("\nPlotting: metric vs generation")
        plot_generation_curves(df_stats, config_output_dir, config_name,
                               palette, markers,
                               metric=args.metric, figsize=tuple(args.figsize))
        
        # 绘制图2：指标随种群规模的变化
        print("\nPlotting: metric vs pop_size")
        plot_popsize_curves(df_stats, config_output_dir, config_name,
                            palette, markers,
                            metric=args.metric, figsize=tuple(args.figsize))
        
        # 绘制图3：算法对比（已禁用 per-gen 和 per-pop 的图，只保留 _generation.svg 和 _popsize.svg）
        # if args.plot_algo_compare and len(all_algorithms) > 1:
        #     print("\nPlotting: algorithm comparison")
        #     plot_algorithm_comparison(df_stats, config_output_dir, config_name,
        #                               palette, markers,
        #                               metric=args.metric, figsize=tuple(args.figsize))
    
    print(f"\n{'='*60}")
    print(f"All done! Plots saved to: {output_dir}")


if __name__ == '__main__':
    main()
