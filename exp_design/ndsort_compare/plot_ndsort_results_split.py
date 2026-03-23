"""
非支配排序对比实验结果可视化（分组版本）
学术风格图表 - 分离子图和图例

功能:
1. 数据分组: CPU组 (pymoo开头 / 以CPU结尾) vs GPU组 (CUDA开头 / 以GPU结尾)
2. 数据重命名: 支持自定义算法名称映射
3. 子图分离: 每个配置一个单独的图片，标题体现在文件名中
4. 图例分离: 图例单独绘制为单独图片

数据格式: data/ndsort/results/*.json

用法:
    python plot_ndsort_results_split.py
    python plot_ndsort_results_split.py --data-dir ./data/ndsort/results -o ./figs
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到路径（支持从任意目录运行）
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# 从公共模块导入
from exp_design.utils import (
    set_plot_style,
    ALGO_PALETTE,
    ALGO_MARKERS,
    remove_outliers_iqr,
    create_academic_palette,
    create_academic_markers,
)


# ============================================================================
# 1. 原始名称到显示名称的映射（从旧脚本继承）
# ============================================================================
NDSORT_ALGO_MAP = {
    "pymoo": "pymoo-NDSort_CPU",
    "platemo": "PlatEMO-NDSort_CPU",
    "platemo_cpu": "PlatEMO-NDSort_CPU",
    "platemo_cuda": "PlatEMO-NDSort_GPU",
    "ens_ss": "ENS-SS_CPU",
    "ens_ss_cpu": "ENS-SS_CPU",
    "ens_ss_cuda": "ENS-SS_GPU",
    "t_ens": "T-ENS_CPU",
    "t_ens_cpu": "T-ENS_CPU",
    "t_ens_cuda": "T-ENS_GPU",
    "evox": "EvoX-NDSort_CPU",
    "evox_cpu": "EvoX-NDSort_CPU",
    "evox_cuda": "EvoX-NDSort_GPU",
    "cuda_bisplit": "HMP-NDSort_GPU",
    "cuda_tilewise": "ITP-NDSort_GPU",
}


# ============================================================================
# 2. 显示名称重命名映射 - 在此处调整最终显示名称
# ============================================================================
# 格式: '原始显示名称': '新显示名称'
# 示例: 'CUDA-BiSplit': 'hmp_ndsort'
RENAME_MAP = {
    # 在此处添加重命名规则，例如：
    # 'CUDA-BiSplit': 'hmp_ndsort',
    # 'CUDA-TileWise': 'tw_ndsort',
    # 'Pymoo-NDS': 'pymoo_baseline',
}


# ============================================================================
# 分组规则定义
# ============================================================================
def get_algorithm_group(display_name: str, device: str) -> str | None:
    """
    判断算法属于哪个分组
    
    参数:
        display_name: 算法显示名称
        device: 设备类型 ('cpu' 或 'cuda')
    
    返回:
        'cpu': CPU组 (pymoo开头 / 以CPU结尾 / device='cpu'且不是CUDA专用算法)
        'gpu': GPU组 (CUDA开头 / 以GPU结尾 / device='cuda')
        None: 不属于任何组（会被过滤掉）
    """
    # GPU组: CUDA专用算法 或 以GPU结尾 或 device='cuda'的双端算法
    if display_name.startswith('CUDA-') or display_name.endswith('-GPU') or device == 'cuda':
        return 'gpu'
    
    # CPU组: pymoo开头 或 以CPU结尾 或 device='cpu'的非CUDA算法
    if display_name.startswith('Pymoo-') or display_name.endswith('-CPU') or device == 'cpu':
        return 'cpu'
    
    # 其他情况：过滤掉
    return None


def apply_rename(display_name: str) -> str:
    """应用重命名映射"""
    return RENAME_MAP.get(display_name, display_name)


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


def load_results(data_dir: Path) -> pd.DataFrame:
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
        
        # 应用重命名
        display_name = apply_rename(display_name)
        
        # 获取原始时间数据，使用 IQR 法去除离群点后重新计算统计量
        times_ms = data.get('times_ms', [])
        if times_ms and len(times_ms) >= 4:
            filtered_times = remove_outliers_iqr(times_ms)
            time_mean_ms = np.mean(filtered_times)
            time_std_ms = np.std(filtered_times, ddof=1)  # 样本标准差
            time_median_ms = np.median(filtered_times)
            # 计算95%置信区间
            n = len(filtered_times)
            sem = time_std_ms / np.sqrt(n)  # 标准误
            ci_95 = stats.t.ppf(0.975, n-1) * sem  # t分布临界值
        else:
            # 数据太少时不进行过滤，直接使用原值
            time_mean_ms = data.get('time_mean_ms', np.nan)
            time_std_ms = data.get('time_std_ms', np.nan)
            time_median_ms = data.get('time_median_ms', np.nan)
            # 从标准差估算95% CI (假设样本量30)
            n = len(times_ms) if times_ms else 30
            ci_95 = time_std_ms / np.sqrt(max(n, 2)) * 1.96
        
        results.append({
            'algorithm': params['algorithm'],
            'device': params['device'],
            'n_obj': params['n_obj'],
            'pop_size': params['pop_size'],
            'display_name': display_name,
            'time_mean_ms': time_mean_ms,
            'time_std_ms': time_std_ms,
            'time_median_ms': time_median_ms,
            'ci_95_ms': ci_95,  # 95%置信区间半宽
            'n_original': len(times_ms),
            'n_filtered': len(times_ms) if not times_ms or len(times_ms) < 4 else len(remove_outliers_iqr(times_ms)),
        })
    
    if not results:
        raise ValueError("No valid results found")
    
    df = pd.DataFrame(results)
    
    # 添加分组标签
    df['group'] = df.apply(lambda row: get_algorithm_group(row['display_name'], row['device']), axis=1)
    
    # 过滤掉不属于任何组的算法
    df = df[df['group'].notna()].copy()
    
    return df


def plot_time_single(df_group: pd.DataFrame, group_name: str, output_dir: Path, 
                     palette: dict, markers: dict,
                     figsize: tuple = (6, 5)):
    """
    为单个分组绘制时间-种群规模图
    每个 (n_obj, pop_size) 配置生成一个单独的子图文件
    
    Args:
        df_group: 分组后的数据框
        group_name: 组名 ('cpu' 或 'gpu')
        output_dir: 组输出目录（如 fig_split/cpu/）
        palette: 颜色映射
        markers: 标记映射
        line_styles: 线型映射
        figsize: 图片尺寸
    """
    set_plot_style()
    
    # 获取所有唯一的 n_obj
    n_objs = sorted(df_group['n_obj'].unique())
    
    for n_obj in n_objs:
        df_obj = df_group[df_group['n_obj'] == n_obj].sort_values('pop_size')
        
        if df_obj.empty:
            continue
        
        # 创建单个子图
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        # 获取该目标数下的所有算法
        algos = sorted(df_obj['display_name'].unique())
        
        for algo in algos:
            df_algo = df_obj[df_obj['display_name'] == algo]
            color = palette.get(algo, 'gray')
            marker = markers.get(algo, 'o')
            
            # 主线条：实线 + 不同标记
            ax.plot(df_algo['pop_size'], df_algo['time_mean_ms'], 
                   marker=marker, label=algo, color=color,
                   linestyle='-', linewidth=4, markersize=10,
                   markerfacecolor=color, markeredgecolor='white', markeredgewidth=1.2,
                   alpha=0.75)
            
            # 添加95%置信区间
            if 'ci_95_ms' in df_algo.columns and not df_algo['ci_95_ms'].isna().all():
                ax.fill_between(df_algo['pop_size'], 
                               df_algo['time_mean_ms'] - df_algo['ci_95_ms'],
                               df_algo['time_mean_ms'] + df_algo['ci_95_ms'],
                               alpha=0.12, color=color)
        
        # 设置坐标轴 - 不使用标题，信息体现在文件名中
        ax.set_xlabel('种群规模', fontsize=22)
        ax.set_ylabel('运行耗时 (毫秒)', fontsize=22)
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # 紧凑布局
        plt.tight_layout()
        
        # 保存图片 - 文件名包含配置信息
        end = output_dir.name.split('_')[-1]
        output_path = output_dir / f'ndsort_time_M{n_obj}_{end}.svg'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close()


def plot_speedup_single(df_group: pd.DataFrame, group_name: str, output_dir: Path,
                        palette: dict, markers: dict, baseline: str,
                        figsize: tuple = (6, 5)):
    """
    为单个分组绘制加速比图
    每个 n_obj 配置生成一个单独的子图文件
    
    Args:
        df_group: 分组后的数据框
        group_name: 组名 ('cpu' 或 'gpu')
        output_dir: 输出目录
        palette: 颜色映射
        markers: 标记映射
        line_styles: 线型映射
        baseline: 基线算法显示名称
        figsize: 图片尺寸
    """
    set_plot_style()
    
    # 获取基线数据
    baseline_df = df_group[df_group['display_name'] == baseline]
    if baseline_df.empty:
        print(f"Warning: Baseline '{baseline}' not found in {group_name} group, skipping speedup plot")
        return
    
    # 获取所有唯一的 n_obj
    n_objs = sorted(df_group['n_obj'].unique())
    
    for n_obj in n_objs:
        df_obj = df_group[df_group['n_obj'] == n_obj].sort_values('pop_size')
        
        if df_obj.empty:
            continue
        
        # 获取该目标数下的基线时间
        baseline_obj_df = df_obj[df_obj['display_name'] == baseline]
        if baseline_obj_df.empty:
            print(f"Warning: No baseline data for M={n_obj} in {group_name} group")
            continue
        
        baseline_times = dict(zip(baseline_obj_df['pop_size'], baseline_obj_df['time_mean_ms']))
        
        # 创建单个子图
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        # 获取该目标数下的所有算法（排除基线）
        algos = [a for a in sorted(df_obj['display_name'].unique()) if a != baseline]
        
        for algo in algos:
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
                color = palette.get(algo, 'gray')
                marker = markers.get(algo, 'o')
                ax.plot(pop_sizes, speedups, marker=marker, label=algo, 
                       color=color, linestyle='-', markersize=7, linewidth=2,
                       markerfacecolor=color, markeredgecolor='white', markeredgewidth=1.2,
                       alpha=0.75)
        
        # 添加基线参考线 (speedup = 1)
        ax.axhline(y=1, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
        
        # 设置坐标轴 - 不使用标题，信息体现在文件名中
        ax.set_xlabel('Population Size', fontsize=12)
        ax.set_ylabel(f'Speedup (vs {baseline})', fontsize=12)
        ax.set_xscale('log', base=2)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # 紧凑布局
        plt.tight_layout()
        
        # 保存图片 - 文件名包含配置信息
        output_path = output_dir / f'speedup_M{n_obj}_vs_{baseline.replace(" ", "_")}.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close()


def plot_legend_only(unique_algos: list, palette: dict, markers: dict,
                     output_dir: Path, filename: str = 'legend.svg',
                     ncols: int = 3, figsize: tuple | None = None):
    """
    单独绘制图例
    
    Args:
        unique_algos: 所有算法名称列表
        palette: 颜色映射
        markers: 标记映射
        output_dir: 输出目录（组子目录）
        filename: 输出文件名
        ncols: 图例列数
        figsize: 图片尺寸 (None表示自适应)
    """
    # 创建图例条目
    legend_elements = []
    for algo in sorted(unique_algos):
        color = palette.get(algo, 'gray')
        marker = markers.get(algo, 'o')
        legend_elements.append(
            plt.Line2D([0], [0], marker=marker, color=color, 
                      label=algo, markersize=10, linewidth=4,
                      linestyle='-',
                      markerfacecolor=color, markeredgecolor='white', markeredgewidth=1.2)
        )
    
    if figsize is None:
        # 自适应尺寸计算：根据算法数量和列数估算
        n_algos = len(unique_algos)
        n_rows = (n_algos + ncols - 1) // ncols
        
        # 估算尺寸：每列约 2.5 英寸宽度，每行约 0.4 英寸高度
        # 加上边距
        width = max(2 * ncols, 4.0)  # 最小宽度 4 英寸
        height = max(0.45 * n_rows, 0.5)  # 高度 + 边距
        
        figsize = (width, height)
    
    # 创建最终图例图
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('off')
    
    # 添加图例（无背景方框）
    legend = ax.legend(handles=legend_elements, loc='center',
                      ncol=ncols, frameon=False, fontsize=10,
                      columnspacing=1.5, handletextpad=0.5)
    
    output_path = output_dir / filename
    # 使用bbox_inches='tight'和pad_inches=0去除白边
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                pad_inches=0.01, facecolor='white', edgecolor='none')
    print(f"Saved: {output_path}")
    plt.close()


def generate_summary_table(df: pd.DataFrame, output_dir: Path):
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
    
    # 同时按组分别保存
    for group in ['cpu', 'gpu']:
        df_group = df[df['group'] == group]
        if not df_group.empty:
            pivot_group = df_group.pivot_table(
                index='display_name',
                columns=['n_obj', 'pop_size'],
                values='time_mean_ms',
                aggfunc='first'
            )
            output_path = output_dir / f'summary_table_{group}.csv'
            pivot_group.to_csv(output_path)
            print(f"Saved: {output_path}")
    
    return pivot


# 项目根目录（用于默认路径）
PROJECT_ROOT = Path(__file__).parent.parent.parent


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Visualize non-dominated sorting comparison results (grouped version)'
    )
    parser.add_argument('--data-dir', type=str, 
                       default=str(PROJECT_ROOT / 'data/ndsort/results'),
                       help='Path to experiment result directory')
    parser.add_argument('--output', '-o', type=str, 
                       default=str(PROJECT_ROOT / 'data/ndsort/fig_split'),
                       help='Output directory for figures')
    parser.add_argument('--cpu-baseline', type=str, default='Pymoo-NDS',
                       help='Baseline algorithm for CPU group speedup (default: Pymoo-NDS)')
    parser.add_argument('--gpu-baseline', type=str, default='CUDA-BiSplit',
                       help='Baseline algorithm for GPU group speedup (default: CUDA-BiSplit)')
    parser.add_argument('--figsize', type=float, nargs=2, default=[6, 5],
                       help='Figure size (width height)')
    parser.add_argument('--legend-cols', type=int, default=6,
                       help='Number of columns in legend (default: 3)')
    parser.add_argument('--exclude', type=str, nargs='+', default=["PlatEMO-NDSort_CPU", "PlatEMO-NDSort_GPU"],
                       help='Algorithms to exclude (e.g., --exclude "PlatEMO-NDSort_CPU" "PlatEMO-NDSort_GPU")')
    parser.add_argument('--custom-groups', type=str, nargs='+', default=["ens_compare:ENS-SS_CPU,ENS-SS_GPU,T-ENS_CPU,T-ENS_GPU,EvoX-NDSort_CPU,EvoX-NDSort_GPU"],
                       help='Custom groups in format "group_name:algo1,algo2,..." (e.g., --custom-groups "ens_compare:ENS-SS_CPU,ENS-SS_GPU,T-ENS_CPU,T-ENS_GPU,Evox-NDSort_CPU,Evox-NDSort_GPU")')
    parser.add_argument('--with-speedup', action='store_true',
                       help='Enable speedup plot generation (disabled by default)')
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not data_dir.exists():
        print(f"Error: Data directory not found: {data_dir}")
        sys.exit(1)
    
    print(f"Loading results from: {data_dir}")
    df = load_results(data_dir)
    
    # 应用排除规则
    if args.exclude:
        print(f"\nExcluding algorithms: {args.exclude}")
        df = df[~df['display_name'].isin(args.exclude)].copy()
        print(f"Remaining results: {len(df)}")
    
    print(f"\nLoaded {len(df)} results:")
    print(f"  Algorithms: {df['display_name'].unique().tolist()}")
    print(f"  Groups: {df['group'].unique().tolist()}")
    print(f"  Objectives: {sorted(df['n_obj'].unique())}")
    print(f"  Pop sizes: {sorted(df['pop_size'].unique())}")
    
    # 获取所有算法列表（用于统一配色，确保所有组颜色不重合）
    all_algos = sorted(df['display_name'].unique())
    
    # 创建统一的学术风格配色方案（所有算法使用统一调色板，避免颜色重合）
    palette = create_academic_palette(all_algos)
    markers = create_academic_markers(all_algos)
    
    print(f"\nGenerating plots in: {output_dir}")
    print(f"  Total algorithms ({len(all_algos)}): {all_algos}")
    
    # 定义要处理的分组
    groups_to_process = [('cpu', 'cpu'), ('gpu', 'gpu')]
    
    # 解析自定义分组
    custom_groups = []
    for cg_str in args.custom_groups:
        if ':' in cg_str:
            group_name, algos_str = cg_str.split(':', 1)
            algo_list = [a.strip() for a in algos_str.split(',')]
            custom_groups.append((group_name, algo_list))
            print(f"  Custom group '{group_name}': {algo_list}")
    
    # 处理所有分组（CPU、GPU 和自定义分组）
    all_groups = groups_to_process + [(name, name) for name, _ in custom_groups]
    
    for group_key, group_name in all_groups:
        if group_key in ['cpu', 'gpu']:
            # 标准分组
            df_group = df[df['group'] == group_key].copy()
        else:
            # 自定义分组
            _, algo_list = next((cg for cg in custom_groups if cg[0] == group_key), (None, []))
            df_group = df[df['display_name'].isin(algo_list)].copy()
            # 为自定义分组添加标识
            df_group['group'] = group_key
        
        if df_group.empty:
            print(f"\nWarning: No data for {group_name.upper()} group")
            continue
        
        # 为当前组创建子目录
        group_output_dir = output_dir / group_name
        group_output_dir.mkdir(parents=True, exist_ok=True)
        
        # 获取当前组的算法列表
        group_algos = sorted(df_group['display_name'].unique())
        print(f"\n--- Processing {group_name.upper()} group ---")
        print(f"  Algorithms: {group_algos}")
        print(f"  Output dir: {group_output_dir}")
        
        # 绘制时间图
        plot_time_single(df_group, group_name, group_output_dir, palette, markers,
                        figsize=tuple(args.figsize))
        
        # 绘制加速比图（除非 --with-speedup 被指定）
        if args.with_speedup:
            if group_key == 'cpu':
                baseline = args.cpu_baseline
            elif group_key == 'gpu':
                baseline = args.gpu_baseline
            else:
                # 自定义分组：使用列表中的第一个算法作为基线
                baseline = group_algos[0] if group_algos else None
                print(f"  Using '{baseline}' as baseline for custom group")
            
            if baseline and baseline in df_group['display_name'].values:
                plot_speedup_single(df_group, group_name, group_output_dir, palette, markers, baseline,
                                   figsize=tuple(args.figsize))
            else:
                print(f"Warning: Baseline '{baseline}' not found in {group_name} group, skipping speedup plot")
        
        # 为当前组单独绘制图例
        print(f"  Generating legend for {group_name.upper()} group...")
        plot_legend_only(group_algos, palette, markers, group_output_dir, 
                        filename=f'ndsort_{group_name}_legend.svg', ncols=args.legend_cols)
        
        # 为当前组生成汇总表
        pivot_group = df_group.pivot_table(
            index='display_name',
            columns=['n_obj', 'pop_size'],
            values='time_mean_ms',
            aggfunc='first'
        )
        summary_path = group_output_dir / 'summary_table.csv'
        pivot_group.to_csv(summary_path)
        print(f"  Saved: {summary_path}")
    
    # 生成全局汇总表（包含所有组）
    print(f"\nGenerating global summary table...")
    generate_summary_table(df, output_dir)
    
    print(f"\nAll done!")
    print(f"  CPU plots: {output_dir / 'cpu'}")
    print(f"  GPU plots: {output_dir / 'gpu'}")
    for name, _ in custom_groups:
        print(f"  {name} plots: {output_dir / name}")


if __name__ == '__main__':
    main()
