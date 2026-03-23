#!/usr/bin/env python3
"""
NSGA3 实验运行时间统计分析脚本
===============================

扫描 data/nsga3-metric/results 中的 JSON 结果文件，统计各类算法在不同配置下的运行时间。

输出包括:
- 汇总统计表（按算法、目标数、决策维度、问题、种群大小分组）
- 每次运行的详细时间数据
- CSV 导出功能

用法:
    python analyze_runtime.py
    python analyze_runtime.py --data-dir ../../data/nsga3-metric/results
    python analyze_runtime.py --output runtime_stats.csv
    python analyze_runtime.py --by-algorithm
    python analyze_runtime.py --by-problem DTLZ2
"""

import sys
import os
import json
import re
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
import statistics

# 自动检测项目根目录
SCRIPT_DIR = Path(__file__).parent.resolve()
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'exp_design'))


@dataclass
class RuntimeRecord:
    """单次运行的运行时间记录"""
    algorithm: str
    problem: str
    n_var: int
    n_obj: int
    pop_size: int
    n_gen: int
    device: str
    run_id: int
    total_time: float  # 该次运行的总时间
    gen_time_mean: float  # 平均每代时间
    gen_time_std: float  # 每代时间标准差
    
    @property
    def config_key(self) -> Tuple:
        """返回配置标识（用于分组）"""
        return (self.algorithm, self.problem, self.n_obj, self.n_var, self.pop_size, self.n_gen, self.device)
    
    @property
    def config_str(self) -> str:
        """返回配置的可读字符串"""
        return f"{self.algorithm}_{self.problem}_M{self.n_obj}_D{self.n_var}_P{self.pop_size}_G{self.n_gen}_{self.device}"


@dataclass
class ConfigStats:
    """某个配置的运行时间统计"""
    algorithm: str
    problem: str
    n_var: int
    n_obj: int
    pop_size: int
    n_gen: int
    device: str
    n_runs: int
    time_mean: float
    time_std: float
    time_min: float
    time_max: float
    time_median: float
    gen_time_mean_mean: float  # 平均每代时间的平均值
    
    @property
    def config_key(self) -> Tuple:
        return (self.algorithm, self.problem, self.n_obj, self.n_var, self.pop_size, self.n_gen, self.device)


def parse_result_filename(filename: str) -> Optional[Dict]:
    """
    解析结果文件名，提取任务参数
    
    文件名格式: {algorithm}_{problem}_M{n_obj}_D{n_var}_P{pop_size}_G{n_gen}_{device}.json
    """
    if filename.endswith('.json'):
        name = filename[:-5]
    else:
        return None
    
    pattern = r'^(.+)_(.+)_M(\d+)_D(\d+)_P(\d+)_G(\d+)_(cpu|cuda)$'
    match = re.match(pattern, name)
    
    if match:
        return {
            'algorithm': match.group(1),
            'problem': match.group(2),
            'n_obj': int(match.group(3)),
            'n_var': int(match.group(4)),
            'pop_size': int(match.group(5)),
            'n_gen': int(match.group(6)),
            'device': match.group(7),
        }
    
    return None


def load_result_file(filepath: Path) -> Optional[Dict]:
    """加载并解析单个结果文件"""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except (json.JSONDecodeError, Exception) as e:
        print(f"Warning: Failed to load {filepath}: {e}")
        return None


def extract_runtime_records(data: Dict, filename_info: Dict) -> List[RuntimeRecord]:
    """从 JSON 数据中提取运行时间记录"""
    records = []
    
    algorithm = data.get('algorithm', filename_info['algorithm'])
    problem = data.get('problem', filename_info['problem'])
    n_var = data.get('n_var', filename_info['n_var'])
    n_obj = data.get('n_obj', filename_info['n_obj'])
    pop_size = data.get('pop_size', filename_info['pop_size'])
    n_gen = data.get('n_gen', filename_info['n_gen'])
    device = data.get('device', filename_info['device'])
    
    runs = data.get('runs', [])
    
    for run in runs:
        run_id = run.get('run_id', 0)
        total_time = run.get('time', 0.0)
        gen_times = run.get('gen_times', [])
        
        if gen_times:
            gen_time_mean = statistics.mean(gen_times)
            gen_time_std = statistics.stdev(gen_times) if len(gen_times) > 1 else 0.0
        else:
            gen_time_mean = 0.0
            gen_time_std = 0.0
        
        record = RuntimeRecord(
            algorithm=algorithm,
            problem=problem,
            n_var=n_var,
            n_obj=n_obj,
            pop_size=pop_size,
            n_gen=n_gen,
            device=device,
            run_id=run_id,
            total_time=total_time,
            gen_time_mean=gen_time_mean,
            gen_time_std=gen_time_std
        )
        records.append(record)
    
    return records


def compute_config_stats(records: List[RuntimeRecord]) -> ConfigStats:
    """计算某个配置的运行时间统计"""
    if not records:
        raise ValueError("No records to compute stats")
    
    first = records[0]
    times = [r.total_time for r in records]
    gen_time_means = [r.gen_time_mean for r in records]
    
    return ConfigStats(
        algorithm=first.algorithm,
        problem=first.problem,
        n_var=first.n_var,
        n_obj=first.n_obj,
        pop_size=first.pop_size,
        n_gen=first.n_gen,
        device=first.device,
        n_runs=len(records),
        time_mean=statistics.mean(times),
        time_std=statistics.stdev(times) if len(times) > 1 else 0.0,
        time_min=min(times),
        time_max=max(times),
        time_median=statistics.median(times),
        gen_time_mean_mean=statistics.mean(gen_time_means)
    )


def scan_results(results_dir: Path) -> Tuple[List[RuntimeRecord], List[ConfigStats]]:
    """
    扫描结果目录，提取所有运行时间数据
    
    Returns:
        (records, stats): 详细记录列表和配置统计列表
    """
    all_records: List[RuntimeRecord] = []
    config_records: Dict[Tuple, List[RuntimeRecord]] = defaultdict(list)
    
    if not results_dir.exists():
        print(f"Error: Results directory does not exist: {results_dir}")
        return [], []
    
    json_files = list(results_dir.glob("*.json"))
    print(f"Found {len(json_files)} result files")
    
    for filepath in json_files:
        filename_info = parse_result_filename(filepath.name)
        if filename_info is None:
            print(f"Warning: Cannot parse filename: {filepath.name}")
            continue
        
        data = load_result_file(filepath)
        if data is None:
            continue
        
        records = extract_runtime_records(data, filename_info)
        all_records.extend(records)
        
        for record in records:
            config_records[record.config_key].append(record)
    
    # 计算每个配置的统计
    all_stats = []
    for config_key, records in config_records.items():
        try:
            stats = compute_config_stats(records)
            all_stats.append(stats)
        except Exception as e:
            print(f"Warning: Failed to compute stats for {config_key}: {e}")
    
    return all_records, all_stats


def format_time(seconds: float) -> str:
    """格式化时间显示"""
    if seconds < 1:
        return f"{seconds*1000:.1f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        return f"{seconds/60:.2f}m"
    else:
        return f"{seconds/3600:.2f}h"


def print_summary_table(stats: List[ConfigStats]):
    """打印汇总统计表"""
    if not stats:
        print("No statistics to display")
        return
    
    print(f"\n{'='*120}")
    print("运行时间汇总统计")
    print(f"{'='*120}")
    
    # 表头
    header = (f"{'Algorithm':<18} {'Problem':<10} {'M':>3} {'D':>4} {'Pop':>6} {'Gen':>6} {'Device':>6} "
              f"{'Runs':>4} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10} {'Median':>10}")
    print(header)
    print("-" * 120)
    
    # 按算法、问题、目标数、决策维度、种群排序
    sorted_stats = sorted(stats, key=lambda x: (x.algorithm, x.problem, x.n_obj, x.n_var, x.pop_size))
    
    for s in sorted_stats:
        row = (f"{s.algorithm:<18} {s.problem:<10} {s.n_obj:>3} {s.n_var:>4} {s.pop_size:>6} {s.n_gen:>6} {s.device:>6} "
               f"{s.n_runs:>4} {format_time(s.time_mean):>10} {format_time(s.time_std):>10} "
               f"{format_time(s.time_min):>10} {format_time(s.time_max):>10} {format_time(s.time_median):>10}")
        print(row)
    
    print(f"{'='*120}")
    print(f"Total configurations: {len(stats)}")


def print_by_algorithm(stats: List[ConfigStats]):
    """按算法分组打印统计"""
    if not stats:
        return
    
    # 按算法分组
    by_algo: Dict[str, List[ConfigStats]] = defaultdict(list)
    for s in stats:
        by_algo[s.algorithm].append(s)
    
    print(f"\n{'='*100}")
    print("按算法分组统计")
    print(f"{'='*100}")
    
    for algo in sorted(by_algo.keys()):
        algo_stats = by_algo[algo]
        print(f"\n>>> Algorithm: {algo} ({len(algo_stats)} configurations)")
        print("-" * 100)
        
        # 表头
        header = (f"{'Problem':<12} {'M':>3} {'D':>4} {'Pop':>6} {'Gen':>6} {'Device':>6} "
                  f"{'Runs':>4} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
        print(header)
        print("-" * 100)
        
        # 排序并打印
        sorted_stats = sorted(algo_stats, key=lambda x: (x.problem, x.n_obj, x.n_var, x.pop_size))
        for s in sorted_stats:
            row = (f"{s.problem:<12} {s.n_obj:>3} {s.n_var:>4} {s.pop_size:>6} {s.n_gen:>6} {s.device:>6} "
                   f"{s.n_runs:>4} {format_time(s.time_mean):>10} {format_time(s.time_std):>10} "
                   f"{format_time(s.time_min):>10} {format_time(s.time_max):>10}")
            print(row)


def print_by_problem(stats: List[ConfigStats], problem_filter: Optional[str] = None):
    """按问题分组打印统计"""
    if not stats:
        return
    
    # 按问题分组
    by_problem: Dict[str, List[ConfigStats]] = defaultdict(list)
    for s in stats:
        by_problem[s.problem].append(s)
    
    print(f"\n{'='*100}")
    print("按问题分组统计")
    print(f"{'='*100}")
    
    problems = [problem_filter] if problem_filter else sorted(by_problem.keys())
    
    for problem in problems:
        if problem not in by_problem:
            print(f"Problem {problem} not found")
            continue
        
        problem_stats = by_problem[problem]
        print(f"\n>>> Problem: {problem} ({len(problem_stats)} configurations)")
        print("-" * 100)
        
        # 表头
        header = (f"{'Algorithm':<18} {'M':>3} {'D':>4} {'Pop':>6} {'Gen':>6} {'Device':>6} "
                  f"{'Runs':>4} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
        print(header)
        print("-" * 100)
        
        # 排序并打印
        sorted_stats = sorted(problem_stats, key=lambda x: (x.algorithm, x.n_obj, x.n_var, x.pop_size))
        for s in sorted_stats:
            row = (f"{s.algorithm:<18} {s.n_obj:>3} {s.n_var:>4} {s.pop_size:>6} {s.n_gen:>6} {s.device:>6} "
                   f"{s.n_runs:>4} {format_time(s.time_mean):>10} {format_time(s.time_std):>10} "
                   f"{format_time(s.time_min):>10} {format_time(s.time_max):>10}")
            print(row)


def print_by_objective(stats: List[ConfigStats]):
    """按目标数分组打印统计"""
    if not stats:
        return
    
    # 按目标数分组
    by_obj: Dict[int, List[ConfigStats]] = defaultdict(list)
    for s in stats:
        by_obj[s.n_obj].append(s)
    
    print(f"\n{'='*100}")
    print("按目标数分组统计")
    print(f"{'='*100}")
    
    for n_obj in sorted(by_obj.keys()):
        obj_stats = by_obj[n_obj]
        print(f"\n>>> Number of Objectives: M={n_obj} ({len(obj_stats)} configurations)")
        print("-" * 100)
        
        # 表头
        header = (f"{'Algorithm':<18} {'Problem':<10} {'D':>4} {'Pop':>6} {'Gen':>6} {'Device':>6} "
                  f"{'Runs':>4} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
        print(header)
        print("-" * 100)
        
        # 排序并打印
        sorted_stats = sorted(obj_stats, key=lambda x: (x.algorithm, x.problem, x.n_var, x.pop_size))
        for s in sorted_stats:
            row = (f"{s.algorithm:<18} {s.problem:<10} {s.n_var:>4} {s.pop_size:>6} {s.n_gen:>6} {s.device:>6} "
                   f"{s.n_runs:>4} {format_time(s.time_mean):>10} {format_time(s.time_std):>10} "
                   f"{format_time(s.time_min):>10} {format_time(s.time_max):>10}")
            print(row)


def print_by_dimension(stats: List[ConfigStats]):
    """按决策维度分组打印统计"""
    if not stats:
        return
    
    # 按决策维度分组
    by_dim: Dict[int, List[ConfigStats]] = defaultdict(list)
    for s in stats:
        by_dim[s.n_var].append(s)
    
    print(f"\n{'='*100}")
    print("按决策维度分组统计")
    print(f"{'='*100}")
    
    for n_var in sorted(by_dim.keys()):
        dim_stats = by_dim[n_var]
        print(f"\n>>> Decision Variables: D={n_var} ({len(dim_stats)} configurations)")
        print("-" * 100)
        
        # 表头
        header = (f"{'Algorithm':<18} {'Problem':<10} {'M':>3} {'Pop':>6} {'Gen':>6} {'Device':>6} "
                  f"{'Runs':>4} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
        print(header)
        print("-" * 100)
        
        # 排序并打印
        sorted_stats = sorted(dim_stats, key=lambda x: (x.algorithm, x.problem, x.n_obj, x.pop_size))
        for s in sorted_stats:
            row = (f"{s.algorithm:<18} {s.problem:<10} {s.n_obj:>3} {s.pop_size:>6} {s.n_gen:>6} {s.device:>6} "
                   f"{s.n_runs:>4} {format_time(s.time_mean):>10} {format_time(s.time_std):>10} "
                   f"{format_time(s.time_min):>10} {format_time(s.time_max):>10}")
            print(row)


def print_by_population(stats: List[ConfigStats]):
    """按种群大小分组打印统计"""
    if not stats:
        return
    
    # 按种群大小分组
    by_pop: Dict[int, List[ConfigStats]] = defaultdict(list)
    for s in stats:
        by_pop[s.pop_size].append(s)
    
    print(f"\n{'='*100}")
    print("按种群大小分组统计")
    print(f"{'='*100}")
    
    for pop_size in sorted(by_pop.keys()):
        pop_stats = by_pop[pop_size]
        print(f"\n>>> Population Size: P={pop_size} ({len(pop_stats)} configurations)")
        print("-" * 100)
        
        # 表头
        header = (f"{'Algorithm':<18} {'Problem':<10} {'M':>3} {'D':>4} {'Gen':>6} {'Device':>6} "
                  f"{'Runs':>4} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
        print(header)
        print("-" * 100)
        
        # 排序并打印
        sorted_stats = sorted(pop_stats, key=lambda x: (x.algorithm, x.problem, x.n_obj, x.n_var))
        for s in sorted_stats:
            row = (f"{s.algorithm:<18} {s.problem:<10} {s.n_obj:>3} {s.n_var:>4} {s.n_gen:>6} {s.device:>6} "
                   f"{s.n_runs:>4} {format_time(s.time_mean):>10} {format_time(s.time_std):>10} "
                   f"{format_time(s.time_min):>10} {format_time(s.time_max):>10}")
            print(row)


def export_to_csv(records: List[RuntimeRecord], stats: List[ConfigStats], output_path: Path):
    """导出统计结果到 CSV 文件"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 导出详细记录
    detail_file = output_path.parent / (output_path.stem + "_detail" + output_path.suffix)
    with open(detail_file, 'w') as f:
        f.write("algorithm,problem,n_var,n_obj,pop_size,n_gen,device,run_id,total_time,gen_time_mean,gen_time_std\n")
        for r in records:
            f.write(f"{r.algorithm},{r.problem},{r.n_var},{r.n_obj},{r.pop_size},{r.n_gen},{r.device},"
                   f"{r.run_id},{r.total_time},{r.gen_time_mean},{r.gen_time_std}\n")
    
    print(f"\nExported detailed records to: {detail_file}")
    
    # 导出配置统计
    stats_file = output_path.parent / (output_path.stem + "_summary" + output_path.suffix)
    with open(stats_file, 'w') as f:
        f.write("algorithm,problem,n_var,n_obj,pop_size,n_gen,device,n_runs,time_mean,time_std,time_min,time_max,time_median,gen_time_mean_mean\n")
        for s in sorted(stats, key=lambda x: (x.algorithm, x.problem, x.n_obj, x.n_var, x.pop_size)):
            f.write(f"{s.algorithm},{s.problem},{s.n_var},{s.n_obj},{s.pop_size},{s.n_gen},{s.device},"
                   f"{s.n_runs},{s.time_mean},{s.time_std},{s.time_min},{s.time_max},{s.time_median},{s.gen_time_mean_mean}\n")
    
    print(f"Exported summary statistics to: {stats_file}")


def print_statistics_summary(stats: List[ConfigStats]):
    """打印整体统计摘要"""
    if not stats:
        return
    
    print(f"\n{'='*80}")
    print("整体统计摘要")
    print(f"{'='*80}")
    
    # 总体统计
    all_times = []
    for s in stats:
        all_times.extend([s.time_mean] * s.n_runs)
    
    print(f"\n总配置数: {len(stats)}")
    print(f"总运行次数: {sum(s.n_runs for s in stats)}")
    print(f"\n运行时间分布:")
    print(f"  最小: {format_time(min(s.time_min for s in stats))}")
    print(f"  最大: {format_time(max(s.time_max for s in stats))}")
    print(f"  平均: {format_time(statistics.mean(s.time_mean for s in stats))}")
    print(f"  中位数: {format_time(statistics.median(s.time_mean for s in stats))}")
    
    # 按算法统计
    print(f"\n按算法统计:")
    by_algo: Dict[str, List[ConfigStats]] = defaultdict(list)
    for s in stats:
        by_algo[s.algorithm].append(s)
    
    for algo in sorted(by_algo.keys()):
        algo_stats = by_algo[algo]
        mean_time = statistics.mean(s.time_mean for s in algo_stats)
        total_runs = sum(s.n_runs for s in algo_stats)
        print(f"  {algo:<20}: 平均 {format_time(mean_time):>10} ({len(algo_stats)} configs, {total_runs} runs)")
    
    # 按设备统计
    print(f"\n按设备统计:")
    by_device: Dict[str, List[ConfigStats]] = defaultdict(list)
    for s in stats:
        by_device[s.device].append(s)
    
    for device in sorted(by_device.keys()):
        device_stats = by_device[device]
        mean_time = statistics.mean(s.time_mean for s in device_stats)
        total_runs = sum(s.n_runs for s in device_stats)
        print(f"  {device:<6}: 平均 {format_time(mean_time):>10} ({len(device_stats)} configs, {total_runs} runs)")
    
    print(f"{'='*80}")


def main():
    parser = argparse.ArgumentParser(
        description='统计 NSGA3 实验的运行时间',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 基本使用 - 扫描默认目录并打印汇总表
  python analyze_runtime.py
  
  # 指定数据目录
  python analyze_runtime.py --data-dir ../../data/nsga3-metric/results
  
  # 按算法分组显示
  python analyze_runtime.py --by-algorithm
  
  # 只查看特定问题的统计
  python analyze_runtime.py --by-problem DTLZ2
  
  # 按不同维度分组
  python analyze_runtime.py --by-objective
  python analyze_runtime.py --by-dimension
  python analyze_runtime.py --by-population
  
  # 导出到 CSV
  python analyze_runtime.py --output runtime_stats.csv
  
  # 只显示统计摘要
  python analyze_runtime.py --summary-only
        """
    )
    
    parser.add_argument('--data-dir', '-d', type=str, default='data/nsga3-metric/results',
                       help='结果数据目录路径 (默认: data/nsga3-metric/results)')
    parser.add_argument('--output', '-o', type=str, default=None,
                       help='导出 CSV 文件路径')
    parser.add_argument('--by-algorithm', '-a', action='store_true',
                       help='按算法分组显示')
    parser.add_argument('--by-problem', '-p', type=str, default=None,
                       help='按问题分组显示，可指定特定问题')
    parser.add_argument('--by-objective', '-m', action='store_true',
                       help='按目标数分组显示')
    parser.add_argument('--by-dimension', '-v', action='store_true',
                       help='按决策维度分组显示')
    parser.add_argument('--by-population', '-pop', action='store_true',
                       help='按种群大小分组显示')
    parser.add_argument('--summary-only', '-s', action='store_true',
                       help='只显示统计摘要')
    
    args = parser.parse_args()
    
    # 处理数据目录路径
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    data_dir = data_dir.resolve()
    
    print(f"Scanning results directory: {data_dir}")
    
    # 扫描结果
    records, stats = scan_results(data_dir)
    
    if not stats:
        print("No valid results found!")
        sys.exit(1)
    
    print(f"\nLoaded {len(records)} runtime records from {len(stats)} configurations")
    
    # 导出 CSV
    if args.output:
        export_to_csv(records, stats, Path(args.output))
    
    # 显示统计
    if args.summary_only:
        print_statistics_summary(stats)
    elif args.by_algorithm:
        print_by_algorithm(stats)
    elif args.by_problem is not None:
        print_by_problem(stats, args.by_problem)
    elif args.by_objective:
        print_by_objective(stats)
    elif args.by_dimension:
        print_by_dimension(stats)
    elif args.by_population:
        print_by_population(stats)
    else:
        # 默认显示汇总表和统计摘要
        print_statistics_summary(stats)
        print_summary_table(stats)
    
    print("\nDone!")


if __name__ == '__main__':
    main()
