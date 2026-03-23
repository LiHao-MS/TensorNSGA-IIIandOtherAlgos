#!/usr/bin/env python3
"""
SLURM 离散实验状态检测脚本
==========================

基于 YAML 配置文件生成期望任务列表，与 results/ 目录中的实际结果文件进行对比：
- 检查哪些试验已完成
- 检查哪些试验缺失（pending）
- 检查哪些试验结果无效
- 识别 results/ 中多余的结果文件（不在 YAML 配置中）
- 输出详细统计信息

用法:
    python check_experiments.py [--data-dir DATA_DIR] [--config CONFIG]

示例:
    python check_experiments.py
    python check_experiments.py --data-dir ../../data/disc_exp
    python check_experiments.py --config config/full_compare.yaml -t
"""

import sys
import os
import re
import json
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Set, Tuple
from collections import defaultdict

# 自动检测项目根目录
SCRIPT_DIR = Path(__file__).parent.resolve()
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent

# 添加项目路径
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'exp_design'))

from exp_design.utils import load_yaml_config, expand_matrix_config


@dataclass
class Task:
    """离散实验任务定义"""
    algorithm: str
    problem: str
    n_var: int
    n_obj: int
    pop_size: int
    n_gen: int
    data_type: str      # 'bool' or 'int'
    device: str         # 'cpu' or 'cuda'
    n_runs: int
    n_warmup: int
    seed: int
    
    @property
    def result_filename(self) -> str:
        """生成结果文件名"""
        return f"{self.algorithm}_{self.problem}_M{self.n_obj}_D{self.n_var}_P{self.pop_size}_G{self.n_gen}_{self.data_type}_{self.device}.json"
    
    @property
    def task_id(self) -> str:
        """生成任务唯一标识"""
        return f"{self.algorithm}_{self.problem}_M{self.n_obj}_D{self.n_var}_P{self.pop_size}_G{self.n_gen}_{self.data_type}_{self.device}"
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class TaskResult:
    """任务执行结果"""
    task: Optional[Task]  # None 表示多余的结果文件（不在期望任务中）
    status: str  # "completed", "invalid", "pending", "orphan"
    result_file: Optional[Path] = None
    error_message: Optional[str] = None


def task_from_dict(task_dict: Dict) -> Task:
    """从字典创建 Task 对象"""
    return Task(
        algorithm=task_dict.get('algorithm', 'unknown'),
        problem=task_dict.get('problem_name', 'MOKnapsack'),
        n_var=task_dict.get('n_var', 100),
        n_obj=task_dict.get('n_obj', 3),
        pop_size=task_dict.get('pop_size', 100),
        n_gen=task_dict.get('n_gen', 500),
        data_type=task_dict.get('data_type', 'bool'),
        device=task_dict.get('device', 'cpu'),
        n_runs=task_dict.get('n_runs', 10),
        n_warmup=task_dict.get('n_warmup', 0),
        seed=task_dict.get('seed', 42),
    )


def parse_result_filename(filename: str) -> Optional[Dict]:
    """
    解析结果文件名，提取任务参数
    
    文件名格式: {algorithm}_{problem}_M{n_obj}_D{n_var}_P{pop_size}_G{n_gen}_{data_type}_{device}.json
    
    Returns:
        包含任务参数的字典，或 None（如果无法解析）
    """
    # 移除 .json 后缀
    if filename.endswith('.json'):
        name = filename[:-5]
    else:
        return None
    
    # 尝试匹配模式
    # 格式: algorithm_problem_M{n_obj}_D{n_var}_P{pop_size}_G{n_gen}_{data_type}_{device}
    # 例如: discrete_nsga3_MOKnapsack_M3_D100_P50_G2000_bool_cpu
    pattern = r'^(.+)_(.+)_M(\d+)_D(\d+)_P(\d+)_G(\d+)_(bool|int)_(cpu|cuda)$'
    match = re.match(pattern, name)
    
    if match:
        return {
            'algorithm': match.group(1),
            'problem_name': match.group(2),
            'n_obj': int(match.group(3)),
            'n_var': int(match.group(4)),
            'pop_size': int(match.group(5)),
            'n_gen': int(match.group(6)),
            'data_type': match.group(7),
            'device': match.group(8),
        }
    
    return None


def check_result_file(result_path: Path) -> Tuple[str, Optional[str]]:
    """
    检查结果文件的状态
    
    Args:
        result_path: 结果文件路径
    
    Returns:
        (status, error_message)
        status: "completed", "invalid"
    """
    if not result_path.exists():
        return "missing", None
    
    try:
        with open(result_path, 'r') as f:
            data = json.load(f)
        
        # 检查必要的字段
        required_fields = ['algorithm', 'problem', 'n_var', 'n_obj', 'pop_size', 'n_gen', 'data_type']
        for field in required_fields:
            if field not in data:
                return "invalid", f"Missing field: {field}"
        
        # 检查运行是否成功完成
        if 'time_mean' not in data:
            return "invalid", "Missing time_mean"
        
        # 检查是否有运行数据
        if 'individual_results' not in data or not data['individual_results']:
            return "invalid", "No individual_results data"
        
        return "completed", None
        
    except json.JSONDecodeError as e:
        return "invalid", f"JSON parse error: {e}"
    except Exception as e:
        return "invalid", f"Error reading file: {e}"


def load_expected_tasks_from_config(config_path: Path) -> List[Task]:
    """
    从 YAML 配置文件加载期望任务列表
    
    使用与 generate_slurm_jobs.py 相同的逻辑：
    1. 加载 YAML 配置
    2. 使用 expand_matrix_config 展开 matrix
    3. 转换为 Task 对象列表
    """
    config = load_yaml_config(config_path)
    task_dicts = expand_matrix_config(config)
    
    tasks = []
    for task_dict in task_dicts:
        task = task_from_dict(task_dict)
        tasks.append(task)
    
    return tasks


def check_experiments(data_dir: Path, config_path: Path) -> Dict:
    """
    检查所有实验状态
    
    基于 YAML 配置生成期望任务列表，与 results/ 目录中的实际结果文件进行对比
    
    Returns:
        包含检查结果的字典
    """
    print(f"\n{'='*70}")
    print(f"SLURM 离散实验状态检测")
    print(f"{'='*70}")
    print(f"数据目录: {data_dir}")
    print(f"配置文件: {config_path}")
    print()
    
    results = {
        'total_tasks': 0,
        'completed': [],
        'invalid': [],
        'pending': [],  # 待运行（结果文件不存在）
        'orphan': [],   # 多余的结果文件（不在 YAML 配置中）
        'by_algorithm': defaultdict(lambda: {'total': 0, 'completed': 0, 'invalid': 0, 'pending': 0}),
        'by_problem': defaultdict(lambda: {'total': 0, 'completed': 0, 'invalid': 0, 'pending': 0}),
        'by_data_type': defaultdict(lambda: {'total': 0, 'completed': 0, 'invalid': 0, 'pending': 0}),
    }
    
    # 1. 从 YAML 配置加载期望任务列表
    try:
        expected_tasks = load_expected_tasks_from_config(config_path)
        print(f"✓ 从配置文件加载期望任务: {len(expected_tasks)} 个")
    except Exception as e:
        print(f"✗ 加载配置文件失败: {e}")
        return results
    
    if not expected_tasks:
        print("✗ 配置文件中没有任务")
        return results
    
    # 创建任务 ID 到 Task 的映射
    expected_task_map: Dict[str, Task] = {}
    for task in expected_tasks:
        expected_task_map[task.task_id] = task
    
    results['total_tasks'] = len(expected_tasks)
    print(f"\n总计期望任务数: {len(expected_tasks)}")
    
    # 统计 CPU/GPU 任务数
    cpu_count = sum(1 for t in expected_tasks if t.device == 'cpu')
    gpu_count = sum(1 for t in expected_tasks if t.device == 'cuda')
    bool_count = sum(1 for t in expected_tasks if t.data_type == 'bool')
    int_count = sum(1 for t in expected_tasks if t.data_type == 'int')
    print(f"  - CPU 任务: {cpu_count} 个")
    print(f"  - GPU 任务: {gpu_count} 个")
    print(f"  - bool 类型: {bool_count} 个")
    print(f"  - int 类型: {int_count} 个")
    print()
    
    # 2. 扫描 results 目录中的所有结果文件
    results_dir = data_dir / "results"
    
    if not results_dir.exists():
        print(f"✗ 结果目录不存在: {results_dir}")
        # 所有期望任务都是 pending
        for task in expected_tasks:
            task_result = TaskResult(
                task=task,
                status="pending",
                result_file=None
            )
            results['pending'].append(task_result)
            results['by_algorithm'][task.algorithm]['total'] += 1
            results['by_algorithm'][task.algorithm]['pending'] += 1
            results['by_problem'][task.problem]['total'] += 1
            results['by_problem'][task.problem]['pending'] += 1
            results['by_data_type'][task.data_type]['total'] += 1
            results['by_data_type'][task.data_type]['pending'] += 1
        return results
    
    print(f"扫描结果目录: {results_dir}")
    
    # 3. 扫描所有结果文件，识别哪些是期望的，哪些是多余的
    result_files_checked = 0
    orphan_files = []
    
    for result_file in results_dir.glob("*.json"):
        result_files_checked += 1
        parsed = parse_result_filename(result_file.name)
        
        if parsed is None:
            # 无法解析的文件名，标记为无效
            orphan_files.append((result_file, "无法解析文件名"))
            continue
        
        # 构建任务 ID
        task_id = f"{parsed['algorithm']}_{parsed['problem_name']}_M{parsed['n_obj']}_D{parsed['n_var']}_P{parsed['pop_size']}_G{parsed['n_gen']}_{parsed['data_type']}_{parsed['device']}"
        
        if task_id not in expected_task_map:
            # 多余的结果文件（不在 YAML 配置中）
            orphan_files.append((result_file, task_id))
    
    print(f"  扫描到 {result_files_checked} 个结果文件")
    if orphan_files:
        print(f"  发现 {len(orphan_files)} 个多余的结果文件（不在 YAML 配置中）")
    print()
    
    # 处理多余的结果文件
    for result_file, info in orphan_files:
        status, error_msg = check_result_file(result_file)
        task_result = TaskResult(
            task=None,  # 没有对应的期望任务
            status="orphan",
            result_file=result_file,
            error_message=info if isinstance(info, str) else f"未在配置中找到: {info}"
        )
        results['orphan'].append(task_result)
    
    # 4. 检查每个期望任务的状态
    print(f"{'='*70}")
    print("正在检查每个期望任务的状态...")
    print(f"{'='*70}")
    
    for i, task in enumerate(expected_tasks, 1):
        result_file = results_dir / task.result_filename
        status, error_msg = check_result_file(result_file)
        
        task_result = TaskResult(
            task=task,
            status=status,
            result_file=result_file if result_file.exists() else None,
            error_message=error_msg
        )
        
        # 更新统计
        results['by_algorithm'][task.algorithm]['total'] += 1
        results['by_problem'][task.problem]['total'] += 1
        results['by_data_type'][task.data_type]['total'] += 1
        
        if status == "completed":
            results['completed'].append(task_result)
            results['by_algorithm'][task.algorithm]['completed'] += 1
            results['by_problem'][task.problem]['completed'] += 1
            results['by_data_type'][task.data_type]['completed'] += 1
        elif status == "invalid":
            results['invalid'].append(task_result)
            results['by_algorithm'][task.algorithm]['invalid'] += 1
            results['by_problem'][task.problem]['invalid'] += 1
            results['by_data_type'][task.data_type]['invalid'] += 1
        elif status == "missing":
            task_result.status = "pending"
            results['pending'].append(task_result)
            results['by_algorithm'][task.algorithm]['pending'] += 1
            results['by_problem'][task.problem]['pending'] += 1
            results['by_data_type'][task.data_type]['pending'] += 1
        
        # 显示进度
        if i % 100 == 0 or i == len(expected_tasks):
            print(f"  已检查: {i}/{len(expected_tasks)} ({i*100//len(expected_tasks)}%)")
    
    return results


def print_summary(results: Dict):
    """打印汇总统计"""
    total = results['total_tasks']
    completed = len(results['completed'])
    invalid = len(results['invalid'])
    pending = len(results['pending'])
    orphan = len(results['orphan'])
    
    print(f"\n{'='*70}")
    print("检测结果汇总")
    print(f"{'='*70}")
    print(f"\n期望任务总数:     {total:>5}")
    print(f"  ├─ 已完成:      {completed:>5} ({completed*100//max(total,1)}%)")
    print(f"  ├─ 结果无效:     {invalid:>5} ({invalid*100//max(total,1)}%)")
    print(f"  └─ 待运行:      {pending:>5} ({pending*100//max(total,1)}%)")
    
    if orphan > 0:
        print(f"\n多余结果文件:     {orphan:>5} (不在 YAML 配置中)")
    
    print()
    
    if total > 0:
        completion_rate = completed / total * 100
        invalid_rate = invalid / total * 100
        print(f"完成率: {completion_rate:.1f}%")
        if invalid > 0:
            print(f"无效率: {invalid_rate:.1f}%")
    
    print()


def print_by_algorithm(results: Dict):
    """按算法打印统计"""
    print(f"{'='*70}")
    print("按算法统计")
    print(f"{'='*70}")
    print(f"{'Algorithm':<18} {'Total':>7} {'Done':>7} {'Invalid':>7} {'Pending':>8} {'Rate':>7}")
    print("-" * 70)
    
    for algo, stats in sorted(results['by_algorithm'].items()):
        total = stats['total']
        completed = stats['completed']
        invalid = stats['invalid']
        pending = stats['pending']
        rate = f"{completed*100//max(total,1)}%"
        print(f"{algo:<18} {total:>7} {completed:>7} {invalid:>7} {pending:>8} {rate:>7}")
    print()


def print_by_problem(results: Dict):
    """按问题打印统计"""
    print(f"{'='*70}")
    print("按问题统计")
    print(f"{'='*70}")
    print(f"{'Problem':<18} {'Total':>7} {'Done':>7} {'Invalid':>7} {'Pending':>8} {'Rate':>7}")
    print("-" * 70)
    
    for prob, stats in sorted(results['by_problem'].items()):
        total = stats['total']
        completed = stats['completed']
        invalid = stats['invalid']
        pending = stats['pending']
        rate = f"{completed*100//max(total,1)}%"
        print(f"{prob:<18} {total:>7} {completed:>7} {invalid:>7} {pending:>8} {rate:>7}")
    print()


def print_by_data_type(results: Dict):
    """按数据类型打印统计"""
    print(f"{'='*70}")
    print("按数据类型统计")
    print(f"{'='*70}")
    print(f"{'Data Type':<12} {'Total':>7} {'Done':>7} {'Invalid':>7} {'Pending':>8} {'Rate':>7}")
    print("-" * 70)
    
    for dtype, stats in sorted(results['by_data_type'].items()):
        total = stats['total']
        completed = stats['completed']
        invalid = stats['invalid']
        pending = stats['pending']
        rate = f"{completed*100//max(total,1)}%"
        print(f"{dtype:<12} {total:>7} {completed:>7} {invalid:>7} {pending:>8} {rate:>7}")
    print()


def print_pending_tasks(results: Dict, limit: int = 20):
    """打印待运行的任务列表"""
    pending = results['pending']
    if not pending:
        return
    
    print(f"{'='*70}")
    print(f"待运行的任务 (共 {len(pending)} 个)")
    print(f"{'='*70}")
    
    for i, task_result in enumerate(pending[:limit], 1):
        t = task_result.task
        print(f"{i:3d}. {t.algorithm:<18} {t.problem:<14} M={t.n_obj:<2} D={t.n_var:<4} "
              f"P={t.pop_size:<5} G={t.n_gen:<5} {t.data_type:<5} {t.device}")
    
    if len(pending) > limit:
        print(f"\n... 还有 {len(pending) - limit} 个任务未显示")
    print()


def print_invalid_tasks(results: Dict, limit: int = 10):
    """打印结果无效的任务列表"""
    invalid = results['invalid']
    if not invalid:
        return
    
    print(f"{'='*70}")
    print(f"结果无效的任务 (共 {len(invalid)} 个)")
    print(f"{'='*70}")
    
    for i, task_result in enumerate(invalid[:limit], 1):
        t = task_result.task
        error = task_result.error_message or "Unknown"
        print(f"{i:3d}. {t.task_id}")
        print(f"     错误: {error}")
    
    if len(invalid) > limit:
        print(f"\n... 还有 {len(invalid) - limit} 个任务未显示")
    print()


def print_orphan_files(results: Dict, limit: int = 10):
    """打印多余的结果文件列表"""
    orphan = results['orphan']
    if not orphan:
        return
    
    print(f"{'='*70}")
    print(f"多余的结果文件 (共 {len(orphan)} 个，不在 YAML 配置中)")
    print(f"{'='*70}")
    
    for i, task_result in enumerate(orphan[:limit], 1):
        result_file = task_result.result_file
        info = task_result.error_message or ""
        print(f"{i:3d}. {result_file.name}")
        if info:
            print(f"     说明: {info[:80]}")
    
    if len(orphan) > limit:
        print(f"\n... 还有 {len(orphan) - limit} 个文件未显示")
    print()


def generate_resubmit_script(results: Dict, data_dir: Path, output_file: Optional[Path] = None):
    """生成重新提交待运行任务的脚本"""
    pending = results['pending']
    if not pending:
        print("没有待运行的任务，无需生成重新提交脚本")
        return
    
    if output_file is None:
        output_file = data_dir / "resubmit_pending.sh"
    
    # 分离 CPU 和 GPU 任务
    cpu_pending = [t for t in pending if t.task.device == 'cpu']
    gpu_pending = [t for t in pending if t.task.device == 'cuda']
    
    script_content = f"""#!/bin/bash
# 重新提交待运行任务的脚本
# 自动生成于 {os.popen('date').read().strip()}
# 共 {len(pending)} 个待运行任务 (CPU: {len(cpu_pending)}, GPU: {len(gpu_pending)})

cd "$(dirname "$0")"

"""
    
    if cpu_pending:
        script_content += f"""
# ===== CPU 任务 ({len(cpu_pending)} 个) =====
echo "提交 CPU 待运行任务..."

"""
        for task_result in cpu_pending:
            t = task_result.task
            script_content += f"""
# {t.algorithm} on {t.problem} M={t.n_obj} D={t.n_var} ({t.data_type})
sbatch --job-name=resubmit_cpu_{t.algorithm}_{t.problem}_M{t.n_obj} \\
    --cpus-per-task=3 --mem=16G \\
    --wrap="python {os.path.relpath(Path(__file__).parent.parent / 'core', data_dir)}/run_single_task.py \\
    --algorithm {t.algorithm} --problem {t.problem} --n-var {t.n_var} --n-obj {t.n_obj} \\
    --pop-size {t.pop_size} --n-gen {t.n_gen} --data-type {t.data_type} --device {t.device} \\
    --n-runs {t.n_runs} --n-warmup {t.n_warmup} --seed {t.seed} \\
    --output-dir results"
"""
    
    if gpu_pending:
        script_content += f"""

# ===== GPU 任务 ({len(gpu_pending)} 个) =====
echo "提交 GPU 待运行任务..."

"""
        for task_result in gpu_pending:
            t = task_result.task
            script_content += f"""
# {t.algorithm} on {t.problem} M={t.n_obj} D={t.n_var} ({t.data_type})
sbatch --job-name=resubmit_gpu_{t.algorithm}_{t.problem}_M{t.n_obj} \\
    --cpus-per-task=2 --gres=gpu:1 \\
    --wrap="python {os.path.relpath(Path(__file__).parent.parent / 'core', data_dir)}/run_single_task.py \\
    --algorithm {t.algorithm} --problem {t.problem} --n-var {t.n_var} --n-obj {t.n_obj} \\
    --pop-size {t.pop_size} --n-gen {t.n_gen} --data-type {t.data_type} --device {t.device} \\
    --n-runs {t.n_runs} --n-warmup {t.n_warmup} --seed {t.seed} \\
    --output-dir results"
"""
    
    script_content += f"""

echo "重新提交完成"
"""
    
    with open(output_file, 'w') as f:
        f.write(script_content)
    
    output_file.chmod(0o755)
    print(f"✓ 生成重新提交脚本: {output_file}")
    print(f"  - CPU 任务: {len(cpu_pending)} 个")
    print(f"  - GPU 任务: {len(gpu_pending)} 个")


def export_pending_tasks(results: Dict, data_dir: Path, output_file: Optional[Path] = None):
    """导出待运行任务列表到 CSV"""
    pending = results['pending']
    if not pending:
        return
    
    if output_file is None:
        output_file = data_dir / "pending_tasks.csv"
    
    with open(output_file, 'w') as f:
        f.write("algorithm,problem,n_var,n_obj,pop_size,n_gen,data_type,device,n_runs,n_warmup,seed\n")
        for task_result in pending:
            t = task_result.task
            f.write(f"{t.algorithm},{t.problem},{t.n_var},{t.n_obj},{t.pop_size},"
                   f"{t.n_gen},{t.data_type},{t.device},{t.n_runs},{t.n_warmup},{t.seed}\n")
    
    print(f"✓ 导出待运行任务列表: {output_file}")


def export_pending_tasks_as_txt(results: Dict, data_dir: Path):
    """导出待运行任务列表为 tasks_cpu.txt / tasks_gpu.txt 格式，可直接用于补任务"""
    pending = results['pending']
    if not pending:
        print("没有待运行的任务，无需导出")
        return
    
    # 分离 CPU 和 GPU 任务
    cpu_pending = [t for t in pending if t.task.device == 'cpu']
    gpu_pending = [t for t in pending if t.task.device == 'cuda']
    
    # 导出 CPU 任务
    if cpu_pending:
        cpu_file = data_dir / "tasks_cpu_append.txt"
        with open(cpu_file, 'w') as f:
            for task_result in cpu_pending:
                t = task_result.task
                f.write(f"{t.algorithm},{t.problem},{t.n_var},{t.n_obj},{t.pop_size},"
                       f"{t.n_gen},{t.data_type},{t.device},{t.n_runs},{t.n_warmup},{t.seed}\n")
        print(f"✓ 导出 CPU 待运行任务: {cpu_file} ({len(cpu_pending)} 个任务)")
    
    # 导出 GPU 任务
    if gpu_pending:
        gpu_file = data_dir / "tasks_gpu_append.txt"
        with open(gpu_file, 'w') as f:
            for task_result in gpu_pending:
                t = task_result.task
                f.write(f"{t.algorithm},{t.problem},{t.n_var},{t.n_obj},{t.pop_size},"
                       f"{t.n_gen},{t.data_type},{t.device},{t.n_runs},{t.n_warmup},{t.seed}\n")
        print(f"✓ 导出 GPU 待运行任务: {gpu_file} ({len(gpu_pending)} 个任务)")


def main():
    parser = argparse.ArgumentParser(
        description='检查 SLURM 离散实验任务状态（基于 YAML 配置）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 基本检查（使用默认配置）
  python check_experiments.py
  
  # 指定数据目录和配置文件
  python check_experiments.py --data-dir ../../data/disc_exp --config full_compare.yaml
  
  # 生成重新提交脚本（仅待运行任务）
  python check_experiments.py --generate-resubmit
  
  # 导出待运行任务列表
  python check_experiments.py --export-pending
  
  # 导出待运行任务为 tasks.txt 格式（直接用于补任务）
  python check_experiments.py --export-tasks-txt
        """
    )
    
    parser.add_argument('--data-dir', '-d', type=str, default="data/disc_exp",
                       help='数据目录路径 (默认: data/disc_exp)')
    parser.add_argument('--config', '-c', type=str, default="full_compare.yaml",
                       help='YAML 配置文件路径 (默认: full_compare.yaml)')
    parser.add_argument('--generate-resubmit', '-gr', action='store_true',
                       help='生成重新提交待运行任务的脚本')
    parser.add_argument('--export-pending', '-e', action='store_true',
                       help='导出待运行任务列表到 CSV')
    parser.add_argument('--export-tasks-txt', '-t', action='store_true',
                       help='导出待运行任务为 tasks.txt 格式 (可直接用于补任务)')
    parser.add_argument('--show-all-pending', '-a', action='store_true',
                       help='显示所有待运行任务 (默认最多显示 20 个)')
    parser.add_argument('--quiet', '-q', action='store_true',
                       help='安静模式，只输出汇总信息')
    
    args = parser.parse_args()
    
    # 处理数据目录路径
    if args.data_dir is None:
        data_dir = PROJECT_ROOT / 'data' / 'disc_exp'
    else:
        data_dir = Path(args.data_dir)
        if not data_dir.is_absolute():
            data_dir = PROJECT_ROOT / data_dir
    
    data_dir = data_dir.resolve()
    
    if not data_dir.exists():
        print(f"✗ 数据目录不存在: {data_dir}")
        sys.exit(1)
    
    # 处理配置文件路径
    config_path = Path(args.config)
    if not config_path.is_absolute():
        # 尝试相对于 config/ 目录
        config_in_dir = SCRIPT_DIR.parent / 'config' / config_path
        if config_in_dir.exists():
            config_path = config_in_dir
        else:
            # 尝试相对于当前工作目录
            config_path = Path.cwd() / config_path
    
    if not config_path.exists():
        print(f"✗ 配置文件不存在: {config_path}")
        sys.exit(1)
    
    # 执行检查
    results = check_experiments(data_dir, config_path)
    
    if results['total_tasks'] == 0:
        sys.exit(1)
    
    # 打印详细结果
    if not args.quiet:
        print_summary(results)
        print_by_algorithm(results)
        print_by_problem(results)
        print_by_data_type(results)
        
        # 显示多余的结果文件
        if results['orphan']:
            print_orphan_files(results)
        
        pending_limit = 999999 if args.show_all_pending else 20
        print_pending_tasks(results, limit=pending_limit)
        
        if results['invalid']:
            print_invalid_tasks(results)
    else:
        # 安静模式只打印关键信息
        total = results['total_tasks']
        completed = len(results['completed'])
        invalid = len(results['invalid'])
        pending = len(results['pending'])
        orphan = len(results['orphan'])
        print(f"Total: {total}, Completed: {completed} ({completed*100//max(total,1)}%), Invalid: {invalid}, Pending: {pending}, Orphan: {orphan}")
    
    # 生成重新提交脚本（仅针对待运行任务）
    if args.generate_resubmit and results['pending']:
        generate_resubmit_script(results, data_dir)
    
    # 导出待运行任务
    if args.export_pending and results['pending']:
        export_pending_tasks(results, data_dir)
    
    # 导出待运行任务为 tasks.txt 格式（分 CPU/GPU）
    if args.export_tasks_txt and results['pending']:
        export_pending_tasks_as_txt(results, data_dir)
    
    # 退出码
    if results['pending'] or results['invalid']:
        sys.exit(1)
    else:
        print("✓ 所有期望任务已完成！")
        if results['orphan']:
            print(f"  (注意: 还有 {len(results['orphan'])} 个多余的结果文件)")
        sys.exit(0)


if __name__ == '__main__':
    main()
