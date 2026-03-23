"""
NSGA3 算法对比脚本 (YAML配置版)
==============================

从 YAML 配置文件读取实验配置，支持：
- base + variants: 基础配置 + 变体覆盖
- matrix: 矩阵展开生成多组实验
- 多 GPU 并行: 自动分配任务到多张显卡
- 多 CPU 并行: 支持3-4个CPU任务并行，自动核心绑定
- 即时数据记录: 每个任务完成后立即保存
- 断点续跑: 支持从上次中断处继续运行

用法:
    # 运行 config/ 目录下所有 yaml
    python exp_design/nsga3_compare/run_comparison.py
    
    # 运行单个配置文件
    python exp_design/nsga3_compare/run_comparison.py algorithm_compare.yaml
    
    # 从指定时间戳目录断点续跑
    python exp_design/nsga3_compare/run_comparison.py --resume 20250202_143052
    
    # 自定义并行度（GPU默认2，CPU默认4）
    python exp_design/nsga3_compare/run_comparison.py --workers 2 --cpu-workers 4
    
    # 查看所有可用配置
    python run_comparison.py --list

输出:
- data/algo_compare/YYYYMMDD_HHMMSS/    # 时间戳目录
  - {config_name}_state.json            # 状态文件
  - {config_name}_summary.json          # 摘要文件
  - data/                               # 单个任务结果
    - {config_name}_task_0001_xxx.json
    - {config_name}_task_0002_xxx.json
    - ...
  - logs/                               # 详细日志
  - *.yaml                              # 配置备份

多 GPU/CPU 说明:
- GPU 任务按轮询方式分配到各显卡 (GPU 0, GPU 1, GPU 0, ...)
- CPU 任务并行运行，自动绑定到不同核心组避免互相干扰
- 每个任务完成后立即保存结果，支持断点续跑
"""

import json
import sys
import os
import shutil
import subprocess
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
import signal
from datetime import datetime

# 获取项目根目录 (graduation/)
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), '../..')
PROJECT_ROOT = os.path.abspath(PROJECT_ROOT)

# 添加关键路径
sys.path.insert(0, PROJECT_ROOT)  # graduation/
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))  # graduation/src/
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'exp_design/nsga3_compare'))  # 为了导入core模块

# 必须在导入 torch 前设置 CUDA_VISIBLE_DEVICES 的 spawn 方式
mp.set_start_method('spawn', force=True)

import torch

# 导入拆分出的模块
from core.experiment_utils import (
    is_gpu_task, variant_to_config, generate_task_id
)
from exp_design.utils import (
    ExperimentState, TaskInfo,
    load_yaml_config, expand_matrix_config, get_cpu_core_groups, list_available_configs
)

# 导入实验运行器
from core.experiment_runner import run_experiment


CONFIG_DIR = Path(__file__).parent / 'config'
BASE_SAVE_DIR = Path(__file__).parent / 'data' / 'disc'


def run_single_task(task_data: Tuple) -> Dict:
    """
    在子进程中运行单个实验任务
    
    Args:
        task_data: (task_info_dict, save_dir)
    Returns:
        任务结果字典
    """
    # 子进程忽略 Ctrl+C，由主进程处理
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    
    task_info_dict, save_dir = task_data
    task = TaskInfo.from_dict(task_info_dict)
    
    # 设置 GPU 设备（如果需要）
    if task.gpu_id >= 0:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(task.gpu_id)
        if hasattr(torch.cuda, '_initialized'):
            torch.cuda._initialized = False
        try:
            torch.cuda.init()
        except:
            pass
    
    # 设置 CPU 核心绑定（仅 CPU 任务）
    if task.cpu_cores and task.gpu_id < 0:
        try:
            pid = os.getpid()
            subprocess.run(['taskset', '-pc', task.cpu_cores, str(pid)], 
                          capture_output=True, check=False)
        except:
            pass
    
    # 创建配置
    cfg = variant_to_config(task.variant)
    
    # 设备信息用于显示
    if task.gpu_id >= 0:
        device_info = f'GPU:{task.gpu_id}'
    else:
        device_info = f'CPU[{task.cpu_cores}]' if task.cpu_cores else 'CPU'
    
    # 设置日志文件
    if save_dir:
        logs_dir = Path(save_dir) / 'logs'
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_file = logs_dir / f'task_{task.display_idx:04d}_{task.task_id}.log'
        cfg.quiet = True
        cfg.log_file = str(log_file)
    
    # 构建基础结果
    result = {
        'task_id': task.task_id,
        'orig_idx': task.orig_idx,
        'display_idx': task.display_idx,
        'gpu_id': task.gpu_id,
        'cpu_cores': task.cpu_cores,
        'algorithm': cfg.algorithm,
        'problem': cfg.problem_name,
        'n_obj': cfg.n_obj,
        'pop_size': cfg.pop_size,
        'n_gen': cfg.n_gen,
        'status': 'running',
    }
    
    try:
        # 运行实验
        exp_result = run_experiment(cfg)
        
        result.update({
            'status': 'success',
            **exp_result,
        })
        
        # 生成显示字符串
        if cfg.run_mode == 'time':
            result['_display'] = (
                f"[{task.display_idx}] [{device_info}] {cfg.algorithm} on {cfg.problem_name} "
                f"(M={cfg.n_obj}, Pop={cfg.pop_size}) ✓ Time={exp_result['time_mean']:.2f}s"
            )
        else:
            result['_display'] = (
                f"[{task.display_idx}] [{device_info}] {cfg.algorithm} on {cfg.problem_name} "
                f"(M={cfg.n_obj}, Pop={cfg.pop_size}) "
                f"✓ IGD={exp_result.get('igd_mean', 0):.4f}, Time={exp_result['time_mean']:.2f}s"
            )
            
    except Exception as e:
        import traceback
        error_msg = str(e)
        result.update({
            'status': 'failed',
            'error': error_msg,
        })
        result['_display'] = (
            f"[{task.display_idx}] [{device_info}] {cfg.algorithm} on {cfg.problem_name} "
            f"✗ FAILED: {error_msg}"
        )
        result['_traceback'] = traceback.format_exc()
    
    return result


def run_config_file(
    yaml_path: Path,
    state: ExperimentState,
    max_workers: int = 2,
    cpu_workers: int = 4,
) -> bool:
    """
    运行单个配置文件中的所有实验
    
    Args:
        yaml_path: YAML配置文件路径
        state: 实验状态管理器
        max_workers: GPU并行数
        cpu_workers: CPU并行数
    Returns:
        是否成功完成
    """
    config = load_yaml_config(yaml_path)
    name = config.get('name', yaml_path.stem)
    description = config.get('description', '')
    
    print("=" * 70)
    print(f"Config: {name}")
    print(f"File: {yaml_path.name}")
    if description:
        print(f"Description: {description}")
    print("=" * 70)
    print()
    
    # 如果是断点续跑，state 已经包含任务
    if not state.tasks:
        # 新实验：展开配置并添加任务
        variants = expand_matrix_config(config)
        state.add_tasks(variants, generate_task_id)
    
    pending_tasks = state.get_pending_tasks()
    total = len(state.tasks)
    pending_count = len(pending_tasks)
    
    if pending_count == 0:
        print("All tasks completed!")
        return True
    
    # 检测 GPU
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    
    # 分离 GPU 和 CPU 任务
    gpu_pending = [t for t in pending_tasks if is_gpu_task(t.variant) and n_gpus > 0]
    cpu_pending = [t for t in pending_tasks if not (is_gpu_task(t.variant) and n_gpus > 0)]
    
    # 获取CPU核心组 (只使用物理核心，避免超线程竞争)
    cpu_core_groups = get_cpu_core_groups(cpu_workers)
    
    print(f"Total tasks: {total}, Pending: {pending_count}")
    print(f"GPU tasks: {len(gpu_pending)} (GPUs: {n_gpus})")
    print(f"CPU tasks: {len(cpu_pending)} (workers: {cpu_workers})")
    print(f"Core groups (physical only): {cpu_core_groups[:min(cpu_workers, len(cpu_core_groups))]}")
    print()
    
    start_time = time.time()
    
    # ========== Phase 1: GPU 任务 ==========
    if gpu_pending:
        print(f"[Phase 1] Running {len(gpu_pending)} GPU tasks...")
        print("-" * 70)
        
        # 准备任务数据
        task_data_list = []
        for i, task in enumerate(gpu_pending):
            task.gpu_id = i % n_gpus  # 轮询分配 GPU
            task_data_list.append((task.to_dict(), str(state.save_dir)))
        
        # 并行执行
        gpu_worker_count = min(max_workers, n_gpus, len(gpu_pending))
        completed = 0
        failed = 0
        
        with ProcessPoolExecutor(max_workers=gpu_worker_count) as executor:
            future_to_task = {
                executor.submit(run_single_task, td): task
                for td, task in zip(task_data_list, gpu_pending)
            }
            
            try:
                for future in as_completed(future_to_task):
                    task = future_to_task[future]
                    try:
                        result = future.result()
                        state.mark_task_complete(task.task_id, result)
                        
                        if result['status'] == 'success':
                            completed += 1
                        else:
                            failed += 1
                        
                        print(result.get('_display', f"Task {task.display_idx} completed"))
                        state.print_progress()
                        
                    except Exception as e:
                        print(f"✗ Task {task.display_idx} crashed: {e}")
                        state.mark_task_failed(task.task_id, str(e))
                        failed += 1
                        
            except KeyboardInterrupt:
                print("\n[!] Interrupted, cancelling...")
                for future in future_to_task:
                    future.cancel()
                executor.shutdown(wait=False)
                raise
        
        print(f"-" * 70)
        print(f"GPU Phase: {completed} success, {failed} failed\n")
    
    # ========== Phase 2: CPU 任务 ==========
    if cpu_pending:
        print(f"[Phase 2] Running {len(cpu_pending)} CPU tasks...")
        print("-" * 70)
        
        # 准备任务数据
        task_data_list = []
        for i, task in enumerate(cpu_pending):
            task.cpu_cores = cpu_core_groups[i % len(cpu_core_groups)]
            task_data_list.append((task.to_dict(), str(state.save_dir)))
        
        # 并行执行
        cpu_worker_count = min(cpu_workers, len(cpu_pending))
        completed = 0
        failed = 0
        
        with ProcessPoolExecutor(max_workers=cpu_worker_count) as executor:
            future_to_task = {
                executor.submit(run_single_task, td): task
                for td, task in zip(task_data_list, cpu_pending)
            }
            
            try:
                for future in as_completed(future_to_task):
                    task = future_to_task[future]
                    try:
                        result = future.result()
                        state.mark_task_complete(task.task_id, result)
                        
                        if result['status'] == 'success':
                            completed += 1
                        else:
                            failed += 1
                        
                        print(result.get('_display', f"Task {task.display_idx} completed"))
                        state.print_progress()
                        
                    except Exception as e:
                        print(f"✗ Task {task.display_idx} crashed: {e}")
                        state.mark_task_failed(task.task_id, str(e))
                        failed += 1
                        
            except KeyboardInterrupt:
                print("\n[!] Interrupted, cancelling...")
                for future in future_to_task:
                    future.cancel()
                executor.shutdown(wait=False)
                raise
        
        print(f"-" * 70)
        print(f"CPU Phase: {completed} success, {failed} failed\n")
    
    elapsed = time.time() - start_time
    print(f"Total time: {elapsed:.1f}s")
    
    return True


def print_summary(state: ExperimentState):
    """打印结果摘要"""
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    
    stats = state.stats
    print(f"Total: {stats['total']}, Success: {stats['success']}, "
          f"Failed: {stats['failed']}, Pending: {stats['pending']}")
    
    if stats['success'] > 0:
        print()
        print(f"{'Algorithm':<15} {'Problem':<10} {'M':>3} {'Pop':>5} {'IGD':>10} {'Time(s)':>10}")
        print("-" * 70)
        
        for task in state.tasks:
            if task.status == 'success' and task.result:
                algo = task.variant.get('algorithm', 'unknown')
                prob = task.variant.get('problem_name', 'unknown')
                m = task.variant.get('n_obj', 0)
                pop = task.variant.get('pop_size', 0)
                igd = task.result.get('igd_mean', float('nan'))
                time_val = task.result.get('time_mean', float('nan'))
                print(f"{algo:<15} {prob:<10} {m:>3} {pop:>5} {igd:>10.4f} {time_val:>10.2f}")
    
    print("=" * 70)


def main():
    """主入口函数"""
    parser = argparse.ArgumentParser(
        description='NSGA3 Algorithm Comparison',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all configs
  python run_comparison.py
  
  # Run specific config
  python run_comparison.py algorithm_compare.yaml
  
  # Resume from timestamp
  python run_comparison.py --resume 20250202_143052
  
  # Custom workers (GPU 2 + CPU 4)
  python run_comparison.py --workers 2 --cpu-workers 4
  
  # Use 5 CPU workers (for 10-core physical CPU)
  python run_comparison.py --cpu-workers 5
  
  # List configs
  python run_comparison.py --list
        """
    )
    
    parser.add_argument('configs', nargs='*', help='Config files to run')
    parser.add_argument('--list', action='store_true', help='List available configs')
    parser.add_argument('--workers', type=int, default=2, help='GPU workers (default: 2)')
    parser.add_argument('--cpu-workers', type=int, default=4, help='CPU workers (default: 4)')
    parser.add_argument('--resume', type=str, metavar='TIMESTAMP',
                       help='Resume from timestamp directory (e.g., 20250202_143052)')
    parser.add_argument('--save-dir', type=str, default=str(BASE_SAVE_DIR),
                       help=f'Base save directory (default: {BASE_SAVE_DIR})')
    
    args = parser.parse_args()
    
    # List mode
    if args.list:
        configs = list_available_configs(CONFIG_DIR)
        print("Available configurations:")
        for cfg in configs:
            print(f"  - {cfg.stem}")
        sys.exit(0)
    
    # Determine config files
    config_files = []
    if args.configs:
        for name in args.configs:
            if name == 'quick':
                path = CONFIG_DIR / 'quick_test.yaml'
            elif name.endswith('.yaml'):
                path = CONFIG_DIR / name
            else:
                path = CONFIG_DIR / f'{name}.yaml'
            
            if path.exists():
                config_files.append(path)
            else:
                print(f"Warning: Config not found: {path}")
    else:
        # Default: run algorithm_compare.yaml if exists, else all
        default = CONFIG_DIR / 'algorithm_compare.yaml'
        if default.exists():
            config_files = [default]
        else:
            config_files = list_available_configs(CONFIG_DIR)
    
    if not config_files:
        print("No valid config files found.")
        sys.exit(1)
    
    # Resume mode: load existing state
    resume_mode = False
    save_dir = None
    
    if args.resume:
        resume_mode = True
        base_path = Path(args.save_dir)
        save_dir = base_path / args.resume
        
        if not save_dir.exists():
            print(f"Error: Resume directory not found: {save_dir}")
            sys.exit(1)
        
        print(f"[Resume Mode] Loading from: {save_dir}")
    else:
        # New experiment: create timestamp directory
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_dir = Path(args.save_dir) / timestamp
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"[New Experiment] Save to: {save_dir}")
    
    # Copy config files (only for new experiments)
    if not resume_mode:
        for cfg_path in config_files:
            try:
                shutil.copy2(cfg_path, save_dir / cfg_path.name)
            except Exception as e:
                print(f"Warning: Failed to copy {cfg_path.name}: {e}")
    
    # Run experiments
    try:
        for cfg_path in config_files:
            config_name = cfg_path.stem
            state = ExperimentState(str(save_dir), config_name)
            
            # Try to load existing state (for resume)
            if resume_mode:
                state.load_existing_state()
            
            # Run
            run_config_file(cfg_path, state, args.workers, args.cpu_workers)
            
            # Print summary for this config
            print_summary(state)
            
    except KeyboardInterrupt:
        print("\n" + "=" * 70)
        print("Interrupted by user.")
        print("Progress saved. Use --resume to continue.")
        print("=" * 70)
        sys.exit(130)
    
    print("\n" + "=" * 70)
    print(f"All done! Results saved to: {save_dir}")
    print("=" * 70)


if __name__ == '__main__':
    main()
