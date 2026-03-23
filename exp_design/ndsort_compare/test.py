#!/usr/bin/env python3
"""
SLURM 任务并行运行测试
======================

实际并行运行任务，测试生成的 SLURM 任务可以正常工作。
分为 CPU 和 GPU 两组测试。

注意:
- macOS 平台仅测试 CPU 任务（无 CUDA 支持）
- GPU 任务需在 Ubuntu + CUDA 环境测试
- 需要依赖: pip install numpy pyyaml torch

用法:
    cd exp_design/ndsort_compare
    
    # 运行 CPU 测试（默认）
    python test.py
    
    # 运行 GPU 测试
    python test.py --gpu
    
    # 快速测试（较少任务）
    python test.py --quick
    
    # 指定并行度
    python test.py --workers 4
"""

import sys
import os
import argparse
import subprocess
import tempfile
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Dict, Any


def check_dependencies() -> bool:
    """检查是否安装了必要的依赖"""
    try:
        import numpy
        import yaml
        import torch
        return True
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Please install: pip install numpy pyyaml torch")
        return False


def run_single_task(task: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    """运行单个任务"""
    algo = task['algorithm']
    n_obj = task['n_obj']
    pop_size = task['pop_size']
    device = task['device']
    
    print(f"[START] {algo} M={n_obj} N={pop_size} device={device}")
    
    start_time = time.time()
    
    # 获取项目根目录
    project_root = Path(__file__).parent / ".." / ".."
    project_root = project_root.resolve()
    
    try:
        cmd = [
            sys.executable,
            str(project_root / "exp_design" / "ndsort_compare" / "run_single_task.py"),
            "--algorithm", algo,
            "--n-obj", str(n_obj),
            "--pop-size", str(pop_size),
            "--device", device,
            "--n-runs", str(task.get('n_runs', 3)),
            "--n-warmup", str(task.get('n_warmup', 1)),
            "--seed", str(task.get('seed', 42)),
            "--output-dir", str(output_dir),
        ]
        
        env = os.environ.copy()
        env['PYTHONPATH'] = str(project_root)
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
            cwd=str(project_root),
            env=env,
        )
        
        elapsed = time.time() - start_time
        
        if result.returncode == 0:
            print(f"[DONE] {algo} M={n_obj} N={pop_size} ({elapsed:.1f}s)")
            return {
                'task': task,
                'status': 'success',
                'time': elapsed,
            }
        else:
            # 收集错误信息（stdout 和 stderr 都可能包含错误）
            error_msg = result.stderr.strip() if result.stderr else ""
            if not error_msg and result.stdout:
                # 有些错误输出到 stdout
                error_msg = result.stdout.strip()[:300]
            if not error_msg:
                error_msg = f"Exit code {result.returncode}"
            
            print(f"[FAIL] {algo} M={n_obj} N={pop_size}: {error_msg[:200]}")
            return {
                'task': task,
                'status': 'failed',
                'error': error_msg,
                'stdout': result.stdout,
                'stderr': result.stderr,
                'time': elapsed,
            }
            
    except subprocess.TimeoutExpired:
        print(f"[TIMEOUT] {algo} M={n_obj} N={pop_size}")
        return {
            'task': task,
            'status': 'timeout',
            'time': 300,
        }
    except Exception as e:
        print(f"[ERROR] {algo} M={n_obj} N={pop_size}: {e}")
        return {
            'task': task,
            'status': 'error',
            'error': str(e),
            'time': time.time() - start_time,
        }


def create_cpu_tasks(quick: bool = False) -> List[Dict]:
    """创建 CPU 测试任务"""
    if quick:
        return [
            {"algorithm": "pymoo", "n_obj": 3, "pop_size": 100, "device": "cpu", "n_runs": 2, "n_warmup": 0, "seed": 42},
            {"algorithm": "platemo", "n_obj": 3, "pop_size": 100, "device": "cpu", "n_runs": 2, "n_warmup": 0, "seed": 42},
            {"algorithm": "ens_ss", "n_obj": 6, "pop_size": 200, "device": "cpu", "n_runs": 2, "n_warmup": 0, "seed": 42},
        ]
    else:
        tasks = []
        for algo in ["pymoo", "platemo", "ens_ss", "t_ens", "evox"]:
            for n_obj in [3, 6]:
                for pop_size in [100, 200]:
                    tasks.append({
                        "algorithm": algo,
                        "n_obj": n_obj,
                        "pop_size": pop_size,
                        "device": "cpu",
                        "n_runs": 3,
                        "n_warmup": 1,
                        "seed": 42,
                    })
        return tasks


def create_gpu_tasks(quick: bool = False) -> List[Dict]:
    """创建 GPU 测试任务"""
    if quick:
        return [
            {"algorithm": "platemo", "n_obj": 3, "pop_size": 100, "device": "cuda", "n_runs": 2, "n_warmup": 1, "seed": 42},
            {"algorithm": "ens_ss", "n_obj": 3, "pop_size": 100, "device": "cuda", "n_runs": 2, "n_warmup": 1, "seed": 42},
            {"algorithm": "t_ens", "n_obj": 6, "pop_size": 200, "device": "cuda", "n_runs": 2, "n_warmup": 1, "seed": 42},
        ]
    else:
        tasks = []
        for algo in ["platemo", "ens_ss", "t_ens", "evox"]:
            for n_obj in [3, 6]:
                for pop_size in [100, 200, 400]:
                    tasks.append({
                        "algorithm": algo,
                        "n_obj": n_obj,
                        "pop_size": pop_size,
                        "device": "cuda",
                        "n_runs": 3,
                        "n_warmup": 1,
                        "seed": 42,
                    })
        return tasks


def run_parallel_tasks(tasks: List[Dict], workers: int, output_dir: Path) -> bool:
    """并行运行任务"""
    print(f"Tasks: {len(tasks)}, Workers: {workers}")
    print()
    
    start_time = time.time()
    results = []
    
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_single_task, task, output_dir): task for task in tasks}
        
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
    
    total_time = time.time() - start_time
    
    # 统计
    success = sum(1 for r in results if r['status'] == 'success')
    failed = sum(1 for r in results if r['status'] != 'success')
    
    print()
    print("-" * 60)
    print(f"Results: {success} success, {failed} failed")
    print(f"Total time: {total_time:.1f}s")
    print("-" * 60)
    
    if failed > 0:
        print("\nFailed tasks:")
        for r in results:
            if r['status'] != 'success':
                task = r['task']
                error = r.get('error', 'Unknown')[:150]
                print(f"  - {task['algorithm']} M={task['n_obj']} N={task['pop_size']}: {error}")
                # 如果有详细输出，打印前500字符
                stdout = r.get('stdout', '')
                if stdout:
                    print(f"    stdout: {stdout[:300]}...")
                stderr = r.get('stderr', '')
                if stderr:
                    print(f"    stderr: {stderr[:300]}...")
    
    return failed == 0


def test_cpu_tasks(quick: bool = False, workers: int = 3) -> bool:
    """测试 CPU 任务并行运行"""
    print("=" * 60)
    print("CPU Tasks Parallel Test")
    print("=" * 60)
    
    tasks = create_cpu_tasks(quick)
    output_dir = Path(tempfile.mkdtemp(prefix="ndsort_cpu_"))
    
    return run_parallel_tasks(tasks, workers, output_dir)


def test_gpu_tasks(quick: bool = False, workers: int = 2) -> bool:
    """测试 GPU 任务并行运行"""
    print("=" * 60)
    print("GPU Tasks Parallel Test")
    print("=" * 60)
    
    # 检查 CUDA
    try:
        import torch
        if not torch.cuda.is_available():
            print("CUDA not available, skipping GPU test")
            return True
        print(f"GPUs: {torch.cuda.device_count()}")
    except ImportError:
        print("PyTorch not installed, skipping GPU test")
        return True
    
    tasks = create_gpu_tasks(quick)
    output_dir = Path(tempfile.mkdtemp(prefix="ndsort_gpu_"))
    
    return run_parallel_tasks(tasks, workers, output_dir)


def main():
    parser = argparse.ArgumentParser(description='Run parallel task tests')
    parser.add_argument('--gpu', action='store_true', help='Run GPU tests instead of CPU')
    parser.add_argument('--quick', '-q', action='store_true', help='Quick test with fewer tasks')
    parser.add_argument('--workers', '-w', type=int, default=None, help='Number of parallel workers')
    
    args = parser.parse_args()
    
    # 检查依赖
    if not check_dependencies():
        return False
    
    # 检查当前目录
    if not Path("run_single_task.py").exists():
        print("Error: Please run from exp_design/ndsort_compare/ directory")
        return False
    
    print("=" * 60)
    print("SLURM Task Parallel Execution Test")
    print("=" * 60)
    print()
    
    # 运行测试
    if args.gpu:
        workers = args.workers if args.workers else 2
        success = test_gpu_tasks(args.quick, workers)
    else:
        workers = args.workers if args.workers else 3
        success = test_cpu_tasks(args.quick, workers)
    
    # 总结
    print()
    print("=" * 60)
    if success:
        print("All tests passed! ✓")
    else:
        print("Some tests failed! ✗")
    print("=" * 60)
    
    return success


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
