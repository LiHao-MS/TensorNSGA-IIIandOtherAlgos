"""
Prepare DISC data: compute normalized HV for each generation (GPU accelerated).

GPU Optimizations:
1. Batch compute HV for multiple generations in parallel using vmap
2. Adaptive num_sample based on n_obj (smaller for high-dim)
3. Multi-process parallel processing of tensor files
4. GPU tensor operations with proper memory management

Usage:
    python prepare_disc_data_gpu.py --problems MNKLandscape --n-objs 3
    python prepare_disc_data_gpu.py --problems MNKLandscape MOKnapsack --n-objs 3 5 7
    python prepare_disc_data_gpu.py --max-workers 4 --batch-size 50
"""

import sys
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import numpy as np

# IMPORTANT: Must set multiprocessing start method before importing torch
import multiprocessing as mp
if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)

import torch
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import Manager
import functools

# Add project path
SCRIPT_DIR = Path(__file__).parent.resolve()
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from metrics import new_hv
from metrics.hv_batch import fast_batch_hv, batch_hv_mc


def parse_tensor_filename(filename: str) -> Optional[dict]:
    """Parse tensor filename to extract metadata."""
    parts = filename.replace('.pt', '').split('_')
    
    m_idx = None
    for i, part in enumerate(parts):
        if part.startswith('M') and len(part) > 1 and part[1:].isdigit():
            m_idx = i
            break
    
    if m_idx is None or m_idx < 2:
        return None
    
    problem = parts[m_idx - 1]
    algorithm = '_'.join(parts[:m_idx - 1])
    n_obj = int(parts[m_idx][1:])
    n_var = int(parts[m_idx + 1][1:])
    pop_size = int(parts[m_idx + 2][1:])
    n_gen = int(parts[m_idx + 3][1:])
    device = parts[m_idx + 4]
    run_idx = int(parts[m_idx + 5][3:])
    
    return {
        'algorithm': algorithm,
        'problem': problem,
        'n_obj': n_obj,
        'n_var': n_var,
        'pop_size': pop_size,
        'n_gen': n_gen,
        'device': device,
        'run_idx': run_idx,
    }


def get_problem_category(info: dict) -> str:
    """Generate problem category identifier for looking up bounds.
    
    问题定义仅由问题名称、目标数和决策变量数决定
    与 compute_objective_bounds.py 保持一致
    """
    return f"{info['problem']}_M{info['n_obj']}_D{info['n_var']}"


def load_objective_bounds(bounds_file: Path) -> Dict:
    """Load objective bounds from JSON file."""
    with open(bounds_file, 'r') as f:
        return json.load(f)


def normalize_objectives(objectives: torch.Tensor, obj_min: np.ndarray, obj_max: np.ndarray) -> torch.Tensor:
    """Normalize objectives to [0, 1] using min-max scaling."""
    obj_range = obj_max - obj_min
    obj_range = np.where(obj_range < 1e-10, 1.0, obj_range)
    
    obj_min_t = torch.from_numpy(obj_min).float().to(objectives.device)
    obj_range_t = torch.from_numpy(obj_range).float().to(objectives.device)
    
    normalized = (objectives - obj_min_t) / obj_range_t
    normalized = torch.clamp(normalized, 0.0, 1.0)
    
    return normalized


def get_adaptive_num_sample(n_obj: int, base_samples: int = 100000) -> int:
    """Get number of samples for MC HV computation.
    
    固定使用 base_samples (100k)，不随目标数变化
    """
    return base_samples


def batch_hv_compute(objs_batch: torch.Tensor, ref_point: torch.Tensor, num_sample: int) -> torch.Tensor:
    """
    Compute HV for a batch of generation data using optimized batch function.
    
    Args:
        objs_batch: (n_generations, pop_size, n_obj) - may contain NaN
        ref_point: (n_obj,)
        num_sample: number of MC samples
    
    Returns:
        hv_values: (n_generations,)
    """
    return batch_hv_mc(objs_batch, ref_point, num_sample)


def compute_hv_for_tensor_gpu(tensor_file: Path, obj_min: np.ndarray, obj_max: np.ndarray,
                               device: torch.device, batch_size: int = 50) -> Tuple[Optional[List], Optional[List]]:
    """
    Compute HV for each generation in a tensor file using GPU acceleration.
    
    Args:
        tensor_file: Path to tensor file
        obj_min: Minimum objective values for normalization
        obj_max: Maximum objective values for normalization  
        device: torch device (cuda or cpu)
        batch_size: Number of generations to process in one batch
    
    Returns:
        (generations_list, hv_list) or (None, None) if error
    """
    try:
        data = torch.load(tensor_file, map_location='cpu', weights_only=False)
        generations = data['recorded_generations']
        gen_data = data['generations']  # (n_recorded, pop_size, n_obj)
        n_obj = data['n_obj']
        
        # Adaptive num_sample based on n_obj
        num_sample = get_adaptive_num_sample(n_obj)
        
        # Convert bounds to tensors on target device
        obj_min_t = torch.from_numpy(obj_min).float().to(device)
        obj_max_t = torch.from_numpy(obj_max).float().to(device)
        
        hv_values = []
        n_recorded = len(generations)
        
        # Process in batches to utilize GPU efficiently
        for batch_start in range(0, n_recorded, batch_size):
            batch_end = min(batch_start + batch_size, n_recorded)
            batch_data = gen_data[batch_start:batch_end]  # (batch_size, pop_size, n_obj)
            
            # Move batch to GPU and compute HV in one go
            batch_hv = fast_batch_hv(
                batch_data.to(device),
                obj_min_t, obj_max_t,
                n_obj, num_sample,
                ref_scale=1.1
            )
            hv_values.extend(batch_hv.cpu().tolist())
            
            # Clear GPU cache periodically
            if device.type == 'cuda' and batch_end % (batch_size * 4) == 0:
                torch.cuda.empty_cache()
        
        return generations, hv_values
    
    except Exception as e:
        print(f"Error processing {tensor_file.name}: {e}")
        import traceback
        traceback.print_exc()
        return None, None


# Global variable to store GPU ID for each worker process
_worker_gpu_id = None


def init_worker(gpu_id: int):
    """Initialize worker process with specific GPU."""
    global _worker_gpu_id
    _worker_gpu_id = gpu_id
    torch.cuda.set_device(gpu_id)


def process_single_file_worker(args: tuple) -> Optional[dict]:
    """Worker function to process a single file (callable from pool).
    
    Args:
        args: (tensor_file, bounds_data, output_dir, batch_size)
    """
    tensor_file, bounds_data, output_dir_str, batch_size = args
    tensor_file = Path(tensor_file)
    output_dir = Path(output_dir_str)
    
    # Use the GPU ID set by init_worker
    global _worker_gpu_id
    device = torch.device(f'cuda:{_worker_gpu_id}')
    
    try:
        info = parse_tensor_filename(tensor_file.name)
        if info is None:
            return None
        
        obj_min = np.array(bounds_data['min'])
        obj_max = np.array(bounds_data['max'])
        
        generations, hv_values = compute_hv_for_tensor_gpu(
            tensor_file, obj_min, obj_max, device, batch_size
        )
        
        if generations is None or not hv_values:
            return None
        
        # Save minimal result file
        result = {
            'algorithm': info['algorithm'],
            'problem': info['problem'],
            'n_obj': info['n_obj'],
            'n_var': info['n_var'],
            'pop_size': info['pop_size'],
            'n_gen': info['n_gen'],
            'device': info['device'],
            'run_idx': info['run_idx'],
            'generations': generations,
            'hv_normalized': hv_values,
        }
        
        output_file = output_dir / f"{tensor_file.stem}.json"
        with open(output_file, 'w') as f:
            json.dump(result, f, indent=2)
        
        return result
    
    except Exception as e:
        print(f"Error processing {tensor_file.name} on GPU {gpu_id}: {e}")
        return None


def process_single_file(tensor_file: Path, bounds_data: dict, output_dir: Path,
                        device: torch.device, batch_size: int) -> Optional[dict]:
    """Process a single tensor file and save result (legacy single-process version)."""
    try:
        info = parse_tensor_filename(tensor_file.name)
        if info is None:
            return None
        
        obj_min = np.array(bounds_data['min'])
        obj_max = np.array(bounds_data['max'])
        
        generations, hv_values = compute_hv_for_tensor_gpu(
            tensor_file, obj_min, obj_max, device, batch_size
        )
        
        if generations is None or not hv_values:
            return None
        
        # Save minimal result file
        result = {
            'algorithm': info['algorithm'],
            'problem': info['problem'],
            'n_obj': info['n_obj'],
            'n_var': info['n_var'],
            'pop_size': info['pop_size'],
            'n_gen': info['n_gen'],
            'device': info['device'],
            'run_idx': info['run_idx'],
            'generations': generations,
            'hv_normalized': hv_values,
        }
        
        output_file = output_dir / f"{tensor_file.stem}.json"
        with open(output_file, 'w') as f:
            json.dump(result, f, indent=2)
        
        return result
    
    except Exception as e:
        print(f"Error in process_single_file for {tensor_file.name}: {e}")
        return None


def process_disc_data_gpu(tensor_dir: Path, bounds_file: Path, output_dir: Path,
                          problems: List[str] = None, n_objs: List[int] = None,
                          max_workers: int = 2, batch_size: int = 50):
    """Process all DISC tensor files with GPU acceleration (multi-GPU support)."""
    
    # Check GPU availability
    if not torch.cuda.is_available():
        print("Warning: CUDA not available, using CPU")
        device = torch.device('cpu')
        max_workers = 1
    else:
        num_gpus = torch.cuda.device_count()
        print(f"Found {num_gpus} GPU(s):")
        for i in range(num_gpus):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            mem = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"       Memory: {mem:.1f} GB")
        
        # Adjust workers based on available GPUs
        max_workers = min(max_workers, num_gpus)
        print(f"\nUsing {max_workers} worker(s) on {max_workers} GPU(s)")
    
    # Load bounds
    print(f"\nLoading bounds from: {bounds_file}")
    bounds = load_objective_bounds(bounds_file)
    
    # Filter bounds
    filtered_bounds = {}
    for category, data in bounds.items():
        if problems and data['problem'] not in problems:
            continue
        if n_objs and data['n_obj'] not in n_objs:
            continue
        filtered_bounds[category] = data
    
    print(f"Processing {len(filtered_bounds)} problem categories")
    if problems:
        print(f"  Problems: {problems}")
    if n_objs:
        print(f"  N_objs: {n_objs}")
    
    # Collect tensor files grouped by category
    files_by_category = {}
    for filepath in tensor_dir.glob('*.pt'):
        info = parse_tensor_filename(filepath.name)
        if info is None:
            continue
        
        category = get_problem_category(info)
        if category not in filtered_bounds:
            continue
        
        if category not in files_by_category:
            files_by_category[category] = []
        files_by_category[category].append(filepath)
    
    total_files = sum(len(files) for files in files_by_category.values())
    print(f"\nFound {total_files} tensor files to process")
    print(f"  Batch size: {batch_size}")
    print(f"  Max workers: {max_workers}")
    
    if not files_by_category:
        print("No files to process!")
        return
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Flatten file list and prepare task args
    all_tasks = []
    for category, files in files_by_category.items():
        for f in files:
            all_tasks.append((f, filtered_bounds[category], str(output_dir), batch_size))
    
    print(f"\nProcessing {len(all_tasks)} files...")
    
    results = []
    skipped = 0
    
    if max_workers > 1 and torch.cuda.is_available():
        # Multi-GPU parallel processing
        # Group tasks by GPU (round-robin assignment)
        tasks_by_gpu = [[] for _ in range(max_workers)]
        for i, task in enumerate(all_tasks):
            gpu_id = i % max_workers
            tasks_by_gpu[gpu_id].append(task)
        
        print(f"\nTask distribution:")
        for i, tasks in enumerate(tasks_by_gpu):
            print(f"  GPU {i}: {len(tasks)} tasks")
        
        # Create one executor per GPU (each with 1 worker, initialized to that GPU)
        executors = []
        futures = []
        for gpu_id, tasks in enumerate(tasks_by_gpu):
            executor = ProcessPoolExecutor(max_workers=1, initializer=init_worker, initargs=(gpu_id,))
            executors.append(executor)
            for task in tasks:
                future = executor.submit(process_single_file_worker, task)
                futures.append((future, task[0]))
        
        # Collect results
        for future, tensor_file in tqdm(futures, total=len(futures), desc="Processing tensors"):
            try:
                result = future.result()
                if result is not None:
                    results.append(result)
                else:
                    skipped += 1
            except Exception as e:
                print(f"Error processing {tensor_file.name}: {e}")
                skipped += 1
        
        # Shutdown all executors
        for executor in executors:
            executor.shutdown()
    else:
        # Single GPU/CPU processing
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        
        for tensor_file, category in tqdm(
            [(t[0], t[1]) for t in all_tasks], 
            total=len(all_tasks), 
            desc="Processing tensors"
        ):
            bounds_data = filtered_bounds[get_problem_category(parse_tensor_filename(tensor_file.name))]
            result = process_single_file(tensor_file, bounds_data, output_dir, device, batch_size)
            
            if result is not None:
                results.append(result)
            else:
                skipped += 1
            
            # Periodic GPU cache clearing
            if device.type == 'cuda' and len(results) % 10 == 0:
                torch.cuda.empty_cache()
    
    print(f"\nSuccessfully processed {len(results)} files, skipped {skipped}")
    
    # Compute and save mean HV statistics
    if results:
        print("\nComputing mean HV statistics...")
        stats = compute_mean_hv(results)
        
        stats_file = output_dir / 'hv_normalized_stats.csv'
        stats.to_csv(stats_file, index=False)
        print(f"Saved statistics to: {stats_file}")
        
        # Print summary
        print_summary(stats)


def compute_mean_hv(results: List[dict]) -> pd.DataFrame:
    """Compute mean HV across runs for each configuration."""
    rows = []
    for result in results:
        for gen_idx, hv in zip(result['generations'], result['hv_normalized']):
            rows.append({
                'algorithm': result['algorithm'],
                'problem': result['problem'],
                'n_obj': result['n_obj'],
                'n_var': result['n_var'],
                'pop_size': result['pop_size'],
                'generation': gen_idx,
                'hv': hv,
            })
    
    df = pd.DataFrame(rows)
    
    # Group by and compute statistics
    grouped = df.groupby(['algorithm', 'problem', 'n_obj', 'n_var', 'pop_size', 'generation'])
    stats = grouped.agg({
        'hv': ['mean', 'std', 'count']
    }).reset_index()
    
    # Flatten column names
    stats.columns = ['algorithm', 'problem', 'n_obj', 'n_var', 'pop_size', 'generation', 'mean_hv', 'std_hv', 'count']
    
    return stats


def print_summary(stats: pd.DataFrame):
    """Print summary statistics."""
    print("\n" + "="*60)
    print("Summary by Problem Configuration")
    print("="*60)
    
    for (problem, n_obj, n_var, pop_size), group in stats.groupby(['problem', 'n_obj', 'n_var', 'pop_size']):
        print(f"\n{problem}_M{n_obj}_D{n_var}_P{pop_size}:")
        for algo in group['algorithm'].unique():
            algo_data = group[group['algorithm'] == algo]
            max_hv = algo_data['mean_hv'].max()
            final_gen = algo_data['generation'].max()
            final_hv = algo_data[algo_data['generation'] == final_gen]['mean_hv'].values[0]
            n_runs = int(algo_data['count'].max())
            print(f"  {algo}: max={max_hv:.4f}, final={final_hv:.4f} (gen {final_gen}), runs={n_runs}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Prepare DISC data with normalized HV (GPU accelerated)')
    parser.add_argument('--tensor-dir', type=str,
                       default=str(PROJECT_ROOT / 'data/disc_exp/tensors'),
                       help='Directory containing tensor files')
    parser.add_argument('--bounds-file', type=str,
                       default=str(PROJECT_ROOT / 'data/disc_exp/objective_bounds.json'),
                       help='Path to objective_bounds.json')
    parser.add_argument('--output-dir', type=str,
                       default=str(PROJECT_ROOT / 'data/disc_exp/results_hv_gpu'),
                       help='Output directory')
    parser.add_argument('--problems', type=str, nargs='+',
                       default=None,
                       help='Filter by problem names (e.g., --problems MNKLandscape)')
    parser.add_argument('--n-objs', type=int, nargs='+',
                       default=None,
                       help='Filter by number of objectives (e.g., --n-objs 3 5)')
    parser.add_argument('--batch-size', type=int, default=6000,
                       help='Number of generations to process in one GPU batch (default: 6000)')
    parser.add_argument('--max-workers', type=int, default=2,
                       help='Number of parallel workers (default: 2, GPU usually benefits from multiple processes)')
    parser.add_argument('--num-samples', type=int, default=100000,
                       help='Base number of MC samples for HV calculation (default: 100000)')
    
    args = parser.parse_args()
    
    tensor_dir = Path(args.tensor_dir)
    bounds_file = Path(args.bounds_file)
    output_dir = Path(args.output_dir)
    
    if not tensor_dir.exists():
        print(f"Error: Tensor directory not found: {tensor_dir}")
        sys.exit(1)
    if not bounds_file.exists():
        print(f"Error: Bounds file not found: {bounds_file}")
        sys.exit(1)
    
    # Override adaptive num_sample if provided
    global get_adaptive_num_sample
    base_samples = args.num_samples
    def get_adaptive_num_sample(n_obj: int, base: int = base_samples) -> int:
        if n_obj <= 3:
            return base
        elif n_obj <= 5:
            return base // 2
        elif n_obj <= 7:
            return base // 5
        else:
            return base // 10
    
    process_disc_data_gpu(tensor_dir, bounds_file, output_dir, 
                          args.problems, args.n_objs, 
                          args.max_workers, args.batch_size)
    
    print(f"\nAll done! Output saved to: {output_dir}")


if __name__ == '__main__':
    main()
