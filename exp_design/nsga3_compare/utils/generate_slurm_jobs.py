#!/usr/bin/env python3
"""
为 SLURM 生成 NSGA3 对比实验的 Array Job 脚本

根据任务类型（CPU/GPU）分别生成两套任务文件：
1. CPU任务: slurm_jobs_cpu.sh + tasks_cpu.txt (每任务3个CPU核心)
2. GPU任务: slurm_jobs_gpu.sh + tasks_gpu.txt (每任务1张GPU+2个CPU核心)

使用Singularity容器运行，参考exp_design/slurm.md格式
"""

import sys
import os
from pathlib import Path

# 设置项目路径
# 获取当前文件所在目录 (utils/)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# 获取实验目录 (nsga3_compare/)
EXP_DIR = os.path.dirname(CURRENT_DIR)
# 获取项目根目录 (graduation/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))

sys.path.insert(0, EXP_DIR)  # nsga3_compare/
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))  # src/
sys.path.insert(0, PROJECT_ROOT)  # graduation/

import argparse
from exp_design.utils import load_yaml_config, expand_matrix_config
from exp_design.utils.slurm_utils import is_gpu_task
from core.experiment_utils import generate_task_id


# GPU任务SLURM模板（使用Singularity）
GPU_ARRAY_JOB_TEMPLATE = """#!/bin/bash
#SBATCH -J {job_name}               # 任务名称
#SBATCH -o logs/job_%A_%a.out       # 日志输出路径（相对于提交目录）
#SBATCH -p {partition}              # 指定分区
#SBATCH --qos={qos}                 # 指定QOS
#SBATCH --nodes=1                   # 1个节点
#SBATCH --ntasks=1                  # 每个子任务1个进程
#SBATCH --cpus-per-task={cpus_per_task}  # 每个进程{cpus_per_task}个CPU核
#SBATCH --gres=gpu:1                # 每个子任务1张卡
#SBATCH --array=1-{n_tasks}%{concurrent_limit}  # {n_tasks}个任务，最大并行{concurrent_limit}
{exclude_line}#SBATCH --mail-type=FAIL            # 仅在失败时发邮件
#SBATCH --mail-user=lh_cse@163.com

# --- 1. 环境准备 ---
cd "$SLURM_SUBMIT_DIR/../.." || exit 1
PROJECT_ROOT=$(pwd)
echo "Project root: $PROJECT_ROOT"
IMAGE_PATH=~/dockers/final.sif
mkdir -p "$SLURM_SUBMIT_DIR/logs"

# 打印一些关键信息到日志，方便以后回溯
echo "------------------------------------------------"
echo "Job ID: $SLURM_ARRAY_JOB_ID, Task ID: $SLURM_ARRAY_TASK_ID"
echo "Time: $(date)"
echo "Running on node: $(hostname)"
echo "------------------------------------------------"

# 读取任务参数
TASK_FILE="$SLURM_SUBMIT_DIR/{task_file}"
LINE=$(sed -n "${{SLURM_ARRAY_TASK_ID}}p" "$TASK_FILE")

# 解析参数
ALGORITHM=$(echo $LINE | cut -d',' -f1)
PROBLEM=$(echo $LINE | cut -d',' -f2)
N_VAR=$(echo $LINE | cut -d',' -f3)
N_OBJ=$(echo $LINE | cut -d',' -f4)
POP_SIZE=$(echo $LINE | cut -d',' -f5)
N_GEN=$(echo $LINE | cut -d',' -f6)
DEVICE=$(echo $LINE | cut -d',' -f7)
N_RUNS=$(echo $LINE | cut -d',' -f8)
N_WARMUP=$(echo $LINE | cut -d',' -f9)
SEED=$(echo $LINE | cut -d',' -f10)
ENABLE_WARMUP=$(echo $LINE | cut -d',' -f11)

# 设置预热标志
WARMUP_FLAG=""
if [ "$ENABLE_WARMUP" = "true" ] || [ "$ENABLE_WARMUP" = "1" ]; then
    WARMUP_FLAG="--enable-warmup"
fi

echo "Running task $SLURM_ARRAY_TASK_ID: $ALGORITHM on $PROBLEM M=$N_OBJ (warmup=$ENABLE_WARMUP)"

# --- 2. 运行任务 ---
# --nv: 挂载宿主机显卡驱动
# -B /etc/localtime:/etc/localtime:ro  让容器内的时间和宿主机同步
singularity exec --nv \\
    -B /etc/localtime:/etc/localtime:ro \\
    -B "$PROJECT_ROOT:$PROJECT_ROOT" \\
    $IMAGE_PATH \\
    python "$PROJECT_ROOT/exp_design/nsga3_compare/core/run_single_task.py" \\
        --algorithm $ALGORITHM \\
        --problem $PROBLEM \\
        --n-var $N_VAR \\
        --n-obj $N_OBJ \\
        --pop-size $POP_SIZE \\
        --n-gen $N_GEN \\
        --device $DEVICE \\
        --n-runs $N_RUNS \\
        --n-warmup $N_WARMUP \\
        $WARMUP_FLAG \\{igd_line}{hv_line}
        --seed $SEED \\
        --output-dir "$SLURM_SUBMIT_DIR/{output_dir}"

# --- 3. 结果检查 ---
if [ $? -eq 0 ]; then
    echo "Task $SLURM_ARRAY_TASK_ID completed successfully."
else
    echo "Task $SLURM_ARRAY_TASK_ID failed with exit code $?."
    exit $?
fi
"""


# CPU任务SLURM模板（使用Singularity）
CPU_ARRAY_JOB_TEMPLATE = """#!/bin/bash
#SBATCH -J {job_name}               # 任务名称
#SBATCH -o logs/job_%A_%a.out       # 日志输出路径（相对于提交目录）
#SBATCH -p {partition}              # 指定分区
#SBATCH --qos={qos}                 # 指定QOS
#SBATCH --nodes=1                   # 每个子任务1个节点
#SBATCH --ntasks=1                  # 每个子任务1个进程
#SBATCH --cpus-per-task={cpus_per_task}  # 每个任务分配{cpus_per_task}个核心
#SBATCH --gres=gpu:0                # 明确不需要GPU
#SBATCH --mem=16G                   # 每个子任务分配16G内存
#SBATCH --array=1-{n_tasks}%{concurrent_limit}  # {n_tasks}个任务，最大并行{concurrent_limit}
{exclude_line}#SBATCH --mail-type=FAIL            # 仅在失败时发邮件
#SBATCH --mail-user=lh_cse@163.com

# --- 1. 环境准备 ---
cd "$SLURM_SUBMIT_DIR/../.." || exit 1
PROJECT_ROOT=$(pwd)
echo "Project root: $PROJECT_ROOT"
IMAGE_PATH=~/dockers/final.sif
mkdir -p "$SLURM_SUBMIT_DIR/logs"

# 2. 限制多线程库（非常重要！）
# 必须限制numpy, pytorch等库只使用分配给的核心，否则性能会因为线程竞争大幅下降
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export VECLIB_MAXIMUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK

# 3. 打印调试信息
echo "------------------------------------------------"
echo "Job ID: $SLURM_ARRAY_JOB_ID, Task ID: $SLURM_ARRAY_TASK_ID"
echo "Time: $(date)"
echo "Running on node: $(hostname)"
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"
echo "------------------------------------------------"

# 读取任务参数
TASK_FILE="$SLURM_SUBMIT_DIR/{task_file}"
LINE=$(sed -n "${{SLURM_ARRAY_TASK_ID}}p" "$TASK_FILE")

# 解析参数
ALGORITHM=$(echo $LINE | cut -d',' -f1)
PROBLEM=$(echo $LINE | cut -d',' -f2)
N_VAR=$(echo $LINE | cut -d',' -f3)
N_OBJ=$(echo $LINE | cut -d',' -f4)
POP_SIZE=$(echo $LINE | cut -d',' -f5)
N_GEN=$(echo $LINE | cut -d',' -f6)
DEVICE=$(echo $LINE | cut -d',' -f7)
N_RUNS=$(echo $LINE | cut -d',' -f8)
N_WARMUP=$(echo $LINE | cut -d',' -f9)
SEED=$(echo $LINE | cut -d',' -f10)
ENABLE_WARMUP=$(echo $LINE | cut -d',' -f11)

# 设置预热标志
WARMUP_FLAG=""
if [ "$ENABLE_WARMUP" = "true" ] || [ "$ENABLE_WARMUP" = "1" ]; then
    WARMUP_FLAG="--enable-warmup"
fi

echo "Running task $SLURM_ARRAY_TASK_ID: $ALGORITHM on $PROBLEM M=$N_OBJ"

echo "Task $SLURM_ARRAY_TASK_ID binding check:"
srun --cpu-bind=cores grep Cpus_allowed_list /proc/self/status

# 4. 运行CPU任务（不需要--nv，因为不使用GPU）
# 使用 srun 启动 singularity 以强制执行核心绑定
srun --cpu-bind=cores --hint=nomultithread \\
    singularity exec \\
    -B /etc/localtime:/etc/localtime:ro \\
    -B "$PROJECT_ROOT:$PROJECT_ROOT" \\
    $IMAGE_PATH \\
    python "$PROJECT_ROOT/exp_design/nsga3_compare/core/run_single_task.py" \\
        --algorithm $ALGORITHM \\
        --problem $PROBLEM \\
        --n-var $N_VAR \\
        --n-obj $N_OBJ \\
        --pop-size $POP_SIZE \\
        --n-gen $N_GEN \\
        --device $DEVICE \\
        --n-runs $N_RUNS \\
        --n-warmup $N_WARMUP \\
        $WARMUP_FLAG \\{igd_line}{hv_line}
        --seed $SEED \\
        --output-dir "$SLURM_SUBMIT_DIR/{output_dir}"

# 5. 结果检查
if [ $? -eq 0 ]; then
    echo "Task $SLURM_ARRAY_TASK_ID completed successfully."
else
    echo "Task $SLURM_ARRAY_TASK_ID failed with exit code $?."
    exit $?
fi
"""


def generate_task_line(task: dict) -> str:
    """生成单行任务参数（CSV格式）"""
    return "{},{},{},{},{},{},{},{},{},{},{}\n".format(
        task.get('algorithm', 'unknown'),
        task.get('problem_name', 'DTLZ2'),
        task.get('n_var', 12),
        task.get('n_obj', 3),
        task.get('pop_size', 100),
        task.get('n_gen', 500),
        task.get('device', 'cpu'),
        task.get('n_runs', 16),
        task.get('n_warmup', 1),
        task.get('seed', 42),
        'true' if task.get('enable_warmup', False) else 'false',
    )


def write_task_file(tasks: list, filepath: Path) -> None:
    """写入任务列表文件"""
    with open(filepath, 'w') as f:
        for task in tasks:
            f.write(generate_task_line(task))


def generate_gpu_slurm_script(
    output_path: Path,
    job_name: str,
    partition: str,
    qos: str,
    cpus_per_task: int,
    n_tasks: int,
    concurrent_limit: int,
    task_file: str,
    output_dir: str,
    exclude_nodes: str = None,
    enable_igd: bool = False,
    enable_hv: bool = False,
) -> None:
    """生成 GPU SLURM array job 脚本 """
    # 构建 exclude 行
    exclude_line = f"#SBATCH --exclude={exclude_nodes}\n" if exclude_nodes else ""
    # 构建 igd 和 hv 行（如果启用则添加）
    igd_line = f"\n        --igd \\" if enable_igd else ""
    hv_line = f"\n        --hv \\" if enable_hv else ""
    
    script_content = GPU_ARRAY_JOB_TEMPLATE.format(
        job_name=job_name[:50],
        partition=partition,
        qos=qos,
        cpus_per_task=cpus_per_task,
        n_tasks=n_tasks,
        concurrent_limit=concurrent_limit,
        task_file=task_file,
        output_dir=output_dir,
        exclude_line=exclude_line,
        igd_line=igd_line,
        hv_line=hv_line,
    )
    
    with open(output_path, 'w') as f:
        f.write(script_content)
    output_path.chmod(0o755)


def generate_cpu_slurm_script(
    output_path: Path,
    job_name: str,
    partition: str,
    qos: str,
    cpus_per_task: int,
    n_tasks: int,
    concurrent_limit: int,
    task_file: str,
    output_dir: str,
    exclude_nodes: str = None,
    enable_igd: bool = False,
    enable_hv: bool = False,
) -> None:
    """生成 CPU SLURM array job 脚本 """
    # 构建 igd 和 hv 行（如果启用则添加）
    exclude_line = f"#SBATCH --exclude={exclude_nodes}\n" if exclude_nodes else ""
    igd_line = f"\n        --igd \\" if enable_igd else ""
    hv_line = f"\n        --hv \\"
    
    script_content = CPU_ARRAY_JOB_TEMPLATE.format(
        job_name=job_name[:50],
        partition=partition,
        qos=qos,
        cpus_per_task=cpus_per_task,
        n_tasks=n_tasks,
        concurrent_limit=concurrent_limit,
        task_file=task_file,
        output_dir=output_dir,
        exclude_line=exclude_line,
        igd_line=igd_line,
        hv_line=hv_line,
    )
    
    with open(output_path, 'w') as f:
        f.write(script_content)
    output_path.chmod(0o755)


def main():
    parser = argparse.ArgumentParser(
        description='Generate SLURM Array Job scripts for NSGA3 (CPU and GPU separately)'
    )
    parser.add_argument('--config', '-c', type=str, default='metric_compare_dtlz.yaml',
                       help='Path to YAML config file')
    parser.add_argument('--limit', '-l', type=int, default=None,
                       help='Limit number of tasks to generate (per type)')
    parser.add_argument('--partition', '-p', type=str, default='v100',
                       help='SLURM partition (default: v100)')
    parser.add_argument('--qos', '-q', type=str, default='dcgpu',
                       help='SLURM QoS (default: dcgpu)')
    parser.add_argument('--concurrent-cpu', type=int, default=30,
                       help='Concurrent CPU tasks limit (default: 30)')
    parser.add_argument('--concurrent-gpu', type=int, default=30,
                       help='Concurrent GPU tasks limit (default: 20)')
    parser.add_argument('--data-subdir', '-d', type=str, default='nsga3-a',
                       help='Data subdirectory name under data/ (default: disc)')
    parser.add_argument('--exclude', '-e', type=str, default="v100gpu005",
                       help='Exclude specific nodes (e.g., "v100gpu001,v100gpu003")')
    parser.add_argument('--igd', action='store_true', default=True,
                       help='Enable IGD calculation (default: disabled)')
    parser.add_argument('--hv', action='store_true', default=False,
                       help='Enable HV calculation (default: disabled)')
    parser.add_argument('--n-runs', '-n', type=int, default=16,
                       help='Number of runs per experiment (default: 16)')
    
    args = parser.parse_args()
    
    # 加载配置
    config_path = Path(args.config)
    if not config_path.is_absolute() and '/' not in str(config_path):
        # 纯文件名，添加默认路径
        config_path = Path('exp_design/nsga3_compare/config') / config_path
    
    config = load_yaml_config(config_path)
    tasks = expand_matrix_config(config)
    
    # 应用命令行指定的 n_runs
    for task in tasks:
        task['n_runs'] = args.n_runs
    
    if args.limit:
        tasks = tasks[:args.limit]
    
    print(f"Config: {config.get('name', 'unknown')}")
    print(f"Total tasks: {len(tasks)}")
    
    if not tasks:
        print("No tasks to generate!")
        return
    
    # 分离 CPU 和 GPU 任务
    cpu_tasks = [t for t in tasks if not is_gpu_task(t, experiment_type='nsga3')]
    gpu_tasks = [t for t in tasks if is_gpu_task(t, experiment_type='nsga3')]
    
    print(f"  - CPU tasks: {len(cpu_tasks)}")
    print(f"  - GPU tasks: {len(gpu_tasks)}")
    print()
    
    # 输出目录（基于data/下指定的子目录）
    output_dir = Path('data') / args.data_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'logs').mkdir(exist_ok=True)
    (output_dir / 'results').mkdir(exist_ok=True)
    
    job_name_base = config.get('name', 'nsga3').replace(' ', '_')
    files_generated = []
    
    # ========== 生成 CPU 任务 ==========
    if cpu_tasks:
        cpu_task_file = 'tasks_cpu.txt'
        cpu_script_file = 'slurm_jobs_cpu.sh'
        cpu_task_path = output_dir / cpu_task_file
        cpu_script_path = output_dir / cpu_script_file
        
        # 写入任务列表
        write_task_file(cpu_tasks, cpu_task_path)
        
        # 生成 SLURM 脚本 (CPU: 3 cores, no GPU, 16G mem)
        generate_cpu_slurm_script(
            output_path=cpu_script_path,
            job_name=f"{job_name_base}_cpu",
            partition=args.partition,
            qos=args.qos,
            cpus_per_task=3,  # CPU任务分配3个核心（参考slurm.md）
            n_tasks=len(cpu_tasks),
            concurrent_limit=args.concurrent_cpu,
            task_file=cpu_task_file,
            output_dir='results',
            exclude_nodes=args.exclude,
            enable_igd=args.igd,
            enable_hv=args.hv,
        )
        
        files_generated.extend([
            ("CPU tasks", cpu_task_path),
            ("CPU script", cpu_script_path),
        ])
        
        print(f"CPU tasks: {len(cpu_tasks)}")
        print(f"  - Task list:    {cpu_task_path}")
        print(f"  - SLURM script: {cpu_script_path}")
        print(f"  - Resources:    3 CPUs + 16G mem per task")
        print()
    
    # ========== 生成 GPU 任务 ==========
    if gpu_tasks:
        gpu_task_file = 'tasks_gpu.txt'
        gpu_script_file = 'slurm_jobs_gpu.sh'
        gpu_task_path = output_dir / gpu_task_file
        gpu_script_path = output_dir / gpu_script_file
        
        # 写入任务列表
        write_task_file(gpu_tasks, gpu_task_path)
        
        # 生成 SLURM 脚本 (GPU: 1 GPU + 3 cores)
        generate_gpu_slurm_script(
            output_path=gpu_script_path,
            job_name=f"{job_name_base}_gpu",
            partition=args.partition,
            qos=args.qos,
            cpus_per_task=3,  # GPU任务分配3个CPU核心
            n_tasks=len(gpu_tasks),
            concurrent_limit=args.concurrent_gpu,
            task_file=gpu_task_file,
            output_dir='results',
            exclude_nodes=args.exclude,
            enable_igd=args.igd,
            enable_hv=args.hv,
        )
        
        files_generated.extend([
            ("GPU tasks", gpu_task_path),
            ("GPU script", gpu_script_path),
        ])
        
        print(f"GPU tasks: {len(gpu_tasks)}")
        print(f"  - Task list:    {gpu_task_path}")
        print(f"  - SLURM script: {gpu_script_path}")
        print(f"  - Resources:    1 GPU + 3 CPUs per task")
        print()
    
    # 打印提交命令
    print("=" * 60)
    print("To submit the array jobs:")
    print(f"  cd {output_dir}")
    if cpu_tasks:
        print(f"  sbatch {cpu_script_file}")
    if gpu_tasks:
        print(f"  sbatch {gpu_script_file}")
    print()
    print("Concurrent limits:")
    if cpu_tasks:
        print(f"  - CPU: {args.concurrent_cpu} tasks at a time")
    if gpu_tasks:
        print(f"  - GPU: {args.concurrent_gpu} tasks at a time")


if __name__ == '__main__':
    main()
