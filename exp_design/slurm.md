# 🚀 集群硬件资源概览 
# 集群硬件资源参考手册

## 1. 核心资源汇总
| 分区 (-p) | QOS (--qos) | GPU 型号 | 单卡显存 | CPU 型号 | 核心数/节点 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| a100 | a100 | A100-SXM4 | 40 GB | AMD/Intel 高核心 | 256 |
| v100 | dcgpu | V100S-PCIE | 32 GB | Xeon Gold 6258R | 96-112 |
| titan | titan | TITAN RTX | 24 GB | Xeon Gold 6240 | 72 |

## 2. 提交建议
- 默认分区：v100 (显存 32GB)
- 阵列任务限制：建议使用 %10 或 %20 限制并行数，保护 IO。
- 路径要求：提交前必须执行 `mkdir -p logs`。

## 3. sbatch 脚本示例
```bash
#!/bin/bash
#SBATCH -J NDSort_GPU_Experiment      # 任务名称
#SBATCH -o logs/job_%A_%a.out     # 日志输出路径
#SBATCH -p v100                   # 指定分区
#SBATCH --qos=dcgpu               # 指定QOS
#SBATCH --nodes=1                 # 1个节点
#SBATCH --ntasks=1                # 每个子任务1个进程
#SBATCH --cpus-per-task=2         # 每个进程2个CPU核
#SBATCH --gres=gpu:1              # 每个子任务1张卡
#SBATCH --array=1-162%30          # 162个任务，最大并行30
#SBATCH --mail-type=FAIL          # 仅在失败时发邮件
#SBATCH --mail-user=lh_cse@163.com

# --- 1. 环境准备 ---
IMAGE_PATH=~/dockers/final.sif
mkdir -p logs

# 打印一些关键信息到日志，方便以后回溯
echo "------------------------------------------------"
echo "Job ID: $SLURM_ARRAY_JOB_ID, Task ID: $SLURM_ARRAY_TASK_ID"
echo "Time: $(date)"
echo "Running on node: $(hostname)"
echo "------------------------------------------------"

# --- 2. 运行任务 ---
# --nv: 挂载宿主机显卡驱动
# -B /etc/localtime:/etc/localtime:ro  让容器内的时间和宿主机同步（可选，方便对日志）
singularity exec --nv \
    -B /etc/localtime:/etc/localtime:ro \
    $IMAGE_PATH \
    python your_code.py --id $SLURM_ARRAY_TASK_ID

# --- 3. 结果检查 ---
if [ $? -eq 0 ]; then
    echo "Task $SLURM_ARRAY_TASK_ID completed successfully."
else
    echo "Task $SLURM_ARRAY_TASK_ID failed with exit code $?."
    exit $?
fi
```
CPU任务示例
```bash
#!/bin/bash
#SBATCH -J CPU_Perf_Array          # 任务名称
#SBATCH -o logs/cpu_job_%A_%a.out  # 日志路径
#SBATCH -p v100                    # 固定在 v100 分区做对比
#SBATCH --qos=dcgpu                # 对应 v100 的 QOS
#SBATCH --nodes=1                  # 每个子任务 1 个节点
#SBATCH --ntasks=1                 # 每个子任务 1 个进程
#SBATCH --cpus-per-task=3          # 每个任务分配 3 个核心
#SBATCH --gres=gpu:0               # 明确不需要 GPU
#SBATCH --mem=16G                  # 每个子任务分配 16G 内存
#SBATCH --array=1-162%30           # 1-162 号任务，最大同时跑 30 个
#SBATCH --cpu-bind=cores           # 核心绑定（非常重要：防止进程在核间跳跃）

# 1. 自动创建日志目录
mkdir -p logs

# 2. 限制多线程库（非常重要！）
# 必须限制 numpy, pytorch 等库只使用分配给你的 2 个核，否则性能会因为线程竞争大幅下降
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export VECLIB_MAXIMUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK

# 3. 打印调试信息
echo "------------------------------------------------"
echo "Task ID: $SLURM_ARRAY_TASK_ID"
echo "Running on node: $(hostname)"
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"
echo "------------------------------------------------"

# 4. 运行 CPU 性能测试程序
# 注意：这里不需要 --nv，因为不使用 GPU
singularity exec ~/dockers/final.sif python my_cpu_script.py --id $SLURM_ARRAY_TASK_ID

```