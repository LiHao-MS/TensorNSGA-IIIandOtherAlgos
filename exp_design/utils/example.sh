#!/bin/bash
#SBATCH -o logs/slurm_logs/job.%j.out
#SBATCH --partition=v100
#SBATCH --qos=dcgpu
#SBATCH -J CPU_dis
#SBATCH --nodes=1
#SBATCH --ntasks=16           # 总任务数
#SBATCH --cpus-per-task=2    # 分配的 CPU 核心数
#SBATCH --gres=gpu:1  
#SBATCH --mail-type=ALL
#SBATCH --mail-user=lh_cse@163.com

set -x  # 开启命令回显
source activate jax
export PYTHONPATH=$(pwd)
export JAX_PLATFORMS=cpu
datetime=$(date "+%Y-%m-%d_%H-%M-%S")
echo "Current datetime: $datetime"


python run_scripts/discExp.py --seeds_start 0 --repeat 1 &
python run_scripts/discExp.py --seeds_start 1 --repeat 1 &
python run_scripts/discExp.py --seeds_start 2 --repeat 1 &  
python run_scripts/discExp.py --seeds_start 3 --repeat 1 &  
python run_scripts/discExp.py --seeds_start 4 --repeat 1 &  
python run_scripts/discExp.py --seeds_start 5 --repeat 1 &  
python run_scripts/discExp.py --seeds_start 6 --repeat 1 &  
python run_scripts/discExp.py --seeds_start 7 --repeat 1 &  
python run_scripts/discExp.py --seeds_start 8 --repeat 1 &  
python run_scripts/discExp.py --seeds_start 9 --repeat 1 &
python run_scripts/discExp.py --seeds_start 10 --repeat 1 &
python run_scripts/discExp.py --seeds_start 11 --repeat 1 &
python run_scripts/discExp.py --seeds_start 12 --repeat 1 &
python run_scripts/discExp.py --seeds_start 13 --repeat 1 &
python run_scripts/discExp.py --seeds_start 14 --repeat 1 &
python run_scripts/discExp.py --seeds_start 15 --repeat 1 &

wait
echo "finish"