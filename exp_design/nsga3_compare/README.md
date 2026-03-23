# NSGA3 算法对比实验框架

本目录包含一个灵活的 NSGA3 算法对比实验框架，支持多种算法、多组实验配置，通过 YAML 文件定义实验矩阵。

## 目录结构

```
exp_design/nsga3_compare/
├── run_comparison.py         # 主实验入口脚本
├── core/                     # 核心实验逻辑
│   ├── experiment_runner.py  # 实验运行器（Config, run_experiment）
│   ├── experiment_utils.py   # 实验工具函数
│   └── run_single_task.py    # 单任务运行器（SLURM调用）
├── utils/                    # 工具脚本
│   └── generate_slurm_jobs.py # 生成 SLURM Array Job
├── analysis/                 # 分析与可视化
│   ├── analyze_runtime.py    # 运行时间统计分析
│   ├── check_experiments.py  # 实验状态检查
│   ├── export_table.py       # 导出表格（Typst格式）
│   ├── plot_nsga3_results.py # 结果可视化
│   └── plot_igd_analysis.py  # IGD分析可视化
├── config/                   # YAML 实验配置目录
│   ├── quick_test.yaml       # 快速测试配置
│   ├── algorithm_compare.yaml    # 算法对比
│   ├── metric_compare_dtlz.yaml  # DTLZ指标对比
│   └── ...                   # 其他配置文件
└── data/                     # 实验结果输出目录
    └── disc/                # SLURM 输出目录
        ├── slurm_jobs_cpu.sh # CPU Array Job 脚本
        ├── tasks_cpu.txt     # CPU 任务列表
        ├── slurm_jobs_gpu.sh # GPU Array Job 脚本
        ├── tasks_gpu.txt     # GPU 任务列表
        ├── logs/             # 日志目录
        └── results/          # 结果目录
```

## 快速开始

### 本地运行

```bash
cd exp_design/nsga3_compare

# 1. 快速测试（1 run, 100 gen）
python run_comparison.py quick_test

# 2. 算法对比（32 runs, 500 gen）
python run_comparison.py algorithm_compare

# 3. 断点续跑
python run_comparison.py --resume 20250202_143052

# 4. 结果可视化
python analysis/plot_nsga3_results.py --data-dir ./data/algo_compare/20250202_143052/results
```

### SLURM 集群运行（Array Job）

脚本会根据配置中的 `device` 字段自动分离 CPU 和 GPU 任务，生成两套独立的 SLURM Array Job：

```bash
# 生成 Array Job 脚本（输出到 data/disc/）
python utils/generate_slurm_jobs.py --config config/metric_compare_dtlz.yaml

# 提交任务（在 data/disc/ 目录下执行）
cd data/disc
sbatch slurm_jobs_cpu.sh   # 提交 CPU 任务
sbatch slurm_jobs_gpu.sh   # 提交 GPU 任务

# 限制任务数量（测试用，每类任务限制数）
python utils/generate_slurm_jobs.py --config config/quick_test.yaml --limit 5

# 自定义并发数
python utils/generate_slurm_jobs.py --config config/quick_test.yaml \
    --concurrent-cpu 30 --concurrent-gpu 5

# 跳过 IGD/HV 计算（用于没有真实PF的问题）
python utils/generate_slurm_jobs.py --config config/metric_compare_dis.yaml \
    --no-igd --no-hv
```

**生成的文件结构：**
```
data/disc/
├── slurm_jobs_cpu.sh  # CPU Array Job 脚本 (3 CPUs per task)
├── tasks_cpu.txt      # CPU 任务参数列表
├── slurm_jobs_gpu.sh  # GPU Array Job 脚本 (1 GPU + 3 CPUs per task)
├── tasks_gpu.txt      # GPU 任务参数列表
├── logs/              # SLURM 日志
│   └── job_xxxxx_1.out
└── results/           # 实验结果
```

**资源分配说明：**
- **CPU 任务**: 每个任务分配 3 个 CPU 核心，不请求 GPU
- **GPU 任务**: 每个任务分配 1 张 GPU 和 3 个 CPU 核心

## YAML 配置格式

### 方式一：base + variants（基础配置 + 变体覆盖）

```yaml
name: "Algorithm Comparison on DTLZ2"
description: "对比三种NSGA3算法"

base:
  problem_name: "DTLZ2"
  n_var: 12
  n_obj: 3
  pop_size: 100
  n_gen: 500
  n_runs: 32
  seed: 42

variants:
  - algorithm: "pymoo_nsga3"
  - algorithm: "tensor_nsga3"
    device: "cuda"
  - algorithm: "nsga3"
```

**支持 List 参数自动展开：**

```yaml
base:
  pop_size: [50, 100, 200, 500]  # 自动生成4组实验
```

### 方式二：matrix 矩阵展开

```yaml
base:
  problem_name: "DTLZ2"
  n_obj: 3

matrix:
  algorithm: ["pymoo_nsga3", "tensor_nsga3", "nsga3"]
  pop_size: [50, 100, 200, 500]

overrides:
  - where:
      algorithm: "tensor_nsga3"
    set:
      device: "cuda"
```

### 配置字段说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `algorithm` | str/list | - | 算法名：`pymoo_nsga3`, `tensor_nsga3`, `nsga3`, `tensor_rvea`, `tensor_moead`, `tensor_hype` 等 |
| `problem_name` | str/list | - | 问题名：`DTLZ1-7`, `MAF1-15`, `LSMOP1-9`, `ZDT1,2,3,4,6`, `MOKnapsack`, `MNKLandscape` |
| `n_var` | int | - | 决策变量维度 |
| `n_obj` | int | - | 目标数 |
| `pop_size` | int | - | 种群规模 |
| `n_gen` | int | - | 迭代代数 |
| `n_runs` | int | 1 | 独立运行次数 |
| `n_warmup` | int | 0 | 预热次数（tensor算法建议≥1） |
| `device` | str | 'cpu' | 'cpu' 或 'cuda' |
| `run_mode` | str | 'log' | 'log'=记录IGD/HV, 'time'=只测时间 |

## run_comparison.py 命令行用法

```bash
# 查看所有可用配置
python run_comparison.py --list

# 运行单个配置
python run_comparison.py algorithm_compare

# 运行多个配置
python run_comparison.py quick_test algorithm_compare

# 控制并行度（GPU默认2，CPU默认4）
python run_comparison.py --workers 2 --cpu-workers 4

# 断点续跑
python run_comparison.py --resume 20250202_143052
```

## 分析与可视化

### 运行时间统计

```bash
python analysis/analyze_runtime.py --data-dir ./data/disc/results
```

### 实验状态检查

```bash
# 检查实验完成情况
python analysis/check_experiments.py --data-dir ./data/disc --config metric_compare_dtlz.yaml

# 生成重新提交脚本（针对pending任务）
python analysis/check_experiments.py --generate-resubmit

# 导出待运行任务列表
python analysis/check_experiments.py --export-tasks-txt
```

### 结果可视化

```bash
# 绘制每代时间 vs 种群规模
python analysis/plot_nsga3_results.py --data-dir ./data/disc/results --metric gen_time

# 绘制总时间
python analysis/plot_nsga3_results.py --data-dir ./data/disc/results --metric total_time

# IGD分析（多算法对比）
python analysis/plot_igd_analysis.py --data-dir ./data/disc/results \
    --problems DTLZ2 --n-objs 3 5 7
```

### 导出表格

```bash
# 导出Typst格式表格
python analysis/export_table.py --data-dir ./data/disc/results \
    --problem LSMOP5 --n-obj 9 --n-var 500
```

## 结果输出结构

### 本地运行

```
data/algo_compare/
└── 20250202_143052/                    # 时间戳目录
    ├── algorithm_compare_state.json    # 状态文件
    ├── algorithm_compare_summary.json  # 摘要文件
    ├── data/                           # 单个任务结果
    │   ├── algorithm_compare_task_0001_xxx.json
    │   └── ...
    ├── logs/                           # 详细日志
    └── algorithm_compare.yaml          # 配置备份
```

### SLURM Array Job

```
data/disc/
├── slurm_jobs_cpu.sh  # CPU Array Job 脚本 (3 CPUs per task)
├── tasks_cpu.txt      # CPU 任务参数列表
├── slurm_jobs_gpu.sh  # GPU Array Job 脚本 (1 GPU + 3 CPUs per task)
├── tasks_gpu.txt      # GPU 任务参数列表
├── logs/              # SLURM 日志
└── results/           # 实验结果
```

## 注意事项

1. **CUDA 可用性**：张量算法自动检测 CUDA，不可用时回退到 CPU
2. **预热重要性**：tensor 算法第一次运行有 JIT 编译开销，建议 `n_warmup >= 1`
3. **断点续跑**：使用 `--resume TIMESTAMP` 从上次中断处继续
4. **核心绑定**：CPU任务自动绑定物理核心，需要 `taskset` 命令
5. **离散问题**：对于没有真实Pareto前沿的问题（如MOKnapsack），使用 `--no-igd` 跳过IGD计算
