# 非支配排序算法对比实验

对比不同非支配排序算法在目标数和种群规模变化时的运行耗时。

## 支持的算法

| 算法 | 标识符 | 设备 | 说明 |
|------|--------|------|------|
| Pymoo NDS | `pymoo` | CPU | pymoo 的 NonDominatedSorting |
| PlatEMO NDS | `platemo` | CPU/GPU | 自动选择 ENS-SS 或 T-ENS |
| ENS-SS | `ens_ss` | CPU/GPU | Efficient Non-dominated Sorting - Sequential Search |
| T-ENS | `t_ens` | CPU/GPU | Tree-based Efficient Non-dominated Sorting |
| Evox NDS | `evox` | CPU/GPU | evox 默认非支配排序实现 |
| CUDA BiSplit | `cuda_bisplit` | CUDA | CUDA 二分分裂实现 (仅 Linux) |
| CUDA TileWise | `cuda_tilewise` | CUDA | CUDA Tile-wise 实现 (仅 Linux) |

## 目录结构

```
exp_design/ndsort_compare/
├── __init__.py              # 模块初始化
├── ndsort_runner.py         # 核心实验逻辑
├── ndsort_utils.py          # 工具函数
├── ndsort_state.py          # 状态管理（断点续跑）
├── run_ndsort_compare.py    # 主入口脚本
├── plot_ndsort_results.py   # 结果可视化
├── generate_slurm_jobs.py   # 生成 SLURM Array Job
├── README.md               # 本文件
├── target.md               # 需求文档
├── config/                 # YAML 配置文件
│   ├── ndsort_compare.yaml    # 完整对比（推荐）
│   ├── quick_test.yaml        # 快速测试
│   ├── cpu_only.yaml          # 仅 CPU 算法
│   └── gpu_only.yaml          # 仅 GPU 算法
└── data/                   # 实验结果（自动生成）
    └── ndsort/              # SLURM 输出目录
        ├── slurm_jobs.sh    # Array Job 脚本
        ├── tasks.txt        # 任务列表
        ├── logs/            # 日志目录
        └── results/         # 结果目录
```

## 用法

### 1. 本地运行实验

```bash
# 进入目录
cd exp_design/ndsort_compare

# 运行默认配置（ndsort_compare.yaml）
python run_ndsort_compare.py

# 运行特定配置
python run_ndsort_compare.py quick_test

# 运行多个配置
python run_ndsort_compare.py quick_test cpu_only

# 列出所有可用配置
python run_ndsort_compare.py --list

# 自定义并行度（GPU 2 + CPU 4）
python run_ndsort_compare.py --workers 2 --cpu-workers 4

# 断点续跑
python run_ndsort_compare.py --resume 20260202_143052
```

### 2. SLURM 集群运行（Array Job）

脚本会根据配置中的 `device` 字段自动分离 CPU 和 GPU 任务，生成两套独立的 SLURM Array Job：

```bash
# 生成 Array Job 脚本（输出到 data/ndsort/）
python generate_slurm_jobs.py --config ndsort_compare.yaml

# 提交任务（在 data/ndsort/ 目录下执行）
cd data/ndsort
sbatch slurm_jobs_cpu.sh   # 提交 CPU 任务
sbatch slurm_jobs_gpu.sh   # 提交 GPU 任务

# 限制任务数量（测试用，每类任务限制数）
python generate_slurm_jobs.py --config ndsort_compare.yaml --limit 5

# 自定义并发数
python generate_slurm_jobs.py --config ndsort_compare.yaml \
    --concurrent-cpu 30 --concurrent-gpu 5
```

**生成的文件结构：**
```
data/ndsort/
├── slurm_jobs_cpu.sh  # CPU Array Job 脚本 (2 CPUs per task)
├── tasks_cpu.txt      # CPU 任务参数列表
├── slurm_jobs_gpu.sh  # GPU Array Job 脚本 (1 GPU + 2 CPUs per task)
├── tasks_gpu.txt      # GPU 任务参数列表
├── logs/              # SLURM 日志
│   └── job_xxxxx_1.out
└── results/           # 实验结果
```

**资源分配说明：**
- **CPU 任务**: 每个任务分配 2 个 CPU 核心，不请求 GPU
- **GPU 任务**: 每个任务分配 1 张 GPU 和 2 个 CPU 核心

### 3. 可视化结果

```bash
# 生成图表
python plot_ndsort_results.py ./data/ndsort_compare/20260202_143052

# 指定输出目录
python plot_ndsort_results.py ./data/ndsort_compare/20260202_143052 -o ./figs

# 指定 baseline 算法
python plot_ndsort_results.py ./data/ndsort_compare/20260202_143052 -b evox
```

生成的图表：
- `time_vs_popsize.png`: 运行时间随种群规模变化
- `speedup.png`: 相对于 baseline 的加速比
- `summary_table.csv`: 汇总表格（CSV）
- `summary_table.md`: 汇总表格（Markdown）

### 4. 作为模块使用

```python
from ndsort_runner import NDSortConfig, run_ndsort_experiment

# 创建配置
cfg = NDSortConfig(
    algorithm='platemo',    # 算法名称
    n_obj=3,               # 目标数
    pop_size=100,          # 种群规模
    n_runs=50,             # 运行次数
    n_warmup=5,            # 预热次数
    device='cuda',         # 设备
    seed=42,
)

# 运行实验
result = run_ndsort_experiment(cfg)
print(f"Average time: {result['time_mean_ms']:.2f} ms")
```

## 配置说明

### YAML 配置格式

```yaml
name: "实验名称"
description: "实验描述"

base:
  n_runs: 50        # 正式运行次数
  n_warmup: 5       # 预热次数
  seed: 42

matrix:
  n_obj: [3, 6, 9]  # 目标数组合
  pop_size: [50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]  # 种群规模组合

variants:
  - algorithm: "pymoo"
    device: "cpu"
  - algorithm: "platemo"
    device: "cuda"
  # ... 更多算法
```

### 配置展开规则

1. **base + variants**: 基础配置 + 变体覆盖
2. **matrix**: 矩阵展开，生成笛卡尔积组合
3. **list 参数**: 自动展开为多个配置

例如，上述配置会生成：
- 3 (目标数) × 9 (种群规模) × 2 (算法变体) = 54 个任务

## 实验参数

### 默认参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `n_obj` | 3 | 目标数 |
| `pop_size` | 100 | 种群规模 |
| `n_runs` | 50 | 正式运行次数 |
| `n_warmup` | 5 | 预热次数 |
| `device` | cpu | 计算设备 |
| `seed` | 42 | 随机种子 |

### 测试规模

推荐测试规模（根据 target.md）：
- 目标数: 3, 6, 9
- 种群规模: 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800

## 输出格式

### 单个任务结果 (JSON)

```json
{
  "task_id": "platemo_M3_N100_cuda",
  "display_idx": 1,
  "status": "success",
  "algorithm": "platemo",
  "n_obj": 3,
  "pop_size": 100,
  "device": "cuda",
  "time_mean_ms": 1.234,
  "time_median_ms": 1.200,
  "time_std_ms": 0.150,
  "max_rank_mean": 5.2,
  "times_ms": [1.2, 1.3, 1.1, ...]
}
```

## 注意事项

1. **CUDA 算法**: 仅在 Linux 环境可用，需要编译 CUDA 扩展
2. **预热**: Tensor/PyTorch 算法需要预热以消除 JIT 编译开销
3. **内存**: 大规模实验（N > 10000）可能超出 GPU 显存
4. **计时**: GPU 任务使用 CUDA Event 计时，CPU 任务使用 perf_counter
5. **断点续跑**: 实验中断后可使用 `--resume` 继续运行

## 与 nsga3_compare 的区别

| 特性 | ndsort_compare | nsga3_compare |
|------|----------------|---------------|
| 对比对象 | 非支配排序算法 | 完整 NSGA3 算法 |
| 评估目标 | 排序耗时 | 算法收敛性 (IGD/HV) + 耗时 |
| 问题 | 随机生成 | DTLZ/MAF/ZDT 等测试问题 |
| 迭代 | 单次排序 | 多代进化 |
| 输出指标 | 时间 (ms) | IGD, HV, 收敛代数, 时间 |
