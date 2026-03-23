# Discrete Problem Experiments

离散问题实验框架 - 专门用于测试和比较多目标离散优化算法。

## 特性

- **离散算子支持**: 使用自定义的 bitflip mutation 和 uniform crossover
- **数据类型支持**: 支持 boolean 和 integer (0/1) 解表示
- **支持的算法**: 
  - `discrete_nsga3`: TensorNSGA3 + 离散算子
  - `discrete_hype`: HypE + 离散算子
  - `discrete_moead`: TensorMOEAD + 离散算子
- **核心设计**: 复用原始张量算法，通过传入离散算子（bitflip mutation + uniform crossover）支持离散问题
- **问题支持**:
  - MOKnapsack: 多目标背包问题
  - MNKLandscape: MNK 景观问题

## 快速开始

### 1. 运行快速测试

```bash
cd exp_design/disc_exp
python run_discrete_exp.py quick_test
```

### 2. 运行完整对比实验

```bash
python run_discrete_exp.py full_compare
```

### 3. 查看可用配置

```bash
python run_discrete_exp.py --list
```

### 4. 使用自定义配置

```bash
python run_discrete_exp.py --config path/to/config.yaml
```

### 5. 在 SLURM 集群上运行

生成 SLURM Array Job 脚本：

```bash
# 生成 CPU 任务脚本
python utils/generate_slurm_jobs.py --config config/full_compare.yaml

# 提交任务
cd data/disc_exp
sbatch slurm_jobs_cpu.sh
```

生成脚本支持以下参数：
- `--partition`: SLURM 分区 (默认: v100)
- `--qos`: QoS 级别 (默认: dcgpu)
- `--concurrent-cpu`: CPU 任务并发数 (默认: 40)
- `--concurrent-gpu`: GPU 任务并发数 (默认: 25)
- `--data-subdir`: 数据子目录名 (默认: disc_exp)
- `--exclude`: 排除的节点 (默认: v100gpu001)

## 项目结构

```
exp_design/disc_exp/
├── core/
│   ├── __init__.py
│   ├── experiment_runner.py      # 实验运行逻辑 (内含算法创建函数)
│   └── run_single_task.py        # 单任务运行脚本 (供SLURM调用)
├── utils/
│   ├── __init__.py
│   └── generate_slurm_jobs.py    # 生成SLURM Array Job脚本
├── config/
│   ├── quick_test.yaml           # 快速测试配置
│   └── full_compare.yaml         # 完整对比配置
├── analysis/
│   └── plot_results.py           # 结果可视化
├── run_discrete_exp.py           # 主入口
└── README.md                     # 本文件
```

## 配置说明

配置文件使用 YAML 格式，支持以下参数：

```yaml
name: "Experiment Name"
description: "Description"

base:
  problem_name: "MOKnapsack"      # 问题名称
  n_var: 100                      # 决策变量数
  n_obj: 3                        # 目标数
  pop_size: 100                   # 种群大小
  n_gen: 500                      # 进化代数
  n_runs: 10                      # 重复运行次数
  n_warmup: 1                     # 预热次数
  run_mode: "log"                 # 运行模式
  seed: 42                        # 随机种子
  device: "cpu"                   # 计算设备
  data_type: "bool"               # 数据类型: bool 或 int
  output_dir: "data/disc_exp/results"

variants:
  - name: "discrete_nsga3"
    algorithm: "discrete_nsga3"
    data_type: "bool"
  
  - name: "discrete_moead"
    algorithm: "discrete_moead"
    data_type: "int"
```

## 数据类型对比

本实验框架支持两种解表示方式：

### Boolean (推荐)
- 每个变量使用 1 bit 存储
- 内存效率更高
- GPU 计算更快
- 适合大规模问题

### Integer (int8)
- 每个变量使用 8 bits 存储
- 更好的兼容性
- 适合与某些算子配合使用

## 可视化结果

```bash
python analysis/plot_results.py data/disc_exp/results/results_*.json
```

将生成以下图表：
- `time_comparison.png`: 算法执行时间对比
- `hv_comparison.png`: 超体积指标对比
- `data_type_comparison.png`: 数据类型性能对比

## 扩展

### 添加新算法

1. 在 `core/experiment_runner.py` 的 `create_discrete_algorithm()` 函数中添加算法创建逻辑
2. 在配置文件中添加变体

### 添加新问题

1. 在 `src/problems/discrete/` 中实现新问题
2. 在 `core/experiment_runner.py` 的 `create_discrete_problem()` 中添加映射

## 依赖

- PyTorch
- Evox
- NumPy
- Matplotlib

复用 `exp_design/utils` 中的工具模块。

## 与其他实验的关系

```
exp_design/
├── utils/          <- 复用的工具模块
├── nsga3_compare/  <- 数值问题对比
├── ndsort_compare/ <- 非支配排序对比
└── disc_exp/       <- 离散问题实验 (本目录)
```
