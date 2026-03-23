# exp_design - 实验设计框架

> 本文件专为AI编程助手设计，包含实验设计框架的架构、使用规范和开发指南。

## 概述

`exp_design` 是GPU加速多目标演化算法项目的实验设计框架，提供：

1. **统一的实验配置系统**：YAML配置 + 矩阵展开
2. **公共工具模块**：绘图、状态管理、SLURM集成
3. **模块化实验结构**：易于添加新的对比实验

## 目录结构

```
exp_design/
├── README.md                      # 本文件（AI代理指南）
├── utils/                         # 公共工具模块
│   ├── __init__.py
│   ├── config_utils.py            # YAML配置、矩阵展开
│   ├── state_manager.py           # 实验状态管理、断点续跑
│   ├── plot_utils.py              # 学术风格绘图工具
│   ├── slurm_utils.py             # SLURM辅助函数
│   └── README.md                  # 工具模块说明
│
├── nsga3_compare/                 # NSGA3算法对比实验
│   ├── experiment_runner.py       # 实验运行逻辑
│   ├── experiment_utils.py        # 配置转换
│   ├── run_comparison.py          # 主入口
│   ├── run_single_task.py         # SLURM单任务
│   ├── generate_slurm_jobs.py     # SLURM脚本生成
│   ├── check_experiments.py       # 实验状态检查
│   ├── plot_nsga3_results.py      # 结果可视化
│   └── config/                    # YAML配置文件
│       ├── base_compare.yaml
│       └── ...
│
├── ndsort_compare/                # 非支配排序对比实验
│   ├── ndsort_runner.py           # 实验运行逻辑
│   ├── ndsort_utils.py            # 配置转换
│   ├── run_ndsort_compare.py      # 主入口
│   ├── run_single_task.py         # SLURM单任务
│   ├── generate_slurm_jobs.py     # SLURM脚本生成
│   ├── plot_ndsort_results_split.py  # 分组结果可视化
│   └── config/                    # YAML配置文件
│
└── slurm/                         # SLURM示例（遗留）
```

## 公共工具模块 (utils/)

### 配置工具 (config_utils.py)

```python
from exp_design.utils import load_yaml_config, expand_matrix_config

# 加载YAML配置
config = load_yaml_config('config/base_compare.yaml')

# 矩阵展开：将matrix配置展开为多组variant
variants = expand_matrix_config(config)
```

### 绘图工具 (plot_utils.py)

学术风格绘图的核心工具：

```python
from exp_design.utils import (
    set_plot_style,           # 设置学术风格
    create_academic_palette,  # 生成统一配色方案
    create_academic_markers,  # 生成标记方案
    ACADEMIC_COLORS,          # Tableau Color Blind 10配色
    ACADEMIC_MARKERS,         # 标记符号列表
    remove_outliers_iqr,      # IQR法去除离群点
)

# 使用统一配色（确保所有组颜色不重合）
algorithms = ['Algo1-CPU', 'Algo2-GPU', 'Algo3-Custom']
palette = create_academic_palette(algorithms)
markers = create_academic_markers(algorithms)

# 绘图
for algo in algorithms:
    ax.plot(x, y, 
            color=palette[algo],
            marker=markers[algo],
            linestyle='-', 
            linewidth=2,           # 线条粗细
            markersize=7,          # 数据点大小
            markerfacecolor=palette[algo],
            markeredgecolor='white',
            markeredgewidth=1.2,
            alpha=0.75)            # 透明度
    
    # 95%置信区间填充
    ax.fill_between(x, y - ci, y + ci, 
                    alpha=0.12, color=palette[algo])
```

**配色方案 (ACADEMIC_COLORS)**：
```python
[
    '#006BA4',  # 深蓝
    '#FF800E',  # 橙色
    '#ABABAB',  # 灰色
    '#595959',  # 深灰
    '#5F9ED1',  # 浅蓝
    '#C85200',  # 深橙
    '#898989',  # 中灰
    '#A2C8EC',  # 天蓝
    '#FFBC79',  # 浅橙
    '#CFCFCF',  # 浅灰
]
```

**标记方案 (ACADEMIC_MARKERS)**：
```python
['o', 's', '^', 'D', 'v', 'p', '*', 'h', '<', '>', 'X', 'd', 'H', '8']
# 圆圈 正方形 上三角 菱形 下三角 五角星 星号 六边形 ...
```

### 状态管理 (state_manager.py)

```python
from exp_design.utils import ExperimentState, TaskStatus, TaskInfo

# 创建实验状态
state = ExperimentState('exp_name', output_dir='./results')

# 添加任务
task = TaskInfo(task_id='001', config={'algorithm': 'nsga3'})
state.add_task(task)

# 更新状态
state.update_task_status('001', TaskStatus.RUNNING)
state.update_task_result('001', {'time': 10.5})

# 保存/加载
state.save()
state = ExperimentState.load('exp_name', output_dir='./results')
```

### SLURM工具 (slurm_utils.py)

```python
from exp_design.utils import generate_task_id, is_gpu_task

task_id = generate_task_id(config)  # 生成唯一任务ID
gpu_flag = is_gpu_task(config)       # 判断是否需要GPU
```

## 实验模块规范

每个实验目录（如 `nsga3_compare/`）必须包含：

### 1. 实验运行器 (`{exp}_runner.py`)

```python
def run_experiment(config: dict, output_dir: Path) -> dict:
    """
    运行单个实验配置
    
    Args:
        config: 实验配置字典
        output_dir: 结果输出目录
    
    Returns:
        结果字典，包含至少：
        - status: 'success' 或 'failed'
        - time: 运行时间（如适用）
    """
    pass
```

### 2. 配置转换 (`{exp}_utils.py`)

```python
from exp_design.utils import load_yaml_config, expand_matrix_config

def variant_to_config(variant: dict) -> dict:
    """将variant转换为实验特定配置"""
    return {
        'algorithm': variant['algorithm'],
        'pop_size': variant['pop_size'],
        # ...
    }
```

### 3. 结果可视化 (`plot_{exp}_results.py`)

```python
from exp_design.utils import (
    set_plot_style,
    create_academic_palette,
    create_academic_markers,
)

def plot_results(data_dir: Path, output_dir: Path):
    """绘制实验结果"""
    set_plot_style()
    
    # 加载数据
    df = load_data(data_dir)
    
    # 统一配色
    algorithms = df['algorithm'].unique()
    palette = create_academic_palette(algorithms)
    markers = create_academic_markers(algorithms)
    
    # 绘图...
```

### 4. 主入口 (`run_{exp}.py`)

```python
from exp_design.utils import ExperimentState, load_yaml_config
from {exp}_utils import variant_to_config
from {exp}_runner import run_experiment

def main():
    # 1. 加载配置
    config = load_yaml_config('config/base.yaml')
    
    # 2. 展开矩阵
    variants = expand_matrix_config(config)
    
    # 3. 初始化状态
    state = ExperimentState(config['name'])
    
    # 4. 运行实验
    for variant in variants:
        exp_config = variant_to_config(variant)
        result = run_experiment(exp_config, output_dir)
        state.update_task_result(variant['id'], result)
    
    # 5. 保存状态
    state.save()
```

## YAML配置规范

### 基础配置

```yaml
name: "Experiment Name"
description: "实验描述"

base:
  problem_name: "DTLZ2"
  n_var: 12
  n_obj: 3
  pop_size: 100
  n_gen: 500
  n_runs: 32        # 重复运行次数
  n_warmup: 1       # 预热次数（用于JIT编译）
  run_mode: "log"   # 运行模式: log/parallel
  seed: 42

# 实验变体
variants:
  - algorithm: "pymoo_nsga3"
    device: "cpu"
  - algorithm: "tensor_nsga3"
    device: "cuda"
  
# 矩阵展开（生成笛卡尔积）
matrix:
  algorithm: ["nsga3", "tensor_nsga3"]
  n_obj: [3, 5, 8]
  pop_size: [100, 200, 400]
```

### 数据输出格式

每个实验结果保存为JSON：

```json
{
  "algorithm": "tensor_nsga3",
  "problem": "DTLZ2",
  "n_var": 12,
  "n_obj": 3,
  "pop_size": 100,
  "n_gen": 500,
  "n_runs": 32,
  "time_mean": 10.5,
  "time_std": 0.5,
  "runs": [
    {
      "run_id": 0,
      "time": 10.2,
      "gen_times": [0.1, 0.12, ...],
      "igd_history": [100, 90, ...],
      "hv_history": [0.5, 0.6, ...]
    }
  ]
}
```

## 添加新实验

以添加 `new_exp` 为例：

### 1. 创建目录结构

```bash
mkdir -p exp_design/new_exp/config
```

### 2. 编写实验运行器

`exp_design/new_exp/new_exp_runner.py`:

```python
from pathlib import Path
import json

def run_new_exp(config: dict, output_dir: Path) -> dict:
    """运行实验"""
    try:
        # 实验逻辑
        result = {
            'status': 'success',
            'time': 10.5,
            'data': {...}
        }
        
        # 保存结果
        output_file = output_dir / f"{config['name']}.json"
        with open(output_file, 'w') as f:
            json.dump(result, f)
        
        return result
    except Exception as e:
        return {'status': 'failed', 'error': str(e)}
```

### 3. 编写配置转换

`exp_design/new_exp/new_exp_utils.py`:

```python
from exp_design.utils import load_yaml_config, expand_matrix_config

def variant_to_config(variant: dict, base: dict) -> dict:
    """转换为实验配置"""
    config = base.copy()
    config.update(variant)
    config['name'] = f"{variant['algorithm']}_{variant['problem']}"
    return config
```

### 4. 编写可视化

`exp_design/new_exp/plot_new_exp_results.py`:

```python
from pathlib import Path
from exp_design.utils import (
    set_plot_style,
    create_academic_palette,
    create_academic_markers,
)
import matplotlib.pyplot as plt

def plot_results(data_dir: Path, output_dir: Path):
    """绘制结果"""
    set_plot_style()
    
    # 加载数据
    df = load_data(data_dir)
    
    # 统一配色
    palette = create_academic_palette(df['algorithm'].unique())
    markers = create_academic_markers(df['algorithm'].unique())
    
    # 绘图...
    fig, ax = plt.subplots()
    for algo in df['algorithm'].unique():
        data = df[df['algorithm'] == algo]
        ax.plot(data['x'], data['y'],
               color=palette[algo],
               marker=markers[algo],
               linestyle='-', linewidth=2)
    
    plt.savefig(output_dir / 'results.svg')
```

### 5. 编写主入口

`exp_design/new_exp/run_new_exp.py`:

```python
#!/usr/bin/env python3
from pathlib import Path
from exp_design.utils import (
    load_yaml_config,
    expand_matrix_config,
    ExperimentState,
)
from new_exp_utils import variant_to_config
from new_exp_runner import run_new_exp

def main():
    # 加载配置
    config = load_yaml_config('config/base.yaml')
    
    # 展开变体
    variants = expand_matrix_config(config)
    
    # 运行实验
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    
    state = ExperimentState(config['name'], output_dir)
    
    for variant in variants:
        exp_config = variant_to_config(variant, config['base'])
        result = run_new_exp(exp_config, output_dir)
        state.add_task_result(variant['id'], result)
    
    state.save()

if __name__ == '__main__':
    main()
```

## 开发规范

### 配色规范

- **必须使用** `create_academic_palette()` 生成配色
- **禁止**在不同组之间重复使用颜色（尤其是自定义组）
- 所有线条使用**实线**（`'-'`），通过颜色和标记区分算法
- 数据点使用白色边框提高可读性

### 绘图规范

```python
# 推荐样式
ax.plot(x, y,
       color=palette[algo],
       marker=markers[algo],
       linestyle='-',
       linewidth=2,           # 2-3 之间
       markersize=7,          # 7-9 之间
       markerfacecolor=palette[algo],
       markeredgecolor='white',
       markeredgewidth=1.2,
       alpha=0.75)            # 0.7-0.8 之间

# 置信区间
ax.fill_between(x, y - ci, y + ci,
               alpha=0.12,    # 0.1-0.15 之间
               color=palette[algo])
```

### 文件组织

- 数据文件：`data/{experiment}/results/*.json`
- 图表输出：`data/{experiment}/figs/*.svg`
- 配置文件：`exp_design/{experiment}/config/*.yaml`

## 常用命令

```bash
# NSGA3对比实验
cd exp_design/nsga3_compare
python run_comparison.py quick_test
python plot_nsga3_results.py --metric gen_time

# 非支配排序对比
cd exp_design/ndsort_compare
python run_ndsort_compare.py
python plot_ndsort_results_split.py

# 检查实验状态
cd exp_design/nsga3_compare
python check_experiments.py --data-dir ../../data/nsga3

# SLURM批量提交
cd exp_design/nsga3_compare
python generate_slurm_jobs.py --config config/base_compare.yaml
```

## 文件修改后需更新的位置

- `AGENTS.md`: 项目级架构变更时更新
- `exp_design/README.md`: 本文件（框架变更时更新）
- `exp_design/utils/README.md`: 工具模块说明更新
- 各实验的 `plot_*.py`: 使用最新绘图规范

---

**最后更新**: 2026-02-09
