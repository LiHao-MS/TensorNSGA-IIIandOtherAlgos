# 实验框架公共工具模块

提供 `exp_design` 下各实验共享的工具函数。

## 目录结构

```
exp_design/utils/
├── __init__.py          # 模块导出
├── README.md           # 本文件
├── config_utils.py     # YAML 配置加载和展开
├── state_manager.py    # 实验状态管理
├── plot_utils.py       # 绘图工具
└── slurm_utils.py      # SLURM 辅助函数
```

## 用法

```python
from exp_design.utils import (
    # 配置工具
    load_yaml_config,
    expand_matrix_config,
    get_cpu_core_groups,
    list_available_configs,
    
    # 状态管理
    ExperimentState,
    TaskInfo,
    TaskStatus,
    
    # 绘图工具
    set_plot_style,
    remove_outliers_iqr,
    ALGO_PALETTE,
    ALGO_MARKERS,
    
    # SLURM 工具
    generate_task_id,
    is_gpu_task,
    get_slurm_resource_config,
)
```

## 模块说明

### config_utils

处理 YAML 配置文件：

```python
from exp_design.utils import load_yaml_config, expand_matrix_config

# 加载配置
config = load_yaml_config(Path('config/experiment.yaml'))

# 展开为任务列表
tasks = expand_matrix_config(config)
# 支持 base + variants + matrix + overrides
```

### state_manager

实验状态管理和断点续跑：

```python
from exp_design.utils import ExperimentState, TaskInfo

# 创建状态管理器
state = ExperimentState(save_dir='./results', config_name='experiment')

# 添加任务
state.add_tasks(variants, task_id_func=custom_id_generator)

# 运行任务并更新状态
for task in state.get_pending_tasks():
    result = run_experiment(task.variant)
    state.mark_task_complete(task.task_id, result)

# 断点续跑
state.load_existing_state()
```

### plot_utils

学术风格图表：

```python
from exp_design.utils import set_plot_style, ALGO_PALETTE, ALGO_MARKERS
import matplotlib.pyplot as plt

# 设置风格
set_plot_style()

# 使用预设配色和标记
for algo in algorithms:
    color = ALGO_PALETTE.get(algo, 'gray')
    marker = ALGO_MARKERS.get(algo, 'o')
    plt.plot(x, y, marker=marker, color=color, label=algo)
```

### slurm_utils

SLURM 任务管理：

```python
from exp_design.utils import generate_task_id, is_gpu_task, get_slurm_resource_config

# 生成任务 ID
task_id = generate_task_id(variant, experiment_type='nsga3')

# 判断是否需要 GPU
if is_gpu_task(variant, experiment_type='ndsort'):
    print("This task needs GPU")

# 获取资源需求
resources = get_slurm_resource_config(variant)
# {'gres': 'gpu:1', 'cpus_per_task': 4, 'mem': '8192M'}
```

## 迁移指南

### 从旧代码迁移

**之前 (ndsort_utils.py / experiment_utils.py):**
```python
from ndsort_utils import load_yaml_config, expand_matrix_config
```

**之后:**
```python
from exp_design.utils import load_yaml_config, expand_matrix_config
```

**之前 (ndsort_state.py / experiment_state.py):**
```python
from ndsort_state import ExperimentState, TaskInfo, TaskStatus
```

**之后:**
```python
from exp_design.utils import ExperimentState, TaskInfo, TaskStatus
```

**注意**: 状态文件格式略有不同，公共模块的状态文件更通用（使用 `variant` 字段存储配置）。

## 依赖

- PyYAML: YAML 配置解析
- numpy: 数据处理和离群点过滤
- matplotlib & seaborn: 绘图（可选）

## 添加新实验

如果要添加新的实验类型：

1. 在 `slurm_utils.py` 中添加新的 `experiment_type` 判断逻辑
2. 在 `plot_utils.py` 中添加新的算法配色和标记
3. 根据需要在具体实验中覆盖默认配置
