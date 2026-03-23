# 实验设计框架 - 路径管理规范

## 问题背景

在 SLURM 集群上运行实验时，Python 脚本通过 `singularity exec` 在容器内执行。由于：
1. 脚本被复制到 `/var/spool` 执行，工作目录发生变化
2. 相对导入在作为脚本直接运行时会失败
3. 各实验模块（nsga3_compare, ndsort_compare）需要导入项目根目录下的 `src/` 模块

因此需要统一的路径管理方案。

## 核心原则

### 1. 路径计算基于 `__file__`

不使用相对路径（如 `../..`），而是基于当前文件的绝对路径计算：

```python
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
```

### 2. 关键目录层级

```
graduation/                          <- PROJECT_ROOT
├── src/                             <- Python 模块根目录
│   ├── metrics/
│   ├── algorithms/
│   └── problems/
└── exp_design/
    └── nsga3_compare/               <- EXP_DIR
        ├── core/                    <- CURRENT_DIR
        │   ├── run_single_task.py
        │   └── experiment_runner.py
        ├── utils/
        └── run_comparison.py
```

### 3. 路径设置模板

#### 对于 core/ 目录下的脚本（如 run_single_task.py）

这些脚本被 SLURM 直接从项目根目录调用：

```python
import sys
import os

# 获取当前文件所在目录 (core/)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# 获取实验目录 (nsga3_compare/)
EXP_DIR = os.path.dirname(CURRENT_DIR)
# 获取项目根目录 (graduation/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))

# 添加路径（按优先级）
sys.path.insert(0, CURRENT_DIR)  # core/ - 首先查找当前目录
sys.path.insert(0, EXP_DIR)      # nsga3_compare/ - 其次查找实验目录
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))  # src/ - 项目模块
sys.path.insert(0, PROJECT_ROOT)  # graduation/ - 项目根目录

# 导入（不使用 core. 前缀，因为 CURRENT_DIR 已在路径中）
from experiment_runner import Config, run_experiment
```

#### 对于实验根目录下的脚本（如 run_comparison.py）

这些脚本从实验目录直接运行：

```python
import sys
import os

# 获取当前文件所在目录 (nsga3_compare/)
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录 (graduation/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))

# 添加路径
sys.path.insert(0, EXP_DIR)      # nsga3_compare/ - 首先查找实验目录
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))  # src/
sys.path.insert(0, PROJECT_ROOT)  # graduation/

# 导入（core/ 是 EXP_DIR 的子目录）
from core.experiment_runner import Config, run_experiment
```

## 具体文件配置

### nsga3_compare

#### core/run_single_task.py
```python
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))

sys.path.insert(0, CURRENT_DIR)
sys.path.insert(0, EXP_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
sys.path.insert(0, PROJECT_ROOT)

from experiment_runner import Config, run_experiment
```

#### core/experiment_runner.py
```python
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))

sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
sys.path.insert(0, PROJECT_ROOT)

from metrics import igd
from algorithms import TensorNSGA3
```

#### core/experiment_utils.py
```python
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))

sys.path.insert(0, CURRENT_DIR)
sys.path.insert(0, EXP_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
sys.path.insert(0, PROJECT_ROOT)

from experiment_runner import Config
```

#### run_comparison.py
```python
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))

sys.path.insert(0, EXP_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
sys.path.insert(0, PROJECT_ROOT)

from core.experiment_utils import is_gpu_task, variant_to_config, generate_task_id
from core.experiment_runner import run_experiment
```

#### utils/generate_slurm_jobs.py
```python
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))

sys.path.insert(0, EXP_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
sys.path.insert(0, PROJECT_ROOT)

from core.experiment_utils import generate_task_id
```

### ndsort_compare

#### run_single_task.py
```python
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))

sys.path.insert(0, CURRENT_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
sys.path.insert(0, PROJECT_ROOT)

from ndsort_runner import NDSortConfig, run_ndsort_experiment
```

#### ndsort_runner.py
```python
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))

sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
sys.path.insert(0, PROJECT_ROOT)

from operators.selection import non_dominate_rank_platemo
```

## 关键区别

| 脚本位置 | 执行方式 | 导入方式 |
|---------|---------|---------|
| `core/*.py` | `python exp_design/nsga3_compare/core/*.py` | `from experiment_runner import ...` |
| `*.py` (实验根目录) | `python exp_design/nsga3_compare/*.py` | `from core.experiment_runner import ...` |

## 常见错误

### ModuleNotFoundError: No module named 'core'

**原因**: 在 `core/*.py` 中使用了 `from core.experiment_runner import ...`

**解决**: 改为 `from experiment_runner import ...`，因为 `core/` 目录已在 `sys.path` 中

### ModuleNotFoundError: No module named 'experiment_runner'

**原因**: `core/` 目录不在 `sys.path` 中

**解决**: 添加 `sys.path.insert(0, CURRENT_DIR)`

### ModuleNotFoundError: No module named 'metrics'

**原因**: `src/` 目录不在 `sys.path` 中

**解决**: 添加 `sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))`

## 调试方法

在脚本开头添加路径调试信息：

```python
import sys
print("Python path:")
for i, p in enumerate(sys.path[:6]):
    print(f"  {i}: {p}")
```

## SLURM 脚本生成

生成 SLURM 脚本时，Python 命令应该：

```bash
# 从项目根目录执行
cd "$PROJECT_ROOT"
python exp_design/nsga3_compare/core/run_single_task.py ...
```

这样 `__file__` 会正确解析为 `exp_design/nsga3_compare/core/run_single_task.py`。
