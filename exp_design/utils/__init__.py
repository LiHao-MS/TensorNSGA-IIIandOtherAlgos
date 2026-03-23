"""
实验框架公共工具模块
===================

提供 exp_design 下各实验共享的工具函数：
- YAML 配置加载和展开
- 实验状态管理
- 结果可视化工具
- SLURM 任务管理
- 自适应 HV 计算

用法:
    from exp_design.utils import (
        load_yaml_config,
        expand_matrix_config,
        ExperimentState,
        TaskInfo,
        TaskStatus,
        set_plot_style,
        compute_adaptive_hv,
    )
"""

from .config_utils import (
    load_yaml_config,
    expand_matrix_config,
    get_cpu_core_groups,
    list_available_configs,
)
from .state_manager import (
    TaskStatus,
    TaskInfo,
    ExperimentState,
)
from .plot_utils import (
    set_plot_style,
    remove_outliers_iqr,
    ALGO_PALETTE,
    ALGO_MARKERS,
    ACADEMIC_COLORS,
    ACADEMIC_MARKERS,
    create_academic_palette,
    create_academic_markers,
)
from .slurm_utils import (
    generate_task_id,
    is_gpu_task,
    get_slurm_resource_config,
)
from .hv_utils import (
    compute_adaptive_hv,
    compute_adaptive_hv_from_data,
    compute_global_bounds,
    normalize_generation,
    batch_compute_adaptive_hv,
)
from .path_utils import (
    setup_project_paths,
    setup_experiment_paths,
    setup_nsga3_paths,
    setup_ndsort_paths,
    find_project_root,
)

__all__ = [
    # Config
    'load_yaml_config',
    'expand_matrix_config',
    'get_cpu_core_groups',
    'list_available_configs',
    # State
    'TaskStatus',
    'TaskInfo',
    'ExperimentState',
    # Plot
    'set_plot_style',
    'remove_outliers_iqr',
    'ALGO_PALETTE',
    'ALGO_MARKERS',
    'ACADEMIC_COLORS',
    'ACADEMIC_MARKERS',
    'create_academic_palette',
    'create_academic_markers',
    # SLURM
    'generate_task_id',
    'is_gpu_task',
    'get_slurm_resource_config',
    # HV
    'compute_adaptive_hv',
    'compute_adaptive_hv_from_data',
    'compute_global_bounds',
    'normalize_generation',
    'batch_compute_adaptive_hv',
    # Path
    'setup_project_paths',
    'setup_experiment_paths',
    'setup_nsga3_paths',
    'setup_ndsort_paths',
    'find_project_root',
]
