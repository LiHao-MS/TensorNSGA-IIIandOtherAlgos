"""
实验设计框架 - 统一路径管理工具
==============================

提供统一的项目路径管理，解决 exp_design 下各实验模块的路径导入问题。

用法:
    # 在脚本开头调用 setup_project_paths()
    from exp_design.utils.path_utils import setup_project_paths
    setup_project_paths(__file__)
    
    # 之后就可以正常导入项目模块
    from metrics import igd
    from algorithms import TensorNSGA3
"""

import sys
import os
from pathlib import Path
from typing import Optional


def find_project_root(start_path: Optional[str] = None) -> str:
    """
    自动查找项目根目录 (graduation/)
    
    通过查找特定标记文件/目录来确定项目根目录:
    - src/ 目录
    - exp_design/ 目录
    - pyproject.toml 或 environment.yml
    
    Args:
        start_path: 起始搜索路径，默认为当前文件所在目录
        
    Returns:
        项目根目录的绝对路径
    """
    if start_path is None:
        start_path = os.getcwd()
    
    current = Path(start_path).resolve()
    
    # 向上搜索，直到找到项目根目录标记
    for parent in [current] + list(current.parents):
        # 检查是否存在项目根目录标记
        markers = ['src', 'exp_design']
        has_markers = all((parent / marker).exists() for marker in markers)
        
        if has_markers:
            return str(parent)
    
    # 如果没找到，返回起始路径的父目录（兼容旧逻辑）
    return str(current.parent)


def setup_project_paths(
    current_file: Optional[str] = None,
    extra_paths: Optional[list] = None,
    insert_at_beginning: bool = True
) -> str:
    """
    设置项目路径，确保可以正确导入项目模块
    
    会自动添加以下路径到 sys.path:
    1. 项目根目录 (graduation/)
    2. src/ 目录 (graduation/src/)
    3. 可选的额外路径
    
    Args:
        current_file: 当前文件路径，通常传入 __file__
        extra_paths: 额外需要添加的路径列表（相对于项目根目录）
        insert_at_beginning: 是否插入到 sys.path 开头
        
    Returns:
        项目根目录的绝对路径
        
    Example:
        # 在脚本开头调用
        from exp_design.utils.path_utils import setup_project_paths
        PROJECT_ROOT = setup_project_paths(__file__)
        
        # 之后可以正常导入
        from metrics import igd
        from algorithms import TensorNSGA3
    """
    # 确定起始路径
    if current_file:
        start_path = os.path.dirname(os.path.abspath(current_file))
    else:
        start_path = os.getcwd()
    
    # 查找项目根目录
    project_root = find_project_root(start_path)
    
    # 构建要添加的路径列表
    paths_to_add = [
        project_root,  # graduation/
        os.path.join(project_root, 'src'),  # graduation/src/
    ]
    
    # 添加额外路径
    if extra_paths:
        for extra in extra_paths:
            if os.path.isabs(extra):
                paths_to_add.append(extra)
            else:
                paths_to_add.append(os.path.join(project_root, extra))
    
    # 添加到 sys.path
    for path in paths_to_add:
        path = os.path.abspath(path)
        if path not in sys.path:
            if insert_at_beginning:
                sys.path.insert(0, path)
            else:
                sys.path.append(path)
    
    return project_root


def setup_experiment_paths(
    current_file: str,
    experiment_subdir: str,
    extra_paths: Optional[list] = None
) -> tuple:
    """
    设置实验模块的路径（用于 exp_design/nsga3_compare, exp_design/ndsort_compare 等）
    
    Args:
        current_file: 当前文件路径，通常传入 __file__
        experiment_subdir: 实验子目录名（如 'exp_design/nsga3_compare'）
        extra_paths: 额外需要添加的路径列表
        
    Returns:
        (项目根目录, 实验目录) 的绝对路径元组
        
    Example:
        # 在 nsga3_compare/run_single_task.py 中
        from exp_design.utils.path_utils import setup_experiment_paths
        PROJECT_ROOT, EXP_DIR = setup_experiment_paths(__file__, 'exp_design/nsga3_compare')
        
        # 之后可以正常导入
        from core.experiment_runner import Config
        from metrics import igd
    """
    extra = [experiment_subdir]
    if extra_paths:
        extra.extend(extra_paths)
    
    project_root = setup_project_paths(current_file, extra)
    exp_dir = os.path.join(project_root, experiment_subdir)
    
    return project_root, exp_dir


# 便捷函数：为特定实验设置路径
def setup_nsga3_paths(current_file: str) -> tuple:
    """为 NSGA3 对比实验设置路径"""
    return setup_experiment_paths(current_file, 'exp_design/nsga3_compare')


def setup_ndsort_paths(current_file: str) -> tuple:
    """为非支配排序对比实验设置路径"""
    return setup_experiment_paths(current_file, 'exp_design/ndsort_compare')
