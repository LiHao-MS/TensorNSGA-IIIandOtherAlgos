"""
配置工具模块
===========

提供 YAML 配置加载和展开功能：
- 加载 YAML 配置文件
- 展开 list 参数为多个配置
- matrix 矩阵展开
- CPU 核心分组计算
"""

from pathlib import Path
from typing import List, Dict, Any
import os


def load_yaml_config(yaml_path: Path) -> Dict[str, Any]:
    """加载 YAML 配置文件"""
    import yaml
    
    with open(yaml_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _expand_list_params(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    展开配置中的 list 参数为多个配置
    
    例如: pop_size: [50, 100] 会展开为两个配置
    """
    list_keys = []
    list_values = []
    
    for key, value in config.items():
        if isinstance(value, list) and key not in ('name', 'description'):
            list_keys.append(key)
            list_values.append(value)
    
    if not list_keys:
        return [config]
    
    import itertools
    combinations = list(itertools.product(*list_values))
    
    result = []
    for combo in combinations:
        new_config = {**config}
        for key, value in zip(list_keys, combo):
            new_config[key] = value
        result.append(new_config)
    
    return result


def expand_matrix_config(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    展开配置为多个实验变体
    
    支持:
    - base + variants: 基础配置 + 变体覆盖
    - matrix: 矩阵展开
    - overrides: 条件覆盖
    - list参数: 自动笛卡尔积展开
    
    注意: variant 中的参数会覆盖 base 中的同名参数，而不是笛卡尔积
    """
    import itertools
    
    base = config.get('base', {})
    matrix = config.get('matrix', {})
    variants = config.get('variants', [{}])
    overrides = config.get('overrides') or []
    
    # 先合并 base 和每个 variant，然后再展开 list 参数
    # 这样可以确保 variant 中的参数正确覆盖 base 中的同名参数
    merged_configs = []
    for variant in variants:
        # variant 覆盖 base
        merged = {**base, **variant}
        merged_configs.append(merged)
    
    # 展开合并后的配置中的 list 参数
    expanded_configs = []
    for merged in merged_configs:
        expanded = _expand_list_params(merged)
        expanded_configs.extend(expanded)
    
    # matrix 矩阵展开（与已有配置做笛卡尔积）
    if matrix:
        matrix_keys = list(matrix.keys())
        matrix_values = [matrix[k] for k in matrix_keys]
        matrix_combinations = list(itertools.product(*matrix_values))
        
        final_variants = []
        for config in expanded_configs:
            for matrix_combo in matrix_combinations:
                merged = {**config}
                for key, value in zip(matrix_keys, matrix_combo):
                    merged[key] = value
                final_variants.append(merged)
    else:
        final_variants = expanded_configs
    
    # 应用 overrides
    for override in overrides:
        where = override.get('where', {})
        set_values = override.get('set', {})
        for variant in final_variants:
            match = all(variant.get(k) == v for k, v in where.items())
            if match:
                variant.update(set_values)
    
    return final_variants


def get_cpu_core_groups(n_groups: int = 4) -> List[str]:
    """
    生成 CPU 核心分组字符串列表，用于 taskset 绑定
    
    只使用物理核心，避免超线程竞争，确保时间测量稳定性。
    
    Args:
        n_groups: 需要的核心组数量
    Returns:
        核心组字符串列表，如 ["0,1", "2,3", "4,5", "6,7"]
    """
    n_cpus = os.cpu_count()
    if n_cpus is None:
        n_cpus = 4
    
    n_physical = n_cpus // 2  # 物理核心数 (0-9)
    
    # 只使用物理核心，避免超线程竞争
    cores_per_group = max(1, n_physical // n_groups)
    groups = []
    for g in range(min(n_groups, n_physical // cores_per_group)):
        start = g * cores_per_group
        end = min((g + 1) * cores_per_group, n_physical)
        cores = list(range(start, end))
        groups.append(','.join(map(str, cores)))
    
    return groups if groups else ['0']


def list_available_configs(config_dir: Path) -> List[Path]:
    """列出所有可用的 YAML 配置文件"""
    if not config_dir.exists():
        return []
    return sorted(config_dir.glob("*.yaml"))
