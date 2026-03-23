#!/usr/bin/env python3
"""
查看张量结果文件结构的工具脚本

用法:
    python inspect_tensor_file.py <path_to_pt_file>
    
示例:
    python inspect_tensor_file.py data/disc/tensors/tensor_nsga3_MNKLandscape_M3_D100_P50_G2000_cuda_run0.pt
"""

import sys
import torch
from pathlib import Path


def format_size(shape):
    """格式化张量尺寸显示"""
    if len(shape) == 0:
        return "scalar"
    return "x".join(str(s) for s in shape)


def inspect_tensor_file(filepath: str):
    """检查张量文件内容"""
    path = Path(filepath)
    if not path.exists():
        print(f"错误: 文件不存在: {filepath}")
        sys.exit(1)
    
    # 加载文件
    try:
        data = torch.load(filepath, map_location='cpu')
    except Exception as e:
        print(f"错误: 无法加载文件: {e}")
        sys.exit(1)
    
    print("=" * 70)
    print(f"文件: {path.name}")
    print(f"路径: {path.absolute()}")
    print(f"大小: {path.stat().st_size / 1024 / 1024:.2f} MB")
    print("=" * 70)
    
    # 如果是字典结构
    if isinstance(data, dict):
        print("\n📦 文件结构 (字典格式)")
        print("-" * 70)
        
        # 按类别分组显示
        metadata_keys = []
        tensor_keys = []
        list_keys = []
        other_keys = []
        
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                tensor_keys.append(key)
            elif isinstance(value, list):
                list_keys.append(key)
            elif isinstance(value, (str, int, float, bool)):
                metadata_keys.append(key)
            else:
                other_keys.append(key)
        
        # 显示元数据
        if metadata_keys:
            print("\n📋 元数据:")
            for key in sorted(metadata_keys):
                value = data[key]
                print(f"  {key:25s}: {type(value).__name__:10s} = {value}")
        
        # 显示张量
        if tensor_keys:
            print("\n🔢 张量数据:")
            for key in sorted(tensor_keys):
                tensor = data[key]
                size_str = format_size(tensor.shape)
                print(f"  {key:25s}: Tensor[{size_str}] ({tensor.dtype})")
        
        # 显示列表
        if list_keys:
            print("\n📚 列表数据:")
            for key in sorted(list_keys):
                lst = data[key]
                print(f"  {key:25s}: list[{len(lst)}]", end="")
                if len(lst) > 0:
                    first_item = lst[0]
                    if isinstance(first_item, torch.Tensor):
                        size_str = format_size(first_item.shape)
                        print(f" 每个元素: Tensor[{size_str}] ({first_item.dtype})")
                    elif isinstance(first_item, dict):
                        print(f" 每个元素: dict with keys {list(first_item.keys())}")
                    else:
                        print(f" 每个元素: {type(first_item).__name__}")
                else:
                    print()
        
        # 显示其他类型
        if other_keys:
            print("\n📦 其他数据:")
            for key in sorted(other_keys):
                value = data[key]
                print(f"  {key:25s}: {type(value).__name__}")
    
    # 如果是张量直接存储
    elif isinstance(data, torch.Tensor):
        print("\n🔢 张量数据 (直接存储)")
        print("-" * 70)
        print(f"  形状: {format_size(data.shape)}")
        print(f"  数据类型: {data.dtype}")
        print(f"  设备: {data.device}")
    
    # 如果是列表存储
    elif isinstance(data, list):
        print("\n📚 列表数据 (直接存储)")
        print("-" * 70)
        print(f"  长度: {len(data)}")
        if len(data) > 0:
            print(f"  元素类型: {type(data[0]).__name__}")
    
    else:
        print(f"\n未知格式: {type(data)}")
        print(f"内容预览: {str(data)[:200]}...")
    
    print("\n" + "=" * 70)
    
    # 特定于 NSGA3 结果文件的详细分析
    if isinstance(data, dict) and 'algorithm' in data and 'generations' in data:
        print("\n📊 算法运行结果分析")
        print("-" * 70)
        print(f"  算法: {data.get('algorithm', 'N/A')}")
        print(f"  问题: {data.get('problem', 'N/A')}")
        print(f"  变量数: {data.get('n_var', 'N/A')}")
        print(f"  目标数: {data.get('n_obj', 'N/A')}")
        print(f"  种群大小: {data.get('pop_size', 'N/A')}")
        print(f"  总代数: {data.get('n_gen', 'N/A')}")
        print(f"  运行索引: {data.get('run_idx', 'N/A')}")
        print(f"  随机种子: {data.get('seed', 'N/A')}")
        
        if 'recorded_generations' in data:
            recorded = data['recorded_generations']
            print(f"\n  记录代数: {len(recorded)} 个快照")
            print(f"    起始代数: {recorded[0] if recorded else 'N/A'}")
            print(f"    最终代数: {recorded[-1] if recorded else 'N/A'}")
            if len(recorded) > 1:
                early_gap = recorded[1] - recorded[0]
                print(f"    早期间隔: 每 {early_gap} 代")
                # 检测间隔变化
                for i in range(2, min(10, len(recorded))):
                    if recorded[i] - recorded[i-1] != early_gap:
                        print(f"    后期间隔变化: 从第 {recorded[i]} 代开始")
                        break
        
        if 'generations' in data and isinstance(data['generations'], torch.Tensor):
            gen_tensor = data['generations']
            print(f"\n  张量形状说明:")
            print(f"    Shape: {list(gen_tensor.shape)}")
            print(f"    - 维度0: {gen_tensor.shape[0]} 个记录点")
            print(f"    - 维度1: {gen_tensor.shape[1]} 个个体 (种群大小)")
            print(f"    - 维度2: {gen_tensor.shape[2]} 个目标")
    
    print()


def main():
    if len(sys.argv) < 2:
        print("用法: python inspect_tensor_file.py <path_to_pt_file>")
        print("\n示例:")
        print("  python inspect_tensor_file.py data/disc/tensors/tensor_nsga3_DTLZ2_M3_D12_P100_G500_cuda_run0.pt")
        sys.exit(1)
    
    filepath = sys.argv[1]
    inspect_tensor_file(filepath)


if __name__ == "__main__":
    main()
