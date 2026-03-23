"""
绘图工具模块
===========

提供学术风格图表绘制工具：
- 设置图表风格
- 去除离群点
- 算法配色和标记

用法:
    from exp_design.utils import set_plot_style, ALGO_PALETTE, ALGO_MARKERS
    
    set_plot_style()
    
    for algo in algorithms:
        color = ALGO_PALETTE.get(algo, 'gray')
        marker = ALGO_MARKERS.get(algo, 'o')
        plt.plot(x, y, marker=marker, color=color, label=algo)
"""

import numpy as np

# 默认字体设置
FONT_CHINESE = "SimSun"
FONT_ENGLISH = "Times New Roman"


def set_plot_style(font_chinese: str = FONT_CHINESE, font_english: str = FONT_ENGLISH):
    """
    设置学术风格图表
    
    Args:
        font_chinese: 中文字体（需要系统支持）
        font_english: 英文字体
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        raise ImportError("matplotlib and seaborn are required for plotting")
    
    sns.set_style("ticks")
    plt.rcParams["font.family"] = [font_english, font_chinese]
    plt.rcParams["axes.unicode_minus"] = False
    
    # 线条更粗，标记更清晰
    plt.rcParams["lines.linewidth"] = 2.0
    plt.rcParams["lines.markersize"] = 8
    plt.rcParams["lines.markeredgewidth"] = 1.2
    plt.rcParams["axes.linewidth"] = 1.2
    plt.rcParams["xtick.major.width"] = 1.2
    plt.rcParams["ytick.major.width"] = 1.2
    plt.rcParams["axes.labelsize"] = 14
    plt.rcParams["xtick.labelsize"] = 12
    plt.rcParams["ytick.labelsize"] = 12
    plt.rcParams["legend.fontsize"] = 11


def remove_outliers_iqr(data):
    """
    使用 IQR 法去除离群点
    
    原理:
    - Q1 = 第25百分位数
    - Q3 = 第75百分位数
    - IQR = Q3 - Q1
    - 下界 = Q1 - 1.5 * IQR
    - 上界 = Q3 + 1.5 * IQR
    - 超出上下界的数据点视为离群点
    
    Args:
        data: 输入数据列表或数组
    Returns:
        过滤后的数据
    """
    if len(data) < 4:  # 数据太少时不进行过滤
        return data
    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    filtered = [x for x in data if lower_bound <= x <= upper_bound]
    return filtered


# 默认算法配色（可以在具体实验中覆盖）
ALGO_PALETTE = {
    # NSGA3 相关
    'Pymoo-NSGA3': '#1f77b4',
    'Tensor-NSGA3': '#d62728',
    'Tensor-NSGA3-CPU': '#ff7f0e',
    'NSGA3-CPU': '#2ca02c',
    'NSGA3-GPU': '#17becf',
    # NDSort 相关
    'Pymoo-NDS': '#1f77b4',
    'PlatEMO-NDS': '#ff7f0e',
    'PlatEMO-NDS-CPU': '#ff7f0e',
    'PlatEMO-NDS-GPU': '#2ca02c',
    'ENS-SS': '#d62728',
    'ENS-SS-CPU': '#d62728',
    'ENS-SS-GPU': '#9467bd',
    'T-ENS': '#8c564b',
    'T-ENS-CPU': '#8c564b',
    'T-ENS-GPU': '#e377c2',
    'Evox-NDS': '#7f7f7f',
    'Evox-NDS-CPU': '#7f7f7f',
    'Evox-NDS-GPU': '#bcbd22',
    'CUDA-BiSplit': '#17becf',
    'CUDA-TileWise': '#d62728',
}

# 默认算法标记
ALGO_MARKERS = {
    # NSGA3 相关
    'Pymoo-NSGA3': 'o',
    'Pymoo-NSGA3-CPU': 'p',        # 五角星
    'Pymoo-NSGA3-GPU': 'h',        # 六边形
    'Tensor-NSGA3': 's',
    'Tensor-NSGA3-CPU': 'D',
    'Tensor-NSGA3-GPU': '<',        # 左三角
    'Tensor-NSGA3-Full-CPU': '*',   # 星号
    'Tensor-NSGA3-Full-GPU': '>',   # 右三角
    'NSGA3-CPU': '^',
    'NSGA3-GPU': 'v',
    # NDSort 相关
    'Pymoo-NDS': 'o',
    'PlatEMO-NDS': 's',
    'PlatEMO-NDS-CPU': 's',
    'PlatEMO-NDS-GPU': 'D',
    'ENS-SS': '^',
    'ENS-SS-CPU': '^',
    'ENS-SS-GPU': 'v',
    'T-ENS': '<',
    'T-ENS-CPU': '<',
    'T-ENS-GPU': '>',
    'Evox-NDS': 'p',
    'Evox-NDS-CPU': 'p',
    'Evox-NDS-GPU': 'h',
    'CUDA-BiSplit': '*',
    'CUDA-TileWise': 'X',
}


# ============================================================================
# 学术风格配色方案（Colorblind-friendly）
# ============================================================================
# Tableau Color Blind 10 调色板 + 扩展
ACADEMIC_COLORS = [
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

# 学术风格标记集合（用于黑白打印时也能区分）
ACADEMIC_MARKERS = [
    'o',      # 圆圈
    's',      # 正方形
    '^',      # 上三角
    'D',      # 菱形
    'v',      # 下三角
    'p',      # 五角星
    '*',      # 星号
    'h',      # 六边形1
    '<',      # 左三角
    '>',      # 右三角
    'X',      # 叉
    'd',      # 细菱形
    'H',      # 六边形2
    '8',      # 八边形
]


def create_academic_palette(algorithms: list) -> dict:
    """
    创建学术风格的配色方案
    
    使用 colorblind-friendly 的 Tableau 调色板，
    自动为算法列表分配颜色。
    
    Args:
        algorithms: 算法名称列表
    
    Returns:
        算法名到颜色的映射字典
    """
    palette = {}
    for i, algo in enumerate(sorted(algorithms)):
        palette[algo] = ACADEMIC_COLORS[i % len(ACADEMIC_COLORS)]
    return palette


def create_academic_markers(algorithms: list) -> dict:
    """
    创建学术风格的标记方案
    
    使用多种不同形状的标记，便于黑白打印时也能区分。
    优先使用 ALGO_MARKERS 中预定义的标记。
    
    Args:
        algorithms: 算法名称列表
    
    Returns:
        算法名到标记的映射字典
    """
    marker_dict = {}
    for i, algo in enumerate(sorted(algorithms)):
        if algo in ALGO_MARKERS:
            marker_dict[algo] = ALGO_MARKERS[algo]
        else:
            marker_dict[algo] = ACADEMIC_MARKERS[i % len(ACADEMIC_MARKERS)]
    return marker_dict
