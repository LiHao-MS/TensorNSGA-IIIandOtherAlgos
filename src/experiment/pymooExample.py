import numpy as np
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.problems import get_problem
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.visualization.scatter import Scatter

# 1. 定义参考方向 (Reference Directions)
# 对于 3 个目标，我们将每个轴划分为 12 份 (partitions)
# 'das-dennis' 是生成结构化参考点的常用方法
ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=12)

# 查看生成的参考点数量 (这将决定建议的种群大小)
print(f"生成的参考点数量: {len(ref_dirs)}")

# 2. 定义问题
# 使用内置的 DTLZ2 问题，3 个目标，10 个变量
problem = get_problem("dtlz2", n_var=10, n_obj=3)

# 3. 初始化 NSGA-III 算法
# pop_size 最好略大于或等于参考点的数量
algorithm = NSGA3(
    pop_size=100,  # 根据上面的 ref_dirs 数量调整 (91个点，取近似值92)
    ref_dirs=ref_dirs,
)

# 4. 执行优化
res = minimize(
    problem,
    algorithm,
    ("n_gen", 400),  # 迭代 400 代
    seed=1,
    verbose=True,
)

# 5. 输出结果
print(f"最优解数量: {len(res.X)}")
print("部分目标函数值 (F):")
print(res.F[:5])

# 6. 可视化 (仅适用于 2D 或 3D 目标)
plot = Scatter()
plot.add(problem.pareto_front(), plot_type="line", color="black", alpha=0.7)
plot.add(res.F, color="red")
plot.show()
