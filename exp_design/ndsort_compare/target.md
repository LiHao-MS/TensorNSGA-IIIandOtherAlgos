# 目的
对比不同的非支配排序算法，在目标不同（3，6，9），种群规模递增[50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]的情况下的运行耗时。

## 算法
src/operators下的：non_dominate_rank_platemo, non_dominate_rank_ens_ss, non_dominate_rank_t_ens
evox中的 from evox.operators.selection import non_dominate_rank
pymoo中的 from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
cuda实现 import ndsort_bisplit, ndsort_tilewise （仅存在于ubuntu，不在mac端）

## 细节
1. 除了pymoo和cuda实现，其它算法均可以在cpu和GPU双端运行，
2. 参考exp_design/nsga3_compare，使用yaml文件配置运行参数，每次写入时间戳目录
3. 对于非支配排序的比较，在cuda_ndsort/benchmark_others.py 和 cuda_ndsort/benchmark_ndsort_versions.py 中已经有实现