# 非支配排序对比试验

## 算法
ens_ss(cpu， gpu)，t_ens(cpu, gpu), pymoo (cpu), non_dominate_rank(cpu,gpu),

## 运行
算法3，6，9，重拳

## 问题
src/problems/numerical 中的 dtlz, lsmop, maf, zdt 系列问题，（这些问题都和evox中的测试问题一致）

## 代码结构
exp_design/nsga3_compare下放代码，data/nsga3_compare下放输出数据/图

## 试验参数
1. 代码中需要提供测试问题的维度，目标数，种群规模，迭代次数的调整。
2. 加入收敛判断的选项，收敛通过连续3代，igd小于0.01判断
3. 画图需要学术风，之前的图可参考cuda_ndsort/plot/cuda_sort_compare.py 代码
4. 跑出来的原始数据，使用json存储

