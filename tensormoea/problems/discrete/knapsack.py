import torch
from evox.core import Problem


class MOKnapsack(Problem):
    """
    E. Zitzler and L. Thiele, Multiobjective evolutionary algorithms:
    A comparative case study and the strength Pareto approach,
    IEEE Transactions on Evolutionary Computation, 1999, 3(4): 257-271.
    """

    def __init__(self, m=None, d=None, seed=0):
        """
        :param m: number of knapsacks (objectives)
        :param d: number of items
        :param seed: random seed for reproducibility
        """
        super().__init__()
        self.num_knapsacks = 2 if m is None else m
        self.num_items = 250 if d is None else d

        # 使用独立的 generator 控制随机状态
        g = torch.Generator()
        g.manual_seed(seed)

        # Initialize random profits and weights [10, 100)
        self.profits = torch.randint(
            10, 100, (self.num_knapsacks, self.num_items), generator=g
        ).float()
        self.weights = torch.randint(
            10, 100, (self.num_knapsacks, self.num_items), generator=g
        ).float()

        # Set capacities to half of the total weight
        self.capacities = (torch.sum(self.weights, dim=1) / 2).int()

        # Sort items by their max profit-to-weight ratio across all knapsacks
        ratios = torch.max(self.profits / self.weights, dim=0).values
        # 默认按升序排列 (最不划算的在前面，作为优先被剔除的候选)
        self.sorted_indices = torch.argsort(ratios, descending=False)

    def evaluate(self, X: torch.Tensor) -> torch.Tensor:
        """
        X: Bool or float/int solutions containing 0s and 1s, shape (Batch, D)
        """
        # 将数据放在同一设备，并确保为布尔型便于处理
        device = X.device
        X_working = X.clone().bool().to(device)
        profits = self.profits.to(device)
        weights = self.weights.to(device)
        capacities = self.capacities.to(device)
        sorted_indices = self.sorted_indices.to(device)

        # 计算初始的利润和重量
        curr_profits = torch.matmul(X_working.float(), profits.T)  # (Batch, M)
        curr_weights = torch.matmul(X_working.float(), weights.T)  # (Batch, M)

        # 扩展容量以匹配 Batch 维度
        cap_expanded = capacities.unsqueeze(0).expand(X_working.size(0), -1)

        # 找到所有违反约束（即任一背包超重）的解
        invalid_mask = (curr_weights > cap_expanded).any(dim=1)

        # 并行批量修复循环 (Batched Repair Loop)
        while invalid_mask.any():
            # 提取当前仍然非法的解的索引
            invalid_indices = invalid_mask.nonzero(as_tuple=True)[0]

            # 获取非法解的数据: (K, D) 其中 K 是当前非法解的数量
            X_invalid = X_working[invalid_indices]

            # 将非法解按性价比重排: 最差的物品排在前面
            X_sorted = X_invalid[:, sorted_indices]

            # 核心技巧: argmax 会返回第一个最大值的索引。
            # 因为数据是 0/1 的，argmax 会精确返回第一个被选中(即值为1)的物品索引，这刚好是性价比最差的！
            first_selected_idx_in_sorted = X_sorted.int().argmax(dim=1)

            # 映射回原始物品的索引位置
            items_to_remove = sorted_indices[first_selected_idx_in_sorted]

            # 剔除该物品 (设为 False)
            X_working[invalid_indices, items_to_remove] = False

            # 更新当前重量和利润 (仅更新非法解)
            # weights[:, items_to_remove].T 的 shape 为 (K, M)
            curr_weights[invalid_indices] -= weights[:, items_to_remove].T
            curr_profits[invalid_indices] -= profits[:, items_to_remove].T

            # 重新评估掩码，看是否还有解超重
            invalid_mask = (curr_weights > cap_expanded).any(dim=1)

        # 最终目标值计算 = 最大可能利润总和 - 修复后的利润
        max_profits = profits.sum(dim=1)
        objectives = max_profits.unsqueeze(0) - curr_profits

        return objectives

    def pf(self):
        """
        返回真实 Pareto 前沿（占位符实现）
        
        对于背包问题，真实 Pareto 前沿是未知的，返回 None
        在 experiment_runner 中会处理为 None 的情况
        """
        return None


# ========== 测试代码 ==========
if __name__ == "__main__":
    dim = 12
    pop = 5
    obj = 3

    # 实例化
    knapsack_problem = MOKnapsack(d=dim, m=obj, seed=0)

    # 随机生成布尔解
    torch.manual_seed(1)
    solutions = torch.randint(0, 2, (pop, dim)).bool()

    # 计算目标值
    objectives = knapsack_problem.evaluate(solutions)

    print("Capacities:", knapsack_problem.capacities)
    print("Objective values:\n", objectives)
    print("sorted_indices:", knapsack_problem.sorted_indices)
