import torch
from evox.core import Problem


class MNKLandscape(Problem):
    """
    Multiobjective MNK-landscapes translated to a minimizing problem.
    """

    def __init__(self, m=None, d=None, k=None, seed=0):
        """
        :param m: Number of objectives
        :param d: Length of bit string
        :param k: Number of epistatic interactions, default is 10 (capped to prevent memory overflow)
        :param seed: Random seed for generating configurations
        """
        super().__init__()
        self.m = 3 if m is None else m
        self.d = 8 if d is None else d
        # Default k is 10, or use provided value (capped at d-1 to ensure valid sampling)
        self.k = min(10 if k is None else k, self.d - 1)

        # 使用独立的 generator 控制随机状态，保证与 JAX 的 PRNGKey 类似的可复现性
        g = torch.Generator()
        g.manual_seed(seed)

        self._create_fitness_config(g)
        self._create_influence_matrix(g)

    def _create_fitness_config(self, generator):
        # 对应 FC 矩阵: shape (m, 2**(k+1))
        self.FC = torch.rand((self.m, 2 ** (self.k + 1)), generator=generator)

    def _create_influence_matrix(self, generator):
        # 我们直接保存相互作用的索引位置，避免后续再使用 argwhere，提升计算性能
        # K_indices shape: (m, d, k+1)
        self.K_indices = torch.zeros((self.m, self.d, self.k + 1), dtype=torch.long)

        for obj in range(self.m):
            for i in range(self.d):
                # 除了自己以外的所有位置概率均等
                prob = torch.ones(self.d)
                prob[i] = 0.0

                # 无放回采样 k 个位置
                k_idx = torch.multinomial(
                    prob, self.k, replacement=False, generator=generator
                )

                # JAX 的 argwhere 会自动按照索引大小排序，所以我们显式将其排序以保持一致
                combined_idx = torch.cat([torch.tensor([i]), k_idx])
                sorted_idx = torch.sort(combined_idx).values
                self.K_indices[obj, i] = sorted_idx

    def evaluate(self, X: torch.Tensor) -> torch.Tensor:
        """
        X: Bool solutions, shape (Batch, D)
        """
        B = X.shape[0]
        device = X.device

        # 将配置放置到与输入数据相同的 device
        K_indices = self.K_indices.to(device)
        FC = self.FC.to(device)

        # 1. 提取所有关联位 (Sub-strings)
        # 通过高级索引直接提取，sub_strings 维度: (Batch, M, D, K+1)
        sub_strings = X[:, K_indices]

        # 2. 转换为十进制索引
        # powers 维度: (K+1,)
        powers = 2 ** torch.arange(self.k + 1, device=device)
        # FC_indices 维度: (Batch, M, D)
        FC_indices = (sub_strings * powers).sum(dim=-1).long()

        # 3. 查表计算 Fitness
        # 扩展 FC 以匹配 Batch 维度: (Batch, M, 2**(K+1))
        FC_expanded = FC.unsqueeze(0).expand(B, -1, -1)
        # 使用 torch.gather 查找具体的 fitness，sub_fitness 维度: (Batch, M, D)
        sub_fitness = torch.gather(FC_expanded, dim=-1, index=FC_indices)

        # 4. 求均值计算单个目标的最终适应度
        # objectives 维度: (Batch, M)
        objectives = sub_fitness.mean(dim=-1)

        # 5. 转化为最小化问题并返回
        return -objectives

    def pf(self):
        """
        返回真实 Pareto 前沿（占位符实现）
        
        对于 MNK Landscape 问题，真实 Pareto 前沿是未知的，返回 None
        在 experiment_runner 中会处理为 None 的情况
        """
        return None


# ========== 测试代码 ==========
if __name__ == "__main__":
    N = 4  # Length of bit string
    K = 2  # Number of epistatic interactions
    M = 2  # Number of objectives
    BATCH_SIZE = 100

    mnk_problem = MNKLandscape(m=M, d=N, k=K, seed=0)

    # 随机生成 BATCH_SIZE 个布尔解 (用 0 和 1 的 float 或者 int 都可以)
    solutions = torch.randint(0, 2, (BATCH_SIZE, N)).float()

    objectives = mnk_problem.evaluate(solutions)

    print("PyTorch Objectives values shape:", objectives.shape)
    print("First 5 Objectives values:\n", objectives[:5])
