import torch


def hv(objs: torch.Tensor, ref: torch.Tensor, num_sample: int = 100000):
    """
    Monte Carlo Hypervolume Calculation using bounding cube method.

    :param objs: Objective points of shape (n_points, n_objs).
    :param ref: Reference point of shape (n_objs, ).
    :param num_sample: Number of Monte Carlo samples.
    :return: Estimated hypervolume.
    """

    points = torch.abs(objs - ref)
    bound = torch.max(points, dim=0).values
    max_vol = torch.prod(bound)
    samples = torch.rand(num_sample, points.size(1)) * bound
    in_hypercube = torch.any(torch.all(samples.unsqueeze(1) < points.unsqueeze(0), dim=2), dim=1)
    hv = in_hypercube.sum() / num_sample * max_vol
    return hv

def new_hv(objs: torch.Tensor, ref: torch.Tensor, num_sample: int = 100000):
    """
    Monte Carlo Hypervolume Calculation (Standard Minimization).

    :param objs: Objective points of shape (n_points, n_objs).
    :param ref: Reference point of shape (n_objs, ). Must be worse than the true Pareto Front.
    :param num_sample: Number of Monte Carlo samples.
    :return: Estimated hypervolume.
    """
    # 1. 过滤掉比参考点还差的无效解（它们对该参考点下的 HV 没有贡献）
    valid_mask = torch.all(objs <= ref, dim=1)
    valid_objs = objs[valid_mask]

    if valid_objs.size(0) == 0:
        return torch.tensor(0.0, device=objs.device)

    # 2. 确定采样的有效包围盒 (Bounding Box)
    # 下界：当前种群在各个目标上的最小值
    # 上界：固定的参考点 ref
    lower_bound = torch.min(valid_objs, dim=0).values

    # 整个包围盒的最大可能体积
    box_vol = torch.prod(ref - lower_bound)

    if box_vol <= 0:
        return torch.tensor(0.0, device=objs.device)

    # 3. 在包围盒内生成均匀的蒙特卡洛随机点
    # 形状: (num_sample, n_objs)
    samples = lower_bound + torch.rand(
        num_sample, valid_objs.size(1), device=objs.device
    ) * (ref - lower_bound)

    # 4. 核心逻辑：判断采样点是否被解集“支配”
    # 在最小化问题中，如果存在一个解 o 满足 o_i <= s_i (对所有目标 i)，则采样点 s 被支配。
    # valid_objs.unsqueeze(0): (1, n_points, n_objs)
    # samples.unsqueeze(1): (num_sample, 1, n_objs)
    # 广播后比较形状: (num_sample, n_points, n_objs)
    is_dominated_by_each = torch.all(
        valid_objs.unsqueeze(0) <= samples.unsqueeze(1), dim=2
    )

    # 只要被解集中【任意一个】解支配，该采样点就属于超体积的一部分
    is_dominated_by_any = torch.any(is_dominated_by_each, dim=1)

    # 5. 估算超体积 = (被支配的采样点比例) * 总包围盒体积
    hv_value = (is_dominated_by_any.sum().float() / num_sample) * box_vol

    return hv_value