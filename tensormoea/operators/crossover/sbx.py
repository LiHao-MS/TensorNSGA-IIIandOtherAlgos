import torch
from evox.utils import clamp


def simulated_binary(
    x: torch.Tensor,
    lb: torch.Tensor = None,
    ub: torch.Tensor = None,
    pro_c: float = 1.0,
    dis_c: float = 20.0
) -> torch.Tensor:
    """Simulated binary crossover (SBX) with clamping.

    :param x: Parent solutions in a 2D tensor (size: n x d).
    :param lb: Lower bounds (optional).
    :param ub: Upper bounds (optional).
    :param pro_c: Probability of doing crossover.
    :param dis_c: Distribution index of SBX.

    :return: Offspring solutions after crossover (clamped if bounds provided).
    """
    n, m = x.size()
    parent1_dec = x[: n // 2, :]
    parent2_dec = x[n // 2 : n // 2 * 2, :]

    # Uniform distribution for mutation
    mu = torch.rand(n // 2, m, device=x.device)

    # Beta calculation for SBX
    beta = torch.zeros(mu.size(), device=x.device)
    beta = torch.where(mu <= 0.5, torch.pow(2 * mu, 1 / (dis_c + 1)), beta)
    beta = torch.where(mu > 0.5, torch.pow(2 - 2 * mu, -1 / (dis_c + 1)), beta)

    # Random binary for mutation direction
    beta = beta * (1 - torch.randint(0, 2, beta.size(), device=x.device) * 2)

    # Apply crossover probability to mutate
    beta = torch.where(torch.rand(mu.size(), device=x.device) < 0.5, 1, beta)
    beta = torch.where(torch.rand(mu.size(), device=x.device) > pro_c, 1, beta)

    offspring_dec = torch.cat(
        [
            (parent1_dec + parent2_dec) / 2 + beta * (parent1_dec - parent2_dec) / 2,
            (parent1_dec + parent2_dec) / 2 - beta * (parent1_dec - parent2_dec) / 2,
        ]
    )

    # Clamp if bounds are provided
    if lb is not None and ub is not None:
        offspring_dec = clamp(offspring_dec, lb, ub)

    return offspring_dec


class SimulatedBinary:
    """Class wrapper for simulated binary crossover with clamping."""

    def __init__(self, pro_c: float = 1.0, dis_c: float = 20.0):
        self.pro_c = pro_c
        self.dis_c = dis_c

    def __call__(self, x: torch.Tensor, lb: torch.Tensor = None, ub: torch.Tensor = None) -> torch.Tensor:
        return simulated_binary(x, lb, ub, self.pro_c, self.dis_c)
