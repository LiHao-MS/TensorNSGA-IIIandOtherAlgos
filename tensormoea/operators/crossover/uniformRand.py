import torch


def _random_pairing(x: torch.Tensor) -> torch.Tensor:
    """Shuffles the batch and pairs adjacent individuals."""
    batch, dim = x.shape
    # Generate random indices for shuffling
    indices = torch.randperm(batch, device=x.device)
    x_shuffled = x[indices]

    # Reshape into pairs: (batch // 2, 2, dim)
    # Note: Assumes the batch size is even.
    return x_shuffled.view(batch // 2, 2, dim)


def _unpair(x: torch.Tensor) -> torch.Tensor:
    """Flattens the pairs back into a single batch."""
    batch_pairs, _, dim = x.shape
    return x.view(batch_pairs * 2, dim)


def uniform_rand(x: torch.Tensor) -> torch.Tensor:
    """Performs uniform crossover on a population."""
    paired = _random_pairing(x)
    num_pairs, _, dim = paired.shape

    # Separate the parents
    p1 = paired[:, 0, :]
    p2 = paired[:, 1, :]

    # Generate a random binary mask for crossover: shape (num_pairs, dim)
    mask = torch.randint(0, 2, (num_pairs, dim), dtype=torch.bool, device=x.device)

    # Swap genes based on the mask
    c1 = torch.where(mask, p1, p2)
    c2 = torch.where(mask, p2, p1)

    # Stack them back together into (num_pairs, 2, dim)
    children = torch.stack([c1, c2], dim=1)

    return _unpair(children)


class UniformRand:
    """Class wrapper for uniform randomized crossover."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return uniform_rand(x)


class UniformRandHalf:
    """
    Class wrapper for uniform randomized crossover (half output).
    
    Only returns the first child from each pair, resulting in half the population size.
    Suitable for algorithms that expect pop_size offspring from pop_size parents.
    """

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        paired = _random_pairing(x)
        num_pairs, _, dim = paired.shape

        # Separate the parents
        p1 = paired[:, 0, :]
        p2 = paired[:, 1, :]

        # Generate a random binary mask for crossover
        mask = torch.randint(0, 2, (num_pairs, dim), dtype=torch.bool, device=x.device)

        # Only return first child
        c1 = torch.where(mask, p1, p2)

        return c1
