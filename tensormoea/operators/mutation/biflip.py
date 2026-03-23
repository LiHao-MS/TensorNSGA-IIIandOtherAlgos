import torch
from typing import Union


def bitflip(
    x: torch.Tensor, prob: float, bool_input: Union[bool, str] = "auto"
) -> torch.Tensor:
    """Perform bitflip mutation, the input x is expected to have a dtype of bool or uint8.
    The mutation can be performed in either bool mode or packed bits mode.
    If bool_input is True, the input is interpreted as a boolean tensor.
    If bool_input is False, the input is interpreted as a uint8 tensor where each number represents 8 bits.
    If bool_input is "auto", it is inferred from x.dtype.

    :param x: The input tensor (boolean or uint8).
    :param prob: The probability of flipping a bit.
    :param bool_input: Mode of operation ("auto", True, or False).
    :return: The mutated tensor.
    """
    if bool_input == "auto":
        if x.dtype == torch.bool:
            bool_input = True
        elif x.dtype == torch.uint8:
            bool_input = False
        else:
            raise TypeError("The input x should be type bool or uint8")

    # xor (^) with True will flip the bit, and xor with False won't
    if bool_input:
        flips = torch.rand(x.shape, device=x.device) < prob
        return x ^ flips

    elif x.dtype == torch.uint8:
        # Generate flip masks for all 8 bits
        flips = torch.rand((*x.shape, 8), device=x.device) < prob

        # PyTorch lacks `packbits`, so we pack manually using big-endian bit order
        powers = torch.tensor(
            [128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=x.device
        )
        flips_packed = (flips.to(torch.uint8) * powers).sum(dim=-1, dtype=torch.uint8)

        return x ^ flips_packed


class Bitflip:
    """Class wrapper for the bitflip mutation.
    
    Compatible with Evox mutation operator interface.
    """

    def __init__(self, prob: float, bool_input: Union[bool, str] = "auto"):
        self.prob = prob
        self.bool_input = bool_input

    def __call__(self, x: torch.Tensor, lb=None, ub=None) -> torch.Tensor:
        """
        Apply bitflip mutation.
        
        Args:
            x: Input tensor
            lb: Lower bound (ignored, for compatibility)
            ub: Upper bound (ignored, for compatibility)
        
        Returns:
            Mutated tensor
        """
        return bitflip(x, self.prob, self.bool_input)
