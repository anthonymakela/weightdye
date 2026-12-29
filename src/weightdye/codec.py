"""Encode element indices as exact floating-point values."""

import torch

BASE = 127
OFFSET = 2  # avoids 0 and 1, the usual initial values
SALT = 51


def n_digits(n_elements: int) -> int:
    k = 1
    while BASE**k < n_elements:
        k += 1
    return k


def check_digit(index: torch.Tensor) -> torch.Tensor:
    """Non-linear hash of the index."""
    x = index + SALT
    x = ((x ^ (x >> 15)) * 0x2C1B3C6D) & 0xFFFFFFFF
    x = ((x ^ (x >> 12)) * 0x297A2D39) & 0xFFFFFFFF
    return (x ^ (x >> 15)) % BASE


def encode(index: torch.Tensor, k: int, dtype: torch.dtype) -> list[torch.Tensor]:
    """Return the digit passes, least significant first, then the check pass."""
    digits = [(index // BASE**t) % BASE for t in range(k)] + [check_digit(index)]
    return [(d + OFFSET).to(dtype) for d in digits]


def decode(passes: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (index, valid)."""
    values = [p.detach().cpu().double() for p in passes]
    valid = torch.ones_like(values[0], dtype=torch.bool)
    for v in values:
        valid &= (v == v.round()) & (v >= OFFSET) & (v < OFFSET + BASE)
    digits = [(v.nan_to_num(0.0) - OFFSET).clamp(0, BASE - 1).long() for v in values]
    index = sum((d * BASE**t for t, d in enumerate(digits[:-1])), torch.zeros_like(digits[0]))
    return index, valid & (check_digit(index) == digits[-1])
