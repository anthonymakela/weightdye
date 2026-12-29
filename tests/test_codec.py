from collections.abc import Callable

import pytest
import torch

from weightdye.codec import BASE, OFFSET, decode, encode, n_digits

N = 2_000_000


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32], ids=str)
def test_round_trip_is_exact(dtype: torch.dtype) -> None:
    index = torch.arange(N)
    passes = encode(index, n_digits(N), dtype)
    assert all(p.dtype == dtype for p in passes)
    got, valid = decode(passes)
    assert valid.all()
    assert torch.equal(got, index)


@pytest.mark.parametrize("k", range(1, 6))
def test_no_constant_fill_looks_like_dye(k: int) -> None:
    constants = torch.tensor([float(c) for c in range(-3, 131)])
    assert not decode([constants] * (k + 1))[1].any()


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param(lambda x: x * 0.5, id="halved"),
        pytest.param(lambda x: x * 2, id="doubled"),
        pytest.param(lambda x: (x + x.roll(1)) / 2, id="averaged"),
        pytest.param(lambda x: -x, id="negated"),
    ],
)
def test_arithmetic_on_dye_is_rejected(fault: Callable[[torch.Tensor], torch.Tensor]) -> None:
    dyed = encode(torch.arange(N), n_digits(N), torch.bfloat16)
    assert decode([fault(p) for p in dyed])[1].double().mean().item() < 0.01


@pytest.mark.parametrize(
    ("n", "k"), [(1, 1), (BASE, 1), (BASE + 1, 2), (BASE**2, 2), (BASE**2 + 1, 3), (BASE**3, 3), (BASE**3 + 1, 4)]
)
def test_digit_count_boundaries(n: int, k: int) -> None:
    assert n_digits(n) == k


def test_stored_values_avoid_common_initial_values() -> None:
    for p in encode(torch.arange(N), n_digits(N), torch.float32):
        assert p.min() >= OFFSET == 2
        assert p.max() <= OFFSET + BASE - 1 == 128
