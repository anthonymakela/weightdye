"""Describe an index map as axis-aligned blocks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from weightdye.checkpoint import Source

MAX_BLOCKS = 16
NO_SOURCE, STALE = -1, -2

Box = tuple[tuple[int, int], ...]  # (start, stop) per axis


@dataclass(frozen=True)
class Block:
    """A loaded block and the checkpoint block it holds, `source[taken].permute(axes)`."""

    loaded: Box
    source: str | None
    taken: Box
    axes: tuple[int, ...]
    stale: bool = False


def describe(index: torch.Tensor, stale: torch.Tensor, sources: Mapping[str, Source]) -> tuple[Block, ...] | None:
    """Return blocks that cover the map, or None if more than MAX_BLOCKS are needed."""
    codes = torch.where(stale, STALE, index)
    todo = torch.ones_like(codes, dtype=torch.bool)
    blocks: list[Block] = []
    while todo.any():
        if len(blocks) == MAX_BLOCKS:
            return None
        first = int(np.argmax(todo.numpy()))  # torch.argmax may not return the first match
        block = _grow(codes, todo, _unravel(first, codes.shape), sources)
        todo[_slices(block.loaded)] = False
        blocks.append(block)
    if not torch.equal(rebuild(blocks, codes.shape, sources), codes):
        raise AssertionError(f"internal error: these blocks do not rebuild the index map: {blocks}")
    return tuple(blocks)


def rebuild(blocks: list[Block], shape: torch.Size, sources: Mapping[str, Source]) -> torch.Tensor:
    """Return the index map that the blocks describe."""
    codes = torch.full(shape, NO_SOURCE)
    for block in blocks:
        target = codes[_slices(block.loaded)]
        if block.source is None:
            target.fill_(STALE if block.stale else NO_SOURCE)
            continue
        source = sources[block.source]
        numbering = torch.arange(source.start, source.start + source.shape.numel()).reshape(source.shape)
        target.copy_(numbering[_slices(block.taken)].permute(block.axes).reshape(target.shape))
    return codes


def format_box(box: Box, shape: torch.Size) -> str:
    parts = [":" if (a, b) == (0, size) else f"{a}:{b}" for (a, b), size in zip(box, shape, strict=True)]
    return f"[{', '.join(parts) or '...'}]"


def _grow(codes: torch.Tensor, todo: torch.Tensor, start: tuple[int, ...], sources: Mapping[str, Source]) -> Block:
    code = int(codes[start])
    name = None if code < 0 else next(n for n, s in sources.items() if s.start <= code < s.start + s.shape.numel())
    shape = torch.Size() if name is None else sources[name].shape
    origin = () if name is None else _unravel(code - sources[name].start, shape)
    loaded = [(i, i + 1) for i in start]
    taken = [(i, i + 1) for i in origin]
    source_axis: dict[int, int] = {}  # loaded axis -> source axis
    want = torch.full([1] * len(start), code)
    for axis in reversed(range(len(start))):
        room = codes.shape[axis] - start[axis]
        step = 0
        if room > 1 and name is not None:
            neighbour = (*start[:axis], start[axis] + 1, *start[axis + 1 :])
            step = int(codes[neighbour]) - code
            along = _axis_with_stride(shape, step)
            if along is None or along in source_axis.values():
                continue
            room = min(room, shape[along] - origin[along])
        if room < 2:
            continue
        region = _slices((*loaded[:axis], (start[axis], start[axis] + room), *loaded[axis + 1 :]))
        steps = (torch.arange(room) * step).reshape([-1 if a == axis else 1 for a in range(len(start))])
        fits = ((codes[region] == want + steps) & todo[region]).movedim(axis, 0).reshape(room, -1).all(1)
        size = room if fits.all() else int(np.argmin(fits.numpy()))
        if size < 2:
            continue
        want = (want + steps).narrow(axis, 0, size)
        loaded[axis] = (start[axis], start[axis] + size)
        if name is not None and along is not None:
            source_axis[axis] = along
            taken[along] = (origin[along], origin[along] + size)
    return Block(tuple(loaded), name, tuple(taken), _permutation(source_axis, len(shape)), code == STALE)


def _axis_with_stride(shape: torch.Size, stride: int) -> int | None:
    return next((a for a in range(len(shape)) if prod(shape[a + 1 :]) == stride), None)


def _permutation(source_axis: dict[int, int], ndim: int) -> tuple[int, ...]:
    in_loaded_order = iter([source_axis[a] for a in sorted(source_axis)])
    return tuple(next(in_loaded_order) if a in source_axis.values() else a for a in range(ndim))


def _unravel(position: int, shape: torch.Size) -> tuple[int, ...]:
    result = []
    for size in reversed(shape):
        result.append(position % size)
        position //= size
    return tuple(reversed(result))


def _slices(box: Box) -> tuple[slice, ...]:
    return tuple(slice(*r) for r in box)
