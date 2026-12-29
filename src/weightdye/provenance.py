"""Trace recorded tensors to their checkpoint elements and check the result."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import cached_property
from itertools import combinations
from typing import TYPE_CHECKING, Literal

import torch

from weightdye.codec import decode
from weightdye.describe import Block, describe, format_box
from weightdye.record import Recorded
from weightdye.report import Failure, Report

if TYPE_CHECKING:
    from weightdye.checkpoint import Dyed, Source

Key = tuple[int, str]  # (rank, name)


@dataclass(frozen=True)
class Traced:
    """The source of every element of one loaded tensor."""

    rank: int
    name: str
    index: torch.Tensor  # -1 where there is no source
    stale: torch.Tensor
    status: Literal["traced", "partial", "opaque"]
    sources: dict[str, int]
    recorded: Recorded
    checkpoint: dict[str, Source] = field(repr=False)

    @cached_property
    def blocks(self) -> tuple[Block, ...] | None:
        """The sources as slices, or None if there are too many."""
        return describe(self.index, self.stale, self.checkpoint)

    def description(self) -> list[str]:
        stale = int(self.stale.sum())
        if self.blocks is None:
            empty = self.index.numel() - sum(self.sources.values()) - stale
            counts = {**self.sources, "stale": stale, "no source": empty}
            return ["permuted <- " + ", ".join(f"{name} ({n})" for name, n in counts.items() if n)]
        return [f"{format_box(b.loaded, self.index.shape)} <- {self._origin(b)}" for b in self.blocks]

    def _origin(self, block: Block) -> str:
        if block.source is None:
            return "stale" if block.stale else "no source"
        text = block.source + format_box(block.taken, self.checkpoint[block.source].shape)
        if block.axes == tuple(range(len(block.axes))):
            return text
        return f"{text}.T" if block.axes == (1, 0) else f"{text}.permute{block.axes}"

    def __str__(self) -> str:
        valid, stale = sum(self.sources.values()), int(self.stale.sum())
        header = f"{self.name} (rank {self.rank}): {self.status}, {valid} of {self.index.numel()} elements valid"
        return "\n  ".join([f"{header}, {stale} stale" if stale else header, *self.description()])


class Map(Mapping[Key, Traced]):
    """Traced tensors by (rank, name), or by name if there is only one rank."""

    def __init__(self, dyed: Dyed, tensors: dict[Key, Traced]) -> None:
        self.dyed = dyed
        self._tensors = tensors

    def __getitem__(self, key: Key | str) -> Traced:
        if isinstance(key, str):
            ranks = sorted({rank for rank, _ in self._tensors})
            if len(ranks) != 1:
                raise KeyError(f"{key} needs a rank, as in map[0, {key!r}]; recorded ranks: {ranks}")
            key = (ranks[0], key)
        return self._tensors[key]

    def __iter__(self) -> Iterator[Key]:
        return iter(self._tensors)

    def __len__(self) -> int:
        return len(self._tensors)

    def __str__(self) -> str:
        return "\n".join(str(t) for t in self.values())

    def check(
        self, exempt: Mapping[str, str] | None = None, exempt_conserved: Mapping[str, str] | None = None
    ) -> Report:
        """Run the four checks.

        `exempt` maps globs of loaded names to the reason they may fail `covered`.
        `exempt_conserved` maps globs of checkpoint names to the reason they may fail `conserved`.
        """
        uncovered = _uncovered(self, parameters=True)
        padding, used, unused = _apply_exemptions(exempt or {}, [(name,) for name in uncovered])
        failures = _source_failures(self.dyed, _copies_per_rank(self.dyed, self))
        lost = [(f.name, *f.aliases) for f in failures if f.check == "conserved"]
        left_out, used_conserved, unused_conserved = _apply_exemptions(exempt_conserved or {}, lost)
        return Report(
            failures=(
                *(Failure("covered", name, n) for name, n in uncovered.items() if name not in padding),
                *(f for f in failures if f.check != "conserved" or f.name not in left_out),
            ),
            exemptions=used,
            unused_exemptions=unused,
            conserved_exemptions=used_conserved,
            unused_conserved_exemptions=unused_conserved,
            uncovered_buffers=_uncovered(self, parameters=False),
        )


def trace(dyed: Dyed) -> Map:
    """Decode every recorded tensor."""
    first = _validated_recordings(dyed)
    checkpoint = {n: s for n, s in dyed.sources.items() if n not in dyed.aliases and s.shape.numel()}
    starts = torch.tensor([s.start for s in checkpoint.values()], dtype=torch.int64)
    tensors = {}
    for rank, recordings in sorted(first.items()):
        for name, recorded in recordings.items():
            index, valid = decode([p.recordings[rank][name].values for p in dyed.passes])
            ours = valid & (index >= dyed.index_offset) & (index < dyed.index_offset + dyed.n_elements)
            status = _status(int(ours.sum()), ours.numel())
            index = torch.where(ours, index, -1) if status != "opaque" else torch.full_like(index, -1)
            owners = torch.bucketize(index[index >= 0], starts, right=True) - 1
            counts = torch.bincount(owners, minlength=len(checkpoint)).tolist()
            sources = {n: count for n, count in zip(checkpoint, counts, strict=True) if count}
            tensors[rank, name] = Traced(rank, name, index, valid & ~ours, status, sources, recorded, checkpoint)
    return Map(dyed, tensors)


def _validated_recordings(dyed: Dyed) -> dict[int, dict[str, Recorded]]:
    first = dyed.passes[0].recordings
    if not first:
        raise ValueError(f"nothing was recorded for {dyed.passes[0].path}")
    for p in dyed.passes[1:]:
        if p.recordings.keys() != first.keys():
            raise ValueError(f"{p.path} has ranks {sorted(p.recordings)}, but the first pass has {sorted(first)}")
        for rank in first:
            expected, got = _layout(first[rank]), _layout(p.recordings[rank])
            if got != expected:
                different = sorted(n for n in expected.keys() | got.keys() if expected.get(n) != got.get(n))
                raise ValueError(f"{p.path}, rank {rank}: names, shapes or dtypes differ from the first: {different}")
    return first


def _layout(recordings: dict[str, Recorded]) -> dict[str, tuple[torch.Size, torch.dtype]]:
    return {name: (r.values.shape, r.values.dtype) for name, r in recordings.items()}


def _status(valid: int, total: int) -> Literal["traced", "partial", "opaque"]:
    if 100 * valid >= 99 * total:
        return "traced"
    return "opaque" if 100 * valid < total else "partial"


def _apply_exemptions(
    exemptions: Mapping[str, str], groups: list[tuple[str, ...]]
) -> tuple[set[str], dict[str, str], dict[str, str]]:
    """Return the excused names, the used exemptions and the unused ones."""
    for glob, reason in exemptions.items():
        if not reason.strip():
            raise ValueError(f"exemption {glob!r} needs a written reason")
    excused: set[str] = set()
    used: set[str] = set()
    for names in groups:
        matches = [{glob for glob in exemptions if fnmatchcase(name, glob)} for name in names]
        if all(matches):
            excused.add(names[0])
            used.update(*matches)
    return (
        excused,
        {glob: reason for glob, reason in exemptions.items() if glob in used},
        {glob: reason for glob, reason in exemptions.items() if glob not in used},
    )


def _uncovered(tensors: Map, parameters: bool) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for t in tensors.values():
        if t.recorded.is_parameter == parameters:
            counts[t.name] += int((t.index < 0).sum())
    return {name: n for name, n in counts.items() if n}


def _copies_per_rank(dyed: Dyed, tensors: Map) -> list[torch.Tensor]:
    by_rank: dict[int, dict[tuple[str, int], list[Traced]]] = defaultdict(lambda: defaultdict(list))
    for t in tensors.values():
        by_rank[t.rank][t.recorded.storage].append(t)
    result = []
    for storages in by_rank.values():
        copies = torch.zeros(dyed.n_elements, dtype=torch.int64)
        for group in storages.values():
            index = _distinct_locations(group) - dyed.index_offset
            if index.numel():
                low, high = int(index.min()), int(index.max()) + 1
                copies[low:high] += torch.bincount(index - low)
        result.append(copies)
    return result


def _distinct_locations(group: list[Traced]) -> torch.Tensor:
    index = torch.cat([t.index.reshape(-1) for t in group])
    has_source = index >= 0  # an opaque view may overlap elements of another view
    if len(group) == 1 and 0 not in group[0].recorded.strides:
        return index[has_source]
    index = index[has_source]
    addresses, order = torch.cat([t.recorded.addresses() for t in group])[has_source].sort()
    is_first = torch.ones_like(addresses, dtype=torch.bool)
    is_first[1:] = addresses[1:] != addresses[:-1]
    return index[order[is_first]]


def _source_failures(dyed: Dyed, copies: list[torch.Tensor]) -> list[Failure]:
    aliases: dict[str, list[str]] = defaultdict(list)
    for alias, original in dyed.aliases.items():
        aliases[original].append(alias)
    failures = []
    for name, source in dyed.sources.items():
        if name in dyed.aliases:
            continue
        start = source.start - dyed.index_offset
        per_rank = [c[start : start + source.shape.numel()] for c in copies]
        lost = torch.stack(per_rank).sum(0) == 0
        repeated = torch.stack(per_rank).amax(0) > 1 + len(aliases[name])
        for check, bad in (("conserved", lost), ("unique", repeated), ("consistent", _conflicts(per_rank))):
            if bad.any():
                failures.append(Failure(check, name, int(bad.sum()), tuple(aliases[name])))
    order = ("conserved", "unique", "consistent")
    return sorted(failures, key=lambda f: order.index(f.check))


def _conflicts(per_rank: list[torch.Tensor]) -> torch.Tensor:
    held = [c > 0 for c in per_rank]
    result = torch.zeros_like(held[0])
    for a, b in combinations(held, 2):
        if not torch.equal(a, b):
            result |= a & b
    return result
