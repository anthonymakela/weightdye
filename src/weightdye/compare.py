"""Compare two maps of the same checkpoint."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from weightdye.provenance import Map, Traced


@dataclass(frozen=True)
class Difference:
    """A loaded tensor that differs. `count` is None if the two sides cannot be compared."""

    a: Traced | None
    b: Traced | None
    count: int | None

    @property
    def rank(self) -> int:
        traced = self.a or self.b
        assert traced is not None
        return traced.rank

    @property
    def name_a(self) -> str | None:
        return self.a.name if self.a else None

    @property
    def name_b(self) -> str | None:
        return self.b.name if self.b else None

    def __str__(self) -> str:
        if self.a is None or self.b is None:
            return f"{self.name_a or self.name_b} (rank {self.rank}): only in {'a' if self.a else 'b'}"
        names = self.a.name if self.a.name == self.b.name else f"{self.a.name} -> {self.b.name}"
        shape_a, shape_b = tuple(self.a.index.shape), tuple(self.b.index.shape)
        if self.count is None:
            return f"{names} (rank {self.rank}): shapes differ, {shape_a} in a and {shape_b} in b"
        lines = [f"{names} (rank {self.rank}): {self.count} of {self.a.index.numel()} elements differ"]
        lines += [f"  {side}: {line}" for side, t in (("a", self.a), ("b", self.b)) for line in t.description()]
        return "\n".join(lines)


def diff(a: Map, b: Map, names: Mapping[str, str] | None = None) -> tuple[Difference, ...]:
    """Return the loaded tensors whose sources differ. `names` translates names of `a` to names of `b`."""
    if different := _different_sources(a, b):
        raise ValueError(f"the maps come from different checkpoints; these tensors differ: {different}")
    names = names or {}
    if unknown := sorted(names.keys() - {name for _, name in a}):
        raise ValueError(f"names to translate that map a does not have: {unknown}")
    partner = {(rank, name): (rank, names.get(name, name)) for rank, name in sorted(a)}
    if repeated := sorted({name for (_, name), n in Counter(partner.values()).items() if n > 1}):
        raise ValueError(f"several names of map a translate to one name of map b: {repeated}")
    offsets = a.dyed.index_offset, b.dyed.index_offset
    result = [_compare(a[key], b[other] if other in b else None, *offsets) for key, other in partner.items()]
    result += [Difference(None, b[key], None) for key in sorted(b.keys() - set(partner.values()))]
    return tuple(d for d in result if d is not None)


def _different_sources(a: Map, b: Map) -> list[str]:
    def shapes(m: Map) -> dict[str, tuple[torch.Size, str | None]]:
        return {name: (s.shape, m.dyed.aliases.get(name)) for name, s in m.dyed.sources.items()}

    in_a, in_b = shapes(a), shapes(b)
    return sorted(name for name in in_a.keys() | in_b.keys() if in_a.get(name) != in_b.get(name))


def _from_zero(traced: Traced, offset: int) -> torch.Tensor:
    return torch.where(traced.index < 0, -1, traced.index - offset)


def _compare(a: Traced, b: Traced | None, offset_a: int, offset_b: int) -> Difference | None:
    if b is None or a.index.shape != b.index.shape:
        return Difference(a, b, None)
    differs = (_from_zero(a, offset_a) != _from_zero(b, offset_b)) | (a.stale != b.stale)
    return Difference(a, b, int(differs.sum())) if differs.any() else None
