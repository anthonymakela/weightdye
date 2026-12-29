"""Dyed copies of a safetensors checkpoint."""

import hashlib
import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from weightdye import provenance
from weightdye.codec import BASE, OFFSET, encode, n_digits
from weightdye.record import Recorded, snapshot

OTHER_WEIGHT_FORMATS = {".bin", ".pt", ".pth", ".ckpt", ".gguf", ".h5", ".msgpack"}


@dataclass(frozen=True)
class Source:
    """A floating-point checkpoint tensor and its first element index."""

    start: int
    shape: torch.Size
    dtype: torch.dtype


@dataclass(frozen=True)
class Pass:
    """One dyed copy of the checkpoint."""

    path: Path
    recordings: dict[int, dict[str, Recorded]] = field(default_factory=dict, repr=False)

    def record(self, model: nn.Module | Mapping[str, torch.Tensor], rank: int = 0) -> None:
        """Record the tensors loaded from this pass on one rank."""
        if rank in self.recordings:
            raise ValueError(f"rank {rank} was already recorded for {self.path}")
        self.recordings[rank] = snapshot(model)


@dataclass(frozen=True)
class Dyed:
    """A dyed checkpoint."""

    passes: tuple[Pass, ...]  # digit passes, then the check pass
    sources: dict[str, Source]
    aliases: dict[str, str]  # alias -> original
    uncoded: tuple[str, ...]  # non-floating tensors
    index_offset: int
    n_elements: int

    def trace(self) -> provenance.Map:
        """Map every loaded element to its checkpoint element."""
        return provenance.trace(self)


@dataclass(frozen=True)
class _Tensor:
    shape: torch.Size
    dtype: torch.dtype
    digest: bytes


def dye(src: str | Path, out: str | Path, *, index_offset: int = 0, min_digits: int = 1) -> Dyed:
    """Write one dyed copy of the checkpoint `src` per pass into `out`."""
    src, out = Path(src), Path(out)
    if index_offset < 0:
        raise ValueError(f"index_offset must not be negative, got {index_offset}")
    _check_output(src, out)
    files = _weight_files(src)
    tensors = _scan(files)
    sources, aliases, end = _number(tensors, index_offset)
    k = max(n_digits(end), min_digits)
    passes = tuple(Pass(out / f"pass-{t}") for t in range(k + 1))
    for t, p in enumerate(passes):
        shutil.copytree(src, p.path, ignore=shutil.ignore_patterns("*.safetensors"), copy_function=shutil.copyfile)
        for file in files:
            _write_dyed(file, p.path / file.relative_to(src), sources, k, t)
    uncoded = tuple(name for name in sorted(tensors) if name not in sources)
    return Dyed(passes, sources, aliases, uncoded, index_offset, end - index_offset)


def _check_output(src: Path, out: Path) -> None:
    if out.resolve().is_relative_to(src.resolve()):
        raise ValueError(f"output {out} is inside the input {src}, which must not be modified")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output {out} is not empty")


def _weight_files(src: Path) -> list[Path]:
    if not (src / "config.json").is_file():
        raise FileNotFoundError(f"no config.json in {src}")
    files = sorted(Path(root, name) for root, _, names in os.walk(src, followlinks=True) for name in names)
    other = [str(f.relative_to(src)) for f in files if f.suffix in OTHER_WEIGHT_FORMATS]
    if other:
        raise ValueError(f"cannot dye weights that are not safetensors; remove them from a copy of {src}: {other}")
    weights = [f for f in files if f.suffix == ".safetensors"]
    if not weights:
        raise FileNotFoundError(f"no .safetensors files in {src}")
    return weights


def _scan(files: list[Path]) -> dict[str, _Tensor]:
    found: dict[str, _Tensor] = {}
    for file in files:
        with safe_open(file, "pt") as f:
            for name in f.keys():
                if name in found:
                    raise ValueError(f"tensor {name} is stored in more than one file, the second being {file}")
                tensor = f.get_tensor(name)
                if tensor.is_floating_point() and not _holds_dye(tensor.dtype):
                    raise ValueError(f"tensor {name} has dtype {tensor.dtype}, which cannot hold 2 to 128 exactly")
                data = tensor.reshape(-1).view(torch.uint8).numpy()
                found[name] = _Tensor(tensor.shape, tensor.dtype, hashlib.sha256(data).digest())
    return found


def _holds_dye(dtype: torch.dtype) -> bool:
    values = torch.arange(OFFSET, OFFSET + BASE)
    return torch.equal(values.to(dtype).double(), values.double())


def _number(tensors: dict[str, _Tensor], start: int) -> tuple[dict[str, Source], dict[str, str], int]:
    sources: dict[str, Source] = {}
    aliases: dict[str, str] = {}
    first: dict[_Tensor, str] = {}
    for name, tensor in sorted(tensors.items()):
        if not tensor.dtype.is_floating_point:
            continue
        original = first.setdefault(tensor, name)
        if original != name:
            aliases[name] = original
            sources[name] = sources[original]
            continue
        sources[name] = Source(start, tensor.shape, tensor.dtype)
        start += tensor.shape.numel()
    return sources, aliases, start


def _write_dyed(file: Path, target: Path, sources: dict[str, Source], k: int, t: int) -> None:
    with safe_open(file, "pt") as f:
        metadata = f.metadata()
    tensors = load_file(file)
    for name in tensors.keys() & sources.keys():
        source = sources[name]
        index = torch.arange(source.start, source.start + source.shape.numel()).reshape(source.shape)
        tensors[name] = encode(index, k, source.dtype)[t]
    save_file(tensors, target, metadata)
