from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from safetensors.torch import load_file, save_file
from torch import nn

import weightdye as wd

Tensors = dict[str, torch.Tensor]
Step = tuple[Any, ...]
Loader = Callable[[Tensors], list[Tensors]]

DTYPES = [torch.bfloat16, torch.float16, torch.float32]


def write_checkpoint(root: Path, tensors: Tensors) -> Path:
    root.mkdir(parents=True)
    (root / "config.json").write_text("{}")
    save_file(tensors, root / "model.safetensors", {"format": "pt"})
    return root


def randn(*shape: int, seed: int = 0, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(dtype)


def true_indices(checkpoint: Tensors, offset: int = 0) -> Tensors:
    result = {}
    for name in sorted(checkpoint):
        shape = checkpoint[name].shape
        result[name] = torch.arange(offset, offset + shape.numel()).reshape(shape)
        offset += shape.numel()
    return result


def record_all(dyed: wd.Dyed, loader: Loader) -> None:
    for p in dyed.passes:
        for rank, state in enumerate(loader(load_file(p.path / "model.safetensors"))):
            if state:
                p.record(state, rank=rank)


def apply_step(step: Step, pool: list[torch.Tensor]) -> list[torch.Tensor]:
    pool = list(pool)
    match step:
        case ("split", i, axis, at):
            t = pool[i]
            pool[i : i + 1] = [t.narrow(axis, 0, at), t.narrow(axis, at, t.shape[axis] - at)]
        case ("concatenate", i, j, axis):
            a, b = pool[i], pool[j]
            rest = a.numel() // a.shape[axis]
            if b.numel() % rest == 0:
                shape = list(a.shape)
                shape[axis] = b.numel() // rest
                pool[i] = torch.cat([a, b.reshape(shape)], dim=axis)
            else:
                pool[i] = torch.cat([a.reshape(-1), b.reshape(-1)])
            if i != j:
                del pool[j]
        case ("transpose", i, a, b):
            pool[i] = pool[i].transpose(a, b)
        case ("slice", i, axis, start, stop, stride):
            pool[i] = pool[i][(slice(None),) * axis + (slice(start, stop, stride),)]
        case ("reshape", i, shape):
            pool[i] = pool[i].reshape(shape)
        case _:
            raise AssertionError(step)
    return pool


def place(placements: list[Step], pool: list[torch.Tensor], ranks: int) -> list[Tensors]:
    models: list[Tensors] = [{} for _ in range(ranks)]
    for i, (placement, t) in enumerate(zip(placements, pool, strict=True)):
        match placement:
            case ("replicate",):
                shards = dict.fromkeys(range(ranks), t)
            case ("shard", axis):
                shards = dict(enumerate(t.tensor_split(ranks, dim=axis)))
            case ("one rank", rank):
                shards = {rank: t}
            case _:
                raise AssertionError(placement)
        for rank, shard in shards.items():
            models[rank][f"p{i}"] = shard
    return models


@st.composite
def shapes_with(draw: st.DrawFn, numel: int) -> tuple[int, ...]:
    shape = []
    for _ in range(draw(st.integers(0, 2))):
        size = draw(st.sampled_from([d for d in range(1, numel + 1) if numel % d == 0]))
        shape.append(size)
        numel //= size
    return (*shape, numel)


@st.composite
def steps(draw: st.DrawFn, pool: list[torch.Tensor]) -> Step:
    i = draw(st.integers(0, len(pool) - 1))
    t = pool[i]
    axis = draw(st.integers(0, t.ndim - 1))
    size = t.shape[axis]
    kinds = ["concatenate", "slice", "reshape"] + ["split"] * (size > 1) + ["transpose"] * (t.ndim > 1)
    match draw(st.sampled_from(kinds)):
        case "split":
            return ("split", i, axis, draw(st.integers(1, size - 1)))
        case "concatenate":
            return ("concatenate", i, draw(st.integers(0, len(pool) - 1)), axis)
        case "transpose":
            return ("transpose", i, axis, draw(st.sampled_from([a for a in range(t.ndim) if a != axis])))
        case "slice":
            start = draw(st.integers(0, size - 1))
            return ("slice", i, axis, start, draw(st.integers(start + 1, size)), draw(st.integers(1, 2)))
        case _:
            return ("reshape", i, draw(shapes_with(t.numel())))


@st.composite
def cases(draw: st.DrawFn) -> tuple[Tensors, int, list[Step], list[Step], int, torch.dtype | None]:
    names = draw(st.lists(st.text("abc.01", min_size=1, max_size=5), min_size=1, max_size=5, unique=True))
    checkpoint = {}
    for seed, name in enumerate(names):
        shape = draw(st.lists(st.integers(1, 12), min_size=1, max_size=3))
        checkpoint[name] = randn(*shape, seed=seed, dtype=draw(st.sampled_from(DTYPES)))
        checkpoint[name].view(-1)[0] = 10 + seed
    offset = draw(st.sampled_from([0, 1, 126, 127, 16_000, 2_048_000]))
    pool = list(true_indices(checkpoint, offset).values())
    program = []
    for _ in range(draw(st.integers(0, 8))):
        step = draw(steps(pool))
        program.append(step)
        pool = apply_step(step, pool)
    ranks = draw(st.integers(1, 4))
    placements: list[Step] = []
    for t in pool:
        axes = [a for a in range(t.ndim) if t.shape[a] >= ranks]
        options = [("replicate",), ("one rank", draw(st.integers(0, ranks - 1)))] + [("shard", a) for a in axes]
        placements.append(draw(st.sampled_from(options)))
    return checkpoint, offset, program, placements, ranks, draw(st.sampled_from([None, *DTYPES]))


@settings(max_examples=150, deadline=None)
@given(case=cases())
def test_trace_equals_the_true_map(
    tmp_path_factory: pytest.TempPathFactory,
    case: tuple[Tensors, int, list[Step], list[Step], int, torch.dtype | None],
) -> None:
    checkpoint, offset, program, placements, ranks, cast = case

    def loader(tensors: Tensors, cast: torch.dtype | None = cast) -> list[Tensors]:
        pool = [tensors[name] for name in sorted(tensors)]
        for step in program:
            pool = apply_step(step, pool)
        return place(placements, [t if cast is None else t.to(cast) for t in pool], ranks)

    root = tmp_path_factory.mktemp("roundtrip")
    dyed = wd.dye(write_checkpoint(root / "in", checkpoint), root / "out", index_offset=offset)
    record_all(dyed, loader)
    traced = dyed.trace()

    expected = {
        (rank, name): index
        for rank, state in enumerate(loader(true_indices(checkpoint, offset), cast=None))
        for name, index in state.items()
    }
    assert set(traced.keys()) == set(expected)
    for key, index in expected.items():
        assert traced[key].index.dtype == torch.int64
        assert torch.equal(traced[key].index, index), key
        assert not traced[key].stale.any(), key
        assert traced[key].status == "traced", key


def test_fused_and_sharded_map_written_by_hand(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"q": randn(4, 2, seed=0), "k": randn(4, 2, seed=1)})
    dyed = wd.dye(src, tmp_path / "out")
    record_all(dyed, lambda c: [{"qk": torch.cat([c["q"][r : r + 2], c["k"][r : r + 2]])} for r in (0, 2)])
    traced = dyed.trace()
    assert traced[0, "qk"].index.tolist() == [[8, 9], [10, 11], [0, 1], [2, 3]]
    assert traced[1, "qk"].index.tolist() == [[12, 13], [14, 15], [4, 5], [6, 7]]


def test_elements_without_a_source_are_minus_one(tmp_path: Path) -> None:
    dyed = wd.dye(write_checkpoint(tmp_path / "in", {"w": randn(3)}), tmp_path / "out")
    record_all(dyed, lambda c: [{"w": torch.cat([torch.zeros(1), c["w"], torch.ones(1), torch.tensor([torch.nan])])}])
    assert dyed.trace()[0, "w"].index.tolist() == [-1, 0, 1, 2, -1, -1]


def test_values_from_another_dye_are_stale(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"w": randn(4)})
    first, second = wd.dye(src, tmp_path / "first"), wd.dye(src, tmp_path / "second", index_offset=4)
    for old, new in zip(first.passes, second.passes, strict=True):
        w = load_file(new.path / "model.safetensors")["w"]
        w[2:] = load_file(old.path / "model.safetensors")["w"][2:]
        w[3] = 0.0
        new.record({"w": w}, rank=0)
    traced = second.trace()[0, "w"]
    assert traced.index.tolist() == [4, 5, -1, -1]
    assert traced.stale.tolist() == [False, False, True, False]


class Tied(nn.Module):
    def __init__(self, checkpoint: Tensors) -> None:
        super().__init__()
        self.embed = nn.Embedding(4, 2, _weight=checkpoint["embed"])
        self.head = nn.Linear(2, 4, bias=False)
        self.head.weight = self.embed.weight
        self.register_buffer("mean", checkpoint["mean"])
        self.register_buffer("inv_freq", torch.tensor([0.5, 0.25]), persistent=False)
        self.register_buffer("steps", torch.tensor(3))


def test_module_parameters_and_floating_buffers_are_recorded(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"embed": randn(4, 2, seed=0), "mean": randn(3, seed=1)})
    dyed = wd.dye(src, tmp_path / "out")
    for p in dyed.passes:
        p.record(Tied(load_file(p.path / "model.safetensors")), rank=0)
    traced = dyed.trace()
    assert set(traced.keys()) == {(0, n) for n in ("embed.weight", "head.weight", "mean", "inv_freq")}
    assert traced[0, "embed.weight"].index.tolist() == [[0, 1], [2, 3], [4, 5], [6, 7]]
    assert torch.equal(traced[0, "head.weight"].index, traced[0, "embed.weight"].index)
    assert traced[0, "mean"].index.tolist() == [8, 9, 10]
    assert traced[0, "inv_freq"].index.tolist() == [-1, -1]


def test_name_alone_is_enough_with_one_rank(tmp_path: Path) -> None:
    dyed = wd.dye(write_checkpoint(tmp_path / "in", {"w": randn(3)}), tmp_path / "out")
    record_all(dyed, lambda c: [c])
    assert dyed.trace()["w"].index.tolist() == [0, 1, 2]


def test_record_takes_a_copy(tmp_path: Path) -> None:
    dyed = wd.dye(write_checkpoint(tmp_path / "in", {"w": randn(3)}), tmp_path / "out")
    for p in dyed.passes:
        state = load_file(p.path / "model.safetensors")
        p.record(state, rank=0)
        state["w"].zero_()
    assert dyed.trace()[0, "w"].index.tolist() == [0, 1, 2]


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda s: {"w": s["w"].reshape(2, 3)}, id="shape"),
        pytest.param(lambda s: {"w": s["w"].half()}, id="dtype"),
        pytest.param(lambda s: {"renamed": s["w"]}, id="name"),
        pytest.param(lambda s: s | {"extra": s["w"]}, id="extra-tensor"),
    ],
)
def test_passes_that_differ_in_layout_raise(tmp_path: Path, change: Callable[[Tensors], Tensors]) -> None:
    dyed = wd.dye(write_checkpoint(tmp_path / "in", {"w": randn(6)}), tmp_path / "out")
    with pytest.raises(ValueError):
        for i, p in enumerate(dyed.passes):
            state = load_file(p.path / "model.safetensors")
            p.record(change(state) if i == 1 else state, rank=0)
        dyed.trace()


@pytest.mark.parametrize("recorded", [[], [(0, 0)], [(0, 0), (1, 0), (0, 1)]], ids=["none", "one-pass", "rank-1-once"])
def test_incomplete_recordings_raise(tmp_path: Path, recorded: list[tuple[int, int]]) -> None:
    dyed = wd.dye(write_checkpoint(tmp_path / "in", {"w": randn(6)}), tmp_path / "out")
    assert len(dyed.passes) == 2
    for p, rank in recorded:
        dyed.passes[p].record(load_file(dyed.passes[p].path / "model.safetensors"), rank=rank)
    with pytest.raises(ValueError):
        dyed.trace()
