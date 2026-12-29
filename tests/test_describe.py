from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from safetensors.torch import load_file, save_file
from test_roundtrip import Tensors, apply_step, cases, place, randn, record_all, true_indices, write_checkpoint

import weightdye as wd


def rebuild(traced: wd.Traced, numbering: Tensors) -> torch.Tensor:
    assert traced.blocks is not None
    result = torch.full(traced.index.shape, -1)
    described = torch.zeros(traced.index.shape, dtype=torch.int64)
    for block in traced.blocks:
        loaded = tuple(slice(*r) for r in block.loaded)
        described[loaded] += 1
        if block.source is not None:
            taken = numbering[block.source][tuple(slice(*r) for r in block.taken)].permute(block.axes)
            result[loaded] = taken.reshape(result[loaded].shape)
    assert (described == 1).all()
    return result


def lines(tmp_path: Path, checkpoint: Tensors, load: Callable[[Tensors], torch.Tensor]) -> list[str]:
    dyed = wd.dye(write_checkpoint(tmp_path / "in", checkpoint), tmp_path / "out")
    record_all(dyed, lambda c: [{"x": load(c)}])
    traced = dyed.trace()["x"]
    if traced.blocks is not None:
        assert torch.equal(rebuild(traced, true_indices(checkpoint)), traced.index)
    return [line.strip() for line in str(traced).splitlines()[1:]]


W = {"w": randn(8, 6)}


@pytest.mark.parametrize(
    ("load", "expected"),
    [
        pytest.param(lambda c: c["w"], ["[:, :] <- w[:, :]"], id="whole"),
        pytest.param(lambda c: c["w"][2:4], ["[:, :] <- w[2:4, :]"], id="rows"),
        pytest.param(lambda c: c["w"][:, 3:], ["[:, :] <- w[:, 3:6]"], id="columns"),
        pytest.param(lambda c: c["w"].T, ["[:, :] <- w[:, :].T"], id="transposed"),
        pytest.param(lambda c: c["w"][1:3, 2:].T, ["[:, :] <- w[1:3, 2:6].T"], id="transposed-slice"),
        pytest.param(lambda c: c["w"][5], ["[:] <- w[5:6, :]"], id="one-row-squeezed"),
        pytest.param(lambda c: c["w"][:, 5], ["[:] <- w[:, 5:6]"], id="one-column-squeezed"),
        pytest.param(lambda c: c["w"][:, None], ["[:, :, :] <- w[:, :]"], id="extra-axis"),
        pytest.param(lambda c: c["w"][3, 4], ["[...] <- w[3:4, 4:5]"], id="scalar"),
        pytest.param(
            lambda c: torch.cat([c["w"][4:], c["w"][:4]]),
            ["[0:4, :] <- w[4:8, :]", "[4:8, :] <- w[0:4, :]"],
            id="halves-swapped",
        ),
        pytest.param(
            lambda c: torch.cat([c["w"], torch.zeros(2, 6)]),
            ["[0:8, :] <- w[:, :]", "[8:10, :] <- no source"],
            id="padded",
        ),
        pytest.param(lambda c: torch.zeros(3, 2), ["[:, :] <- no source"], id="never-loaded"),
        pytest.param(
            lambda c: c["w"][:2].reshape(-1),
            ["[0:6] <- w[0:1, :]", "[6:12] <- w[1:2, :]"],
            id="flattened",
        ),
    ],
)
def test_description(tmp_path: Path, load: Callable[[Tensors], torch.Tensor], expected: list[str]) -> None:
    assert lines(tmp_path, W, load) == expected


def test_blocks_do_not_overlap_around_a_corner(tmp_path: Path) -> None:

    def corner(c: Tensors) -> torch.Tensor:
        result = torch.zeros(2, 3)
        result[0, 0] = c["w"][0, 0]
        return result

    assert lines(tmp_path, W, corner) == [
        "[0:1, 0:1] <- w[0:1, 0:1]",
        "[:, 1:3] <- no source",
        "[1:2, 0:1] <- no source",
    ]


def test_sliding_windows_do_not_use_one_source_axis_twice(tmp_path: Path) -> None:
    printed = lines(tmp_path, {"w": randn(3)}, lambda c: c["w"][torch.tensor([[0, 1], [1, 2]])])
    assert printed == ["[0:1, :] <- w[0:2]", "[1:2, :] <- w[1:3]"]


@pytest.mark.parametrize("shape", [(4, 1), (1, 4), (3, 1, 4), (1, 1, 1)])
def test_axes_of_size_one(tmp_path: Path, shape: tuple[int, ...]) -> None:
    whole = "[" + ", ".join(":" * len(shape)) + "]"
    assert lines(tmp_path, {"w": randn(*shape)}, lambda c: c["w"]) == [f"{whole} <- w{whole}"]


def test_fused_and_sharded(tmp_path: Path) -> None:
    c = {name: randn(4, 6, seed=i) for i, name in enumerate("qkv")}
    assert lines(tmp_path, c, lambda c: torch.cat([c[n][2:] for n in "qkv"])) == [
        "[0:2, :] <- q[2:4, :]",
        "[2:4, :] <- k[2:4, :]",
        "[4:6, :] <- v[2:4, :]",
    ]


def test_neighbours_in_the_numbering_are_not_merged_across_tensors(tmp_path: Path) -> None:
    c = {"a": randn(3, seed=0), "b": randn(3, seed=1)}
    assert lines(tmp_path, c, lambda c: torch.cat([c["a"], c["b"]])) == ["[0:3] <- a[:]", "[3:6] <- b[:]"]


def test_axes_of_a_three_dimensional_tensor(tmp_path: Path) -> None:
    c = {"w": randn(2, 3, 4)}
    assert lines(tmp_path, c, lambda c: c["w"].permute(2, 0, 1)) == ["[:, :, :] <- w[:, :, :].permute(2, 0, 1)"]


def test_square_transpose_is_not_mistaken_for_the_identity(tmp_path: Path) -> None:
    assert lines(tmp_path, {"w": randn(4, 4)}, lambda c: c["w"].T) == ["[:, :] <- w[:, :].T"]


def test_sixteen_blocks_are_listed_and_seventeen_are_not(tmp_path: Path) -> None:
    c = {"w": randn(17, 3)}
    assert len(lines(tmp_path / "16", c, lambda c: c["w"][:16].flip(0))) == 16
    assert lines(tmp_path / "17", c, lambda c: c["w"].flip(0)) == ["permuted <- w (51)"]


def test_permuted_lists_everything_it_holds(tmp_path: Path) -> None:
    c = {"a": randn(20, seed=0), "b": randn(20, seed=1)}
    printed = lines(tmp_path, c, lambda c: torch.cat([c["a"].flip(0), c["b"], torch.zeros(5)]))
    assert printed == ["permuted <- a (20), b (20), no source (5)"]


def test_stale_blocks_are_named(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"w": randn(4, 2)})
    first, second = wd.dye(src, tmp_path / "first"), wd.dye(src, tmp_path / "second", index_offset=8)
    for old, new in zip(first.passes, second.passes, strict=True):
        w = load_file(new.path / "model.safetensors")["w"]
        w[2] = load_file(old.path / "model.safetensors")["w"][2]
        w[3] = 0.0
        new.record({"w": w})
    traced = second.trace()["w"]
    assert str(traced).splitlines() == [
        "w (rank 0): partial, 4 of 8 elements valid, 2 stale",
        "  [0:2, :] <- w[0:2, :]",
        "  [2:3, :] <- stale",
        "  [3:4, :] <- no source",
    ]
    assert [(b.source, b.stale) for b in traced.blocks] == [("w", False), (None, True), (None, False)]


def test_empty_tensor_has_no_blocks(tmp_path: Path) -> None:
    root = tmp_path / "in"
    root.mkdir()
    (root / "config.json").write_text("{}")
    save_file({"empty": torch.zeros(0, 4), "w": randn(2)}, root / "model.safetensors")
    dyed = wd.dye(root, tmp_path / "out")
    record_all(dyed, lambda c: [c])
    assert dyed.trace()["empty"].blocks == ()


@settings(max_examples=150, deadline=None)
@given(case=cases())
def test_blocks_rebuild_the_map_of_random_loaders(tmp_path_factory: pytest.TempPathFactory, case: tuple) -> None:
    checkpoint, offset, program, placements, ranks, _ = case

    def loader(tensors: Tensors) -> list[Tensors]:
        pool = [tensors[name] for name in sorted(tensors)]
        for step in program:
            pool = apply_step(step, pool)
        return place(placements, pool, ranks)

    root = tmp_path_factory.mktemp("describe")
    dyed = wd.dye(write_checkpoint(root / "in", checkpoint), root / "out", index_offset=offset)
    record_all(dyed, loader)
    for traced in dyed.trace().values():
        if traced.blocks is None:
            assert "permuted" in str(traced)
        else:
            assert len(traced.blocks) <= 16
            assert torch.equal(rebuild(traced, true_indices(checkpoint, offset)), traced.index)


@st.composite
def pieces(draw: st.DrawFn) -> tuple[int, list[tuple[int, int, int, bool]]]:
    result = []
    for _ in range(draw(st.integers(1, 16))):
        size = draw(st.integers(1, 5))
        start = draw(st.integers(0, size - 1))
        result.append((size, start, draw(st.integers(start + 1, size)), draw(st.booleans())))
    return draw(st.integers(1, 5)), result


@settings(max_examples=60, deadline=None)
@given(case=pieces(), axis=st.integers(0, 1))
def test_fusing_slices_of_n_tensors_gives_n_blocks(
    tmp_path_factory: pytest.TempPathFactory, case: tuple[int, list[tuple[int, int, int, bool]]], axis: int
) -> None:
    width, parts = case
    checkpoint = {}
    for i, (size, _, _, transposed) in enumerate(parts):
        checkpoint[f"t{i:02d}"] = randn(*((width, size) if transposed else (size, width)), seed=i)
        checkpoint[f"t{i:02d}"].view(-1)[0] = 10 + i

    def loader(c: Tensors) -> list[Tensors]:
        rows = [(c[f"t{i:02d}"].T if t else c[f"t{i:02d}"])[a:b] for i, (_, a, b, t) in enumerate(parts)]
        return [{"x": torch.cat([r.T for r in rows], dim=1) if axis else torch.cat(rows)}]

    root = tmp_path_factory.mktemp("fused")
    dyed = wd.dye(write_checkpoint(root / "in", checkpoint), root / "out")
    record_all(dyed, loader)
    traced = dyed.trace()["x"]
    assert traced.blocks is not None
    assert [b.source for b in traced.blocks] == [f"t{i:02d}" for i in range(len(parts))]
    assert torch.equal(rebuild(traced, true_indices(checkpoint)), traced.index)
