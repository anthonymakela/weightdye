import pickle
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from test_roundtrip import Tensors, randn, record_all, write_checkpoint

import weightdye as wd

CHECKPOINT = {"k": randn(4, 4, seed=0), "q": randn(4, 4, seed=1), "norm": randn(4, seed=2)}


def trace(
    root: Path, load: Callable[[Tensors], list[Tensors]], checkpoint: Tensors = CHECKPOINT, offset: int = 0
) -> wd.Map:
    dyed = wd.dye(write_checkpoint(root / "in", checkpoint), root / "out", index_offset=offset)
    record_all(dyed, load)
    return dyed.trace()


def clean(c: Tensors) -> list[Tensors]:
    return [dict(c)]


def test_equal_maps_have_no_differences(tmp_path: Path) -> None:
    assert wd.diff(trace(tmp_path / "a", clean), trace(tmp_path / "b", clean)) == ()


def test_swap_that_passes_every_check_is_found(tmp_path: Path) -> None:
    a = trace(tmp_path / "a", clean)
    b = trace(tmp_path / "b", lambda c: [c | {"q": c["k"], "k": c["q"]}])
    assert b.check().failures == ()
    found = wd.diff(a, b)
    assert [(d.rank, d.name_a, d.name_b, d.count) for d in found] == [(0, "k", "k", 16), (0, "q", "q", 16)]
    assert str(found[0]) == "k (rank 0): 16 of 16 elements differ\n  a: [:, :] <- k[:, :]\n  b: [:, :] <- q[:, :]"


def test_count_is_the_number_of_elements_that_differ(tmp_path: Path) -> None:
    def swap_two_rows(c: Tensors) -> list[Tensors]:
        return [c | {"q": c["q"][[1, 0, 2, 3]]}]

    (d,) = wd.diff(trace(tmp_path / "a", clean), trace(tmp_path / "b", swap_two_rows))
    assert (d.name_a, d.count) == ("q", 8)


def test_swapped_ranks_are_found(tmp_path: Path) -> None:
    a = trace(tmp_path / "a", lambda c: [c | {"q": c["q"][:2]}, c | {"q": c["q"][2:]}])
    b = trace(tmp_path / "b", lambda c: [c | {"q": c["q"][2:]}, c | {"q": c["q"][:2]}])
    assert b.check().failures == ()
    assert [(d.rank, d.name_a) for d in wd.diff(a, b)] == [(0, "q"), (1, "q")]


def test_names_are_translated_and_others_keep_their_name(tmp_path: Path) -> None:
    a = trace(tmp_path / "a", clean)
    b = trace(tmp_path / "b", lambda c: [{"query": c["q"], "key": c["k"], "norm": c["norm"]}])
    assert wd.diff(a, b, {"q": "query", "k": "key"}) == ()
    wrong = wd.diff(a, b, {"q": "key", "k": "query"})
    assert [(d.name_a, d.name_b, d.count) for d in wrong] == [("k", "query", 16), ("q", "key", 16)]
    assert str(wrong[0]).startswith("k -> query (rank 0): 16 of 16 elements differ")


def test_tensors_on_one_side_only_are_reported(tmp_path: Path) -> None:
    a = trace(tmp_path / "a", lambda c: [{"q": c["q"], "only_a": c["k"]}])
    b = trace(tmp_path / "b", lambda c: [{"q": c["q"], "only_b": c["k"]}, {"q": c["q"]}])
    found = wd.diff(a, b)
    assert [(d.rank, d.name_a, d.name_b, d.count) for d in found] == [
        (0, "only_a", None, None),
        (0, None, "only_b", None),
        (1, None, "q", None),
    ]
    assert str(found[0]) == "only_a (rank 0): only in a"


def test_different_shapes_are_reported_and_not_compared(tmp_path: Path) -> None:
    a, b = trace(tmp_path / "a", clean), trace(tmp_path / "b", lambda c: [c | {"q": c["q"][:3]}])
    (d,) = wd.diff(a, b)
    assert (d.name_a, d.name_b, d.count) == ("q", "q", None)
    assert "(4, 4)" in str(d) and "(3, 4)" in str(d)


def test_index_offsets_do_not_matter(tmp_path: Path) -> None:
    assert wd.diff(trace(tmp_path / "a", clean), trace(tmp_path / "b", clean, offset=5000)) == ()


def test_unloaded_and_stale_elements_differ(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"w": randn(4)})

    def traced(name: str, load: Callable[[Tensors], list[Tensors]]) -> wd.Map:
        dyed = wd.dye(src, tmp_path / name, index_offset=4)
        old = wd.dye(src, tmp_path / f"{name}-old")
        for new_pass, old_pass in zip(dyed.passes, old.passes, strict=True):
            paths = {"new": new_pass.path, "old": old_pass.path}
            new_pass.record(load({key: load_file(p / "model.safetensors")["w"] for key, p in paths.items()})[0])
        return dyed.trace()

    a = traced("a", lambda w: [{"w": torch.cat([w["new"][:3], torch.zeros(1)])}])
    b = traced("b", lambda w: [{"w": torch.cat([w["new"][:3], w["old"][3:]])}])
    assert [d.count for d in wd.diff(a, b)] == [1]


def test_maps_of_different_checkpoints_cannot_be_compared(tmp_path: Path) -> None:
    a = trace(tmp_path / "a", clean)
    b = trace(tmp_path / "b", clean, {"k": randn(4, 4, seed=0), "q": randn(4, 5, seed=1), "norm": randn(4, seed=2)})
    with pytest.raises(ValueError, match="checkpoint.*q"):
        wd.diff(a, b)


@pytest.mark.parametrize("names", [{"typo": "q"}, {"q": "k"}], ids=["unknown-name", "two-names-for-one"])
def test_bad_name_mappings_raise(tmp_path: Path, names: dict[str, str]) -> None:
    a, b = trace(tmp_path / "a", clean), trace(tmp_path / "b", clean)
    with pytest.raises(ValueError, match=r"typo|\bk\b"):
        wd.diff(a, b, names)


def test_maps_survive_pickling(tmp_path: Path) -> None:
    a = trace(tmp_path / "a", clean)
    b = pickle.loads(pickle.dumps(trace(tmp_path / "b", lambda c: [c | {"q": c["k"], "k": c["q"]}])))
    assert [d.name_a for d in wd.diff(a, b)] == ["k", "q"]
