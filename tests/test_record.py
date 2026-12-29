from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

import weightdye as wd

Tensors = dict[str, torch.Tensor]


def dye(root: Path, **tensors: torch.Tensor) -> wd.Dyed:
    (root / "in").mkdir()
    (root / "in" / "config.json").write_text("{}")
    save_file(tensors, root / "in" / "model.safetensors")
    return wd.dye(root / "in", root / "out")


def load(p: wd.Pass) -> Tensors:
    return load_file(p.path / "model.safetensors")


def trace(dyed: wd.Dyed, loader: Callable[[Tensors], Tensors | nn.Module]) -> wd.Map:
    for p in dyed.passes:
        p.record(loader(load(p)), rank=0)
    return dyed.trace()


def failures(m: wd.Map) -> set[tuple[str, str, int]]:
    return {(f.check, f.name, f.count) for f in m.check().failures}


def test_overlapping_views_of_one_storage_are_not_duplicates(tmp_path: Path) -> None:
    m = trace(
        dye(tmp_path, w=torch.randn(4, 6)),
        lambda c: {"w": c["w"], "rows": c["w"][1:3], "columns": c["w"].T[::2], "row": c["w"][:1].expand(5, 6)},
    )
    assert failures(m) == set()


def test_a_real_copy_next_to_a_view_is_a_duplicate(tmp_path: Path) -> None:
    m = trace(
        dye(tmp_path, w=torch.randn(4, 6)), lambda c: {"w": c["w"], "view": c["w"][1:3], "copy": c["w"][1:3].clone()}
    )
    assert failures(m) == {("unique", "w", 12)}


def test_separate_tensors_in_one_storage_are_still_checked(tmp_path: Path) -> None:

    def packed(c: Tensors) -> Tensors:
        buffer = torch.cat([c["w"], c["w"]])
        return {"a": buffer[:5], "b": buffer[5:]}

    assert failures(trace(dye(tmp_path, w=torch.randn(5)), packed)) == {("unique", "w", 5)}


def test_recording_a_rank_twice_in_one_pass_raises(tmp_path: Path) -> None:
    p = dye(tmp_path, w=torch.randn(3)).passes[0]
    p.record(load(p), rank=0)
    with pytest.raises(ValueError, match="rank 0"):
        p.record(load(p), rank=0)


def test_name_alone_is_ambiguous_with_two_ranks(tmp_path: Path) -> None:
    dyed = dye(tmp_path, w=torch.randn(3))
    for p in dyed.passes:
        p.record(load(p), rank=0)
        p.record(load(p), rank=1)
    m = dyed.trace()
    assert m[1, "w"].index.tolist() == [0, 1, 2]
    with pytest.raises(KeyError, match="rank"):
        m["w"]


def test_zero_size_tensors_are_harmless(tmp_path: Path) -> None:
    m = trace(dye(tmp_path, w=torch.randn(3), empty=torch.zeros(0, 4)), lambda c: c)
    assert failures(m) == set()


def test_traced_tensor_lists_its_sources(tmp_path: Path) -> None:
    dyed = dye(tmp_path, k=torch.randn(4), q=torch.randn(6))
    traced = trace(dyed, lambda c: {"qk": torch.cat([c["q"], c["k"], torch.zeros(2)])})["qk"]
    assert traced.sources == {"k": 4, "q": 6}
    assert str(traced).splitlines()[0] == "qk (rank 0): partial, 10 of 12 elements valid"


def test_report_lists_buffers_without_a_source(tmp_path: Path) -> None:
    class Model(nn.Module):
        def __init__(self, c: Tensors) -> None:
            super().__init__()
            self.w = nn.Parameter(c["w"])
            self.register_buffer("inv_freq", torch.tensor([0.5, 0.25]))

    report = trace(dye(tmp_path, w=torch.randn(3)), Model).check()
    assert report.failures == ()
    assert report.uncovered_buffers == {"inv_freq": 2}
    assert "inv_freq" in str(report)
