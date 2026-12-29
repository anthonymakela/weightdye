from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from safetensors.torch import load_file, save_file

import weightdye as wd

Tensors = dict[str, torch.Tensor]


def trace(root: Path, checkpoint: Tensors, load: Callable[[Tensors], Tensors]) -> wd.Map:
    (root / "in").mkdir(parents=True)
    (root / "in" / "config.json").write_text("{}")
    save_file(checkpoint, root / "in" / "model.safetensors")
    dyed = wd.dye(root / "in", root / "out")
    for p in dyed.passes:
        p.record(load(load_file(p.path / "model.safetensors")))
    return dyed.trace()


def only_w(c: Tensors) -> Tensors:
    return {"w": c["w"]}


def with_masks() -> Tensors:
    return {"w": torch.randn(6)} | {f"h.{i}.mask": torch.tril(torch.ones(3, 3)) for i in range(3)}


def flags(report: wd.Report) -> set[tuple[str, str]]:
    return {(f.check, f.name) for f in report.failures}


def test_every_identical_tensor_is_named(tmp_path: Path) -> None:
    report = trace(tmp_path, with_masks(), only_w).check()
    (failure,) = report.failures
    assert (failure.check, failure.name, failure.count) == ("conserved", "h.0.mask", 9)
    assert failure.aliases == ("h.1.mask", "h.2.mask")
    assert "conserved: h.0.mask (9 elements), identical to h.1.mask, h.2.mask" in str(report)


def test_duplicates_of_identical_tensors_name_them_too(tmp_path: Path) -> None:
    w = torch.randn(4)
    m = trace(tmp_path, {"a": w, "b": w.clone()}, lambda c: {n: c["a"].clone() for n in "xyz"})
    (failure,) = m.check().failures
    assert (failure.check, failure.name, failure.aliases) == ("unique", "a", ("b",))


def test_tensors_without_a_twin_have_no_aliases(tmp_path: Path) -> None:
    m = trace(tmp_path, {"w": torch.randn(4), "x": torch.randn(4)}, only_w)
    (failure,) = m.check().failures
    assert (failure.name, failure.aliases) == ("x", ())
    assert "identical" not in str(m.check())


def test_deliberate_loss_can_be_excused_and_is_reported(tmp_path: Path) -> None:
    report = trace(tmp_path, with_masks(), only_w).check(
        exempt_conserved={"*.mask": "fixed mask, rebuilt by the model"}
    )
    assert report.failures == ()
    report.raise_if_failed()
    assert report.conserved_exemptions == {"*.mask": "fixed mask, rebuilt by the model"}
    assert report.unused_conserved_exemptions == {}
    assert "fixed mask, rebuilt by the model" in str(report)


def test_every_identical_tensor_must_be_excused(tmp_path: Path) -> None:
    m = trace(tmp_path, with_masks(), only_w)
    partly = m.check(exempt_conserved={"h.0.mask": "unused"})
    assert flags(partly) == {("conserved", "h.0.mask")}
    assert partly.unused_conserved_exemptions == {"h.0.mask": "unused"}
    each = {f"h.{i}.mask": "unused" for i in range(3)}
    assert m.check(exempt_conserved=each).failures == ()
    assert m.check(exempt_conserved=each).conserved_exemptions == each


def test_the_two_kinds_of_exemption_do_not_mix(tmp_path: Path) -> None:
    m = trace(tmp_path, {"w": torch.randn(6)}, lambda c: {"w": torch.cat([c["w"][:3], torch.zeros(3)])})
    assert flags(m.check()) == {("covered", "w"), ("conserved", "w")}
    assert flags(m.check(exempt={"w": "padding"})) == {("conserved", "w")}
    assert flags(m.check(exempt_conserved={"w": "dropped"})) == {("covered", "w")}
    assert flags(m.check(exempt={"w": "padding"}, exempt_conserved={"w": "dropped"})) == set()


def test_excusing_a_loss_does_not_excuse_a_duplicate(tmp_path: Path) -> None:
    m = trace(tmp_path, {"w": torch.randn(4)}, lambda c: {"x": c["w"][[0, 0, 1]]})
    assert flags(m.check(exempt_conserved={"*": "test"})) == {("unique", "w")}


def test_unused_and_unexplained_exemptions(tmp_path: Path) -> None:
    m = trace(tmp_path, {"w": torch.randn(4)}, only_w)
    report = m.check(exempt_conserved={"typo": "old"})
    assert report.unused_conserved_exemptions == {"typo": "old"}
    assert "typo" in str(report)
    with pytest.raises(ValueError, match="reason"):
        m.check(exempt_conserved={"w": " "})


@pytest.mark.parametrize("view_first", [False, True])
def test_mostly_empty_view_does_not_hide_loaded_elements(tmp_path: Path, view_first: bool) -> None:

    def load(c: Tensors) -> Tensors:
        buffer = torch.cat([torch.zeros(500), c["w"], torch.zeros(490)])
        views = {"all": buffer, "end": buffer[506:]}
        return dict(reversed(views.items())) if view_first else views

    m = trace(tmp_path, {"w": torch.randn(10)}, load)
    assert (m["all"].status, m["end"].status) == ("partial", "opaque")
    assert {f.name for f in m.check().failures if f.check != "covered"} == set()


@st.composite
def views(draw: st.DrawFn) -> list[tuple[int, int, int, bool]]:
    result = []
    for _ in range(draw(st.integers(1, 5))):
        first = draw(st.integers(0, 5))
        result.append((first, draw(st.integers(first + 1, 6)), draw(st.integers(1, 3)), draw(st.booleans())))
    return result


@settings(max_examples=60, deadline=None)
@given(chosen=views())
def test_copies_are_counted_per_memory_location(
    tmp_path_factory: pytest.TempPathFactory, chosen: list[tuple[int, int, int, bool]]
) -> None:

    def take(buffer: torch.Tensor) -> Tensors:
        cut = [(buffer[a:b, ::step], transposed) for a, b, step, transposed in chosen]
        return {f"v{i}": v.T if transposed else v for i, (v, transposed) in enumerate(cut)}

    root = tmp_path_factory.mktemp("views")
    m = trace(root, {"w": torch.randn(3, 4)}, lambda c: take(torch.cat([c["w"], c["w"]])))
    reached = {int(i) for v in take(torch.arange(24).reshape(6, 4)).values() for i in v.reshape(-1)}
    lost = sum(i not in reached and i + 12 not in reached for i in range(12))
    repeated = sum(i in reached and i + 12 in reached for i in range(12))
    counts = {f.check: f.count for f in m.check().failures}
    assert (counts.get("conserved", 0), counts.get("unique", 0)) == (lost, repeated)
