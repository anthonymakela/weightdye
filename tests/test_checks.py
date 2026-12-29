from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

import weightdye as wd

Tensors = dict[str, torch.Tensor]
Models = list[Tensors]
Fault = Callable[[Models, Tensors, Tensors], object]

SHAPES = {"embed": (12, 8), "head": (12, 8), "norm": (8,)}
for _layer in ("l0", "l1"):
    SHAPES |= {f"{_layer}.{n}": (8, 8) for n in "qkvo"}
    SHAPES |= {f"{_layer}.up": (16, 8), f"{_layer}.down": (8, 16), f"{_layer}.norm": (8,)}
N = 1240


def checkpoint() -> Tensors:
    generator = torch.Generator().manual_seed(0)
    return {name: torch.randn(shape, generator=generator) for name, shape in SHAPES.items()}


def write(root: Path, tensors: Tensors) -> Path:
    root.mkdir(parents=True)
    (root / "config.json").write_text("{}")
    save_file(tensors, root / "model.safetensors", {"format": "pt"})
    return root


def load_clean(c: Tensors, ranks: int) -> Models:
    def rows(name: str, rank: int) -> torch.Tensor:
        return c[name].chunk(ranks, dim=0)[rank]

    def columns(name: str, rank: int) -> torch.Tensor:
        return c[name].chunk(ranks, dim=1)[rank]

    models = []
    for r in range(ranks):
        model = {"embed": rows("embed", r), "head": rows("head", r), "norm": c["norm"]}
        for i in ("l0", "l1"):
            model[f"{i}.qkv"] = torch.cat([rows(f"{i}.{n}", r) for n in "qkv"])
            model |= {f"{i}.o": columns(f"{i}.o", r), f"{i}.down": columns(f"{i}.down", r)}
            model |= {f"{i}.up": rows(f"{i}.up", r), f"{i}.norm": c[f"{i}.norm"]}
        models.append({name: t.clone() for name, t in model.items()})
    return models


def trace(tmp_path: Path, load: Callable[[Tensors, Tensors], Models], source: Tensors | None = None) -> wd.Map:
    src = write(tmp_path / "in", checkpoint() if source is None else source)
    current = wd.dye(src, tmp_path / "current", index_offset=N)
    stale = wd.dye(src, tmp_path / "stale", min_digits=len(current.passes) - 1)
    for new, old in zip(current.passes, stale.passes, strict=True):
        models = load(load_file(new.path / "model.safetensors"), load_file(old.path / "model.safetensors"))
        for rank, model in enumerate(models):
            new.record(model, rank=rank)
    return current.trace()


def failures(report: wd.Report) -> set[tuple[str, str]]:
    return {(f.check, f.name) for f in report.failures}


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_clean_loader_passes(tmp_path: Path, ranks: int) -> None:
    report = trace(tmp_path, lambda c, _: load_clean(c, ranks)).check()
    assert failures(report) == set()
    report.raise_if_failed()


def test_layers_on_different_ranks_pass(tmp_path: Path) -> None:

    def load(c: Tensors, _: Tensors) -> Models:
        (model,) = load_clean(c, 1)
        first = {n: t for n, t in model.items() if n == "embed" or n.startswith("l0")}
        return [first, {n: t for n, t in model.items() if n not in first}]

    assert failures(trace(tmp_path, load).check()) == set()


def test_transposed_destination_passes(tmp_path: Path) -> None:
    def load(c: Tensors, _: Tensors) -> Models:
        (model,) = load_clean(c, 1)
        return [model | {"l0.up": model["l0.up"].T.contiguous()}]

    assert failures(trace(tmp_path, load).check()) == set()


def test_groups_of_ranks_may_share_a_slice(tmp_path: Path) -> None:

    def load(c: Tensors, _: Tensors) -> Models:
        models = load_clean(c, 4)
        for r, model in enumerate(models):
            k, v = (c[f"l0.{n}"].chunk(2)[r // 2] for n in "kv")
            model["l0.qkv"] = torch.cat([c["l0.q"].chunk(4)[r], k, v])
        return models

    assert failures(trace(tmp_path, load).check()) == set()


def test_shared_storage_passes(tmp_path: Path) -> None:

    def load(c: Tensors, _: Tensors) -> Models:
        (model,) = load_clean(c | {"head": c["embed"]}, 1)
        return [model | {"head": model["embed"]}]

    source = checkpoint()
    del source["head"]
    assert failures(trace(tmp_path, load, source).check()) == set()


def test_tied_tensors_stored_twice_pass(tmp_path: Path) -> None:
    source = checkpoint()
    source["head"] = source["embed"].clone()
    assert failures(trace(tmp_path, lambda c, _: load_clean(c, 1), source).check()) == set()


def test_non_floating_checkpoint_tensors_are_not_lost_elements(tmp_path: Path) -> None:
    source = checkpoint() | {"position_ids": torch.arange(5)}
    assert failures(trace(tmp_path, lambda c, _: load_clean(c, 1), source).check()) == set()


@dataclass(frozen=True)
class Case:
    name: str
    fault: Fault
    expected: set[tuple[str, str]]
    ranks: int = 1
    exact: bool = True


def fill(name: str, value: float, rank: int = 0) -> Fault:
    return lambda m, c, s: m[rank][name].fill_(value)


def replace(name: str, make: Callable[[Tensors], torch.Tensor], rank: int = 0) -> Fault:
    return lambda m, c, s: m[rank].update({name: make(c).clone()})


def compute(name: str, function: Callable[[torch.Tensor], torch.Tensor], rank: int = 0) -> Fault:
    return lambda m, c, s: m[rank].update({name: function(m[rank][name])})


def zero(name: str, where: object, rank: int = 0) -> Fault:
    return lambda m, c, s: m[rank][name].__setitem__(where, 0.0)


def drop(*names: str) -> Fault:
    return lambda m, c, s: [model.pop(name) for model in m for name in names]


def every_norm_ones(m: Models, c: Tensors, s: Tensors) -> None:
    for name in ("l0.norm", "l1.norm", "norm"):
        m[0][name].fill_(1.0)


def last_layer_ones(m: Models, c: Tensors, s: Tensors) -> None:
    for name, t in m[0].items():
        if name.startswith("l1."):
            t.fill_(1.0)


def garbage(m: Models, c: Tensors, s: Tensors) -> None:
    m[0]["head"].copy_(torch.randn(12, 8, generator=torch.Generator().manual_seed(9)))


def tie_head(m: Models, c: Tensors, s: Tensors) -> None:
    m[0]["head"] = m[0]["embed"]


def copy_first_layer(m: Models, c: Tensors, s: Tensors) -> None:
    for name in ("qkv", "o", "up", "down", "norm"):
        m[0][f"l1.{name}"] = m[0][f"l0.{name}"].clone()


def both_ranks_take_the_last_shard(m: Models, c: Tensors, s: Tensors) -> None:
    m[0]["embed"] = c["embed"][6:].clone()


def vocab_rounded_down(m: Models, c: Tensors, s: Tensors) -> None:
    m[0]["embed"], m[1]["embed"] = c["embed"][0:5].clone(), c["embed"][5:10].clone()


def vocab_rounded_up(m: Models, c: Tensors, s: Tensors) -> None:
    m[0]["embed"], m[1]["embed"] = c["embed"][0:7].clone(), c["embed"][5:12].clone()


def fused(c: Tensors, *names: str) -> torch.Tensor:
    return torch.cat([c[name] for name in names])


L1_SOURCES = [f"l1.{n}" for n in ("q", "k", "v", "o", "up", "down", "norm")]
L1_PARAMETERS = [f"l1.{n}" for n in ("qkv", "o", "up", "down", "norm")]

NEVER_LOADED = [
    Case("norm-ones", fill("l0.norm", 1.0), {("covered", "l0.norm"), ("conserved", "l0.norm")}),
    Case(
        "every-norm-ones",
        every_norm_ones,
        {(check, name) for check in ("covered", "conserved") for name in ("l0.norm", "l1.norm", "norm")},
    ),
    Case("embedding-zeros", fill("embed", 0.0), {("covered", "embed"), ("conserved", "embed")}),
    Case("nan", fill("l0.o", torch.nan), {("covered", "l0.o"), ("conserved", "l0.o")}),
    Case("infinity", fill("l0.o", torch.inf), {("covered", "l0.o"), ("conserved", "l0.o")}),
    Case("constant-two", fill("l0.up", 2.0), {("covered", "l0.up"), ("conserved", "l0.up")}),
    Case("uninitialised", garbage, {("covered", "head"), ("conserved", "head")}),
    Case(
        "fused-tensor-zeros",
        fill("l1.qkv", 0.0),
        {("covered", "l1.qkv"), ("conserved", "l1.q"), ("conserved", "l1.k"), ("conserved", "l1.v")},
    ),
    Case(
        "last-layer-ones",
        last_layer_ones,
        {("covered", n) for n in L1_PARAMETERS} | {("conserved", n) for n in L1_SOURCES},
    ),
    Case("replica-ones-on-rank-1", fill("l0.norm", 1.0, rank=1), {("covered", "l0.norm")}, ranks=2),
    Case("shard-zeros-on-rank-1", fill("l0.up", 0.0, rank=1), {("covered", "l0.up"), ("conserved", "l0.up")}, ranks=2),
    Case("shard-zeros-on-rank-3", fill("l0.o", 0.0, rank=3), {("covered", "l0.o"), ("conserved", "l0.o")}, ranks=4),
]

PARTLY_LOADED = [
    Case("fused-without-q", zero("l0.qkv", slice(0, 8)), {("covered", "l0.qkv"), ("conserved", "l0.q")}),
    Case("fused-without-k", zero("l0.qkv", slice(8, 16)), {("covered", "l0.qkv"), ("conserved", "l0.k")}),
    Case(
        "fused-second-half-empty",
        zero("l0.qkv", slice(12, 24)),
        {("covered", "l0.qkv"), ("conserved", "l0.k"), ("conserved", "l0.v")},
    ),
    Case("last-row-empty", zero("l0.up", -1), {("covered", "l0.up"), ("conserved", "l0.up")}),
    Case("last-column-empty", zero("l0.down", (slice(None), -1)), {("covered", "l0.down"), ("conserved", "l0.down")}),
    Case("every-other-row-empty", zero("head", slice(0, None, 2)), {("covered", "head"), ("conserved", "head")}),
    Case("one-element-empty", zero("l1.up", (3, 5)), {("covered", "l1.up"), ("conserved", "l1.up")}),
    Case(
        "fused-without-v-on-rank-1",
        zero("l0.qkv", slice(8, 12), rank=1),
        {("covered", "l0.qkv"), ("conserved", "l0.v")},
        ranks=2,
    ),
    Case(
        "replica-half-empty-on-rank-1",
        zero("l0.norm", slice(4, 8), rank=1),
        {("covered", "l0.norm"), ("consistent", "l0.norm")},
        ranks=2,
    ),
]

LOST = [
    Case("parameter-missing", drop("l0.o"), {("conserved", "l0.o")}),
    Case("head-missing", drop("head"), {("conserved", "head")}),
    Case("norm-missing-on-both-ranks", drop("norm"), {("conserved", "norm")}, ranks=2),
    Case("oversized-source-loses-last-rows", replace("embed", lambda c: c["embed"][:10]), {("conserved", "embed")}),
    Case("oversized-source-loses-first-row", replace("embed", lambda c: c["embed"][1:]), {("conserved", "embed")}),
    Case("oversized-source-loses-columns", replace("l0.up", lambda c: c["l0.up"][:, :6]), {("conserved", "l0.up")}),
    Case("strided-read", replace("l0.down", lambda c: c["l0.down"][:, ::2]), {("conserved", "l0.down")}),
    Case("vocab-rounded-down-per-rank", vocab_rounded_down, {("conserved", "embed")}, ranks=2),
    Case("tied-despite-separate-head", tie_head, {("conserved", "head")}),
]

DUPLICATED = [
    Case(
        "q-in-place-of-k",
        replace("l0.qkv", lambda c: fused(c, "l0.q", "l0.q", "l0.v")),
        {("unique", "l0.q"), ("conserved", "l0.k")},
    ),
    Case(
        "k-in-place-of-v",
        replace("l0.qkv", lambda c: fused(c, "l0.q", "l0.k", "l0.k")),
        {("unique", "l0.k"), ("conserved", "l0.v")},
    ),
    Case("o-from-wrong-layer", replace("l1.o", lambda c: c["l0.o"]), {("unique", "l0.o"), ("conserved", "l1.o")}),
    Case(
        "norm-from-wrong-layer", replace("norm", lambda c: c["l1.norm"]), {("unique", "l1.norm"), ("conserved", "norm")}
    ),
    Case(
        "first-layer-loaded-twice",
        copy_first_layer,
        {("unique", n.replace("l1", "l0")) for n in L1_SOURCES} | {("conserved", n) for n in L1_SOURCES},
    ),
    Case(
        "head-copied-from-embedding",
        replace("head", lambda c: c["embed"]),
        {("unique", "embed"), ("conserved", "head")},
    ),
    Case(
        "duplicated-slice",
        replace("l0.up", lambda c: torch.cat([c["l0.up"][:8], c["l0.up"][:8]])),
        {("unique", "l0.up"), ("conserved", "l0.up")},
    ),
    Case(
        "duplicated-row",
        replace("l0.up", lambda c: c["l0.up"][[0, 0, *range(2, 16)]]),
        {("unique", "l0.up"), ("conserved", "l0.up")},
    ),
    Case(
        "one-row-broadcast",
        replace("l0.up", lambda c: c["l0.up"][:1].expand(16, 8)),
        {("unique", "l0.up"), ("conserved", "l0.up")},
    ),
    Case("extra-copy", replace("cache", lambda c: c["l0.o"]), {("unique", "l0.o")}),
    Case("source-repeated-whole", replace("norm", lambda c: c["norm"].repeat(2)), {("unique", "norm")}),
    Case(
        "norm-from-wrong-layer-on-rank-1",
        replace("l0.norm", lambda c: c["l1.norm"], rank=1),
        {("unique", "l1.norm")},
        2,
    ),
]

WRONG_RANK = [
    Case("rank-1-takes-rank-0-rows", replace("l0.up", lambda c: c["l0.up"][:8], rank=1), {("conserved", "l0.up")}, 2),
    Case(
        "rank-1-takes-rank-0-columns", replace("l0.o", lambda c: c["l0.o"][:, :4], rank=1), {("conserved", "l0.o")}, 2
    ),
    Case("both-ranks-take-the-last-shard", both_ranks_take_the_last_shard, {("conserved", "embed")}, 2),
    Case(
        "only-v-from-the-wrong-rank",
        replace(
            "l0.qkv", lambda c: fused({"q": c["l0.q"][4:], "k": c["l0.k"][4:], "v": c["l0.v"][:4]}, *"qkv"), rank=1
        ),
        {("conserved", "l0.v")},
        2,
    ),
    Case(
        "shard-off-by-one-row",
        replace("l0.up", lambda c: c["l0.up"][7:15], rank=1),
        {("consistent", "l0.up"), ("conserved", "l0.up")},
        2,
    ),
    Case("rank-1-not-sharded", replace("l0.up", lambda c: c["l0.up"], rank=1), {("consistent", "l0.up")}, 2),
    Case("vocab-rounded-up-per-rank", vocab_rounded_up, {("consistent", "embed")}, 2),
    Case(
        "rank-1-sharded-on-the-wrong-axis",
        replace("l0.o", lambda c: c["l0.o"][4:].T, rank=1),
        {("consistent", "l0.o"), ("conserved", "l0.o")},
        2,
    ),
    Case(
        "norm-sharded-on-rank-1-only",
        replace("l0.norm", lambda c: c["l0.norm"][4:], rank=1),
        {("consistent", "l0.norm")},
        2,
    ),
    Case(
        "rank-3-takes-rank-2-rows",
        replace("l0.up", lambda c: c["l0.up"][8:12], rank=3),
        {("conserved", "l0.up")},
        4,
    ),
    Case(
        "one-overlapping-pair-of-four",
        replace("l0.up", lambda c: c["l0.up"][11:15], rank=3),
        {("consistent", "l0.up"), ("conserved", "l0.up")},
        4,
    ),
]

STALE = [
    Case(
        "stale-tensor",
        lambda m, c, s: m[0]["l0.o"].copy_(s["l0.o"]),
        {("covered", "l0.o"), ("conserved", "l0.o")},
    ),
    Case(
        "stale-norm",
        lambda m, c, s: m[0]["norm"].copy_(s["norm"]),
        {("covered", "norm"), ("conserved", "norm")},
    ),
    Case(
        "stale-part-of-fused-tensor",
        lambda m, c, s: m[0]["l0.qkv"][8:16].copy_(s["l0.k"]),
        {("covered", "l0.qkv"), ("conserved", "l0.k")},
    ),
    Case(
        "stale-row",
        lambda m, c, s: m[0]["l1.up"][3].copy_(s["l1.up"][3]),
        {("covered", "l1.up"), ("conserved", "l1.up")},
    ),
    Case(
        "stale-shard-on-rank-1",
        lambda m, c, s: m[1]["l0.down"].copy_(s["l0.down"][:, 8:]),
        {("covered", "l0.down"), ("conserved", "l0.down")},
        2,
    ),
    Case("stale-replica-on-rank-1", lambda m, c, s: m[1]["l0.norm"].copy_(s["l0.norm"]), {("covered", "l0.norm")}, 2),
]

CHANGED_VALUES = [
    Case(name, compute(target, function), {("covered", target), ("conserved", target)}, exact=False)
    for name, target, function in [
        ("halved", "l0.o", lambda t: t * 0.5),
        ("doubled", "l0.o", lambda t: t * 2),
        ("scaled-by-root-of-hidden-size", "embed", lambda t: t * 8**0.5),
        ("negated", "l0.up", lambda t: -t),
        ("shifted-by-one", "l0.up", lambda t: t + 1),
        ("averaged-with-neighbour", "l0.down", lambda t: (t + t.roll(1)) / 2),
        ("clamped", "l0.down", lambda t: t.clamp(max=64)),
        ("rounded-to-multiples-of-four", "head", lambda t: (t / 4).round() * 4),
        ("row-normalised", "head", lambda t: t / t.norm(dim=1, keepdim=True)),
        ("mean-subtracted", "head", lambda t: t - t.mean()),
        ("cumulative-sum", "l1.o", lambda t: t.cumsum(0)),
    ]
] + [
    Case(
        "layers-averaged",
        replace("l0.o", lambda c: (c["l0.o"] + c["l1.o"]) / 2),
        {("covered", "l0.o"), ("conserved", "l0.o")},
        exact=False,
    ),
    Case(
        "delta-added",
        replace("l0.up", lambda c: c["l0.up"] + c["l1.up"]),
        {("covered", "l0.up"), ("conserved", "l0.up")},
        exact=False,
    ),
]

FAULTS = NEVER_LOADED + PARTLY_LOADED + LOST + DUPLICATED + WRONG_RANK + STALE + CHANGED_VALUES


def test_there_are_at_least_fifty_distinct_faults() -> None:
    assert len({case.name for case in FAULTS}) == len(FAULTS) >= 50


@pytest.mark.parametrize("case", FAULTS, ids=lambda case: case.name)
def test_fault_fails_the_named_checks(tmp_path: Path, case: Case) -> None:
    def load(c: Tensors, s: Tensors) -> Models:
        models = load_clean(c, case.ranks)
        case.fault(models, c, s)
        return models

    report = trace(tmp_path, load).check()
    if case.exact:
        assert failures(report) == case.expected
    else:
        assert failures(report) >= case.expected
    with pytest.raises(AssertionError) as error:
        report.raise_if_failed()
    for check, name in case.expected:
        assert check in str(error.value)
        assert name in str(error.value)


def swap_q_and_k(m: Models, c: Tensors, s: Tensors) -> None:
    m[0]["l0.qkv"] = fused(c, "l0.k", "l0.q", "l0.v")


def swap_layers(m: Models, c: Tensors, s: Tensors) -> None:
    m[0]["l0.o"], m[0]["l1.o"] = m[0]["l1.o"], m[0]["l0.o"]


def transpose_square_weight(m: Models, c: Tensors, s: Tensors) -> None:
    m[0]["l0.o"] = c["l0.o"].T.contiguous()


def swap_ranks(m: Models, c: Tensors, s: Tensors) -> None:
    m[0]["l0.up"], m[1]["l0.up"] = m[1]["l0.up"], m[0]["l0.up"]


@pytest.mark.parametrize(
    ("fault", "ranks"), [(swap_q_and_k, 1), (swap_layers, 1), (transpose_square_weight, 1), (swap_ranks, 2)]
)
def test_complete_but_wrong_mappings_pass_every_check(tmp_path: Path, fault: Fault, ranks: int) -> None:
    """Known limitation: every element is still loaded exactly once."""

    def load(c: Tensors, s: Tensors) -> Models:
        models = load_clean(c, ranks)
        fault(models, c, s)
        return models

    traced = trace(tmp_path, load)
    clean = trace(tmp_path / "clean", lambda c, _: load_clean(c, ranks))
    assert failures(traced.check()) == set()
    assert any(not torch.equal(traced[key].index, clean[key].index) for key in clean.keys())


def trace_one(tmp_path: Path, source: torch.Tensor, load: Callable[[torch.Tensor], torch.Tensor | nn.Module]) -> wd.Map:
    dyed = wd.dye(write(tmp_path / "in", {"w": source}), tmp_path / "out")
    for p in dyed.passes:
        loaded = load(load_file(p.path / "model.safetensors")["w"])
        p.record({"w": loaded} if isinstance(loaded, torch.Tensor) else loaded, rank=0)
    return dyed.trace()


def test_failures_carry_exact_counts(tmp_path: Path) -> None:
    order = [5, 5, 6, 7, 8, 9]
    m = trace_one(tmp_path, torch.randn(10), lambda w: torch.cat([w[order], torch.zeros(3)]))
    assert {(f.check, f.name, f.count) for f in m.check().failures} == {
        ("covered", "w", 3),
        ("conserved", "w", 5),
        ("unique", "w", 1),
    }


@pytest.mark.parametrize(
    ("valid", "status"),
    [(1000, "traced"), (990, "traced"), (989, "partial"), (10, "partial"), (9, "opaque"), (0, "opaque")],
)
def test_status_labels_never_hide_a_failure(tmp_path: Path, valid: int, status: str) -> None:
    def load(w: torch.Tensor) -> torch.Tensor:
        w[valid:] = 0.0
        return w

    m = trace_one(tmp_path, torch.randn(1000), load)
    assert m[0, "w"].status == status
    assert (("covered", "w") in failures(m.check())) == (valid < 1000)


@pytest.mark.parametrize(
    ("valid", "covered", "conserved"),
    [
        pytest.param(9, 1000, 1000, id="opaque-has-no-sources"),
        pytest.param(10, 990, 990, id="partial-counts-each-valid-element"),
    ],
)
def test_sources_of_barely_valid_tensors(tmp_path: Path, valid: int, covered: int, conserved: int) -> None:

    def load(w: torch.Tensor) -> torch.Tensor:
        w[valid:] = 0.0
        return w

    m = trace_one(tmp_path, torch.randn(1000), load)
    assert int((m[0, "w"].index >= 0).sum()) == 1000 - covered
    assert {(f.check, f.name, f.count) for f in m.check().failures} == {
        ("covered", "w", covered),
        ("conserved", "w", conserved),
    }


@pytest.mark.parametrize(
    ("valid", "expected"),
    [
        pytest.param(9, {("covered", "extra", 1000)}, id="opaque"),
        pytest.param(10, {("covered", "extra", 990), ("unique", "w", 10)}, id="partial"),
    ],
)
def test_opaque_tensors_do_not_cause_duplicates(
    tmp_path: Path, valid: int, expected: set[tuple[str, str, int]]
) -> None:
    dyed = wd.dye(write(tmp_path / "in", {"w": torch.randn(1000)}), tmp_path / "out")
    for p in dyed.passes:
        w = load_file(p.path / "model.safetensors")["w"]
        p.record({"w": w, "extra": torch.cat([w[:valid], torch.zeros(1000 - valid)])}, rank=0)
    assert {(f.check, f.name, f.count) for f in dyed.trace().check().failures} == expected


def test_aliases_allow_one_copy_per_identical_tensor(tmp_path: Path) -> None:
    source = checkpoint()
    source["head"] = source["embed"].clone()

    def load(c: Tensors, _: Tensors) -> Models:
        (model,) = load_clean(c, 1)
        return [model | {"cache": c["embed"].clone()}]

    report = trace(tmp_path, load, source).check()
    assert {(f.check, f.name, f.count) for f in report.failures} == {("unique", "embed", 96)}


class WithBuffers(nn.Module):
    def __init__(self, w: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("mean", w)
        self.register_buffer("inv_freq", torch.tensor([0.5, 0.25]))


def test_buffers_never_fail_covered_but_do_conserve_their_source(tmp_path: Path) -> None:
    m = trace_one(tmp_path, torch.randn(4), WithBuffers)
    assert m[0, "inv_freq"].status == "opaque"
    assert failures(m.check()) == set()


def pad(w: torch.Tensor) -> torch.Tensor:
    return torch.cat([w, torch.zeros(2, 3)])


def test_exemption_covers_padding_and_is_reported(tmp_path: Path) -> None:
    m = trace_one(tmp_path, torch.randn(4, 3), pad)
    assert failures(m.check()) == {("covered", "w")}
    report = m.check(exempt={"w*": "vocabulary padded to a multiple of 6"})
    assert failures(report) == set()
    report.raise_if_failed()
    assert report.exemptions == {"w*": "vocabulary padded to a multiple of 6"}
    assert "vocabulary padded to a multiple of 6" in str(report)


def test_exemption_does_not_reach_other_tensors(tmp_path: Path) -> None:
    def load(c: Tensors, _: Tensors) -> Models:
        (model,) = load_clean(c, 1)
        model["l0.norm"][0] = model["l1.norm"][0] = 0.0
        return [model]

    report = trace(tmp_path, load).check(exempt={"l0.*": "test"})
    assert ("covered", "l0.norm") not in failures(report)
    assert ("covered", "l1.norm") in failures(report)


@pytest.mark.parametrize("reason", ["", "  "])
def test_exemption_needs_a_reason(tmp_path: Path, reason: str) -> None:
    m = trace_one(tmp_path, torch.randn(4, 3), pad)
    with pytest.raises(ValueError, match="reason"):
        m.check(exempt={"w": reason})


def test_exemption_does_not_excuse_lost_elements(tmp_path: Path) -> None:
    m = trace_one(tmp_path, torch.randn(4, 3), lambda w: torch.cat([w[:3], torch.zeros(1, 3)]))
    assert failures(m.check(exempt={"*": "padding"})) == {("conserved", "w")}


@pytest.mark.parametrize("glob", ["typo.*", "l0.norm"], ids=["matches-no-tensor", "matches-a-complete-tensor"])
def test_exemption_that_excused_nothing_is_reported_as_unused(tmp_path: Path, glob: str) -> None:
    def load(c: Tensors, _: Tensors) -> Models:
        (model,) = load_clean(c, 1)
        return [model | {"head": torch.cat([model["head"], torch.zeros(4, 8)])}]

    report = trace(tmp_path, load).check(exempt={"head": "padded vocabulary", glob: "no longer needed"})
    assert failures(report) == set()
    assert report.exemptions == {"head": "padded vocabulary"}
    assert report.unused_exemptions == {glob: "no longer needed"}
    assert glob in str(report)
