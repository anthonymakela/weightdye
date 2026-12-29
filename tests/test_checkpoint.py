import json
from pathlib import Path

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from weightdye.checkpoint import Dyed, dye
from weightdye.codec import BASE, decode, n_digits

Tensors = dict[str, torch.Tensor]


def write_checkpoint(root: Path, *shards: Tensors, metadata: dict[str, str] | None = None) -> Path:
    root.mkdir(parents=True)
    (root / "config.json").write_text('{"model_type": "toy"}')
    if len(shards) == 1:
        save_file(shards[0], root / "model.safetensors", metadata or {"format": "pt"})
        return root
    weight_map = {}
    for i, shard in enumerate(shards, start=1):
        file = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, root / file, metadata or {"format": "pt"})
        weight_map |= {name: file for name in shard}
    size = sum(t.numel() * t.element_size() for shard in shards for t in shard.values())
    index = {"metadata": {"total_size": size}, "weight_map": weight_map}
    (root / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    return root


def files(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def layout(root: Path) -> dict[str, tuple[dict[str, str], dict[str, tuple[torch.dtype, torch.Size]]]]:
    result = {}
    for path in sorted(root.rglob("*.safetensors")):
        with safe_open(path, "pt") as f:
            metadata = f.metadata()
        result[str(path.relative_to(root))] = (metadata, {n: (t.dtype, t.shape) for n, t in load_file(path).items()})
    return result


def load_all(root: Path) -> Tensors:
    return {name: t for path in sorted(root.rglob("*.safetensors")) for name, t in load_file(path).items()}


def decoded(dyed: Dyed, name: str) -> torch.Tensor:
    index, valid = decode([load_all(p.path)[name] for p in dyed.passes])
    assert valid.all()
    return index


def randn(*shape: int, seed: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(dtype)


def test_elements_are_numbered_in_sorted_name_order(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"b": randn(4, seed=0), "a": randn(2, 3, seed=1), "c": randn(2, seed=2)})
    dyed = dye(src, tmp_path / "out")
    assert decoded(dyed, "a").tolist() == [[0, 1, 2], [3, 4, 5]]
    assert decoded(dyed, "b").tolist() == [6, 7, 8, 9]
    assert decoded(dyed, "c").tolist() == [10, 11]
    assert dyed.n_elements == 12


def test_numbering_follows_names_not_shard_order(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"c": randn(2, seed=0), "a": randn(3, seed=1)}, {"b": randn(4, seed=2)})
    dyed = dye(src, tmp_path / "out")
    assert decoded(dyed, "a").tolist() == [0, 1, 2]
    assert decoded(dyed, "b").tolist() == [3, 4, 5, 6]
    assert decoded(dyed, "c").tolist() == [7, 8]


def test_names_sort_as_plain_strings(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"layers.2.w": randn(2, seed=0), "layers.10.w": randn(2, seed=1)})
    dyed = dye(src, tmp_path / "out")
    assert decoded(dyed, "layers.10.w").tolist() == [0, 1]
    assert decoded(dyed, "layers.2.w").tolist() == [2, 3]


def test_scalar_tensor(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"scale": randn(seed=0), "w": randn(2, seed=1)})
    dyed = dye(src, tmp_path / "out")
    assert decoded(dyed, "scale").shape == ()
    assert decoded(dyed, "scale").item() == 0
    assert decoded(dyed, "w").tolist() == [1, 2]


def test_sources_describe_every_floating_tensor(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"b": randn(4, seed=0, dtype=torch.float16)}, {"a": randn(2, 3, seed=1)})
    dyed = dye(src, tmp_path / "out", index_offset=100)
    assert list(dyed.sources) == ["a", "b"]
    a, b = dyed.sources["a"], dyed.sources["b"]
    assert (a.start, tuple(a.shape), a.dtype) == (100, (2, 3), torch.float32)
    assert (b.start, tuple(b.shape), b.dtype) == (106, (4,), torch.float16)


@pytest.mark.parametrize("n", [1, BASE, BASE + 1, BASE**2, BASE**2 + 1])
def test_pass_count_is_digits_plus_one_check_pass(tmp_path: Path, n: int) -> None:
    dyed = dye(write_checkpoint(tmp_path / "in", {"w": randn(n, seed=0)}), tmp_path / "out")
    assert len(dyed.passes) == n_digits(n) + 1
    assert torch.equal(decoded(dyed, "w"), torch.arange(n))


def test_each_pass_is_its_own_directory_inside_the_output(tmp_path: Path) -> None:
    dyed = dye(write_checkpoint(tmp_path / "in", {"w": randn(200, seed=0)}), tmp_path / "out")
    paths = [p.path for p in dyed.passes]
    assert len(set(paths)) == len(paths) == 3
    assert set((tmp_path / "out").iterdir()) == set(paths)


def test_string_paths_are_accepted(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"w": randn(3, seed=0)})
    dyed = dye(str(src), str(tmp_path / "out"))
    assert decoded(dyed, "w").tolist() == [0, 1, 2]


def test_index_offset_shifts_every_index(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"a": randn(3, seed=0), "b": randn(2, seed=1)})
    dyed = dye(src, tmp_path / "out", index_offset=1000)
    assert decoded(dyed, "a").tolist() == [1000, 1001, 1002]
    assert decoded(dyed, "b").tolist() == [1003, 1004]
    assert dyed.index_offset == 1000
    assert dyed.n_elements == 5


@pytest.mark.parametrize(("offset", "digits"), [(BASE - 3, 1), (BASE - 2, 2), (BASE**2 - 3, 2), (BASE**2 - 2, 3)])
def test_offset_counts_towards_the_number_of_digits(tmp_path: Path, offset: int, digits: int) -> None:
    dyed = dye(write_checkpoint(tmp_path / "in", {"w": randn(3, seed=0)}), tmp_path / "out", index_offset=offset)
    assert len(dyed.passes) == digits + 1
    assert decoded(dyed, "w").tolist() == [offset, offset + 1, offset + 2]


def test_negative_offset_is_rejected(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"w": randn(3, seed=0)})
    with pytest.raises(ValueError, match="index_offset"):
        dye(src, tmp_path / "out", index_offset=-1)


def test_min_digits_adds_passes_without_changing_the_numbering(tmp_path: Path) -> None:
    dyed = dye(write_checkpoint(tmp_path / "in", {"w": randn(3, seed=0)}), tmp_path / "out", min_digits=3)
    assert len(dyed.passes) == 4
    assert decoded(dyed, "w").tolist() == [0, 1, 2]


def test_min_digits_never_removes_a_needed_digit(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"w": randn(BASE + 1, seed=0)})
    assert len(dye(src, tmp_path / "out", min_digits=1).passes) == 3


def test_stale_values_from_a_first_dye_decode_to_its_own_range(tmp_path: Path) -> None:
    n = 10_000
    src = write_checkpoint(tmp_path / "in", {"w": randn(n, seed=0)})
    second = dye(src, tmp_path / "second", index_offset=n)
    first = dye(src, tmp_path / "first", min_digits=len(second.passes) - 1)
    mixed = []
    for old, new in zip(first.passes, second.passes, strict=True):
        w = load_all(old.path)["w"].clone()
        w[: n // 2] = load_all(new.path)["w"][: n // 2]
        mixed.append(w)
    index, valid = decode(mixed)
    assert valid.all()
    assert torch.equal(index, torch.cat([torch.arange(n, n + n // 2), torch.arange(n // 2, n)]))


@pytest.mark.parametrize("sharded", [False, True])
def test_names_shapes_dtypes_shards_and_metadata_are_preserved(tmp_path: Path, sharded: bool) -> None:
    first = {"a": randn(2, 3, seed=0, dtype=torch.bfloat16), "b": randn(4, seed=1, dtype=torch.float16)}
    second = {"c": randn(5, 1, 2, seed=2), "d": randn(3, seed=3).double(), "ids": torch.arange(4)}
    shards = (first, second) if sharded else (first | second,)
    src = write_checkpoint(tmp_path / "in", *shards, metadata={"format": "pt", "note": "keep me"})
    dyed = dye(src, tmp_path / "out")
    assert len(layout(src)) == len(shards)
    for p in dyed.passes:
        assert layout(p.path) == layout(src)


def test_files_without_metadata_stay_without_metadata(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"w": randn(3, seed=0)})
    save_file({"w": randn(3, seed=0)}, src / "model.safetensors")
    assert layout(src)["model.safetensors"][0] is None
    for p in dye(src, tmp_path / "out").passes:
        assert layout(p.path) == layout(src)


def test_index_and_other_files_are_copied_byte_for_byte(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"a": randn(3, seed=0)}, {"b": randn(3, seed=1)})
    (src / "tokenizer.model").write_bytes(bytes(range(256)))
    (src / "sub" / "deep").mkdir(parents=True)
    (src / "sub" / "deep" / "vocab.txt").write_text("hello\n")
    for p in dye(src, tmp_path / "out").passes:
        before, after = files(src), files(p.path)
        assert after.keys() == before.keys()
        assert "model.safetensors.index.json" in before
        for name in before:
            if not name.endswith(".safetensors"):
                assert after[name] == before[name], name


def test_missing_tensor_in_the_index_is_not_repaired(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"a": randn(3, seed=0)}, {"b": randn(3, seed=1), "c": randn(3, seed=2)})
    save_file({"b": randn(3, seed=1)}, src / "model-00002-of-00002.safetensors", {"format": "pt"})
    dyed = dye(src, tmp_path / "out")
    assert list(dyed.sources) == ["a", "b"]
    for p in dyed.passes:
        index = json.loads((p.path / "model.safetensors.index.json").read_text())
        assert "c" in index["weight_map"]
        assert "c" not in load_all(p.path)


def test_non_floating_tensors_are_copied_and_recorded(tmp_path: Path) -> None:
    ids, mask = torch.tensor([5, 0, -7]), torch.tensor([True, False])
    src = write_checkpoint(tmp_path / "in", {"a": randn(2, seed=0), "ids": ids, "mask": mask, "z": randn(2, seed=1)})
    dyed = dye(src, tmp_path / "out")
    assert set(dyed.uncoded) == {"ids", "mask"}
    assert set(dyed.sources) == {"a", "z"}
    assert decoded(dyed, "z").tolist() == [2, 3]
    for p in dyed.passes:
        tensors = load_all(p.path)
        assert tensors["ids"].dtype == torch.int64 and torch.equal(tensors["ids"], ids)
        assert tensors["mask"].dtype == torch.bool and torch.equal(tensors["mask"], mask)


@pytest.mark.parametrize("sharded", [False, True])
def test_identical_tensors_share_one_index_range(tmp_path: Path, sharded: bool) -> None:
    tied = randn(2, 2, seed=0)
    first = {"embed": tied.clone(), "mid": randn(3, seed=1)}
    second = {"lm_head": tied.clone(), "norm": randn(2, seed=2)}
    shards = (first, second) if sharded else (first | second,)
    dyed = dye(write_checkpoint(tmp_path / "in", *shards), tmp_path / "out")
    assert decoded(dyed, "embed").tolist() == decoded(dyed, "lm_head").tolist() == [[0, 1], [2, 3]]
    assert decoded(dyed, "mid").tolist() == [4, 5, 6]
    assert decoded(dyed, "norm").tolist() == [7, 8]
    assert dyed.aliases == {"lm_head": "embed"}
    assert dyed.sources["lm_head"].start == dyed.sources["embed"].start == 0
    assert dyed.n_elements == 9
    for p in dyed.passes:
        tensors = load_all(p.path)
        assert torch.equal(tensors["embed"], tensors["lm_head"])


def test_three_identical_tensors_all_point_at_the_first(tmp_path: Path) -> None:
    w = randn(3, seed=0)
    dyed = dye(write_checkpoint(tmp_path / "in", {n: w.clone() for n in ("c", "a", "b")}), tmp_path / "out")
    assert dyed.aliases == {"b": "a", "c": "a"}
    assert dyed.n_elements == 3


@pytest.mark.parametrize(
    ("a", "b"),
    [
        pytest.param([1.0, 2.0, 3.0], [1.0, 2.0, 3.0000002], id="last-bit"),
        pytest.param([0.0, 1.0], [-0.0, 1.0], id="signed-zero"),
        pytest.param([1.0, 2.0], [[1.0, 2.0]], id="shape"),
    ],
)
def test_almost_identical_tensors_are_not_aliases(tmp_path: Path, a: list[float], b: list[float]) -> None:
    src = write_checkpoint(tmp_path / "in", {"a": torch.tensor(a), "b": torch.tensor(b)})
    dyed = dye(src, tmp_path / "out")
    assert dyed.aliases == {}
    assert dyed.n_elements == 2 * len(a)
    assert not set(decoded(dyed, "a").flatten().tolist()) & set(decoded(dyed, "b").flatten().tolist())


def test_equal_values_in_different_dtypes_are_not_aliases(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"a": torch.ones(3), "b": torch.ones(3, dtype=torch.float16)})
    assert dye(src, tmp_path / "out").aliases == {}


def test_bitwise_identical_nans_are_aliases(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"a": torch.tensor([1.0, torch.nan]), "b": torch.tensor([1.0, torch.nan])})
    assert dye(src, tmp_path / "out").aliases == {"b": "a"}


def test_constant_tensors_are_aliases_too(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"norm1": torch.ones(4), "norm2": torch.ones(4)})
    assert dye(src, tmp_path / "out").aliases == {"norm2": "norm1"}


def test_input_directory_is_unchanged(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"a": randn(3, seed=0)}, {"b": randn(3, seed=1), "ids": torch.arange(3)})
    before = files(src)
    dye(src, tmp_path / "out")
    assert files(src) == before


def test_symlinked_input_gives_an_independent_copy(tmp_path: Path) -> None:
    blobs = write_checkpoint(tmp_path / "blobs", {"w": randn(3, seed=0)})
    before = files(blobs)
    src = tmp_path / "snapshot"
    src.mkdir()
    for blob in blobs.iterdir():
        (src / blob.name).symlink_to(blob)
    dyed = dye(src, tmp_path / "out")
    for p in dyed.passes:
        assert not any(f.is_symlink() for f in p.path.rglob("*"))
        (p.path / "config.json").write_text("changed by a loader")
    assert files(blobs) == before


@pytest.mark.parametrize("out", ["in", "in/dyed"])
def test_output_inside_the_input_is_rejected(tmp_path: Path, out: str) -> None:
    src = write_checkpoint(tmp_path / "in", {"w": randn(3, seed=0)})
    before = files(src)
    with pytest.raises(ValueError, match="inside"):
        dye(src, tmp_path / out)
    assert files(src) == before
    assert not (src / "dyed").exists()


def test_non_empty_output_is_rejected(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"w": randn(3, seed=0)})
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "mine.txt").write_text("precious")
    with pytest.raises(FileExistsError, match="out"):
        dye(src, tmp_path / "out")
    assert files(tmp_path / "out") == {"mine.txt": b"precious"}


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=str)
def test_dtype_too_small_for_the_dye_is_rejected_before_writing(tmp_path: Path, dtype: torch.dtype) -> None:
    src = write_checkpoint(tmp_path / "in", {"fine": randn(3, seed=0)}, {"tiny": randn(3, seed=1, dtype=dtype)})
    with pytest.raises(ValueError, match=r"tiny.*float8"):
        dye(src, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_same_name_in_two_files_is_rejected(tmp_path: Path) -> None:
    src = write_checkpoint(tmp_path / "in", {"w": randn(3, seed=0)})
    save_file({"w": randn(3, seed=1)}, src / "extra.safetensors")
    with pytest.raises(ValueError, match=r"\bw\b"):
        dye(src, tmp_path / "out")


@pytest.mark.parametrize("missing", ["config.json", "model.safetensors"])
def test_incomplete_input_is_rejected(tmp_path: Path, missing: str) -> None:
    src = write_checkpoint(tmp_path / "in", {"w": randn(3, seed=0)})
    (src / missing).unlink()
    with pytest.raises(FileNotFoundError, match=missing.split(".")[-1]):
        dye(src, tmp_path / "out")


@pytest.mark.parametrize("name", ["pytorch_model.bin", "consolidated.00.pth"])
def test_weights_in_other_formats_are_rejected(tmp_path: Path, name: str) -> None:
    src = write_checkpoint(tmp_path / "in", {"w": randn(3, seed=0)})
    torch.save({"w": randn(3, seed=0)}, src / name)
    with pytest.raises(ValueError, match=name):
        dye(src, tmp_path / "out")


@st.composite
def random_shards(draw: st.DrawFn) -> list[Tensors]:
    names = draw(st.lists(st.text("ab.01", min_size=1, max_size=6), min_size=1, max_size=8, unique=True))
    shards: list[Tensors] = [{} for _ in range(draw(st.integers(1, 3)))]
    for seed, name in enumerate(names):
        shape = draw(st.lists(st.integers(1, 6), max_size=3))
        dtype = draw(st.sampled_from([torch.bfloat16, torch.float16, torch.float32]))
        tensor = randn(*shape, seed=seed, dtype=dtype)
        tensor.view(-1)[0] = 10 + seed
        draw(st.sampled_from(shards))[name] = tensor
    return [s for s in shards if s]


@settings(max_examples=40, deadline=None)
@given(shards=random_shards(), offset=st.integers(0, 3 * BASE**2))
def test_random_checkpoints_decode_to_the_expected_numbering(
    tmp_path_factory: pytest.TempPathFactory, shards: list[Tensors], offset: int
) -> None:
    root = tmp_path_factory.mktemp("random")
    src = write_checkpoint(root / "in", *shards)
    dyed = dye(src, root / "out", index_offset=offset)
    tensors = {name: t for shard in shards for name, t in shard.items()}
    start = offset
    for name in sorted(tensors):
        expected = torch.arange(start, start + tensors[name].numel()).reshape(tensors[name].shape)
        assert torch.equal(decoded(dyed, name), expected), name
        start += tensors[name].numel()
    assert dyed.n_elements == start - offset
    assert all(layout(p.path) == layout(src) for p in dyed.passes)


def test_transformers_loads_a_dyed_sharded_checkpoint(tmp_path: Path) -> None:
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        tie_word_embeddings=False,
    )
    src = tmp_path / "in"
    transformers.Qwen3ForCausalLM(config).save_pretrained(src, max_shard_size="4KB")
    assert len(list(src.glob("*.safetensors"))) > 1
    dyed = dye(src, tmp_path / "out")
    for p in dyed.passes:
        loaded = transformers.Qwen3ForCausalLM.from_pretrained(p.path, dtype=torch.float32).state_dict()
        on_disk = load_all(p.path)
        assert loaded.keys() == on_disk.keys()
        assert all(torch.equal(loaded[name], on_disk[name]) for name in on_disk)
