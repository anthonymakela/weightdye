# weightdye

weightdye finds silent weight-loading bugs: weights that end up in the wrong place, or are never loaded, without an error.
It replaces every value in a checkpoint with a code for its position ("dye"), runs your unmodified loader, and reads back
where every element landed.

v0.1 supports PyTorch loaders on CPU and is tested with Hugging Face Transformers.

## Example

This runs on CPU and downloads nothing.

```python
import torch
import weightdye as wd
from transformers import Qwen3Config, Qwen3ForCausalLM

sizes = dict(vocab_size=64, hidden_size=16, intermediate_size=32, head_dim=8)
config = Qwen3Config(**sizes, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
model = Qwen3ForCausalLM(config)
for weight in model.parameters():
    torch.nn.init.normal_(weight)  # avoid identical tensors
model.save_pretrained("tiny-qwen3")

dyed = wd.dye("tiny-qwen3", "dyed")
for p in dyed.passes:
    p.record(Qwen3ForCausalLM.from_pretrained(p.path))
m = dyed.trace()
print(m["model.layers.0.self_attn.q_proj.weight"])
print(m.check())
```

```text
model.layers.0.self_attn.q_proj.weight (rank 0): traced, 256 of 256 elements valid
  [:, :] <- model.layers.0.self_attn.q_proj.weight[:, :]
clean
  buffer without a source: model.rotary_emb.inv_freq (4 elements)
  buffer without a source: model.rotary_emb.original_inv_freq (4 elements)
```

`record` accepts a module or a dict of tensors. To fail a test when something is wrong, call `m.check().raise_if_failed()`.

## Installation

weightdye is not on PyPI yet. From a clone:

```bash
pip install .
```

It needs Python 3.10 or later and depends on `torch`, `safetensors` and `numpy`. The example also needs `transformers`.

## A real bug

[Transformers #48154](https://github.com/huggingface/transformers/issues/48154): some T5 checkpoints, such as
`google/madlad400-3b-mt`, store a decoder embedding and a separate output head, but no shared embedding. Transformers 5.15.1
filled the encoder embedding from the output head. It raised no error, only a warning about a different pair of weights,
and the issue reports that the model then generated repeated nonsense.

[`bugs/transformers_48154.py`](bugs/transformers_48154.py) builds a tiny T5 with the same layout and traces it. This is
`wd.diff(a, b)`, where `a` was traced with 5.15.1 and `b` with 5.27.1:

```text
encoder.embed_tokens.weight (rank 0): 512 of 512 elements differ
  a: [:, :] <- lm_head.weight[:, :]
  b: [:, :] <- decoder.embed_tokens.weight[:, :]
shared.weight (rank 0): 512 of 512 elements differ
  a: [:, :] <- lm_head.weight[:, :]
  b: [:, :] <- decoder.embed_tokens.weight[:, :]
```

The four checks below report `clean` for both versions, because every checkpoint element was loaded somewhere. The bug only
shows when you read the map or compare it with another one.

## The four checks

`m.check()` needs no knowledge of the model. It reports flags for a person to look at, not proven bugs.

| Check | Fails when |
| --- | --- |
| covered | a parameter has elements that came from no checkpoint element |
| conserved | a checkpoint element was loaded nowhere |
| unique | a checkpoint element was loaded more than once on one rank, outside shared storage and identical tensors |
| consistent | two ranks hold slices of a tensor that overlap but are not the same |

Padding is a legitimate failure of `covered`. Exempt it by name, with a reason, which the report then lists:

```python
m.check(exempt={"model.embed_tokens.weight": "vocabulary padded to a multiple of 64"})
```

Some loaders leave checkpoint tensors out on purpose. GPT-2 stores a fixed attention mask that Transformers ignores, for
example. Those fail `conserved` and have their own argument, which takes checkpoint names:

```python
m.check(exempt_conserved={"*.attn.bias": "causal mask, rebuilt by the model"})
```

Buffers without a source, such as rotary frequencies computed at load time, are listed but never fail.

## Comparing two maps

`wd.diff(a, b)` returns every loaded tensor whose elements come from different places. Use it to compare two versions of a
loader, or two loaders. If their names differ, pass a translation as the third argument. Maps can be pickled, so each one
can be traced in its own environment.

## What it cannot detect

- **Complete but wrong mappings.** Swapping Q and K, swapping two layers, transposing a square matrix, or loading each
  other's shards on two ranks passes all four checks. Read the map, or use `diff` with a loader you trust.
- **Mix-ups between identical tensors.** Tensors that are bitwise identical in the checkpoint get the same dye. Swapping them
  is invisible, and so is leaving one out of the model. Randomise a fresh model before you trace it.
- **What happened to changed values.** If a loader scales, averages, merges or quantises weights, the result has no
  source. The tensor is flagged, but weightdye cannot say which tensors went into it or whether the change was right.
- **Integer and boolean tensors.** They are copied unchanged and not traced.
- **Anything after loading.** weightdye says where weights are, not whether the model uses them correctly.
- **Code paths that depend on the values.** A loader that inspects weights sees dye instead of the real ones.

## Limits of v0.1

- vLLM, GPUs and real multi-process loading are untested. Ranks are supported, but have only been simulated.
- Checkpoints must be safetensors files next to a `config.json`. Directories that also hold `.bin`, `.pt` or similar files
  are rejected.
- Every pass is a full copy of the checkpoint on disk and a full load. A model with 7 billion parameters needs six. All
  recorded copies are kept in memory, so use a tiny model with the same architecture where you can.
- `diff` compares one loaded tensor with one other. It cannot yet match separate q, k and v with a fused tensor.
- A tensor that needs more than 16 slices to describe is printed as `permuted`, with its sources and element counts.

## Development

```bash
uv venv && uv pip install -e ".[dev]"
```

```bash
pytest -q -m "not engine"
```

## Licence

[MIT](LICENSE)
