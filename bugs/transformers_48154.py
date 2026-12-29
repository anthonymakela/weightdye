"""Trace the embeddings of a tiny T5 affected by Transformers #48154."""

import json
import tempfile
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file

import weightdye as wd

EMBEDDINGS = ("shared.weight", "encoder.embed_tokens.weight", "decoder.embed_tokens.weight", "lm_head.weight")
ABSENT = ("shared.weight", "encoder.embed_tokens.weight")


def write_checkpoint(root: Path) -> Path:
    config = transformers.T5Config(
        vocab_size=32,
        d_model=16,
        d_kv=8,
        d_ff=24,
        num_layers=1,
        num_heads=2,
        decoder_start_token_id=0,
    )
    names = transformers.T5ForConditionalGeneration(config).state_dict()
    generator = torch.Generator().manual_seed(0)
    tensors = {n: torch.randn(t.shape, generator=generator) for n, t in names.items() if n not in ABSENT}
    root.mkdir()
    config.architectures = ["T5ForConditionalGeneration"]
    config.save_pretrained(root)
    # T5Config rewrites this flag, so set it in the saved file
    path = root / "config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"tie_word_embeddings": False}, indent=2))
    save_file(tensors, root / "model.safetensors", {"format": "pt"})
    return root


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src = write_checkpoint(Path(tmp) / "in")
        dyed = wd.dye(src, Path(tmp) / "out")
        for p in dyed.passes:
            torch.manual_seed(0)
            model = transformers.T5ForConditionalGeneration.from_pretrained(p.path, dtype=torch.float32)
            p.record(model)
        traced = dyed.trace()
        saved = json.loads((src / "config.json").read_text())["tie_word_embeddings"]
        stored = [n for n in EMBEDDINGS if n in dyed.sources]

    print(f"transformers {transformers.__version__}, torch {torch.__version__}")
    print(f"tie_word_embeddings: {saved} in config.json, {model.config.tie_word_embeddings} after loading")
    print(f"embeddings in the checkpoint: {', '.join(stored)}\n")
    for name in EMBEDDINGS:
        print(traced[name] if (0, name) in traced else f"{name}: not a parameter of the loaded model")
    print(f"\n{traced.check()}")


if __name__ == "__main__":
    main()
