from pathlib import Path

from transformers import Gemma4ForCausalLM

from pumice.checkpoint import CheckpointManager
from pumice.config import build_config, load_tokenizer


def export_pretrained(
    size: str,
    checkpoint_dir: str,
    output_dir: str,
    include_tokenizer: bool = True,
) -> Path:
    """Materialise an HF-format `pretrained/` directory from a training checkpoint.

    The output directory is the input that `llama.cpp`'s `convert_hf_to_gguf.py`
    (and anything else that accepts a stock HuggingFace model checkpoint) expects:
    `config.json`, `model.safetensors`, `generation_config.json`, and — when the
    tokenizer is included — the full Gemma 4 tokenizer file set.

    Returns the output directory as a Path.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    config = build_config(size)
    model = Gemma4ForCausalLM(config)

    cp = CheckpointManager(checkpoint_dir)
    step = cp.resume_latest(model)
    if step == 0:
        raise RuntimeError(
            f"no checkpoint found in {checkpoint_dir!r} — nothing to export"
        )

    model.save_pretrained(output)
    if include_tokenizer:
        load_tokenizer().save_pretrained(output)
    return output


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="pumice.export")
    parser.add_argument("--size", required=True, choices=["tiny", "1.7B", "16B", "32B"])
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--skip-tokenizer",
        action="store_true",
        help="omit tokenizer files (useful if downstream is injecting a custom one)",
    )
    args = parser.parse_args()

    out = export_pretrained(
        size=args.size,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        include_tokenizer=not args.skip_tokenizer,
    )
    print(f"Exported to {out}")
    print()
    print("Next steps (see docs/plans/009-export-and-ollama.md for the full runbook):")
    print(f"  python convert_hf_to_gguf.py {out} --outfile model-bf16.gguf --outtype bf16")
    print("  ./llama-quantize model-bf16.gguf model-q4_k_m.gguf Q4_K_M")
    print("  ollama create pumice-1.7b -f Modelfile")


if __name__ == "__main__":
    main()
