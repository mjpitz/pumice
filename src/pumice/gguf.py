"""Convert an HF-format checkpoint to GGUF, optionally quantizing in one call.

Discovers the llama.cpp install via --llamacpp or the LLAMACPP_HOME env var.
Shells out to `convert_hf_to_gguf.py` and (if --quantize is passed)
`llama-quantize`. Requires the operator to have run `pumice gguf-setup`
(or installed llama.cpp themselves).
"""

import os
import subprocess
from pathlib import Path


def _resolve_llamacpp(llamacpp: str | Path | None) -> Path:
    candidate = llamacpp or os.environ.get("LLAMACPP_HOME")
    if not candidate:
        raise RuntimeError(
            "llama.cpp location unknown — pass --llamacpp PATH or set LLAMACPP_HOME. "
            "Run `pumice gguf-setup` to install at a known path."
        )
    root = Path(candidate).expanduser().resolve()
    if not (root / "convert_hf_to_gguf.py").exists():
        raise RuntimeError(f"convert_hf_to_gguf.py not found under {root}")
    return root


def _find_quantize_binary(llamacpp_root: Path) -> Path:
    # Different llama.cpp release versions place the binary at different paths.
    candidates = [
        llamacpp_root / "build" / "bin" / "llama-quantize",
        llamacpp_root / "llama-quantize",
    ]
    for c in candidates:
        if c.exists() and os.access(c, os.X_OK):
            return c
    raise RuntimeError(
        f"llama-quantize binary not found under {llamacpp_root} — did the build step fail?"
    )


def convert(
    input_dir: str | Path,
    output_path: str | Path,
    outtype: str = "bf16",
    llamacpp: str | Path | None = None,
) -> Path:
    """Run `convert_hf_to_gguf.py` on an HF-format pretrained directory."""
    input_dir = Path(input_dir).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    root = _resolve_llamacpp(llamacpp)
    cmd = [
        "python",
        str(root / "convert_hf_to_gguf.py"),
        str(input_dir),
        "--outfile",
        str(output_path),
        "--outtype",
        outtype,
    ]
    subprocess.run(cmd, check=True)
    return output_path


def quantize(
    input_path: str | Path,
    output_path: str | Path,
    level: str = "Q4_K_M",
    llamacpp: str | Path | None = None,
) -> Path:
    """Run `llama-quantize` on a BF16 or FP16 GGUF to produce a quantized GGUF."""
    input_path = Path(input_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    root = _resolve_llamacpp(llamacpp)
    binary = _find_quantize_binary(root)
    cmd = [str(binary), str(input_path), str(output_path), level]
    subprocess.run(cmd, check=True)
    return output_path


def convert_and_quantize(
    input_dir: str | Path,
    output_path: str | Path,
    quant_level: str = "Q4_K_M",
    intermediate_outtype: str = "bf16",
    llamacpp: str | Path | None = None,
    keep_intermediate: bool = False,
) -> Path:
    """One-shot: HF pretrained dir → intermediate BF16 GGUF → quantized GGUF.

    The intermediate file is written next to the final output with a `.bf16.gguf`
    suffix and removed after quantization unless `keep_intermediate=True`.
    """
    output_path = Path(output_path).expanduser().resolve()
    intermediate = output_path.with_name(output_path.stem + ".bf16.gguf")

    convert(input_dir, intermediate, outtype=intermediate_outtype, llamacpp=llamacpp)
    try:
        quantize(intermediate, output_path, level=quant_level, llamacpp=llamacpp)
    finally:
        if not keep_intermediate and intermediate.exists():
            intermediate.unlink()
    return output_path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="pumice.gguf")
    parser.add_argument("--input", required=True, help="HF-format pretrained/ directory")
    parser.add_argument("--output", required=True, help="output GGUF path")
    parser.add_argument(
        "--quantize",
        default=None,
        help="quantize level (e.g. Q4_K_M, Q5_K_M, Q8_0); omit for plain BF16 GGUF",
    )
    parser.add_argument(
        "--outtype",
        default="bf16",
        help="intermediate / direct GGUF dtype when not quantizing (default bf16)",
    )
    parser.add_argument(
        "--llamacpp",
        default=None,
        help="path to llama.cpp install (defaults to $LLAMACPP_HOME)",
    )
    parser.add_argument(
        "--keep-intermediate",
        action="store_true",
        help="when --quantize is set, keep the intermediate BF16 GGUF file",
    )
    args = parser.parse_args()

    if args.quantize:
        out = convert_and_quantize(
            input_dir=args.input,
            output_path=args.output,
            quant_level=args.quantize,
            intermediate_outtype=args.outtype,
            llamacpp=args.llamacpp,
            keep_intermediate=args.keep_intermediate,
        )
    else:
        out = convert(
            input_dir=args.input,
            output_path=args.output,
            outtype=args.outtype,
            llamacpp=args.llamacpp,
        )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
