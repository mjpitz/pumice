"""Side-load a GGUF into Ollama.

Writes a Modelfile pointing at the given GGUF path, then runs `ollama create`.
The default template is a bare pass-through — fine for base-model generation;
for an instruction/chat model swap in the proper Gemma 4 chat template.
"""

import subprocess
import tempfile
from pathlib import Path

_DEFAULT_TEMPLATE = "{{ .Prompt }}"


def build_modelfile(
    gguf_path: str | Path,
    num_ctx: int = 32768,
    template: str = _DEFAULT_TEMPLATE,
    extra_parameters: dict[str, str | int | float] | None = None,
) -> str:
    lines = [f"FROM {gguf_path}"]
    lines.append(f"PARAMETER num_ctx {num_ctx}")
    for k, v in (extra_parameters or {}).items():
        lines.append(f"PARAMETER {k} {v}")
    # Ollama expects TEMPLATE on a single line with triple-quote wrapping for
    # multi-line templates; a single-liner just uses double quotes.
    escaped = template.replace('"', '\\"')
    lines.append(f'TEMPLATE "{escaped}"')
    return "\n".join(lines) + "\n"


def install(
    gguf_path: str | Path,
    name: str,
    num_ctx: int = 32768,
    template: str = _DEFAULT_TEMPLATE,
    extra_parameters: dict[str, str | int | float] | None = None,
) -> None:
    """Materialise a Modelfile and run `ollama create <name> -f <modelfile>`.

    Requires `ollama` in PATH.
    """
    gguf = Path(gguf_path).resolve()
    if not gguf.exists():
        raise FileNotFoundError(f"GGUF not found: {gguf}")

    body = build_modelfile(
        gguf, num_ctx=num_ctx, template=template, extra_parameters=extra_parameters
    )

    with tempfile.NamedTemporaryFile(
        mode="w", prefix="pumice-", suffix=".Modelfile", delete=False
    ) as f:
        f.write(body)
        modelfile = f.name

    try:
        subprocess.run(["ollama", "create", name, "-f", modelfile], check=True)
    finally:
        Path(modelfile).unlink(missing_ok=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="pumice.ollama")
    parser.add_argument("--gguf", required=True, help="path to the GGUF file to install")
    parser.add_argument("--name", required=True, help="Ollama model name (e.g. pumice-1.7b)")
    parser.add_argument("--ctx", type=int, default=32768, help="num_ctx parameter")
    parser.add_argument(
        "--template",
        default=_DEFAULT_TEMPLATE,
        help="Ollama TEMPLATE string (default is a bare {{ .Prompt }})",
    )
    args = parser.parse_args()
    install(args.gguf, name=args.name, num_ctx=args.ctx, template=args.template)
    print(f"Installed {args.name} — try: ollama run {args.name}")


if __name__ == "__main__":
    main()
