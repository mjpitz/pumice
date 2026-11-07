"""Install llama.cpp at a pinned version for use by `pumice gguf`.

Idempotent: if `convert_hf_to_gguf.py` already exists at the target prefix, the
clone is skipped. Requires `git`, `make`, a C++ toolchain, and `pip`. Optionally
builds with CUDA if `--cuda` is passed.
"""

import os
import subprocess
from pathlib import Path

_DEFAULT_REPO = "https://github.com/ggml-org/llama.cpp"
_DEFAULT_PIN = "b8637"


def install(
    prefix: str | Path,
    pin: str = _DEFAULT_PIN,
    repo: str = _DEFAULT_REPO,
    cuda: bool = False,
    force: bool = False,
) -> Path:
    """Clone + build llama.cpp at `prefix` pinned to `pin`. Returns prefix path."""
    root = Path(prefix).expanduser().resolve()
    sentinel = root / "convert_hf_to_gguf.py"

    if sentinel.exists() and not force:
        print(f"llama.cpp already installed at {root} (pass --force to reinstall)")
        return root

    if root.exists() and force:
        import shutil

        shutil.rmtree(root)

    root.parent.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        ["git", "clone", "--depth", "1", "--branch", pin, repo, str(root)],
        check=True,
    )

    make_env = {**os.environ}
    make_cmd = ["make", "-j"]
    if cuda:
        make_cmd.append("GGML_CUDA=1")
    subprocess.run(make_cmd, cwd=root, env=make_env, check=True)

    requirements = root / "requirements.txt"
    if requirements.exists():
        subprocess.run(["pip", "install", "-r", str(requirements)], check=True)

    print(f"Installed llama.cpp at {root}. Set LLAMACPP_HOME={root} or pass --llamacpp.")
    return root


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="pumice.gguf_setup")
    parser.add_argument(
        "--prefix",
        default="./.llamacpp",
        help="where to clone llama.cpp (default ./.llamacpp)",
    )
    parser.add_argument(
        "--pin", default=_DEFAULT_PIN, help=f"git tag/branch (default {_DEFAULT_PIN})"
    )
    parser.add_argument("--repo", default=_DEFAULT_REPO, help="git remote URL")
    parser.add_argument("--cuda", action="store_true", help="build with CUDA support (GGML_CUDA=1)")
    parser.add_argument(
        "--force",
        action="store_true",
        help="rm -rf prefix and reinstall even if already present",
    )
    args = parser.parse_args()

    install(prefix=args.prefix, pin=args.pin, repo=args.repo, cuda=args.cuda, force=args.force)


if __name__ == "__main__":
    main()
