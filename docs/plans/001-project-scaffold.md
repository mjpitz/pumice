# 001 — Project Scaffold

Parent: [000-kickoff.md](000-kickoff.md)

## Goal

Make `uv sync` + `pnpm prettier:check` + `uv run ruff check` + `.husky/pre-commit` all pass on a
fresh clone, with every runtime dependency pumice needs declared. No model code yet — this plan is
purely project-infra so every downstream plan can assume a working baseline.

## Context

The repo was initialised with `uv init` + `husky` + `prettier` but has several loose ends:

- [pyproject.toml](../../pyproject.toml) declares **zero** runtime dependencies.
- [package.json:10-11](../../package.json#L10-L11) references `uv format` and `uv check` — neither
  is a real uv subcommand, so `.husky/pre-commit` fails as soon as the venv exists.
- [.python-version](../../.python-version) pins `3.14`. torch wheel coverage for 3.14 is thin
  (verify before committing; fall back to 3.12 if any required wheel is missing).
- No linter config exists.
- No `tests/` directory.

## Changes

### Python toolchain

Verify first, then pick a version:

```bash
uv python list | grep -E '3\.(12|13|14)'
# then, inside a scratch venv:
uv pip install --dry-run torch transformers datasets accelerate safetensors sentencepiece
```

- If all wheels resolve on 3.14 → keep [.python-version](../../.python-version).
- If any package forces a sdist build or is missing → change pin to `3.12`.

### `pyproject.toml`

Add:

```toml
dependencies = [
    "torch>=2.6",
    "transformers>=4.56",          # verify this is the first version with Gemma4ForCausalLM
    "tokenizers>=0.20",
    "datasets>=2.20",
    "accelerate>=0.34",
    "safetensors>=0.4",
    "sentencepiece>=0.2",
]

[dependency-groups]
dev = [
    "ruff>=0.7",
    "pytest>=8",
    "pytest-xdist>=3",
]

[tool.ruff]
line-length = 100
target-version = "py312"  # or py314 depending on the python choice above

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "SIM"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

**Known unknown:** the minimum `transformers` version that shipped `Gemma4ForCausalLM`. Resolve by
checking `pip index versions transformers` and the Gemma 4 release note (April 2026). Pin to the
first release that includes it; do not use `>=` without a verified floor — HF has changed the API
across minor versions.

### `package.json`

Replace [package.json:10-11](../../package.json#L10-L11):

```json
"python:format": "uv run ruff format .",
"python:check": "uv run ruff check ."
```

### `.husky/pre-commit`

No change needed if the script renames above land — it already calls `pnpm python:check`.

### Repo layout

Create:

- `tests/` with `__init__.py` and a placeholder `test_sanity.py` that asserts `import pumice`.
- `.gitignore` additions: `dist/`, `*.egg-info/`, `.pytest_cache/`, `checkpoints/`, `wandb/`.

## Verification

```bash
# From a fresh clone:
rm -rf .venv node_modules
uv sync
pnpm install
uv run pytest -q              # placeholder test passes
uv run ruff check .           # clean
uv run ruff format --check .  # clean
pnpm prettier:check            # clean
echo "scratch" >> README.md && git add README.md && git commit -m "scratch"  # hook passes
git reset --hard HEAD~1       # undo the scratch commit
```

All six commands exit 0.

## Out of scope

- Any `pumice` module code beyond the stub (that's plan 002+).
- CI config (GitHub Actions / etc.) — defer until after plan 004 lands locally.
- Pre-commit hook additions beyond what already exists.
