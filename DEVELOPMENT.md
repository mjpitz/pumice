# Development

Local dev loop for pumice. Everything in this doc runs on a laptop in minutes, for free. If you want
to actually produce a model, see [WALKTHROUGH.md](WALKTHROUGH.md).

## Setup (once)

```bash
git clone https://github.com/mjpitz/pumice.git && cd pumice
uv sync                   # Python 3.14, torch, transformers, etc.
pnpm install              # prettier + husky pre-commit
uv run pytest -q          # 60 tests should pass
```

## The loop

```bash
# Make your change, then:
uv run pytest tests/test_<module>.py      # tests for the thing you touched
uv run pumice <subcommand> --size tiny    # end-to-end smoke
uv run ruff format . && uv run ruff check .
```

Pre-commit runs prettier + ruff automatically on `git commit`.

## Per-subsystem smokes

The `tiny` preset (53M params, 2 layers, 4 experts) runs forward+backward in seconds on CPU/MPS. Use
it as the universal smoke config.

```bash
pumice profile --size tiny                                 # 1-step forward+backward, prints params + timings
pumice data --max-blocks 2 --shuffle-buffer 10             # streams FineWeb-Edu, packs 2 blocks (~30s cold)
pumice train --size tiny --total-steps 5 --synthetic       # 5-step training on random tokens (no network)
pumice train --size tiny --total-steps 5 --save-every 2 \  # same, with checkpointing
             --checkpoint-dir /tmp/dev-ckpt --synthetic
pumice export --size tiny --checkpoint-dir /tmp/dev-ckpt \ # export to HF format (needs a checkpoint)
              --output-dir /tmp/dev-pretrained --skip-tokenizer
pumice estimate --tokens 1e9 --tps 5000 --rate 18.00       # pure math, instant
```

## Testing distributed + preemption locally

Both run on macOS/Linux CPU via gloo; no CUDA needed.

```bash
# DDP smoke (2 ranks, 3 steps):
uv run pytest tests/test_distributed.py::test_ddp_two_ranks_tiny_run -v

# SIGTERM handler smoke (spawns, kills, checks for saved checkpoint):
uv run pytest tests/test_distributed.py::test_sigterm_saves_checkpoint_and_exits_cleanly -v

# Run DDP directly (useful if you're debugging the loop):
MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 GLOO_SOCKET_IFNAME=lo0 \
  torchrun --nproc_per_node=2 --standalone \
  -m pumice.train --size tiny --total-steps 3 --batch 1 --seq 32 --synthetic \
  --save-every 0 --checkpoint-dir /tmp/dev-ddp
```

## File layout

```
src/pumice/
├── __init__.py       # CLI dispatch (subcommand → module.main)
├── config.py         # presets (tiny/150m/700m/2b/16b/32b), count_params, load_tokenizer
├── profile.py        # pumice profile — forward+backward timing
├── data.py           # pumice data — FineWeb-Edu stream + pack
├── train.py          # pumice train — loop + DDP + SIGTERM + aux loss
├── checkpoint.py     # atomic save/resume + remote_sync hook
├── sync.py           # S3Sync, HfHubSync, URI → backend
├── estimate.py       # pumice estimate — cost projection
├── export.py         # pumice export — checkpoint → HF pretrained/ dir
├── gguf.py           # pumice gguf — HF → GGUF via llama.cpp
├── gguf_setup.py     # pumice gguf-setup — clone + build llama.cpp
└── ollama.py         # pumice ollama — Modelfile + ollama create

tests/                # one test_<module>.py per src module
docs/
├── designs/          # original architecture proposal (historical)
└── plans/            # per-plan implementation docs with resolved findings
```

## Adding a new subcommand

1. Write `src/pumice/<thing>.py` with a `main()` that uses argparse.
2. Add a `sub.add_parser("<thing>", help="...")` and dispatch branch in
   [src/pumice/\_\_init\_\_.py](src/pumice/__init__.py).
3. Add `tests/test_<thing>.py` with mocked subprocess for any shell-outs.

## What the tests cover

| File                  | What it exercises                                                   |
| --------------------- | ------------------------------------------------------------------- |
| `test_config.py`      | preset invariants + param counts within range                       |
| `test_tokenizer.py`   | Gemma 4 tokenizer round-trip (UTF-8 incl. emoji, non-Latin)         |
| `test_profile.py`     | tiny-preset end-to-end forward+backward                             |
| `test_data.py`        | pack_tokens math + batched tokenize                                 |
| `test_checkpoint.py`  | save/resume/prune/RNG/dataloader cursor + remote_sync + LocalMirror |
| `test_train.py`       | param groups, LR schedule, aux collector, tiny end-to-end + resume  |
| `test_distributed.py` | 2-rank DDP smoke + SIGTERM graceful save                            |
| `test_estimate.py`    | cost math + input validation                                        |
| `test_export.py`      | export → `from_pretrained` round-trip + tied-weight preservation    |
| `test_gguf.py`        | converter/quantize command shape (mocked subprocess)                |
| `test_gguf_setup.py`  | idempotent clone + make + CUDA flag                                 |
| `test_ollama.py`      | Modelfile generation + `ollama create` shell-out                    |

Run just one:

```bash
uv run pytest tests/test_train.py -v                     # whole file
uv run pytest tests/test_train.py::test_scheduler_warmup_then_cosine -v  # one test
```

## Code style

- `line-length = 100`, ruff with `E F I UP B SIM` rules (see [pyproject.toml](pyproject.toml)).
- Docstrings: short, one-line preferred; multi-line only when the WHY is non-obvious.
- No comments that restate the code. Comments explain reasons, not actions.
- Tests use mocked `subprocess.run` for anything that would shell out to external tools.

## Working with plan docs

Each `docs/plans/0NN-*.md` has the same shape:

- **Scope / What landed in-repo** — what the code does
- **Resolved findings** — things we learned while implementing that weren't obvious from the spec
  (this is where the gold is)
- **Known unknowns** / **Deferred** — what the operator should watch for

If you make a change that invalidates a resolved finding, update the plan doc in the same PR.
Resolved findings are the project's institutional memory; they're what keeps the next session from
re-discovering the same gotcha.
