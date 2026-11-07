# Quickstart

Six commands from `git clone` to a model loaded in Ollama. All local, no cloud, no spend. About 10
minutes end to end — most of it is one git clone of llama.cpp.

**Expectation setting:** the model you produce will output gibberish. It's a 53M-param MoE trained
for 100 steps on random tokens. The point is to prove the pipeline works on your machine, not to
produce a usable model — for that, see [WALKTHROUGH.md](WALKTHROUGH.md).

## Prerequisites

- Python 3.14, [`uv`](https://docs.astral.sh/uv/), `pnpm`, `git`, `ollama`
- About 1 GB of free disk space

## Go

```bash
git clone https://github.com/mjpitz/pumice.git && cd pumice
uv sync

# 1. Train (100 steps of synthetic data — ~10s on CPU/MPS)
uv run pumice train \
  --size tiny --total-steps 100 --batch 2 --seq 64 \
  --synthetic --save-every 100 --checkpoint-dir .tmp/ckpt

# 2. Export to HuggingFace format
uv run pumice export --size tiny \
  --checkpoint-dir .tmp/ckpt --output-dir .tmp/pretrained

# 3. Install the llama.cpp conversion tool (one-time, ~100 MB shallow clone)
uv run pumice gguf-setup --prefix .tmp/.llamacpp --no-build

# 4. Convert HF → GGUF (BF16, no quantization; Ollama accepts it natively)
uv run pumice gguf \
  --input .tmp/pretrained --output .tmp/pumice-tiny.gguf \
  --llamacpp .tmp/.llamacpp

# 5. Load into Ollama
uv run pumice ollama \
  --gguf "$(pwd)/.tmp/pumice-tiny.gguf" \
  --name pumice-tiny --ctx 1024

# 6. Run it
ollama run pumice-tiny
```

Prompt it with anything. It will stream back tokens in dozens of languages at random — that's the
untrained MoE routing to whichever experts it happens to prefer. Press `Ctrl-D` to exit.

## Cleanup

```bash
ollama rm pumice-tiny
rm -rf .tmp
```

## What next

- **A real model** (coherent text, proper training): follow [WALKTHROUGH.md](WALKTHROUGH.md). Same
  commands, different scale: `--size 1.7B` on 8×H100, 10B tokens of FineWeb-Edu, ~$80–150 on RunPod.
- **Hacking on pumice itself:** [DEVELOPMENT.md](DEVELOPMENT.md).
- **Why we chose this architecture:** [docs/plans/000-kickoff.md](docs/plans/000-kickoff.md).
