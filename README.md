# pumice

**Build the model, don't just rent the API.**

A pretraining toolkit for Gemma-4-shaped Mixture-of-Experts language models: data pipeline,
architecture, training loop, checkpointing, GGUF export, and local deployment via Ollama. All
auditable, nothing behind a login.

This started as a personal learning project: understanding what goes into building a language model
from scratch rather than just calling an API. If you want to follow the same path, the [plan
docs][plans] capture the reasoning behind each decision as it was worked through, not just the final
answer.

---

## What you'll build

A Mixture-of-Experts model with the Gemma 4 architecture (RMSNorm, GQA, sliding-window + full
attention interleave, per-layer embeddings, top-k MoE routing), trained on [FineWeb-Edu][fineweb]
with Google's 262k-vocab [Gemma 4 tokenizer][tokenizer], and exported to a GGUF file loadable in
Ollama or `llama.cpp`.

---

## Quick start

Six commands from clone to a model loaded in Ollama. All local, no cloud. See the
[quickstart][quickstart] for the walk-through.

```bash
git clone https://github.com/mjpitz/pumice.git && cd pumice
uv sync

uv run pumice train --size tiny --total-steps 100 --synthetic \
  --save-every 100 --checkpoint-dir .tmp/ckpt
uv run pumice export --size tiny --checkpoint-dir .tmp/ckpt --output-dir .tmp/pretrained
uv run pumice gguf-setup --prefix .tmp/.llamacpp --no-build
uv run pumice gguf --input .tmp/pretrained --output .tmp/pumice-tiny.gguf \
  --llamacpp .tmp/.llamacpp
uv run pumice ollama --gguf "$(pwd)/.tmp/pumice-tiny.gguf" --name pumice-tiny --ctx 1024

ollama run pumice-tiny
```

For a model trained on real data and real hardware, see the [walkthrough][walkthrough].

---

## Presets

| preset | total | active | ratio | realistic hardware                           |
| ------ | ----- | ------ | ----- | -------------------------------------------- |
| `tiny` | 53M   | 52M    | 99%   | CI smoke, any laptop                         |
| `150m` | 162M  | 138M   | 85%   | a few hours on an M2 Max or similar          |
| `700m` | 665M  | 240M   | 36%   | overnight on a laptop GPU                    |
| `2b`   | 1.69B | 0.56B  | 33%   | single 8×H100 node, ~$80–$150 on RunPod spot |
| `16b`  | 16.5B | 3.6B   | 22%   | multi-node training                          |
| `32b`  | 32.3B | 6.8B   | 21%   | tracks `google/gemma-4-26B-A4B` shape        |

All six are valid Gemma-4 `Gemma4ForCausalLM` configs. `active` = non-routed params +
(`top_k / num_experts`) × routed params, per the Mixtral convention.

---

## CLI

```
pumice profile      # instantiate a preset, run one forward+backward pass
pumice data         # stream + tokenize + pack a few FineWeb-Edu blocks
pumice train        # pretraining loop (single-GPU or torchrun DDP)
pumice estimate     # project cost of a training run before spending
pumice export       # training checkpoint → HuggingFace pretrained/ directory
pumice gguf-setup   # install llama.cpp at a pinned version
pumice gguf         # convert pretrained/ → GGUF (optionally quantized)
pumice ollama       # side-load a GGUF into Ollama
```

Both `--remote s3://bucket/prefix` and `--remote hf://user/repo` offload checkpoints off-node so
training survives spot-instance preemption. The training loop installs a SIGTERM handler that
finishes the current step, saves a checkpoint, and exits cleanly within RunPod's 30 s grace window.

---

## Architecture

| aspect               | choice                                                             |
| -------------------- | ------------------------------------------------------------------ |
| Model family         | Google Gemma 4 (`transformers.Gemma4ForCausalLM`, no custom arch)  |
| Tokenizer            | `google/gemma-4-E2B` (SentencePiece, 262k vocab, byte-fallback)    |
| Attention            | Grouped-query + alternating sliding-window / full-attention layers |
| Positional encoding  | p-RoPE on global layers, standard RoPE on sliding                  |
| Normalization        | RMSNorm with pre- and post-feedforward norms                       |
| MoE routing          | Top-k softmax router per layer, switch-transformer aux loss        |
| Per-layer embeddings | Enabled, with configurable `hidden_size_per_layer_input`           |
| Checkpoint format    | Safetensors weights + `training_state.pt` sidecar, atomic writes   |
| Data corpus          | `HuggingFaceFW/fineweb-edu` (1.3T tokens, Apache 2.0)              |
| Export target        | GGUF via `llama.cpp` master (Gemma 4 support)                      |
| Inference            | Ollama, `llama-cli`, or stock `transformers.from_pretrained`       |

Full design rationale for every component lives in the [plan docs][plans]; start with the [strategic
kickoff][kickoff] for the overview.

---

## Documentation

| Doc                           | Audience                                                  |
| ----------------------------- | --------------------------------------------------------- |
| [QUICKSTART.md][quickstart]   | Just want to see the pipeline work — six commands, 10 min |
| [WALKTHROUGH.md][walkthrough] | Want to pretrain a model for real — seven-phase guide     |
| [DEVELOPMENT.md][development] | Hacking on pumice itself — dev loop + test coverage       |
| [docs/plans/][plans]          | Why we made each decision — per-plan rationale + findings |
| [docs/designs/][designs]      | Original architectural proposal (historical)              |

---

## Status

Everything that doesn't require a cloud budget is complete and tested. 65 tests cover config, data
pipeline, training loop, checkpointing, DDP + SIGTERM, cost estimator, export, GGUF conversion, and
Ollama install. The full `tiny` pipeline has been run end-to-end on an M2 Max. The `2b`-and-above
cloud training path has been implemented but not yet executed; the budget gate and next steps are in
the [cloud training runbook][cloud-plan].

```bash
uv run pytest -q    # 65 passed
```

---

## Requirements

- Python 3.14+, [`uv`][uv]
- `pnpm` + Node (for the prettier/husky pre-commit chain)
- `git`, `ollama` (for the quickstart)
- For cloud training: Linux + CUDA; a RunPod/Lambda/AWS account

---

## License

Apache 2.0. Pumice uses Gemma 4 architecture + tokenizer (Apache 2.0, Google) and FineWeb-Edu
(Apache 2.0, HuggingFace). All components in the pipeline are open-source and auditable; no
component requires a login, licence click-through, or paid API.

[fineweb]: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
[tokenizer]: https://huggingface.co/google/gemma-4-E2B
[uv]: https://docs.astral.sh/uv/
[quickstart]: QUICKSTART.md
[walkthrough]: WALKTHROUGH.md
[development]: DEVELOPMENT.md
[plans]: docs/plans/
[designs]: docs/designs/
[kickoff]: docs/plans/000-kickoff.md
[cloud-plan]: docs/plans/008-cloud-training.md
