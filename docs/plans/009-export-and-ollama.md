# 009 — Export and Ollama

Parent: [000-kickoff.md](000-kickoff.md) Depends on:
[006-checkpoint-manager.md](006-checkpoint-manager.md),
[008-cloud-training.md](008-cloud-training.md)

**Status:** the HF-format export code is landed and round-trip tested. The llama.cpp → GGUF → Ollama
leg is a documented runbook — nothing to verify locally without a trained checkpoint and an
installed llama.cpp toolchain.

## What landed in-repo

- [src/pumice/export.py](../../src/pumice/export.py) —
  `export_pretrained(size, checkpoint_dir, output_dir, include_tokenizer=True)` loads the latest
  training checkpoint, instantiates `Gemma4ForCausalLM`, saves HF format + Gemma 4 tokenizer files.
- [src/pumice/gguf_setup.py](../../src/pumice/gguf_setup.py) — `pumice gguf-setup` clones and builds
  llama.cpp at a pinned version. Idempotent; honours `--cuda` for GPU builds.
- [src/pumice/gguf.py](../../src/pumice/gguf.py) — `pumice gguf` runs `convert_hf_to_gguf.py` and
  (optionally) `llama-quantize` in a single command, using the llama.cpp install discovered via
  `--llamacpp` or `LLAMACPP_HOME`.
- [src/pumice/ollama.py](../../src/pumice/ollama.py) — `pumice ollama` writes a Modelfile and shells
  `ollama create`. Handles num_ctx, template escaping, and arbitrary extra parameters.
- [tests/test_export.py](../../tests/test_export.py),
  [tests/test_gguf.py](../../tests/test_gguf.py),
  [tests/test_gguf_setup.py](../../tests/test_gguf_setup.py),
  [tests/test_ollama.py](../../tests/test_ollama.py) — round-trip export test + command-shape tests
  (mocked subprocess) for the three new modules.

## Resolved findings (from implementation)

- **The export round-trip through HF actually works** — a tiny-preset checkpoint saved by
  `CheckpointManager`, exported via `export_pretrained`, and reloaded via
  `Gemma4ForCausalLM.from_pretrained(...)` returns a model whose `embed_tokens.weight` matches the
  source and whose `lm_head.weight` is the tied alias. This de-risks the single biggest unknown of
  the original plan ("does `model.save_pretrained` + `from_pretrained` survive our custom
  `Gemma4TextConfig` shape?") without needing a trained checkpoint.
- **Tied weights survive the save→load→save chain.** `save_pretrained` records
  `tie_word_embeddings=True` in config.json and drops the duplicate `lm_head.weight` from the
  safetensors shard; on reload, HF re-ties automatically.
- **Export produces three top-level files** for a non-tokenizer export: `config.json`,
  `generation_config.json`, `model.safetensors`. With tokenizer included, add `tokenizer.json`,
  `tokenizer_config.json`, `special_tokens_map.json`, and (for Gemma 4) `tokenizer.model`
  (SentencePiece).
- **Sharding threshold.** `save_pretrained` auto-shards models above its default threshold. For the
  1.7B preset the shard count will be 1; for 32B it will be several. `from_pretrained` handles
  sharding transparently; `convert_hf_to_gguf.py` also handles sharded inputs.
- **Resume from untrained weights is still an error** — `export_pretrained` raises
  `RuntimeError: no checkpoint found` if the checkpoint dir is empty. This is intentional: exporting
  random weights to Ollama would be worse than silent, since quantization + GGUF would still produce
  a working-looking file.

## llama.cpp → GGUF → Ollama runbook

The six-shell-command sequence collapsed into three `pumice` subcommands. Each shells out to the
right underlying binary; nothing new has to live in the operator's muscle memory.

```bash
# 1. Produce the HF-format pretrained/ directory from the latest training checkpoint.
pumice export \
  --size 1.7B \
  --checkpoint-dir /mnt/nvme/checkpoints \
  --output-dir /mnt/nvme/pretrained

# 2. Install llama.cpp. Default pin is `master` since Gemma 4 MoE support
#    landed after the last numbered release (b8637 does NOT have it — verified).
#    Idempotent; drop --cuda for CPU-only; add --no-build to skip the C++
#    toolchain if you only need the conversion script.
pumice gguf-setup --prefix /opt/llama.cpp --cuda

# 3. Convert + Q4_K_M quantize in one command (intermediate BF16 GGUF is cleaned up).
LLAMACPP_HOME=/opt/llama.cpp pumice gguf \
  --input /mnt/nvme/pretrained \
  --output /tmp/pumice-1.7b-q4_k_m.gguf \
  --quantize Q4_K_M

# 4. (Optional) Smoke-test the GGUF directly before involving Ollama.
/opt/llama.cpp/build/bin/llama-cli \
  -m /tmp/pumice-1.7b-q4_k_m.gguf \
  -p "The capital of France is" \
  -n 20

# 5. Side-load into Ollama.
pumice ollama --gguf /tmp/pumice-1.7b-q4_k_m.gguf --name pumice-1.7b --ctx 32768
ollama run pumice-1.7b
```

The llama.cpp smoke (step 4) stays as a raw binary call because it's a throwaway sanity-check — no
need for a wrapper. Everything else is a `pumice` subcommand that can be scripted, re-run, and
reasoned about like any other command in the toolchain.

## Known unknowns (open until first real run)

- **`convert_hf_to_gguf.py` with our specific shape — verified end to end.** Trains a tiny preset,
  exports, converts via master-branch llama.cpp, loads in Ollama, generates tokens. See
  [QUICKSTART.md](../../QUICKSTART.md) for the exact command sequence. **Important:** the
  originally-cited pin `b8637` (April 2026) does NOT contain Gemma 4 support — that landed in Sept
  2026 via commit 633733d0. Default pin is now `master`; the operator can pin to a specific SHA for
  reproducibility.
- **Chat template for Gemma 4.** The Modelfile template above is a bare pass-through — fine for
  base-model generation testing. For instruction / chat use, steal the proper template from the
  official `google/gemma-4-E2B-it` Ollama card. We're training a base model, so this is a
  plan-010-if-we-get-there concern.
- **Q4_K_M quality on a 1.7B MoE.** 4-bit quantisation of a small MoE can hit expert quality harder
  than a dense model of the same active size, because routing decisions use fewer bits per weight.
  If perplexity post-quant degrades sharply, try Q5_K_M or Q6_K instead — same pipeline, different
  quantisation level string.
- **Expert quantisation.** Some GGUF variants quantise routed experts differently from the always-on
  path (`--tensor-type` or per-tensor overrides). Default Q4_K_M treats them uniformly. If the
  Mixtral-pattern quality regression shows up, revisit.

## Deferred (add when actually needed)

- **GGUF conversion smoke in CI.** Would require pinning llama.cpp + ~500 MB of clone + a few
  minutes of conversion per run. Not worth it until the operator has verified the full chain once
  manually.
- **Multi-level quantisation sweeps** (Q4_0, Q5_K_M, Q8_0, bf16-direct). Operator decision after the
  first Q4_K_M run.
- **Publishing the GGUF to the Ollama registry** (`ollama push`). Not needed for local use;
  one-command step once the model is proven.
- **Chat-format fine-tune on top of the base model.** Out of scope for the pretraining project; a
  separate initiative if we decide to productise.

## Success criteria

- `uv run pytest tests/test_export.py tests/test_gguf.py tests/test_gguf_setup.py tests/test_ollama.py`
  — all tests pass.
- `pumice export --size tiny --checkpoint-dir <ckpt> --output-dir <out>` on a locally-saved tiny
  checkpoint produces `config.json`, `model.safetensors`, `generation_config.json` (and tokenizer
  files unless `--skip-tokenizer`) that re-load via `from_pretrained`.
- End-to-end on a real checkpoint: `pumice export` → `pumice gguf-setup` → `pumice gguf` →
  `pumice ollama` chain succeeds; `ollama run pumice-1.7b` generates coherent text on a trivial
  prompt. **To be executed once plan 008 produces a real checkpoint.**

## Out of scope

- Fine-tuned chat variants (base model only for v0).
- iOS/Android deployment (llama.rn, llm-rs, mlx-swift — different pipelines not in scope).
