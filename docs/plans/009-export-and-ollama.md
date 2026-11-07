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
  training checkpoint, instantiates `Gemma4ForCausalLM` from the preset config, calls
  `model.save_pretrained(output)`, and (by default) also writes the Gemma 4 tokenizer files via
  `load_tokenizer().save_pretrained(...)`. Returns the path. CLI:
  `pumice export --size 1.7B --checkpoint-dir ./checkpoints --output-dir ./pretrained`.
- `pumice export` subcommand wired in [src/pumice/\_\_init\_\_.py](../../src/pumice/__init__.py).
- [tests/test_export.py](../../tests/test_export.py) — two tests, including a full round-trip: save
  a tiny checkpoint, export, then `Gemma4ForCausalLM.from_pretrained(output_dir)` and verify the
  embedding weights match the original + tied `lm_head` alias survives.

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

## llama.cpp → GGUF → Ollama runbook (operational, not executed here)

```bash
# 1. Produce the HF-format pretrained/ directory from the latest training checkpoint.
pumice export \
  --size 1.7B \
  --checkpoint-dir /mnt/nvme/checkpoints \
  --output-dir /mnt/nvme/pretrained

# 2. Clone llama.cpp at the first release with Gemma 4 MoE support. Pin the tag —
#    master can and will break the converter without notice.
git clone --depth 1 --branch b8637 https://github.com/ggml-org/llama.cpp /opt/llama.cpp
cd /opt/llama.cpp
make -j GGML_CUDA=1    # drop GGML_CUDA for CPU-only conversion
pip install -r requirements.txt

# 3. HF → BF16 GGUF. The converter reads config.json, dispatches on `model_type == "gemma4"`,
#    and should Just Work since our preset builds a stock Gemma4TextConfig. If it
#    doesn't, the diff is almost certainly in a config field name — not in the model shape.
python convert_hf_to_gguf.py /mnt/nvme/pretrained \
  --outfile /tmp/pumice-1.7b-bf16.gguf \
  --outtype bf16

# 4. Q4_K_M quantisation — the standard edge-deployment format for Ollama.
./build/bin/llama-quantize \
  /tmp/pumice-1.7b-bf16.gguf \
  /tmp/pumice-1.7b-q4_k_m.gguf \
  Q4_K_M

# 5. Smoke-test the GGUF directly (no Ollama in the loop).
./build/bin/llama-cli \
  -m /tmp/pumice-1.7b-q4_k_m.gguf \
  -p "The capital of France is" \
  -n 20

# 6. Side-load into Ollama.
cat > /tmp/Modelfile <<'EOF'
FROM /tmp/pumice-1.7b-q4_k_m.gguf
PARAMETER num_ctx 32768
TEMPLATE "{{ .Prompt }}"
EOF
ollama create pumice-1.7b -f /tmp/Modelfile
ollama run pumice-1.7b
```

## Known unknowns (open until first real run)

- **`convert_hf_to_gguf.py` with our specific shape.** Verified at the API level (HF round-trip
  works) but not through the llama.cpp converter itself. The converter has shape assumptions that
  occasionally need updates when a new arch variant appears. If this fails, the fix is usually a
  small PR to `convert_hf_to_gguf.py` (not a rewrite). Pin b8637 and check the converter's Gemma 4
  branch first.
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

- `uv run pytest tests/test_export.py` — two tests pass.
- `pumice export --size tiny --checkpoint-dir <ckpt> --output-dir <out>` on a locally-saved tiny
  checkpoint produces `config.json`, `model.safetensors`, `generation_config.json` (and tokenizer
  files unless `--skip-tokenizer`) that re-load via `from_pretrained`.
- End-to-end on a real checkpoint: all six runbook commands succeed; `ollama run pumice-1.7b`
  generates coherent text on a trivial prompt. **To be executed once plan 008 produces a real
  checkpoint.**

## Out of scope

- Fine-tuned chat variants (base model only for v0).
- iOS/Android deployment (llama.rn, llm-rs, mlx-swift — different pipelines not in scope).
