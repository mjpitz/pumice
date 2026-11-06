# 009 — Export and Ollama (Deferred Stub)

Parent: [000-kickoff.md](000-kickoff.md) Depends on:
[006-checkpoint-manager.md](006-checkpoint-manager.md),
[008-cloud-training.md](008-cloud-training.md)

Status: **deferred** — last step. Needed only after a trained checkpoint exists.

## Scope

Convert the trained HF checkpoint to a Q4_K_M GGUF file and side-load into Ollama. Because the model
conforms to `Gemma4ForCausalLM`, this is mostly a sequence of upstream commands — not a pile of
custom code.

## Pipeline

```bash
# 1. Save HF-format checkpoint from the final training step
# (handled by CheckpointManager final save; outputs model.safetensors + config.json + tokenizer files)

# 2. Clone llama.cpp (pin to a known-good release that includes Gemma 4 MoE support — b8637 or later)
git clone --depth 1 --branch b8637 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp
cd /tmp/llama.cpp
make -j GGML_CUDA=1    # or without CUDA if converting on CPU
pip install -r requirements.txt

# 3. Convert HF → GGUF (BF16 intermediate)
python convert_hf_to_gguf.py \
    /path/to/pumice/pretrained \
    --outfile /tmp/pumice-1.5b-bf16.gguf \
    --outtype bf16

# 4. Quantize to Q4_K_M for edge deployment
./llama-quantize /tmp/pumice-1.5b-bf16.gguf /tmp/pumice-1.5b-q4_k_m.gguf Q4_K_M

# 5. Smoke-test the GGUF directly
./llama-cli -m /tmp/pumice-1.5b-q4_k_m.gguf -p "The capital of France is" -n 20

# 6. Create Ollama manifest
cat > /tmp/Modelfile <<'EOF'
FROM /tmp/pumice-1.5b-q4_k_m.gguf
PARAMETER num_ctx 32768
TEMPLATE "{{ .Prompt }}"
EOF
ollama create pumice-1.5b -f /tmp/Modelfile
ollama run pumice-1.5b
```

## Known unknowns

- **llama.cpp Gemma 4 MoE support status at run time.** Verified as of April 2026 release (b8637).
  Pin to a known-working release rather than `master` to avoid surprise regressions.
- **`convert_hf_to_gguf.py` behavior with a custom-shape Gemma 4.** The converter reads the config
  and dispatches by `model_type == "gemma4"`. As long as the config is a stock `Gemma4TextConfig`
  from plan 002, it should Just Work. If it doesn't, the fix is in the converter (add a case) or in
  the config field names (align to what the converter expects).
- **Tokenizer export.** The converter picks up `tokenizer.model` (SentencePiece) from the HF
  checkpoint. If plan 003's "reuse Gemma 4 tokenizer" decision holds, this is automatic. If a custom
  tokenizer was trained, additional conversion work is required.
- **Template format.** The `TEMPLATE` above is a bare pass-through. If the trained model should
  support chat / tool use, a proper Gemma 4 chat template is needed (steal from the official Gemma 4
  Modelfile on the Ollama registry).

## Success criteria

- Q4_K_M GGUF loads in `llama-cli` and generates coherent text on a trivial prompt.
- `ollama run pumice-1.5b` starts and responds.
- Model file is ≤ 1.5 GB on disk (4-bit quantisation of a 1.5B model).

## Out of scope

- Publishing to the Ollama registry (manual step; doesn't need a plan).
- Fine-tuned chat variants — v0 is a base model only.
- Alternative quantisation levels (Q5_K_M, Q8_0) — add once Q4_K_M is proven.
- iOS/Android deployment — different pipeline (llama.rn, llm-rs, mlx-swift) not in scope.
