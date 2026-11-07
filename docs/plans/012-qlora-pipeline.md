# 012 — QLoRA Pipeline (Quantized Parameter-Efficient Fine-Tuning)

Parent: [000-kickoff.md](000-kickoff.md) Depends on: [011-peft-pipeline.md](011-peft-pipeline.md)
Related: [010-production-model.md](010-production-model.md),
[009-export-and-ollama.md](009-export-and-ollama.md)

**Status:** deferred — no work started. Captures the quantization-aware variant of the PEFT
pipeline: load the base model in 4-bit NF4, attach LoRA adapters in bf16, train with paged
optimizer. Enables fine-tuning pumice's large shapes (16b, 32b) on hardware that cannot fit them in
full precision.

## Why QLoRA is its own plan

[011-peft-pipeline.md](011-peft-pipeline.md) handles the general PEFT case: base model in bf16,
adapter on top, train. For 2b or 700m that fits comfortably on a single consumer GPU. For 16b/32b it
does not — the base weights alone are 32–64 GB.

QLoRA (Dettmers et al., 2023) solves this with three choices that only make sense together:

1. **4-bit NF4 quantization** of the base model via `bitsandbytes`. 4× memory reduction, minimal
   quality loss (NF4 is distribution-matched to pretrained weight statistics).
2. **LoRA adapters in bf16** attached to the quantized base. Adapters are the only trainable params,
   so gradient and optimizer state stay small.
3. **Paged AdamW optimizer** (also `bitsandbytes`). Offloads optimizer state to CPU when GPU memory
   spikes, preventing OOM at long sequence lengths.

Together: fine-tune Gemma-4-26B-equivalent on a single 24 GB consumer GPU. Fine-tune pumice's 16b
preset on consumer hardware — see unknowns below for the Apple Silicon asterisk.

## What would land

Extend `pumice peft train` (from plan 011) with quantization flags:

- `--quantize 4bit` — NF4 base loading via `bitsandbytes.BitsAndBytesConfig`
- `--quantize 8bit` — int8 variant for cases where NF4 regresses quality
- `--paged-optim` — swap AdamW for `bitsandbytes.optim.PagedAdamW8bit`
- Memory budgeting: predict peak GPU usage before training starts, fail fast if it won't fit

Deliverables:

- Minor extension to `src/pumice/peft.py` (from plan 011)
- `bitsandbytes>=0.44` added as an optional extra:
  `[project.optional-dependencies] quantize = ["bitsandbytes>=0.44"]`
- Memory-budget utility: given preset + seq_len + adapter config, predict peak GPU usage; reuses
  shape math from [src/pumice/estimate.py](../../src/pumice/estimate.py)
- Tests: quantized load round-trip (mocked bnb), paged optimizer step smoke
- Walkthrough section: "fine-tune 16b on a single 24 GB consumer GPU"

## Realistic effort

**1–2 weeks engineering** on top of plan 011. No new compute budget — QLoRA is specifically about
enabling fine-tunes on hardware you already own.

## Known unknowns

- **bitsandbytes + Apple Silicon.** bnb has no MPS backend as of 2026 — it is CUDA-only (ROCm is
  experimental). Mac users cannot run true 4-bit base loading via this pipeline. Partial
  alternative: `mlx-lm` has its own 4-bit quantization + LoRA, but it is a different framework and
  out of pumice's scope. **Document as CUDA/ROCm-only** for now.
- **QLoRA + MoE.** The original QLoRA paper was dense-only. Mixtral-QLoRA fine-tunes exist and work;
  the Gemma 4 MoE variant has not been widely validated with 4-bit base quantization. May need to
  leave routed experts in bf16 (partial quantization).
- **Quality delta vs full-precision LoRA.** Published results suggest <1-point regression on
  standard benchmarks; may differ for our specific MoE shape and will not be known until measured.
- **Merge path.** Adapters save in bf16; base weights stay quantized on disk. Merging a QLoRA
  adapter back into a 4-bit base is nontrivial — you typically dequantize → merge → re-quantize for
  inference. Document the exact command sequence; do not try to hide it behind one subcommand.
- **Long-context QLoRA.** Paged optimizer handles spikes but context > 8k on a quantized base can
  still OOM. The memory-budget utility must warn, not just predict.

## Success criteria

- `pumice peft train --size 16b --quantize 4bit --paged-optim` fits on a single 24 GB consumer GPU
  and trains to convergence on a standard instruction dataset.
- Memory-budget utility predicts peak GPU usage within ±10 % of observed.
- Documented merge-and-export path produces a GGUF that loads in Ollama with adapter behavior.

## Out of scope

- **Full-precision PEFT.** That's [011-peft-pipeline.md](011-peft-pipeline.md) — shared code, but a
  different hardware regime that doesn't need quantization.
- **Inference quantization.** GGUF via `llama-quantize` already handles Q4_K_M / Q5_K_M / etc. for
  inference ([009-export-and-ollama.md](009-export-and-ollama.md)). QLoRA is specifically a
  training-time technique.
- **QAT (quantization-aware training).** A different and more invasive approach; not needed if NF4
  base + bf16 adapters prove sufficient.
- **Mac / MPS support.** Blocked by bitsandbytes upstream. Not pumice's to solve.
