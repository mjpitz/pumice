# 014 — Unsloth (memory-reduction kernels for consumer-GPU fine-tuning)

Parent: [000-kickoff.md](000-kickoff.md) Depends on: [011-peft-pipeline.md](011-peft-pipeline.md),
[012-qlora-pipeline.md](012-qlora-pipeline.md) Related:
[013-megablocks-deepspeed.md](013-megablocks-deepspeed.md)

**Status:** deferred — no work started. Captures what it would take to add Unsloth as a backend for
pumice's fine-tuning paths. Unsloth is the library most practitioners actually use to run QLoRA on
consumer GPUs; this plan exists so we can decide whether to wire it in as an alternative to the
naive peft + bitsandbytes stack sketched in [012-qlora-pipeline.md](012-qlora-pipeline.md).

## Why Unsloth

Unsloth provides custom Triton kernels for the hot paths of transformer fine-tuning — attention,
RoPE, RMSNorm, MLP, cross-entropy, LoRA — plus a smarter gradient-checkpointing implementation and
tight bitsandbytes integration. Published results on Llama/Mistral/Gemma-3 at QLoRA shapes:

- **~50-80 % lower peak GPU memory** vs. HF + peft + bitsandbytes at the same batch and sequence
  length.
- **~2× fine-tuning throughput** at the same settings.
- Enables fine-tuning that would otherwise OOM — the canonical demo is Llama-3-70B QLoRA on a single
  48 GB consumer card, or Gemma-7B QLoRA on 12 GB.

For pumice, the direct consequence is that someone with a single 24 GB consumer GPU can fine-tune
pumice's 16b preset at longer context than a naive stack would allow, and the overnight-laptop story
from the 700m training commands becomes meaningfully better if the laptop has a CUDA GPU.

## How Unsloth differs from 012 and 013

- **vs. [012-qlora-pipeline.md](012-qlora-pipeline.md):** 012 sketches a generic QLoRA path (peft +
  bitsandbytes + paged optimizer). Unsloth is a **specific implementation of that path** with custom
  kernels that make it actually fast. If 012 lands first, 014 is an upgrade — swap the kernel
  backend without changing the user-facing flags. If 014 lands first, it subsumes most of 012's
  "what would land" section.
- **vs. [013-megablocks-deepspeed.md](013-megablocks-deepspeed.md):** Different problem. MegaBlocks
  optimizes MoE routing kernels for **pretraining**; DeepSpeed shards state for **multi-node**.
  Unsloth is **single-GPU fine-tuning**. The two groups don't compete — they'd stack if everything
  lands.
- **vs. stock pumice training loop:** Unsloth is not useful for pretraining pumice from scratch —
  it's optimized for the fine-tune-from-existing-checkpoint workflow, and its multi-GPU story in the
  open-source tier is weak.

## What would land

Extend the PEFT subcommand (from plan 011) with an Unsloth backend:

- `pumice peft train --backend unsloth` — load the model via
  `FastLanguageModel.from_pretrained(...)` instead of `AutoModelForCausalLM.from_pretrained(...)`.
  Unsloth then monkey-patches the model with its Triton kernels at load time.
- Automatic combination with `--quantize 4bit` — Unsloth's QLoRA path is the common case.
- Memory-budget utility (from 012) updates to reflect Unsloth's lower peak usage so the "will it
  fit" check doesn't under-utilize hardware.

Pumice-side changes:

- `src/pumice/peft.py` grows a `--backend {stock,unsloth}` switch; `stock` is the default
- `unsloth` added as an optional extra: `[project.optional-dependencies] unsloth = ["unsloth>=..."]`
- Tests: Unsloth load round-trip (mocked), smoke that `--backend unsloth --quantize 4bit` dispatches
  correctly on CUDA-available CI only
- Walkthrough section for a QLoRA-via-Unsloth run on the 2b checkpoint

No changes to pretraining ([007-training-loop.md](007-training-loop.md)) — Unsloth is
fine-tuning-only.

## Realistic effort

**1 week engineering** if 011 is already in place and Unsloth has native Gemma 4 support at the time
of implementation. **2-3 weeks** if Gemma 4 support requires an upstream Unsloth contribution or a
local patch. Most of the complexity is in testing the memory/throughput claims on our actual shapes,
not in the integration code.

## Known unknowns

- **Gemma 4 MoE support in Unsloth.** As of 2026-11 Unsloth supports Gemma 3 dense; Gemma 4 MoE
  specifically needs confirmation at implementation time. If absent, options are (a) contribute
  upstream, (b) use Unsloth's generic HF patcher and accept partial kernel coverage, (c) defer until
  support lands. **Check the Unsloth repo README before committing to this plan.**
- **Monkey-patch fragility.** Same concern as MegaBlocks in 013 — Unsloth patches HF internals, so
  Transformers major-version bumps can break it. Pin or test aggressively.
- **CUDA-only.** No MPS, no CPU. Same hardware constraint as 012/013; the stock PEFT path in 011
  stays the Mac/CPU fallback.
- **Multi-GPU in the open-source tier.** Unsloth OSS is predominantly single-GPU. Multi-GPU is gated
  behind Unsloth Pro (commercial). For pumice, this limits Unsloth's role to single-GPU fine-tuning;
  the pretraining + DDP story stays with the stock path or DeepSpeed (013).
- **License nuance.** Unsloth core is Apache 2.0. Some optimizations (particularly in the Pro tier)
  are commercial. Keep pumice's integration on the OSS kernels only; document the boundary on the
  model card if we publish adapters trained with Unsloth.
- **Interaction with MegaBlocks.** Unsloth patches attention/MLP/norm; MegaBlocks patches the MoE
  block. In principle they target disjoint modules and could stack, but this hasn't been publicly
  validated. Measure before promising it in docs.

## Success criteria

- `pumice peft train --backend unsloth --quantize 4bit --size 16b` fits in a single 24 GB consumer
  GPU and trains to convergence, where the stock peft + bitsandbytes path (012) OOMs or requires
  smaller batch/sequence settings for the same shape.
- Loss curves within noise of the stock-backend run at the same hyperparameters.
- Export → merge → GGUF → Ollama path works unchanged — Unsloth is an internal detail, not visible
  at the artifact boundary.
- The stock backend remains the default. `--backend unsloth` is opt-in.

## Out of scope

- **Pretraining backend.** Unsloth is not designed for from-scratch pretraining and its
  multi-GPU/multi-node story is weak. Pretraining stays on the stock loop (007) or the
  MegaBlocks/DeepSpeed paths (013).
- **Unsloth Pro features.** Multi-GPU fine-tuning, FSDP integration, and other Pro-tier capabilities
  are explicitly out — pumice is Apache-2.0 end-to-end and should not take dependencies on
  commercial features.
- **Replacing bitsandbytes outright.** Unsloth composes with bitsandbytes for 4-bit base loading; we
  don't need (and won't try) to replace the quantization library wholesale.
- **Writing custom Triton kernels in pumice.** If Unsloth is missing a kernel we need, the right
  answer is an upstream PR, not a fork.
