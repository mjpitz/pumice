# 011 — PEFT Pipeline (Parameter-Efficient Fine-Tuning)

Parent: [000-kickoff.md](000-kickoff.md) Depends on:
[009-export-and-ollama.md](009-export-and-ollama.md) Related:
[010-production-model.md](010-production-model.md), [012-qlora-pipeline.md](012-qlora-pipeline.md)

**Status:** deferred — no work started. Captures the shape of a PEFT subcommand (LoRA / IA3 /
prefix-tuning) that lets someone fine-tune a pumice checkpoint — or a stock Gemma 4 — without
full-fine-tune memory and without a new multi-billion-token pretraining budget.

## Why PEFT (and why it's a separate plan from B in 010)

[010-production-model.md](010-production-model.md) workstream B describes full-parameter SFT: every
weight trainable, back-prop through every layer, write a new full-size checkpoint. For a 2b-active
MoE and UltraChat-tier data on a single node that's realistic. For larger pumice shapes (16b, 32b),
or for iterating across many downstream tasks, it's wasteful — most of the capability is already
baked into the base weights.

PEFT trains a small adapter (~0.1 %–1 % of base params) instead of the whole model. Core benefits:

- **Memory** — gradient + optimizer state scale with trainable params, not base size. LoRA on 16B at
  bf16 fits in a single 24 GB consumer GPU vs. needing 8×H100 for full fine-tune.
- **Compose** — multiple adapters per base model. Swap at load time for different tasks without
  maintaining N copies of the base.
- **Share** — adapters are MB-scale instead of GB-scale. Easy to publish, version, review.
- **Reversible** — base weights untouched; discard or A/B adapters without consequences.

Primary pumice use case: once you have a base model (pumice-trained or `google/gemma-4-E2B`), use
PEFT to add instruction-following, domain specialization, or style transfer without repeating
pretraining.

## What would land

New subcommand `pumice peft` with these operations:

- `pumice peft train` — wrap an HF-format checkpoint with `peft.get_peft_model(...)`, train on an
  instruction dataset, save the adapter. Reuses [src/pumice/train.py](../../src/pumice/train.py)'s
  loop (optimizer, scheduler, aux-loss collector, SIGTERM handler, remote sync) — the only new
  pieces are adapter attachment and adapter-scoped checkpointing.
- `pumice peft merge` — fuse an adapter back into the base weights. Produces a standard HF
  checkpoint consumable by `pumice export` → GGUF → Ollama.
- `pumice peft swap` — documentation only: how to load multiple adapters alongside one base at
  inference. No new code; `transformers` + `peft` already handle this at runtime.

Adapter types supported out of the box:

| adapter       | target                   | typical trainable % | notes                                 |
| ------------- | ------------------------ | ------------------- | ------------------------------------- |
| LoRA          | q/v projections          | 0.1-1 %             | the default; broadly validated        |
| IA3           | k/v/ffn scaling vectors  | 0.01-0.1 %          | cheapest, works well for small shifts |
| Prefix tuning | prepended virtual tokens | 0.01 %              | best for very narrow task adaptation  |

Deliverables:

- `src/pumice/peft.py` subcommand dispatch
- `peft>=0.11` + `accelerate` added to pyproject
- Tests: adapter save/load round-trip, merge → export → GGUF path works end-to-end
- Walkthrough section for a toy LoRA run on top of the WALKTHROUGH-trained 2b

## Realistic effort

Small — most work is wiring `peft` to the existing train loop. **1–2 weeks engineering**, no new
compute budget required (adapter training is cheap enough that overnight laptop runs produce real
results, unlike base pretraining per
[010-production-model.md:105-120](010-production-model.md#L105-L120)).

## Known unknowns

- **MoE + LoRA interaction.** Standard LoRA targets attention q/v projections. Gemma 4 MoE's routed
  experts are separate modules — do you adapt the router, the experts, both, neither? Published
  Mixtral-LoRA runs target attention only and leave experts frozen. Mirror that until there's a
  specific reason to deviate.
- **Chat template interaction.** If the base was pretrained without instruction tokens, LoRA alone
  may not teach `<start_of_turn>` reliably. Either add template tokens before SFT (changes vocab) or
  accept that first-SFT must be more involved than a pure LoRA.
- **Adapter rank selection.** r=8 is the common default; r=16–64 for complex tasks. No clear rule;
  empirical.
- **Multi-adapter composition.** `peft` library supports composition but it's lightly tested at MoE
  scale — expect corner cases.

## Success criteria

- `pumice peft train --size 2b --adapter lora --rank 8` trains an instruction adapter on top of a
  pumice checkpoint and produces a <100 MB adapter file.
- `pumice peft merge` + `pumice export` + `pumice gguf` + `pumice ollama` round-trips to a usable
  Ollama model with adapter behavior baked in.
- End-to-end smoke in CI using the `tiny` preset (no real data required).

## Out of scope

- **Full fine-tuning.** That's workstream B in [010-production-model.md](010-production-model.md).
  PEFT and full-SFT are both valid; this plan covers the cheap path.
- **Quantized PEFT (QLoRA).** That's [012-qlora-pipeline.md](012-qlora-pipeline.md) — related but
  has distinct hardware and dependency implications.
- **Adapter-hub infrastructure.** `huggingface-cli upload` already covers publishing adapters; no
  pumice-specific registry needed.
- **Training adapters from scratch with no base.** PEFT presumes a trained base model. If there is
  none, do pretraining first (that's the rest of pumice).
