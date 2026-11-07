# 016 — Optimizations (living checklist)

Parent: [000-kickoff.md](000-kickoff.md) Related: [007-training-loop.md](007-training-loop.md),
[008-cloud-training.md](008-cloud-training.md),
[013-megablocks-deepspeed.md](013-megablocks-deepspeed.md), [014-unsloth.md](014-unsloth.md)

**Status:** living — revisit on every cloud run, every major upstream version bump, and quarterly
for horizon scanning. Unlike the other deferred plans, this one is never "done": it is a checklist
of operator-level and architectural optimizations with revisit cadence and a changelog.

## Why this plan exists

Pumice runs on whatever hardware is available, not whatever hardware is ideal. The purpose of this
file is to make sure we've turned on every optimization that costs less to enable than to go
without.

DeepSeek is the canonical hardware-constrained example: lacking NVLink/InfiniBand, they rewrote the
math (Multi-Head Latent Attention, fine-grained + shared experts, auxiliary-loss-free routing) and
the communication layer (custom PTX, DualPipe scheduling) rather than accept the throughput ceiling.
Pumice is not going to rewrite PTX — that would violate the "reuse upstream faithfully" thesis in
[000-kickoff.md](000-kickoff.md) — but we can be systematic about turning on the HF + torch + triton
optimizations that _are_ upstream, and we can watch the architectural frontier to know when upstream
has absorbed something worth adopting.

Two tiers:

- **Tier 1 — operator-level** (in pumice's scope). Switch-flip optimizations that don't change the
  model architecture. If upstream has an implementation, we should know about it and have it on by
  default — or behind a flag with a measured reason to disable it.
- **Tier 2 — architectural** (opt-in, requires base-model change). MLA, fine-grained experts, shared
  experts, auxiliary-loss-free routing. Adopting any of these means abandoning `Gemma4ForCausalLM`
  for that run. Documented for horizon scanning; **not** on the pumice roadmap unless upstream
  absorbs them into Transformers.

## Tier 1 checklist (operator-level)

Each item: current state, where configured, expected win, and when to revisit.

### Data pipeline

- **Pre-tokenized packed datasets** — status: **partial**.
  [src/pumice/data.py](../../src/pumice/data.py) tokenizes on the fly via `build_stream`. Action:
  add `pumice data --tokenize --out .tmp/tokens.bin` that writes a packed binary cache;
  `pumice train --token-cache` consumes it. Eliminates the CPU→GPU data-starvation gap for long
  runs. **Priority: medium** — matters more for 16b/32b runs where GPU time is expensive per hour.
- **Dataloader workers + pinned memory** — status: **check**. Verify `num_workers≥4`,
  `pin_memory=True`, `prefetch_factor≥2` in the DataLoader construction in
  [src/pumice/train.py](../../src/pumice/train.py). Marginal on MPS; meaningful on CUDA.

### Attention

- **FlashAttention-2 / SDPA** — status: **on** (via Transformers default `sdpa` implementation).
  Verify Gemma 4 attention actually dispatches to FA on CUDA runs; log the attention backend at
  training start. Revisit when FlashAttention-3 becomes default (Hopper-only).
- **KV cache quantization** — status: **off**. Inference-side; affects `pumice ollama` latency and
  quality. Revisit when we run inference at scale.

### Loss

- **Fused linear cross-entropy** — status: **off**. Stock HF materializes the full logits tensor
  `(batch, seq, vocab=262k)`. At seq=4096, batch=4, bf16 that's **~16 GB just for logits**. Fused
  variants (Liger-Kernel's `LigerFusedLinearCrossEntropyLoss`, `cut_cross_entropy`, Unsloth's
  implementation) avoid materializing the full tensor. **Highest-value tier-1 win; action item**:
  wire Liger-Kernel into [src/pumice/train.py](../../src/pumice/train.py) behind a
  `--fused-ce / --no-fused-ce` flag, default on where supported.

### MoE

- **Grouped GEMM** — status: **off** in stock HF. Gemma 4's MoE forward pads expert batches to the
  max per layer, wasting VRAM. Grouped GEMM handles variable per-expert token counts in one kernel
  call. **Overlaps [013-megablocks-deepspeed.md](013-megablocks-deepspeed.md)** — pick one path and
  don't do both.
- **Auxiliary-free load balancing** — status: **N/A today**. Pumice uses switch-transformer aux loss
  (see `AuxLossCollector` in [src/pumice/train.py](../../src/pumice/train.py)). DeepSeek-V3 showed
  bias-based aux-free routing can match or exceed aux-loss quality at scale. Not in HF Gemma 4.
  Revisit when upstream absorbs it.

### Memory

- **Activation / gradient checkpointing** — status: **check**. HF's
  `gradient_checkpointing_enable()` trades ~30 % throughput for ~5× less activation memory. Default
  should be **on for 16b/32b training** and probably on for 2b at seq > 4k.
- **`torch.compile`** — status: **off**. Can give 20-40 % throughput on CUDA if nothing breaks.
  Gemma 4 + MoE + bf16 is a complex graph; likely needs per-module compile and may hit bugs. Revisit
  quarterly or when a specific run justifies the investigation time.
- **bf16 autocast** — status: **on**. Default via `torch.autocast(bfloat16)` in the train loop.
- **fp8 mixed precision** — status: **off**. Hopper+ only; requires NVIDIA Transformer Engine.
  Significant throughput win on H100. Revisit when a sustained H100 run justifies the integration
  cost.

### Distributed / communication

- **ZeRO sharding (DeepSpeed)** — status: **off**. Current path uses torch DDP which replicates
  optimizer state across every rank. Covered by
  [013-megablocks-deepspeed.md](013-megablocks-deepspeed.md); defer to that plan.
- **Expert parallelism** — status: **off**. For 16b/32b runs spanning multiple nodes, routing tokens
  to experts on remote GPUs becomes a communication bottleneck. DeepSpeed-MoE handles this; pure
  torch DDP does not. Same plan 013 dependency.
- **Mixed-precision collectives** — status: **check**. torch DDP defaults to fp32 all-reduce; bf16
  collectives are faster if the loss landscape tolerates it.

### Compilation / vendor kernels

- **NVIDIA Transformer Engine** — status: **off**. Brings fp8 + fused LayerNorm/attention on Hopper.
  Revisit on sustained H100 runs.
- **xformers** — status: **N/A**. Superseded by SDPA + FlashAttention in modern torch.

## Tier 2 architectural (horizon-scan, not action items)

DeepSeek-family innovations that require model-definition changes. Adopting any of these means
either (a) upstream absorbs them into HF Transformers' Gemma 4 (preferred — then we just flip a
config flag) or (b) pumice adopts a different base architecture entirely (violates thesis).
Documented here for awareness and to know what to watch for in upstream release notes.

- **Multi-Head Latent Attention (MLA).** Low-rank projection of Keys and Values into a compressed
  "latent vector" (DeepSeek-V2 uses 512-dim). Reported ~93 % KV cache reduction, enabling
  long-context inference without proportional VRAM. Would supersede GQA. Watch for HF support
  outside the standalone `DeepseekV3ForCausalLM` class.
- **Fine-grained + shared experts.** More, smaller routed experts plus a few always-on shared
  experts handling universal patterns. DeepSeek-V2/V3 reports better expert specialization at the
  same active-parameter count. Gemma 4 uses a coarser-grained MoE; upstream would need a config
  option or a new model class.
- **Auxiliary-loss-free routing.** Bias-based load balancing without the gradient-affecting
  auxiliary term. DeepSeek-V3 paper shows a quality win. Watch for Transformers PR activity.
- **DualPipe-style scheduling.** Custom pipeline that overlaps compute and communication at a level
  torch's native stack doesn't reach. Lives below PyTorch — would require a training-framework swap
  beyond what [013-megablocks-deepspeed.md](013-megablocks-deepspeed.md) sketches.

## Revisit cadence

Walk this file:

- **After every cloud training run** — did anything bottleneck the run? Update the status line for
  any item whose state changed.
- **When a major upstream version lands** — Transformers minor release, torch major, triton version.
- **Quarterly as a horizon scan** — check DeepSeek / Mistral / Qwen papers, MosaicML and HF blogs,
  and Transformers release notes for new techniques worth adding to the checklist.

When an item moves from `off` to `on`, record what was measured (throughput before/after, memory
before/after) in the commit message and append to the changelog below.

## Known unknowns

- **Gemma 4 + torch.compile stability.** MoE + sliding-window attention + per-layer embeddings is a
  complex graph. Expect compile failures on first try; may need per-module compilation.
- **Liger-Kernel + Gemma 4 compatibility.** Liger integrates per model class — confirm current
  support before committing to fused CE wiring. If Gemma 4 isn't in Liger's supported list yet, the
  options are (a) upstream contribution, (b) a generic fused-CE implementation that doesn't need
  model-class integration, (c) wait.
- **Grouped GEMM via MegaBlocks vs. standalone.**
  [013-megablocks-deepspeed.md](013-megablocks-deepspeed.md) owns MoE kernel optimization. Decide
  which path first; don't implement both.
- **fp8 + MoE.** Transformer Engine fp8 recipes are validated for dense models; MoE fp8 is newer.
  May need to leave routed experts in bf16 (partial fp8).

## Changelog

Prepend new entries; oldest at bottom.

- **2026-11-07** — initial plan landed. Baseline state: SDPA attention on, bf16 autocast on, torch
  DDP, switch-transformer aux loss. Nothing else from this list wired explicitly.

## Out of scope

- **Writing PTX or custom CUDA kernels.** If a kernel doesn't exist in triton, torch, or a
  well-maintained library, we accept the ceiling.
- **Rewriting Gemma 4's model code.** Config tweaks via `Gemma4TextConfig` only.
- **Hardware purchases.** This plan tunes what we have; hardware procurement is a separate decision.
- **Distributed-training framework swap.** Covered by
  [013-megablocks-deepspeed.md](013-megablocks-deepspeed.md).
- **Chasing every published paper.** Only add items to the checklist if (a) a reasonable
  implementation is upstream or (b) the win is large enough to justify integration cost. Horizon
  scanning is for awareness, not an implicit TODO list.
