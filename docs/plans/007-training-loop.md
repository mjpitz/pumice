# 007 — Training Loop (Deferred Stub)

Parent: [000-kickoff.md](000-kickoff.md) Depends on: [002-model-config.md](002-model-config.md),
[005-data-pipeline.md](005-data-pipeline.md), [006-checkpoint-manager.md](006-checkpoint-manager.md)

Status: **deferred** — not part of the kickoff bundle. Needed before the first real pretraining run;
single-GPU first, then DDP in [008-cloud-training.md](008-cloud-training.md).

## Scope

Single-GPU training loop that consumes the data pipeline, steps the model, saves checkpoints, and
logs metrics. Replaces [001-proposal.md:167-214](../designs/001-proposal.md#L167-L214) with
corrected / completed logic.

## Required features

- **Gradient accumulation.** Target micro-batch × accum = global batch of 1–2M tokens.
- **BFloat16 autocast.** `torch.amp.autocast(dtype=torch.bfloat16)`. No GradScaler (BF16 doesn't
  need loss scaling).
- **Gradient clipping.** `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` per
  [001:206](../designs/001-proposal.md#L206).
- **AdamW optimizer.** `lr=3e-4`, `betas=(0.9, 0.95)`, `weight_decay=0.1`, `eps=1e-8`. Decoupled
  weight decay — exclude norms and biases from decay.
- **LR schedule.** Linear warmup over first 2000 steps → cosine decay to 10% of peak over remaining
  steps.
- **MoE auxiliary losses.** `Gemma4ForCausalLM` output includes a routing aux loss; add it to the
  main loss with coefficient from config (typically `router_aux_loss_coef = 0.01`).
- **Logging.** Per-step: loss, aux loss, LR, grad norm, tokens/sec, GPU memory. Every N steps log to
  stdout and to a backend (wandb or tensorboard — decide based on preference).
- **Checkpoint integration.** Call `CheckpointManager.save` every 500 steps, `resume` on startup.
- **Eval loop.** Hold out a small slice of GneissWeb (not in training stream) and compute perplexity
  every N steps. Decide N based on step time from [004-shape-profiler.md](004-shape-profiler.md).

## Non-features (deferred)

- DDP / multi-GPU — [008-cloud-training.md](008-cloud-training.md).
- Gradient checkpointing — add if memory-constrained; not needed on H100 for 1.5B.
- Expert-level sharding — not needed at 16 experts × 1.5B scale.
- Preemption-safe signal handlers — part of [008](008-cloud-training.md) for spot instances.

## Known unknowns

- **Exact MoE aux loss name / coefficient field.** Depends on `Gemma4ForCausalLM` output schema.
  Verify by inspecting `model(...).aux_loss` or similar after plan 004 lands.
- **Warmup length.** 2000 steps is a conservative default; may need tuning for the 1.5B scale.
- **Learning rate for a from-scratch 1.5B MoE.** 3e-4 is Granite/Llama territory; MoE often benefits
  from slightly lower peak LR. Consider 2e-4 if early loss diverges.

## Success criteria

- Runs for 100 steps on the local GPU (or a short cloud smoke) without NaN loss.
- Loss curve is monotonically decreasing over 1000 steps on real data.
- Checkpoint saved at step 500 can be resumed at step 501 with no loss discontinuity.
- Tokens/sec ≥ 50% of the raw forward+backward throughput from
  [004-shape-profiler.md](004-shape-profiler.md) (overhead budget).

## Out of scope

- Fine-tuning / instruction tuning / RLHF — pretraining only.
- Evaluation on standard benchmarks (MMLU, HumanEval, etc.) — perplexity is enough for v0.
