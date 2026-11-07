# 007 — Training Loop

Parent: [000-kickoff.md](000-kickoff.md) Depends on: [002-model-config.md](002-model-config.md),
[005-data-pipeline.md](005-data-pipeline.md), [006-checkpoint-manager.md](006-checkpoint-manager.md)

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
- Gradient checkpointing — add if memory-constrained; not needed on H100 for 1.7B.
- Expert-level sharding — not needed at 16 experts × 1.7B scale.
- Preemption-safe signal handlers — part of [008](008-cloud-training.md) for spot instances.

## Resolved findings (from implementation)

- **MoE aux loss is hooked manually, not read off the model output.** HF's `Gemma4ForCausalLM` does
  not surface routing load-balance loss (confirmed back in
  [plan 002](002-model-config.md#resolved-findings-from-implementation)). `AuxLossCollector` in
  [src/pumice/train.py](../../src/pumice/train.py) registers forward hooks on every
  `Gemma4TextRouter`, captures `(router_probabilities, top_k_index)` per forward, and computes the
  standard switch-transformer loss `N · Σ f_i · P_i`. Added to main loss with coefficient
  `aux_loss_coef=0.01` (Mixtral default).
- **Router returns a 3-tuple**
  `(router_probabilities[B·S, N], top_k_weights[B·S, K], top_k_index[B·S, K])`. The hook caches the
  first and third — the second is for computing routed-expert outputs and isn't needed for
  load-balancing math.
- **Uniform-routing baseline aux loss = `top_k`**, not 1.0. For top-k routing, each expert's
  fraction-routed under uniform allocation is `K/N`, so the loss evaluates to
  `N · N · (K/N) · (1/N) = K`. The 32-expert / top-2 preset starts at ~2.0 aux loss (confirmed in
  the live smoke); if it stays there the router is uniform; collapse would show as the loss drifting
  toward `N = num_experts`.
- **Checkpoint integration needed `save_model` not `save_file`.** `tie_word_embeddings=True` means
  `lm_head.weight` is an alias for `embed_tokens.weight`; raw safetensors refuses to save aliased
  tensors. Fixed in [src/pumice/checkpoint.py](../../src/pumice/checkpoint.py) by using
  `safetensors.torch.save_model` on save and `load_model(..., strict=False)` + `model.tie_weights()`
  on load.
- **MPS sync in the log-step timer.** Same async-op issue as plan 004 — fixed inline via a `_sync()`
  helper shared between train.py and profile.py (currently duplicated; worth consolidating into a
  `pumice.device` module when there's a third caller).
- **Scheduler never reaches exactly `final_ratio=0.1`** because cosine reaches `progress=1.0` only
  one step past `total_steps`. At step `total_steps - 1` the lr lands at ~`final_ratio + ε` for
  small ε. Not worth fixing; the step after that is the final-save checkpoint, not training.

## Smoke results (M2 Max, MPS fp32, tiny preset, synthetic data)

```
step=     0 loss=12.5339 aux=2.0002 lr=3.00e-06 gnorm=28.93 tok/s=584
step=     1 loss=12.5088 aux=2.0006 lr=6.00e-06 gnorm=24.06 tok/s=2,214
...
step=     9 loss=12.4396 aux=2.0009 lr=3.00e-05 gnorm=24.58 tok/s=2,301
# Resume after kill:
step=    10 loss=12.4937 aux=2.0007 lr=3.30e-05 gnorm=30.73 tok/s=613
step=    11 loss=12.5120 aux=2.0003 lr=3.60e-05 gnorm=23.66 tok/s=2,269
```

Loss stays near `ln(vocab_size) = 12.47` as expected for untrained weights; aux loss sits at
`top_k=2` (uniform routing at init); LR schedule continues cleanly across the resume boundary.

## Known unknowns (for later)

- **Warmup length** currently defaults to 100 steps — fine for tiny-preset smokes. For a real
  10B-token run, 2000 steps is the Llama/Gemma convention; tune in plan 008.
- **Peak LR for the 1.7B MoE.** 3e-4 is Granite/Llama territory and should work, but MoE often
  prefers slightly lower. Consider 2e-4 if early loss diverges or if gradient norms blow up.
- **`aux_loss_coef=0.01`** is a Mixtral default. If experts collapse (aux loss drifts toward
  `num_experts`), raise it; if main loss is poisoned by aux (slow learning), lower it.

## Eval loop — deferred

The original plan called for a held-out perplexity eval every N steps. Punted for v0:
monotonically-decreasing training loss over 1000 steps on real data is enough to prove the loop
works. Eval harness is a plan 008 addition when we commit to a real cloud run.

## Non-features (deferred to 008)

- DDP / multi-GPU.
- Gradient checkpointing — add if memory-constrained; not needed on H100 for 1.7B.
- Expert-level sharding — not needed at 32 experts × 1.7B scale.
- Preemption-safe SIGTERM handler — part of [008](008-cloud-training.md) for spot instances.
- wandb / tensorboard logging — stdout is enough for v0; a ~20-LOC logger swap when wanted.

## Success criteria

- `uv run pytest tests/test_train.py` — all 5 tests pass (param-group split, scheduler shape,
  aux-collector zero case, aux-collector balanced case, end-to-end tiny smoke with checkpoint
  resume).
- `uv run python -m pumice.train --size tiny --synthetic --total-steps 10 --save-every 5` runs
  end-to-end locally in <30s, produces a checkpoint at step 4, resumable at step 5 on next
  invocation (verified — see smoke output above).
- On real data (`--size 1.7B` on cloud hardware, FineWeb-Edu stream), loss curve is monotonically
  decreasing over 1000 steps. **To be measured once plan 008 provisions hardware.**
- Tokens/sec ≥ 50% of the raw forward+backward throughput from
  [004-shape-profiler.md](004-shape-profiler.md).

## Out of scope

- Fine-tuning / instruction tuning / RLHF — pretraining only.
- Evaluation on standard benchmarks (MMLU, HumanEval, etc.) — perplexity is enough for v0.
