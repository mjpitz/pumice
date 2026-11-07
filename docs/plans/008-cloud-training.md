# 008 — Cloud Training (Deferred Stub)

Parent: [000-kickoff.md](000-kickoff.md) Depends on:
[006-checkpoint-manager.md](006-checkpoint-manager.md), [007-training-loop.md](007-training-loop.md)

Status: **deferred** — spends money. Do not execute until all upstream plans are green and the
budget gate is explicitly approved.

## Scope

Wrap the single-GPU loop in DDP, provision a cloud instance, run the full 10B-token pretraining,
survive spot-instance preemption, land a trained checkpoint.

## Provider choice

[002-training.md:21-26](../designs/002-training.md#L21-L26) lists four options. The ranking:

1. **RunPod Spot H100** — cheapest per step, highest preemption risk, best fit if
   [006-checkpoint-manager.md](006-checkpoint-manager.md) is solid. **Recommended default.**
2. **Lambda Labs On-Demand A100** — more expensive, no preemption. Fallback if RunPod spot is
   unavailable.
3. **AWS Managed Spot** — more expensive than RunPod, no advantage unless the team is already on
   AWS. Skip.
4. **AWS On-Demand** — only if there's a specific reason (e.g. compliance). ~4× the cost.

## Budget gate

Before provisioning anything:

1. Run [004-shape-profiler.md](004-shape-profiler.md) at "1.7B" on the chosen cloud instance for 100
   steps. Record real tokens/sec.
2. Compute: `estimated_hours = 10e9 tokens / tokens_per_sec / 3600`.
3. Compute: `estimated_cost = estimated_hours * hourly_rate * 1.3` (30% buffer for restarts).
4. **If `estimated_cost` exceeds 2× the number in
   [002-training.md:21-26](../designs/002-training.md#L21-L26), stop and re-plan.** The original
   doc's $81 figure assumed ideal FLOPs utilisation; realistic PyTorch MoE throughput on H100 is
   30–50% of peak, so a 3–5× overrun is plausible.

## DDP wrapping

- `torch.distributed.init_process_group(backend="nccl")`
- `DistributedDataParallel(model, device_ids=[local_rank])`
- `datasets.distributed.split_dataset_by_node(...)` for sharded streaming
- Mixed-precision via `torch.amp.autocast` as in [007](007-training-loop.md); no changes needed.

## Preemption survival

- `SIGTERM` handler → finish current micro-batch → save checkpoint → exit 0.
- RunPod spot sends SIGTERM 30s before preemption; the handler must complete in <30s. Save async if
  needed.
- On restart: `CheckpointManager.resume` → continue.

## Known unknowns

- **Real throughput on a custom-shape Gemma 4 MoE.** Published numbers are for the shipped
  checkpoints; a 1.7B custom shape may be faster or slower per token.
- **MoE expert load balance in practice.** If experts are poorly balanced, effective throughput
  drops. Monitor the aux loss and per-expert utilization.
- **Checkpoint upload bandwidth.** 1.7B BF16 = ~3GB per checkpoint. S3 upload at a few hundred Mbps
  = 1–2 min per save. Acceptable at 500-step cadence.

## Success criteria

- 10B tokens consumed, final checkpoint saved.
- Perplexity at end of training is better than at step 1000 (sanity).
- Total cost within 2× the pre-run estimate.

## Out of scope

- Multi-node training — single-node 8×H100 is enough for 1.7B.
- Model sharding (FSDP / ZeRO-3) — not needed at this scale.
- Instance orchestration beyond manual provisioning — Terraform/Pulumi overkill for a one-shot
  pretrain.
