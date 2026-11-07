# 008 — Cloud Training

Parent: [000-kickoff.md](000-kickoff.md) Depends on:
[006-checkpoint-manager.md](006-checkpoint-manager.md), [007-training-loop.md](007-training-loop.md)

**Status:** code is landed, tests pass. **Nothing in this plan has been executed against paid
compute.** Pulling the trigger is a separate, explicit, budget-approved step by the operator.

## What landed in-repo

Everything implementable without spending money is now in the codebase and tested:

- **DDP wrapping** in [src/pumice/train.py](../../src/pumice/train.py). Auto-detects torchrun
  (`WORLD_SIZE > 1`), initialises `torch.distributed` with `nccl`/`gloo`, wraps the model in
  `DistributedDataParallel`, shards the FineWeb-Edu stream with
  `datasets.distributed.split_dataset_by_node`, and gates all logging + checkpointing on rank 0 with
  `torch.distributed.barrier()` for coordination. Verified with
  `tests/test_distributed.py::test_ddp_two_ranks_tiny_run` (gloo on CPU, two ranks, 3 steps).
- **SIGTERM-based preemption handler.** `_PreemptFlag` installs a signal handler at train startup;
  the loop checks it at each step boundary, and if set triggers a barrier-coordinated final save and
  clean exit. Verified with
  `tests/test_distributed.py::test_sigterm_saves_checkpoint_and_exits_cleanly`.
- **Remote-offload interface** in [src/pumice/checkpoint.py](../../src/pumice/checkpoint.py).
  `CheckpointManager` grew an optional `remote_sync: Callable[[Path, int], None]` arg;
  `LocalMirrorSync(target_dir)` is a drop-in for testing. A real S3/R2/HF backend only has to
  implement the same callable signature — see "Remote offload for real" below.
- **Budget estimator** in [src/pumice/estimate.py](../../src/pumice/estimate.py). Pure math;
  `pumice estimate --tokens 10e9 --tps 5000 --rate 18.0` reports hours, cost, $/1B tokens with a 30%
  overhead factor.

## Resolved findings (from implementation)

- **macOS cannot host DDP's init_process_group without env help.** Default behaviour hangs on an
  IPv6 gai error. Fix in the test (and runbook): set `MASTER_ADDR=127.0.0.1`,
  `MASTER_PORT=<free port>`, `GLOO_SOCKET_IFNAME=lo0`. On Linux the defaults work.
- **torch 2.15 MPS does not implement distributed collectives** (`c10d::allgather_`). DDP on MPS
  raises `NotImplementedError` at `DistributedDataParallel.__init__`. `_pick_device()` in train.py
  falls through to CPU under DDP when CUDA is unavailable. Real cloud training will be on CUDA and
  use `nccl`.
- **Rank-0-only I/O must be barrier-wrapped.** Without `dist.barrier()` before and after `cp.save`,
  other ranks race ahead while rank 0 is writing. In practice this doesn't corrupt anything but it
  muddles step accounting. Both save and preempt-save are barrier-wrapped.
- **DDP wraps the model in a `module` attribute.** `CheckpointManager.save` needs the unwrapped
  model so safetensors sees the right state-dict keys. Helper `_underlying(model)` in train.py does
  this.
- **Per-rank RNG seed** is `cfg.seed + dstate.rank` so each rank's synthetic data (and any dropout,
  if later enabled) doesn't duplicate rank 0.

## Provider choice (unchanged from stub)

[002-training.md:21-26](../designs/002-training.md#L21-L26) lists four options. Ranking:

1. **RunPod Spot H100 (recommended default).** Cheapest per step; highest preemption risk. Mitigated
   by [006-checkpoint-manager.md](006-checkpoint-manager.md) and the SIGTERM handler.
2. **Lambda Labs On-Demand A100.** Fallback if RunPod spot is unavailable.
3. **AWS Managed Spot.** More expensive than RunPod, no advantage unless already on AWS. Skip.
4. **AWS On-Demand.** Only for specific compliance needs. ~4× cost.

## Budget gate — the runbook

Before provisioning the long training job, run the pilot to turn the theoretical estimate into a
measured one.

```bash
# 1. Pilot the 1.7B profile on the chosen cloud instance.
#    (This should take 2-3 minutes and cost single-digit dollars.)
uv run pumice profile --size 1.7B --batch 2 --seq 512

# 2. From the profile report, read `tokens/sec` (call it X).
#    On an 8×H100 BF16 node, expect roughly 5000-15000 tok/s for a 1.7B MoE
#    in pure PyTorch (no FlashAttention). CUDA Graphs or torch.compile would
#    push that higher but are out of scope for v0.

# 3. Compute the full-run estimate:
uv run pumice estimate --tokens 10e9 --tps <X> --rate <HOURLY_RATE_USD>

# 4. If estimated_cost exceeds 2× the number in 002-training.md:21-26, STOP.
#    The original $81 figure assumed ideal FLOPs utilisation; realistic PyTorch
#    MoE throughput on H100 is 30-50% of peak, so a 3-5× overrun is plausible.
```

## Runbook — the actual training launch

```bash
# Single-node, 8 GPUs, nccl backend. torchrun handles process spawn + rank
# assignment. No MASTER_ADDR/MASTER_PORT needed on Linux with --standalone.
torchrun \
  --nproc_per_node=8 \
  --standalone \
  -m pumice.train \
  --size 1.7B \
  --total-steps 20000 \
  --batch 4 \
  --accum 4 \
  --seq 4096 \
  --warmup 2000 \
  --lr 3e-4 \
  --log-every 10 \
  --save-every 500 \
  --checkpoint-dir /mnt/nvme/checkpoints \
  2>&1 | tee train.log
```

Global batch = `nproc * batch * accum * seq` = `8 * 4 * 4 * 4096` = **524k tokens/step**. 20 000
steps × 524k = **~10.5B tokens**, matching the budget target.

## Remote offload for real

The `remote_sync` interface accepts any `(local_dir, step) → None` callable. Two production
patterns:

```python
# S3 / R2 via AWS CLI (simplest, no new Python deps):
import subprocess
def s3_sync(local_dir, step):
    subprocess.run(
        ["aws", "s3", "sync", str(local_dir), f"s3://my-bucket/pumice/{local_dir.name}/"],
        check=True,
    )
cp = CheckpointManager("/mnt/nvme/checkpoints", remote_sync=s3_sync)

# HuggingFace Hub (uses huggingface_hub):
from huggingface_hub import HfApi
api = HfApi()
def hf_sync(local_dir, step):
    api.upload_folder(
        folder_path=str(local_dir),
        path_in_repo=f"pumice/{local_dir.name}",
        repo_id="mjpitz/pumice-checkpoints",
        repo_type="model",
    )
cp = CheckpointManager("/mnt/nvme/checkpoints", remote_sync=hf_sync)
```

For a 1.7B BF16 checkpoint (~3.4 GB weights + ~7 GB optimizer state ≈ 10 GB total), an upload at 1
Gbps takes ~80 seconds — longer than RunPod's 30 s SIGTERM grace window. For spot instances, do the
remote sync asynchronously in a background thread so local save completes fast enough to exit
cleanly.

## Known unknowns (open questions for the pilot)

- **Real throughput on this custom-shape Gemma 4 MoE.** Published numbers are for shipped
  checkpoints; a 1.7B shape with 32 experts, top-2 may be faster or slower per token. The budget
  gate measures this before committing.
- **Expert load balance.** `aux_loss` sits at `top_k=2` under uniform routing at init (plan 007 live
  smoke). If it drifts up toward `num_experts=32` during training, experts are collapsing — raise
  `aux_loss_coef` from 0.01 to 0.05 or higher. If it stays flat near 2 and main loss learns, routing
  is healthy.
- **Checkpoint upload cadence under preemption pressure.** If RunPod preempts frequently, the
  overhead of save+sync could dominate. Watch the ratio of saved checkpoints vs active training time
  in the first 2 hours; adjust `save_every` upward if needed.

## Deferred — add when actually needed

- **Multi-node training.** Single 8×H100 node suffices for 1.7B at 10B tokens.
- **FSDP / ZeRO-3 sharded model.** Not needed until we push past the 32B total preset.
- **Gradient checkpointing.** Enable only if activation memory becomes a constraint — not expected
  at 4096 seq × 1.7B on H100 80GB.
- **wandb / tensorboard.** Stdout + `tee train.log` is enough for v0; add a ~20-LOC logger swap when
  a real dashboard matters.
- **Perplexity eval loop.** Held-out slice of FineWeb-Edu + periodic eval. Sketch:
  `load_dataset("HuggingFaceFW/fineweb-edu", split="train", streaming=True).skip(1_000_000).take(1_000)`
  as the held-out slice; run model in eval mode every N steps.
- **Cost telemetry during training.** Print running cost every N steps using the estimator with
  observed tok/s so the operator can abort if actual cost is diverging from estimate.

## Success criteria

- `uv run pytest tests/test_distributed.py tests/test_estimate.py` — all 5 new tests pass.
- Pilot profile on cloud yields real tokens/sec; `pumice estimate` output is within 2× the original
  $81 proposal figure, OR the operator explicitly accepts the higher number.
- Full run consumes 10B tokens, final checkpoint saved, resumable across at least one simulated
  preemption without loss discontinuity.

## Out of scope

- Hands-on provisioning. The operator picks a provider, provisions, runs the pilot, runs the full
  job. This plan gives them every piece of code and every command they need.
