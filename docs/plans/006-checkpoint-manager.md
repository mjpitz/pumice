# 006 — Checkpoint Manager

Parent: [000-kickoff.md](000-kickoff.md) Depends on: [002-model-config.md](002-model-config.md)

## Scope

Atomic, resumable training checkpoints. Carries forward the design from
[002-training.md:128-192](../designs/002-training.md#L128-L192) with concrete choices made for file
layout, serialization split, and dataloader state.

## On-disk layout

Each saved step materialises as a directory:

```
checkpoints/
├── step_0000000500/
│   ├── model.safetensors      ← model weights
│   ├── training_state.pt      ← optimizer + scheduler + RNG + step (torch.save)
│   ├── data_state.json        ← HF IterableDataset.state_dict() output
│   └── metadata.json          ← step, loss, timestamp (human-readable)
└── latest.txt                  ← integer step of newest complete save
```

**Why the split:**

- `model.safetensors` — model weights go through `safetensors.torch.save_file`. No pickle, portable
  across torch versions.
- `training_state.pt` — optimizer state is a nested mix of tensors + Python scalars + lists; it
  doesn't fit safetensors cleanly. `torch.save` with `weights_only=False` on load is the standard HF
  pattern here. Pickle risk is lower on operator-owned optimizer files than on untrusted model
  weights, which is why the split is worth it.
- `data_state.json` — small, human-readable, independently inspectable.
- `metadata.json` — operator-facing summary for `ls`/`cat` debugging.

## Atomicity

Writes land in `step_*.tmp/` first, then `os.rename` into place. `latest.txt` is written via
`os.replace` from `latest.txt.tmp`. A crashed save leaves at most a half-written `.tmp` directory
and never corrupts the `latest.txt` pointer.

## Resolved findings (from implementation)

- **Dataloader resume is a solved problem in `datasets 5.1.0`.** `IterableDataset.state_dict()`
  returns `{"examples_iterable": {"shard_idx", "shard_example_idx", ...}, "epoch": N}` — small,
  JSON-serialisable, and `load_state_dict()` resumes at exactly the next item. No need for
  `torchdata.StatefulDataLoader` or manual step-skip. Verified by the round-trip test in
  [tests/test_checkpoint.py](../../tests/test_checkpoint.py).
- **MPS RNG is a separate namespace.** `torch.get_rng_state()` only covers CPU; MPS needs
  `torch.mps.get_rng_state()`, CUDA needs `torch.cuda.get_rng_state_all()` (list, one per device).
  The implementation saves all three when their backend is live.
- **`torch.load` requires `weights_only=False`** for anything beyond a plain tensor state_dict.
  Setting it explicitly suppresses the deprecation-warning flood. Risk is accepted: these files are
  operator-written, not downloaded.
- **Serialization size for the 1.7B preset** will be ~3.4 GB per step (1.7B × 2 bytes BF16 for
  weights) + ~7 GB for AdamW optimizer state (two fp32 moments per param) = ~10 GB per checkpoint.
  At `max_to_keep=2` that's 20 GB on disk — fine for cloud instances with NVMe. S3 upload
  ring-buffer for crash survival handled in [008](008-cloud-training.md).

## Integration contract

```python
from pumice.checkpoint import CheckpointManager

cp = CheckpointManager("./checkpoints", max_to_keep=2)

# At training startup:
start_step = cp.resume_latest(model, optimizer, scheduler, data_stream)
# → 0 if no checkpoint, else the step to continue training from.

# During training loop (plan 007):
for step in range(start_step, total_steps):
    ...
    if step % 500 == 0:
        cp.save(model, optimizer, scheduler, data_stream, step=step, loss=loss.item())
```

Each of `optimizer`, `scheduler`, `data_stream` is optional — passing `None` skips that component.
Useful for unit tests and for pre-training phases where no scheduler exists yet.

## Success criteria

- `uv run pytest tests/test_checkpoint.py` — six tests, all passing: model weight round-trip,
  optimizer moment round-trip, RNG round-trip, prune keeps newest N, dataloader resume continues at
  next item, no `.tmp` dir leaks.
- Write checkpoint, kill mid-training, restart, resume: loss curve has no discontinuity. (Validated
  end-to-end once plan 007 lands.)
- Checkpoint directory portable across machines with a fresh venv.

## Deferred to plan 008 (cloud training)

- **Remote offload** to S3/R2 after each local save. Provider choice depends on plan 008's compute
  provider pick (RunPod = R2 for egress; AWS = native S3).
- **SIGTERM handler** that calls `cp.save(...)` before exit, so spot preemption is survivable with
  <30s grace.
- **FSDP sharded checkpoints** — not needed at the 1.7B scale; revisit if we scale past the 32B
  preset.

## Deferred to plan 009 (export)

- **`model.save_pretrained(pretrained/)`** at end-of-training produces an HF-format directory for
  `convert_hf_to_gguf.py`. This is architecturally separate from the resumable training checkpoint —
  the latter is lower-level and change-frequency is much higher.

## Out of scope

- Multi-corpus mix-state (single corpus for v0, so a single `data_state.json` suffices).
- Rollback-to-previous-checkpoint command — easy to add, not needed for v0.
