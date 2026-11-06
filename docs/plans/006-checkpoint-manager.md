# 006 — Checkpoint Manager (Deferred Stub)

Parent: [000-kickoff.md](000-kickoff.md) Depends on: [002-model-config.md](002-model-config.md)

Status: **deferred** — not part of the kickoff bundle. Needed before any training run that spans
more than an hour, and before [008-cloud-training.md](008-cloud-training.md) (spot instances require
resumable training).

## Scope

Carry forward the design from [002-training.md:128-192](../designs/002-training.md#L128-L192) with
these changes:

1. **safetensors instead of pickle.** `torch.save` + `torch.load` use pickle, which is a security
   hole and brittle across torch versions. Use `safetensors.torch.save_file` for weights; stash
   non-tensor state (step, RNG, dataloader cursor) in a sidecar JSON.
2. **Full training state, not just weights.** Save:
   - model `state_dict`
   - optimizer `state_dict`
   - LR scheduler `state_dict`
   - RNG state (`torch.get_rng_state()`, `numpy.random.get_state()`, `random.getstate()`, CUDA RNG
     via `torch.cuda.get_rng_state_all()`)
   - current training step
   - current dataloader position (for iterable datasets, this means `StatefulDataLoader` from
     `torchdata` or manual step-counting)
3. **Atomic write.** Already in the original design; keep the `temp + os.replace` pattern.
4. **Remote offload.** Optional S3/R2 push after each local save, so checkpoints survive instance
   termination. Local `max_to_keep=2` to bound disk usage; remote ring-buffer separate.
5. **Save cadence.** Every 500 steps per [002:36-37](../designs/002-training.md#L36-L37), plus a
   final `pretrained/` save at end of training using `model.save_pretrained(...)` so the export
   pipeline ([009-export-and-ollama.md](009-export-and-ollama.md)) has a standard-layout directory
   to consume.

## Known unknowns

- **Dataloader resume.** `datasets.IterableDataset` doesn't support deterministic resume out of the
  box. Options: `torchdata.StatefulDataLoader`, or step-skip on resume (cheap but wastes tokens), or
  a custom cursor.
- **Remote storage choice.** S3 is default; R2 is cheaper for egress. Decide in
  [008-cloud-training.md](008-cloud-training.md) based on provider.

## Success criteria

- Write a checkpoint, kill the process mid-step, restart, resume: loss curve shows no discontinuity.
- Checkpoint directory is portable — can be loaded on a different machine with a fresh venv.

## Out of scope

- Training-loop integration (lives in [007-training-loop.md](007-training-loop.md)).
- Distributed checkpointing sharded across DDP ranks — not needed at the 1.5B scale; defer until
  actually needed.
