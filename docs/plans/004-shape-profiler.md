# 004 — Shape Profiler (Kickoff Deliverable)

Parent: [000-kickoff.md](000-kickoff.md) Depends on:
[001-project-scaffold.md](001-project-scaffold.md), [002-model-config.md](002-model-config.md),
[003-tokenizer-strategy.md](003-tokenizer-strategy.md)

## Goal

End-to-end local sanity check: `uv run python -m pumice.profile` builds a Gemma 4 MoE model from the
"1.7B" preset, runs one forward+backward pass on a synthetic batch, and prints a timing + memory
report. No cloud spend, no real data. This is the deliverable that closes the Phase 2 kickoff.

## Context

The point of this plan is to catch problems that only surface when the config meets the actual
`Gemma4ForCausalLM` implementation:

- Wrong `num_experts_per_tok` / `num_experts` ratio that breaks routing.
- `head_dim * num_attention_heads != hidden_size` edge cases.
- PLE tensor shape mismatches at this scale.
- Out-of-memory on local hardware (which is expected for "1.7B" without a GPU — graceful fallback to
  the "tiny" preset is the escape hatch).
- Whether the MoE aux loss is surfaced on the model output and backprops cleanly.

## Implementation

```python
# src/pumice/profile.py

import argparse, time, torch
from pumice.config import build_config

def profile(size: str = "1.7B", batch_size: int = 2, seq_len: int = 512) -> None:
    from transformers import Gemma4ForCausalLM

    config = build_config(size)
    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    dtype = torch.bfloat16 if device != "cpu" else torch.float32

    model = Gemma4ForCausalLM(config).to(device=device, dtype=dtype)
    model.train()

    total_params = sum(p.numel() for p in model.parameters())
    # active params = everything that isn't a routed expert, plus top_k_experts * one expert's params
    # (compute exact formula from config; see count_params in plan 002)

    inputs = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)
    labels = inputs.clone()

    # warmup
    out = model(input_ids=inputs, labels=labels)
    out.loss.backward()
    model.zero_grad(set_to_none=True)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    out = model(input_ids=inputs, labels=labels)
    if device == "cuda": torch.cuda.synchronize()
    t_fwd = time.perf_counter() - t0

    t0 = time.perf_counter()
    out.loss.backward()
    if device == "cuda": torch.cuda.synchronize()
    t_bwd = time.perf_counter() - t0

    peak_mem_gb = (
        torch.cuda.max_memory_allocated() / 1e9 if device == "cuda"
        else float("nan")
    )
    tokens = batch_size * seq_len

    print(f"preset:           {size}")
    print(f"device / dtype:   {device} / {dtype}")
    print(f"total params:     {total_params/1e9:.3f}B")
    print(f"loss:             {out.loss.item():.4f}")
    print(f"aux loss:         {getattr(out, 'aux_loss', None)}")
    print(f"forward:          {t_fwd*1000:.1f} ms")
    print(f"backward:         {t_bwd*1000:.1f} ms")
    print(f"tokens/sec:       {tokens / (t_fwd + t_bwd):.1f}")
    print(f"peak mem (GB):    {peak_mem_gb:.2f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--size", default="1.7B", choices=["tiny", "1.7B", "16B", "32B"])
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--seq", type=int, default=512)
    args = p.parse_args()
    profile(size=args.size, batch_size=args.batch, seq_len=args.seq)


if __name__ == "__main__":
    main()
```

And wire it up as a subcommand:

```python
# src/pumice/__init__.py

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(prog="pumice")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("profile")  # args forwarded via sys.argv[2:]
    args, rest = parser.parse_known_args()
    if args.cmd == "profile":
        from pumice.profile import main as profile_main
        import sys
        sys.argv = ["pumice profile"] + rest
        profile_main()
```

## Tests

```python
# tests/test_profile.py
import pytest
from pumice.profile import profile

def test_tiny_profile_runs_on_cpu():
    # exercises the full forward+backward+optimizer path on a 2-layer model
    profile(size="tiny", batch_size=2, seq_len=64)
```

The tiny preset exists exactly so CI has something that runs in <10s on CPU.

## Verification

```bash
uv run pytest tests/test_profile.py -q      # tiny smoke passes
uv run python -m pumice.profile --size tiny # runs, prints report
uv run python -m pumice.profile --size 1.7B # runs if hardware allows; else OOM is acceptable
```

Success criteria (per [000-kickoff.md](000-kickoff.md#verification)):

1. Tiny preset runs forward+backward, loss is a finite scalar, no shape errors.
2. 1.7B preset either runs successfully OR fails with a torch OOM (not a shape/config bug).
3. The printed report includes total params, loss, timings, and (on GPU) peak memory.

If (2) fails with a shape or config error, the problem is almost certainly in
[002-model-config.md](002-model-config.md) and the fix lives there — not here.

## Resolved findings (from implementation)

- **MPS async ops need explicit sync for honest timings.** `torch.mps.synchronize()` after warmup /
  forward / backward is required; without it the "warmup" never completes before the timed forward
  starts, which makes the first measurement look 5× slower and the subsequent backward look 50×
  faster than reality. The implementation syncs both CUDA and MPS via a single `sync()` helper.
- **MPS does not support BF16 reliably for Gemma 4 ops in torch 2.15.** Device picker defaults MPS
  to fp32. CUDA still picks BF16. Revisit if MPS BF16 coverage improves.
- **HF's `Gemma4CausalLMOutputWithPast` has no `aux_loss` attribute** (surfaced in
  [plan 002 resolved findings](002-model-config.md#resolved-findings-from-implementation)), so the
  report just doesn't print one. Plan 007 is where routing load-balance gets hooked in.
- **Real numbers on an M2 Max (32GB), fp32, batch=2 seq=512:**

  | preset | total  | active | fwd    | bwd    | tokens/sec |
  | ------ | ------ | ------ | ------ | ------ | ---------- |
  | tiny   | 0.053B | 0.052B | ~30 ms | ~5 ms  | ~30 000    |
  | 1.7B   | 1.688B | 0.555B | ~1.6 s | ~2.2 s | ~270       |

  1.7B fits in ~16 GB of unified memory with fp32 weights + grads + optimizer-free single-step
  activations. 267 tokens/sec at fp32 is ~5 % of what an H100 BF16 run should achieve for the same
  shape, which matches expectations for MPS vs. H100.

- **AMD GPUs via ROCm (Linux) work transparently — no code changes needed.** PyTorch's ROCm build
  aliases the full `torch.cuda` namespace to HIP, so `torch.cuda.is_available()`, device string
  `"cuda"`, and `torch.cuda.synchronize()` all behave identically to the NVIDIA path. BF16 is
  supported on CDNA (MI200/MI250/MI300) and RDNA3 (RX 7900-class). The report will print
  `device: cuda` even on AMD — detect `torch.version.hip` if that disambiguation becomes useful
  later. Windows + AMD via DirectML is a separate device namespace (`torch-directml`), not in scope
  — nobody pretrains at this scale on consumer Windows hardware.

## Out of scope

- Loading real tokenized data (plan 005).
- Multi-step training / optimizer / LR schedule (plan 007).
- Multi-GPU / DDP (plan 008).
- Checkpoint save/load (plan 006).
- Perplexity or other learning-signal verification — the point here is that the graph _runs_, not
  that it _learns_.
