import resource
import sys
import time

import torch
from transformers import Gemma4ForCausalLM

from pumice.config import build_config, count_params


def _peak_mem_gb(device: str) -> float:
    """Peak memory in GB. For CUDA uses torch's exact counter; for CPU/MPS falls
    back to process RSS via getrusage (MPS uses unified memory so this captures
    the real cost)."""
    if device.startswith("cuda"):
        return torch.cuda.max_memory_allocated() / 1e9
    # ru_maxrss unit: bytes on Darwin/BSD, kibibytes on Linux.
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scale = 1 if sys.platform == "darwin" else 1024
    return maxrss * scale / 1e9


def _pick_device() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if torch.backends.mps.is_available():
        # BF16 on MPS is inconsistent across torch versions and across Gemma 4 ops;
        # fp32 is slower but reliably works. Revisit if MPS BF16 becomes stable.
        return "mps", torch.float32
    return "cpu", torch.float32


def profile(size: str = "1.7B", batch_size: int = 2, seq_len: int = 512) -> dict:
    """Instantiate the preset on local hardware, run one fwd+bwd pass, return a report.

    Returns a dict with keys: size, device, dtype, total_params, active_params, loss,
    forward_ms, backward_ms, tokens_per_sec, peak_mem_gb. On CUDA, peak_mem_gb is
    the exact torch counter; on CPU/MPS it's process RSS (includes interpreter +
    loaded libraries, but a reliable proxy for "does this model fit").
    """
    config = build_config(size)
    total_params, active_params = count_params(size)
    device, dtype = _pick_device()

    model = Gemma4ForCausalLM(config).to(device=device, dtype=dtype)
    model.train()

    inputs = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)
    labels = inputs.clone()

    def sync() -> None:
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()

    # Warmup — first pass triggers lazy init on MPS and primes caches.
    out = model(input_ids=inputs, labels=labels)
    out.loss.backward()
    model.zero_grad(set_to_none=True)
    sync()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    out = model(input_ids=inputs, labels=labels)
    sync()
    t_fwd = time.perf_counter() - t0

    t0 = time.perf_counter()
    out.loss.backward()
    sync()
    t_bwd = time.perf_counter() - t0

    peak_mem_gb = _peak_mem_gb(device)
    tokens = batch_size * seq_len

    report = {
        "size": size,
        "device": device,
        "dtype": str(dtype).removeprefix("torch."),
        "total_params": total_params,
        "active_params": active_params,
        "loss": out.loss.item(),
        "forward_ms": t_fwd * 1000,
        "backward_ms": t_bwd * 1000,
        "tokens_per_sec": tokens / (t_fwd + t_bwd),
        "peak_mem_gb": peak_mem_gb,
    }
    return report


def _format_report(r: dict) -> str:
    lines = [
        f"preset:         {r['size']}",
        f"device / dtype: {r['device']} / {r['dtype']}",
        f"total params:   {r['total_params'] / 1e9:.3f}B",
        f"active params:  {r['active_params'] / 1e9:.3f}B",
        f"loss:           {r['loss']:.4f}",
        f"forward:        {r['forward_ms']:.1f} ms",
        f"backward:       {r['backward_ms']:.1f} ms",
        f"tokens/sec:     {r['tokens_per_sec']:.1f}",
        f"peak mem (GB):  {r['peak_mem_gb']:.2f}",
    ]
    return "\n".join(lines)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="pumice.profile")
    parser.add_argument("--size", default="1.7B", choices=["tiny", "1.7B", "16B", "32B"])
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seq", type=int, default=512)
    args = parser.parse_args()
    report = profile(size=args.size, batch_size=args.batch, seq_len=args.seq)
    print(_format_report(report))


if __name__ == "__main__":
    main()
