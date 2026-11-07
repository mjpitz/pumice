import math
import os
import signal
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import Gemma4ForCausalLM
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRouter

from pumice.checkpoint import CheckpointManager
from pumice.config import SIZES, build_config

# ---------------------------------------------------------------------------
# distributed


@dataclass
class _DistState:
    enabled: bool
    rank: int
    world_size: int
    local_rank: int

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @classmethod
    def from_env(cls) -> _DistState:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if world_size <= 1:
            return cls(enabled=False, rank=0, world_size=1, local_rank=0)
        return cls(
            enabled=True,
            rank=int(os.environ["RANK"]),
            world_size=world_size,
            local_rank=int(os.environ.get("LOCAL_RANK", "0")),
        )


def _init_distributed(state: _DistState) -> None:
    if not state.enabled:
        return
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(state.local_rank)


def _cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# device


def _pick_device(dstate: _DistState | None = None) -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        if dstate is not None and dstate.enabled:
            return f"cuda:{dstate.local_rank}", torch.bfloat16
        return "cuda", torch.bfloat16
    # torch 2.15 MPS does not implement distributed collectives (c10d::allgather_),
    # so under DDP we fall through to CPU even when MPS is otherwise available.
    if torch.backends.mps.is_available() and not (dstate is not None and dstate.enabled):
        return "mps", torch.float32
    return "cpu", torch.float32


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


# ---------------------------------------------------------------------------
# optimizer / scheduler


def make_param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """Split parameters into decay / no-decay groups per standard LLM pretraining recipe.

    Biases and 1D parameters (RMSNorm weights, LayerNorm weights) are excluded from
    weight decay. Everything else gets the full decay.
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def make_optimizer(
    model: torch.nn.Module,
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> AdamW:
    return AdamW(make_param_groups(model, weight_decay), lr=lr, betas=betas, eps=eps)


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    final_ratio: float = 0.1,
) -> LambdaLR:
    """Linear warmup over `warmup_steps`, then cosine decay from 1.0 to `final_ratio`."""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return final_ratio + (1.0 - final_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# MoE aux loss


class AuxLossCollector:
    """Hooks every Gemma4TextRouter and computes switch-transformer load-balancing
    loss from the captured router outputs.

    HF's Gemma 4 does not surface routing aux loss on the model output; without it
    the routers tend to collapse to a small subset of experts (expert underuse,
    wasted parameters). This collector attaches forward hooks, caches each layer's
    (full probabilities, selected indices) per forward, and the training loop calls
    .compute() to turn them into a scalar loss.
    """

    def __init__(self, model: torch.nn.Module, num_experts: int, top_k: int) -> None:
        self.num_experts = num_experts
        self.top_k = top_k
        self._handles: list[Any] = []
        self._cache: list[tuple[torch.Tensor, torch.Tensor]] = []

        def hook(_mod, _inputs, output):
            router_probs, _top_k_weights, top_k_index = output
            self._cache.append((router_probs, top_k_index))

        for module in model.modules():
            if isinstance(module, Gemma4TextRouter):
                self._handles.append(module.register_forward_hook(hook))

    def reset(self) -> None:
        self._cache.clear()

    def compute(self) -> torch.Tensor:
        """Return the mean per-layer load-balancing loss. Call *after* forward,
        *before* the next forward (then .reset())."""
        if not self._cache:
            return torch.tensor(0.0)
        losses = []
        for router_probs, top_k_index in self._cache:
            # Fraction of tokens routed to each expert.
            one_hot = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts)
            # one_hot: [B*S, top_k, E] → sum over top_k, mean over tokens → [E]
            fraction_routed = one_hot.sum(dim=1).float().mean(dim=0)
            # Mean router probability per expert.
            mean_prob = router_probs.mean(dim=0)
            # Switch-transformer loss: N * sum(f_i * P_i). Uniform allocation → loss = top_k.
            losses.append(self.num_experts * (fraction_routed * mean_prob).sum())
        return torch.stack(losses).mean()

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


# ---------------------------------------------------------------------------
# config + preemption


@dataclass
class TrainConfig:
    size: str = "2b"
    total_steps: int = 10
    micro_batch_size: int = 2
    grad_accum_steps: int = 1
    seq_len: int = 512
    lr: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 100
    grad_clip: float = 1.0
    aux_loss_coef: float = 0.01
    log_every: int = 1
    save_every: int = 500
    checkpoint_dir: str = "./checkpoints"
    seed: int = 42
    extra: dict[str, Any] = field(default_factory=dict)


class _PreemptFlag:
    """Shared SIGTERM-triggered flag. Checked at step boundaries so spot-instance
    preemption gets a chance to save before the 30s grace window closes."""

    def __init__(self) -> None:
        self.preempted = False

    def install(self, rank: int) -> None:
        def handler(signum, _frame):
            self.preempted = True
            print(
                f"[rank {rank}] signal {signum} received — will save at next step boundary",
                flush=True,
            )

        signal.signal(signal.SIGTERM, handler)


# ---------------------------------------------------------------------------
# training loop


def train(cfg: TrainConfig, data_iterator, data_stream=None, remote_sync=None) -> None:
    """Run the pretraining loop.

    `data_iterator` yields dicts with key "input_ids" shaped [micro_batch, seq_len].
    For the smoke test it can be a synthetic generator; for real runs it comes from
    `pumice.data.build_stream()` wrapped in a DataLoader.

    `data_stream` is the underlying HF IterableDataset (optional). When provided, its
    cursor is included in checkpoints so resume continues from the next unseen row.

    If run under torchrun (`WORLD_SIZE > 1`), initializes a DDP group, wraps the model,
    and only rank 0 logs and writes checkpoints.
    """
    dstate = _DistState.from_env()
    _init_distributed(dstate)
    device, dtype = _pick_device(dstate)
    torch.manual_seed(cfg.seed + dstate.rank)  # distinct RNG per rank

    preempt = _PreemptFlag()
    preempt.install(dstate.rank)

    model_config = build_config(cfg.size)
    model = Gemma4ForCausalLM(model_config).to(device=device, dtype=dtype)
    model.train()

    num_experts = model_config.num_experts
    top_k = model_config.top_k_experts
    aux_collector = AuxLossCollector(model, num_experts=num_experts, top_k=top_k)

    optimizer = make_optimizer(model, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = make_scheduler(optimizer, cfg.warmup_steps, cfg.total_steps)
    cp = CheckpointManager(cfg.checkpoint_dir, remote_sync=remote_sync)

    start_step = cp.resume_latest(model, optimizer, scheduler, data_stream=data_stream)

    if dstate.enabled:
        device_ids = [dstate.local_rank] if device.startswith("cuda") else None
        model = DistributedDataParallel(model, device_ids=device_ids)

    try:
        _run_loop(
            cfg,
            model,
            optimizer,
            scheduler,
            data_iterator,
            data_stream,
            cp,
            aux_collector,
            device,
            dstate,
            preempt,
            start_step,
        )
    finally:
        aux_collector.close()
        _cleanup_distributed()


def _underlying(model: torch.nn.Module) -> torch.nn.Module:
    """Return the real model behind a DDP wrapper (or the model itself)."""
    return model.module if hasattr(model, "module") else model


def _save_and_exit_if_preempted(
    preempt: _PreemptFlag,
    cp: CheckpointManager,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    data_stream: Any,
    step: int,
    loss: float,
    dstate: _DistState,
) -> None:
    if not preempt.preempted:
        return
    if dstate.enabled:
        dist.barrier()
    if dstate.is_main:
        cp.save(_underlying(model), optimizer, scheduler, data_stream, step=step, loss=loss)
        print(f"[rank 0] saved preemption checkpoint at step {step}; exiting", flush=True)
    if dstate.enabled:
        dist.barrier()
    _cleanup_distributed()
    sys.exit(0)


def _run_loop(
    cfg,
    model,
    optimizer,
    scheduler,
    data_iterator,
    data_stream,
    cp,
    aux_collector,
    device,
    dstate,
    preempt,
    start_step,
):
    batch_iter = iter(data_iterator)
    t0 = time.perf_counter()
    for step in range(start_step, cfg.total_steps):
        optimizer.zero_grad(set_to_none=True)
        step_main_loss = 0.0
        step_aux_loss = 0.0
        tokens_this_step = 0

        for _ in range(cfg.grad_accum_steps):
            batch = next(batch_iter)
            inputs = batch["input_ids"].to(device)
            labels = inputs
            tokens_this_step += inputs.numel()

            aux_collector.reset()
            out = model(input_ids=inputs, labels=labels)
            aux = aux_collector.compute().to(out.loss)
            loss = (out.loss + cfg.aux_loss_coef * aux) / cfg.grad_accum_steps

            loss.backward()
            step_main_loss += out.loss.item() / cfg.grad_accum_steps
            step_aux_loss += aux.item() / cfg.grad_accum_steps

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        scheduler.step()

        if dstate.is_main and ((step + 1) % cfg.log_every == 0 or step == start_step):
            _sync(device)
            elapsed = time.perf_counter() - t0
            global_tokens_per_step = tokens_this_step * dstate.world_size
            tok_per_sec = global_tokens_per_step * cfg.log_every / max(1e-9, elapsed)
            lr_now = scheduler.get_last_lr()[0]
            from pumice.profile import _peak_mem_gb

            peak_mem = _peak_mem_gb(device)
            print(
                f"step={step:>6d} loss={step_main_loss:.4f} aux={step_aux_loss:.4f} "
                f"lr={lr_now:.2e} gnorm={float(grad_norm):.2f} tok/s={tok_per_sec:,.0f} "
                f"peak_mem_gb={peak_mem:.2f}",
                flush=True,
            )
            t0 = time.perf_counter()

        if cfg.save_every > 0 and (step + 1) % cfg.save_every == 0:
            if dstate.enabled:
                dist.barrier()
            if dstate.is_main:
                cp.save(
                    _underlying(model),
                    optimizer,
                    scheduler,
                    data_stream,
                    step=step,
                    loss=step_main_loss,
                )
            if dstate.enabled:
                dist.barrier()

        _save_and_exit_if_preempted(
            preempt, cp, model, optimizer, scheduler, data_stream, step, step_main_loss, dstate
        )


# ---------------------------------------------------------------------------
# CLI


def _synthetic_iterator(vocab_size: int, batch_size: int, seq_len: int):
    """Infinite stream of random-token batches — for the tiny-config smoke."""
    while True:
        yield {"input_ids": torch.randint(0, vocab_size, (batch_size, seq_len))}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="pumice.train")
    parser.add_argument("--size", default="2b", choices=list(SIZES))
    parser.add_argument("--total-steps", type=int, default=10)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--checkpoint-dir", default="./checkpoints")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="use random tokens instead of real data (for smoke runs)",
    )
    parser.add_argument(
        "--data-files",
        default=None,
        help="local parquet glob to train from; bypasses HF streaming (see WALKTHROUGH)",
    )
    parser.add_argument(
        "--remote",
        default=None,
        help="remote offload URI, e.g. s3://bucket/prefix or hf://user/repo",
    )
    args = parser.parse_args()

    cfg = TrainConfig(
        size=args.size,
        total_steps=args.total_steps,
        micro_batch_size=args.batch,
        grad_accum_steps=args.accum,
        seq_len=args.seq,
        lr=args.lr,
        warmup_steps=args.warmup,
        log_every=args.log_every,
        save_every=args.save_every,
        checkpoint_dir=args.checkpoint_dir,
    )

    data_stream = None
    if args.synthetic:
        model_cfg = build_config(cfg.size)
        data = _synthetic_iterator(model_cfg.vocab_size, cfg.micro_batch_size, cfg.seq_len)
    else:
        from torch.utils.data import DataLoader

        from pumice.data import build_stream

        dstate = _DistState.from_env()
        data_stream = build_stream(block_size=cfg.seq_len, data_files=args.data_files)
        if dstate.enabled:
            from datasets.distributed import split_dataset_by_node

            data_stream = split_dataset_by_node(
                data_stream, rank=dstate.rank, world_size=dstate.world_size
            )
        data = iter(DataLoader(data_stream, batch_size=cfg.micro_batch_size))

    remote_sync = None
    if args.remote:
        from pumice.sync import sync_from_uri

        remote_sync = sync_from_uri(args.remote)

    train(cfg, data, data_stream=data_stream, remote_sync=remote_sync)


if __name__ == "__main__":
    main()
