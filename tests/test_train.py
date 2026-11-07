import math

import torch

from pumice.train import (
    AuxLossCollector,
    TrainConfig,
    _synthetic_iterator,
    make_optimizer,
    make_param_groups,
    make_scheduler,
    train,
)


class _TinyMoEModel(torch.nn.Module):
    """Model with a 'norm' weight and a biased linear so param-group splitting has
    something to classify. Not a real Gemma4 model."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(4, 4, bias=True)
        self.norm = torch.nn.LayerNorm(4)


def test_make_param_groups_splits_norms_and_biases_out_of_decay():
    model = _TinyMoEModel()
    groups = make_param_groups(model, weight_decay=0.1)
    assert len(groups) == 2
    decay, no_decay = groups

    decay_names = {
        name for name, p in model.named_parameters() if any(p is q for q in decay["params"])
    }
    no_decay_names = {
        name for name, p in model.named_parameters() if any(p is q for q in no_decay["params"])
    }

    assert decay_names == {"linear.weight"}
    assert no_decay_names == {"linear.bias", "norm.weight", "norm.bias"}
    assert decay["weight_decay"] == 0.1
    assert no_decay["weight_decay"] == 0.0


def test_scheduler_warmup_then_cosine():
    model = _TinyMoEModel()
    opt = make_optimizer(model, lr=1.0)  # unit peak so lr == multiplier
    sched = make_scheduler(opt, warmup_steps=10, total_steps=100, final_ratio=0.1)

    opt.step()  # scheduler requires an optimizer step before get_last_lr
    lrs = []
    for _ in range(100):
        lrs.append(sched.get_last_lr()[0])
        sched.step()

    assert lrs[0] == 0.0
    assert abs(lrs[9] - 0.9) < 1e-6
    assert abs(lrs[10] - 1.0) < 1e-6  # peak at end of warmup
    # Cosine decay monotonically decreases over the remaining steps.
    tail = lrs[10:]
    assert all(a >= b for a, b in zip(tail, tail[1:], strict=False))
    # Final step lands near final_ratio=0.1 but not exactly, since cosine doesn't
    # reach progress=1.0 until one step past total_steps.
    assert abs(lrs[-1] - 0.1) < 1e-2


def test_aux_collector_zero_when_no_forward_run():
    class _NoRouterModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(2, 2)

    model = _NoRouterModel()
    c = AuxLossCollector(model, num_experts=4, top_k=2)
    assert c.compute().item() == 0.0
    c.close()


def test_aux_collector_balanced_routing_gives_loss_equal_to_top_k():
    """Switch-transformer loss = N * Σ f_i · P_i. Under uniform top-k routing each
    expert's fraction is top_k/N and probability is 1/N, so loss = top_k. (For
    top_k=1 this collapses to the canonical "uniform → 1.0" case.)"""
    n_tokens, n_experts, top_k = 8, 4, 2
    c = AuxLossCollector(model=torch.nn.Module(), num_experts=n_experts, top_k=top_k)
    probs = torch.full((n_tokens, n_experts), 1.0 / n_experts)
    indices = torch.tensor([[i % n_experts, (i + 1) % n_experts] for i in range(n_tokens)])
    c._cache.append((probs, indices))
    loss = c.compute().item()
    assert math.isclose(loss, float(top_k), rel_tol=1e-6)
    c.close()


def test_train_runs_tiny_without_nan(tmp_path):
    """End-to-end smoke: instantiate tiny model, train 3 steps on synthetic data,
    confirm checkpointing works and resume continues cleanly."""
    cfg = TrainConfig(
        size="tiny",
        total_steps=3,
        micro_batch_size=2,
        grad_accum_steps=1,
        seq_len=32,
        warmup_steps=2,
        log_every=1,
        save_every=2,
        checkpoint_dir=str(tmp_path / "ckpt"),
    )
    data = _synthetic_iterator(vocab_size=262144, batch_size=2, seq_len=32)
    train(cfg, data)

    # Checkpoint was saved at step 2 (end of step index 1 since save_every=2 fires
    # when (step+1) % save_every == 0).
    saved = sorted((tmp_path / "ckpt").iterdir())
    assert any(p.name.startswith("step_") for p in saved)

    # Resume: new TrainConfig pointing at the same dir should pick up at step+1.
    cfg_resume = TrainConfig(
        size="tiny",
        total_steps=5,
        micro_batch_size=2,
        grad_accum_steps=1,
        seq_len=32,
        warmup_steps=2,
        log_every=1,
        save_every=0,  # no save during resume
        checkpoint_dir=str(tmp_path / "ckpt"),
    )
    data_resume = _synthetic_iterator(vocab_size=262144, batch_size=2, seq_len=32)
    train(cfg_resume, data_resume)
