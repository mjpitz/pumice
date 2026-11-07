# 013 — MegaBlocks / DeepSpeed (replacing the stock PyTorch loop)

Parent: [000-kickoff.md](000-kickoff.md) Depends on: [007-training-loop.md](007-training-loop.md),
[008-cloud-training.md](008-cloud-training.md) Related:
[010-production-model.md](010-production-model.md)

**Status:** deferred — no work started. Captures what it would take to replace pumice's
stock-PyTorch training path with a specialized stack (MegaBlocks for MoE kernels, DeepSpeed for
distributed training + ZeRO sharding). This is the throughput multiplier that
[010-production-model.md](010-production-model.md)'s "Reference: the frontier gap" section calls out
as the gap between pumice and frontier labs.

## Why consider this

Pumice's current stack is stock HF `Gemma4ForCausalLM` + torch DDP + torch AdamW +
`torch.autocast(bf16)`. Simple, maintainable, consistent with "reuse upstream choices faithfully."
It is also **2-5× slower per GPU-hour** than what specialized stacks achieve on the same hardware.
At the 10B-token WALKTHROUGH baseline that difference is $80 vs. $200 — negligible. At the 500B-1T
token "shareable personal" target in [010.A](010-production-model.md), it's $4-10k vs. $10-25k. The
multiplier compounds with compute budget.

Two candidates, chosen for different reasons:

- **MegaBlocks** — Trevor Gale's dropless-MoE library. Replaces the standard "route tokens to top-k
  experts, pad or drop to a capacity factor" routing with block-sparse GEMM operations that handle
  the irregular token-to-expert assignment directly. 1.5-3× throughput for MoE training, no token
  dropping (recovers the quality lost to capacity-factor truncation). Directly addresses pumice's
  architecture.
- **DeepSpeed** — Microsoft's training optimization library. ZeRO-1/2/3 sharding of optimizer /
  gradient / parameter state across ranks. DeepSpeed-MoE for expert parallelism. Ulysses sequence
  parallelism for long context. Big wins at >1-node scale, where current torch DDP replicates
  optimizer state across every rank (~2× memory waste).

## What a MegaBlocks integration looks like

Replace Gemma 4's MoE block with a MegaBlocks-backed variant:

- `transformers.models.gemma4.modeling_gemma4.Gemma4TextSparseMoeBlock` becomes a wrapper that
  routes through `megablocks.layers.moe.MoE` instead of the stock scatter-gather + matmul path.
- Done via a model-level monkey-patch at load time (preferred — one function) or a
  `Gemma4MegaBlocks` subclass (more invasive — maintenance commitment every Transformers release).
- The rest of the model (attention, embeddings, norms, lm_head) stays stock.
- Config translation: MegaBlocks has its own `MoEArgs` — needs an adapter from `Gemma4TextConfig`'s
  `num_experts` / `num_experts_per_tok` / `moe_intermediate_size` fields. One-time helper.

Pumice-side changes:

- `src/pumice/moe_backend.py` — new module exposing `wrap_with_megablocks(model)`
- `pumice train --moe-backend megablocks` flag
- Tests: numerical equivalence at low precision (MegaBlocks ≈ stock within fp16 tolerance on random
  inputs) and loss-match on a toy run

## What a DeepSpeed integration looks like

Replace torch DDP with DeepSpeed in the train loop:

- `deepspeed.initialize(model=model, optimizer=optimizer, config=ds_config)` instead of
  `DistributedDataParallel(model)`.
- ZeRO config file (JSON) alongside pumice's training config. Likely start at ZeRO-2 (shard
  optimizer + gradient state, keep params replicated) — simplest big win.
- SIGTERM handler changes: DeepSpeed has its own checkpoint API. Either pumice's `CheckpointManager`
  delegates to DeepSpeed's save/load, or we keep two parallel paths and pick at runtime. Delegation
  is cleaner.
- Remote sync still works — just points at the DeepSpeed-saved files.

Pumice-side changes:

- `src/pumice/train.py` grows a `--deepspeed-config PATH` flag
- `configs/deepspeed/zero2.json`, `configs/deepspeed/zero3.json` ship as starter templates
- Tests: 2-rank DeepSpeed smoke (analogous to the existing torch DDP smoke in
  [tests/test_distributed.py](../../tests/test_distributed.py))
- [008-cloud-training.md](008-cloud-training.md) runbook updates: DeepSpeed uses its own launcher,
  not torchrun

## Why probably MegaBlocks first

- **Architecture fit.** Pumice is specifically an MoE project; MegaBlocks is specifically an MoE
  optimization. Direct impedance match.
- **Scales with the model, not the cluster.** MegaBlocks helps even at single-GPU; DeepSpeed's
  biggest wins require multi-node. Pumice's budget-conscious path doesn't hit multi-node often.
- **Smaller scope.** One MoE block swap vs. an entire distributed-training refactor.
- **Quality side-effect.** Dropless routing eliminates the quality tax from capacity-factor
  truncation — a free win on top of throughput.

DeepSpeed makes sense once pumice regularly runs multi-node (16b/32b target shapes, or sustained
500B+ token runs where DDP's replicated optimizer state starts biting).

## Realistic effort

- **MegaBlocks integration:** 2-3 weeks engineering, mostly on the config adapter, numerical
  equivalence tests, and shaking out dtype/device bugs. Dependency is one new pyproject entry
  (`megablocks`) plus triton as a transitive requirement.
- **DeepSpeed integration:** 3-4 weeks engineering. More surface area (config files, checkpoint
  format, launcher differences).
- **Both together:** NOT additive. DeepSpeed-MoE has its own MoE optimizations that overlap
  partially with MegaBlocks. Pick one at a time; measure before stacking.

## Known unknowns

- **Transformers upstream churn.** Monkey-patching an HF internal module
  (`Gemma4TextSparseMoeBlock`) will break on major Transformers upgrades. Need a version-pin
  strategy or an upstream contribution (MegaBlocks has HF PRs for other MoE models — may be
  pre-integrated by the time this plan runs).
- **CUDA/ROCm only.** MegaBlocks requires triton. Triton on consumer NVIDIA is good; on Apple
  Silicon there's no path. DeepSpeed's optimized kernels are similar. Document explicitly;
  non-regression for Mac dev loop (the stock path stays the default).
- **Numerical equivalence.** MegaBlocks' block-sparse GEMM is not bit-exact with scatter-gather.
  Loss curves should match within noise over 100+ steps; verify before a long run.
- **DeepSpeed ZeRO-3 + MoE.** Parameter sharding of routed experts has sharp edges. Validated for
  dense models; MoE ZeRO-3 is less widely used. Start with ZeRO-2.
- **Checkpoint compatibility.** DeepSpeed-saved checkpoints are not directly loadable by stock HF
  without a convert step. The export path in [009-export-and-ollama.md](009-export-and-ollama.md)
  needs a convert-from-deepspeed branch.
- **Interaction with QLoRA path.** [012-qlora-pipeline.md](012-qlora-pipeline.md) uses bitsandbytes,
  which has had friction with both DeepSpeed ZeRO-3 and MegaBlocks historically. Validate
  compatibility if/when both land; may need to leave the PEFT path on the stock backend.

## Success criteria

- MegaBlocks path: `pumice train --size 2b --moe-backend megablocks` produces loss curves within
  noise of the stock path at **≥1.5× tokens/sec/GPU** throughput.
- DeepSpeed path: `pumice train --size 16b --deepspeed-config configs/deepspeed/zero2.json` fits in
  memory budgets that would OOM stock DDP at the same shape.
- Both paths continue to produce checkpoints consumable by `pumice export` → GGUF → Ollama without
  manual intervention.
- The stock path remains the default and the Mac dev-loop stays unaffected.

## Out of scope

- **Megatron-LM.** Different model-definition layer (NVIDIA's own transformer impl) — adopting it
  means abandoning stock `Gemma4ForCausalLM`, which is pumice's thesis. If you want Megatron-grade
  throughput, you're building a different project.
- **Custom Triton kernels for non-MoE paths.** FlashAttention, fused RoPE, etc. are already upstream
  in Transformers.
- **Replacing `torch.autocast` with APEX or a custom mixed-precision wrapper.** Stock autocast is
  sufficient for single-node.
- **Framework comparison as a public deliverable.** Pumice produces models, not papers. Measure
  enough to make the call; don't publish a benchmark suite.
- **FSDP.** Torch's own ZeRO-equivalent. Reasonable to revisit if DeepSpeed proves too heavy;
  tracked here only as an implicit alternative, not a separate plan.
