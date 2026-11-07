# 010 — From Baseline to a Shareable Personal Model

Parent: [000-kickoff.md](000-kickoff.md) Depends on: [008-cloud-training.md](008-cloud-training.md),
[009-export-and-ollama.md](009-export-and-ollama.md)

**Status:** deferred — no work started. Captures the gap between the model pumice produces at the
end of [WALKTHROUGH.md](../../WALKTHROUGH.md) (a 2b-active MoE trained on 10B tokens of FineWeb-Edu)
and a model that's good enough for **personal use and open sharing**. It exists so we know what
we're signing up for when we decide to go there.

Scope deliberately excludes anything that only matters for running this as a service — no production
serving infra, no red-teaming program, no content-moderation pipeline. If that changes later, those
workstreams go in their own plan.

## What pumice produces today

The current end-of-walkthrough artifact is a **basic, under-trained base LM**:

- 2b-total / 0.56B-active MoE, Gemma-4 arch
- Trained on 10B tokens of FineWeb-Edu — ~90% Chinchilla-optimal, ~30-700× less than published open
  models at similar size (see table below)
- No post-training (no SFT, no DPO/RLHF, no chat template)
- No evaluation beyond "loss curve decreases"

Expected behavior when prompted:

- Grammatical English words, correct local syntax
- No coherent reasoning, Q&A, or long-range sense
- "Hello world!" → "Hello world! The system was designed to…" (plausible-looking continuation, no
  actual meaning)
- Comparable to GPT-1-era quality: a model that knows English exists but has no useful knowledge,
  instruction-following, or chat behavior

Calibration against published small-LM runs:

| model               | params           | training tokens | tokens/param |
| ------------------- | ---------------- | --------------- | ------------ |
| SmolLM-1.7B         | 1.7B             | 1T              | 588          |
| TinyLlama-1.1B      | 1.1B             | 3T              | 2 700        |
| Qwen2-0.5B          | 0.5B             | 7T              | 14 000       |
| **pumice 2b @ 10B** | **0.56B active** | **10B**         | **~18**      |

## The gap, by category

Four workstreams separate "pumice baseline" from "shareable personal LM".

### A — Scale training (the biggest single lift)

Push from 10B tokens to **500B–1T tokens**. Expected cost on RunPod H100 spot: **$4 000–$10 000+**
depending on throughput and preemption rate.

- Multi-corpus mix (not just FineWeb-Edu). Published 2026 open-model recipes use 10–20 corpora: web
  (FineWeb raw), code (The Stack v2), books, math (OpenMathInstruct), scientific (RedPajama arxiv +
  wikipedia + books), long-form reasoning. Mixing weights are themselves a tuning parameter.
- Longer context pretraining. The 2b preset tops out at 32k context. If 128k or 1M matters, either
  train longer at 32k and extend via YaRN / position interpolation, or pretrain directly at the long
  context (expensive).
- Curriculum / annealing: decay to higher-quality data for the last 10 % of tokens.
- **Light-touch licensing check** on any code corpora you include — The Stack v2 has opt-outs;
  verify per-licence before baking it in. Matters even for open sharing because you'll want to be
  able to say "trained on X, licensed Y" on the model card.

#### Cloud provider pricing (reference, as of 2026-11)

Snapshot of per-GPU on-demand pricing as a sanity check against the $4k-10k estimate above. Spot /
preemptible pricing is typically 50-70% of these numbers (which is the regime the RunPod estimate
assumes). Prices drift quarter-over-quarter; verify at execution time.

| Cloud provider    | NVIDIA H100 80GB (SXM/PCIe) | NVIDIA A100 80GB | Billing increment | Ideal use case                                |
| ----------------- | --------------------------- | ---------------- | ----------------- | --------------------------------------------- |
| Vast.ai           | ~$2.40 / hr                 | ~$1.42 / hr      | Per-minute        | Max savings on checkpoint-backed runs         |
| Hyperstack        | ~$2.50 / hr                 | ~$1.35 / hr      | Per-hour          | Distributed training with clean nodes         |
| RunPod            | ~$2.89 / hr                 | ~$1.79 / hr      | Per-second        | Blazing-fast prototyping and template deploys |
| Thunder Compute   | ~$3.20 / hr                 | ~$1.09 / hr      | Per-minute        | Small-scale scripts and burst testing         |
| Lambda Labs       | ~$3.99 / hr                 | ~$2.79 / hr      | Per-hour          | Standard, zero-egress stable cluster runs     |
| AWS (hyperscaler) | ~$6.88+ / hr                | ~$3.43+ / hr     | Per-hour          | Avoid for bootstrap phase                     |

_⚠️ Hidden Fees to Watch Out For_

When calculating your training budget across these cheap providers, keep these three operational
details in mind so your credit card isn't unexpectedly drained:

1. Storage Commitments: Most providers charge a small background rate for storage volumes even when
   your GPU instance is stopped. If you leave a 500GB dataset sitting on a paused node for a month,
   you will still be billed for that disk space. Tip: Destroy instances completely when a major
   experiment is over.
2. Network Egress Fees: While alternative clouds like Lambda and RunPod offer free network egress,
   verify the host terms on open marketplaces like Vast.ai. Downloading a massive 32B model merge or
   large checkpoint files across a high-bandwidth host can sometimes tack on unexpected data
   transfer penalties.
3. Unbundled System Overheads: Make sure the advertised price includes the necessary system CPU
   cores and system RAM. Training an MoE requires substantial host system memory to coordinate
   partitioning; ensuring your rented instance has ample system RAM paired with the GPU avoids
   hitting bottlenecks or paying unbundled system add-on markups.

### B — Instruction tune (post-training)

Base model → chat model. **1–4 week project** at small scale.

- **Stage 1 — SFT** on an instruction dataset (OpenAssistant, Tulu-3, UltraChat, OpenHermes).
  10M–100M instruction tokens. Pumice's train loop handles this directly; data pipeline needs a
  chat-formatted variant.
- **Stage 2 — Preference optimization** (DPO, KTO, or ORPO). Needs a preference dataset
  (UltraFeedback, HH-RLHF). Not supported by pumice's current train loop — integrate `trl` or write
  our own preference-loss variant.
- **Chat template** — Gemma 4's instruction variants use `<start_of_turn>` / `<end_of_turn>`
  markers. The Ollama Modelfile needs the proper `TEMPLATE` string (see `google/gemma-4-E2B-it` for
  reference).

### C — Evaluate rigorously

Without eval you can't tell if the training is working, where it regresses, or how you compare to
published models.

- Wire up `lm-evaluation-harness` for the standard suite: MMLU (knowledge), HumanEval (code),
  HellaSwag (common sense), ARC (reasoning), GSM8K (math), TruthfulQA (factuality), MT-Bench (chat).
  Runs directly on the HF checkpoint — no new pumice tooling needed beyond a wrapper.
- Perplexity eval during training on a held-out FineWeb-Edu slice (sketched in plan 007; not
  implemented).
- Expected scores at the 10B-token scale are roughly random-baseline for everything except
  HellaSwag. At 1T tokens with SFT, expect scores comparable to SmolLM-1.7B-Instruct.

### D — Expand capabilities (optional, scope-dependent)

- **Tool use / function calling** — additional fine-tuning on tool-use datasets (ToolBench, Glaive).
  Gemma 4 has native tool tokens; pumice tokenizer already ships them.
- **Multimodal** — Gemma 4 ships vision + audio encoders (`Gemma4VisionModel`, `Gemma4AudioModel`).
  Pumice is text-only; adding vision would mean a different architecture config + aligned image-text
  training corpora. Big lift — probably its own plan.
- **Long context > 32k** — either pretrain at longer context (expensive) or extend via YaRN /
  LongRoPE / position interpolation during fine-tuning.
- **Reasoning (`o1`-style)** — chain-of-thought SFT + preference optimization on reasoning datasets.
  Still an active research area.

## Realistic phasing

```
Today (baseline, after WALKTHROUGH): $80-150, 10B tokens, basic LM
    ↓
A.1 — Scale training to 100B tokens         ~$800-1500, 2-3 weeks compute
    ↓
A.2 — Mix in code + math corpora            same budget, rerun or continue
    ↓
A.3 — Hit 500B-1T tokens                    $4k-10k, 6-12 weeks compute
    ↓
B — SFT (+ optional DPO) on instruction    ~$100-500, 1-2 weeks
    ↓
C — Eval harness + iterate                  mostly engineering, ongoing
    ↓
(D — Expand capabilities, as desired)       varies
    ↓
Shareable personal v1:                      ~$5k-12k compute + 2-4 months calendar
```

Realistic single-engineer cost to produce something "SmolLM-Instruct tier" for personal use and open
sharing: **~$5 000–$12 000 of compute + 2–4 months of engineering time**.

## Known unknowns

- **MoE scaling behavior at 1T tokens.** Pumice's 32-expert top-2 routing is in the regime
  Mixtral/DeepSeek have validated; the Gemma-4 variant with per-layer embeddings + hybrid attention
  is newer and may need recipe adjustments.
- **Expert utilization under extended training.** Our switch-transformer aux-loss is a crude balance
  pressure. At trillion-token scale, more sophisticated balancing (expert choice routing, Mixtral's
  auxiliary-free load balancing) may matter.
- **Chat template specifics for our model.** Gemma 4 instruction variants use specific tokens; our
  base model doesn't know them until SFT. Choice of chat format affects downstream tool-use
  behavior.
- **Open-sharing legal position.** Model card needs to disclose training data provenance; most
  corpora are Apache 2.0 but code and books may have per-item nuance worth documenting.

## Success criteria

When this plan is eventually executed, success is a model that:

- Scores within ~5 points of SmolLM-1.7B-Instruct on MMLU, HellaSwag, ARC
- Follows instructions in multi-turn chat with coherent (if imperfect) responses
- Has a model card documenting training data, licence, intended use, and known limitations
  (lightweight — not the HF "responsible AI" treatise, just enough that a reader of the repo knows
  what they're pulling)
- Loads and runs in Ollama at acceptable personal-use latency (not optimized for throughput)

## Reference: the frontier gap

Roughly two orders of magnitude of compute, data, and organizational scale separate the "shareable
personal" target above from frontier (GPT-5 / Claude 4.X / Gemini 2 tier). Documented here for
calibration — single-engineer open-source cannot credibly aim here, and the gap is wider than it
looks from the outside.

### Compute

- Frontier training runs as of 2026: estimated **~10²⁶ FLOPs, $500M–$2B per run**. GPT-4 (~2×10²⁵
  FLOPs, ~$100M compute, 2023) is now a lower bound, not a ceiling.
- Hardware: **5 000–25 000 H100-class GPUs** in one cluster, custom InfiniBand topology, weeks to
  months of wall-clock time per run.
- Pumice's 2b-at-1T phase uses roughly 1 % of one frontier run. The 26B shape at similar
  tokens-per-param would use ~10 %. Frontier labs run many such experiments per release cycle — the
  gap is not a single arithmetic jump.

### Data

- **15T–30T tokens** of multi-source curated data. FineWeb-Edu's 1.3T is a slice of what's needed,
  and the mix matters as much as the raw count.
- **Synthetic data pipelines** at training scale — reasoning traces, tool-use trajectories,
  multi-turn dialogues — generated by other large models, filtered, and re-trained on. Running those
  generators is itself a sub-run.
- **Multi-modal corpora** (image, audio, video) aligned with text. A separate data-engineering
  workstream the size of the text pipeline.
- Licensing teams negotiating data access rather than using only open corpora.

### Training stack

- Pumice uses stock HF transformers + torch DDP. Frontier labs use custom stacks (Megatron-LM,
  JAX/TPU, custom MoE kernels) with 2–5× the throughput of stock. The multiplier compounds with
  compute budget.
- Silent-data-corruption detection, hierarchical checkpointing, elastic fault recovery across
  thousand-GPU runs — failures that pumice can shrug off at single-node scale become run-killers.
- FP8 training and custom numerics beyond BF16; loss-scaling schedules co-designed with hardware.

### Post-training

- **RLHF with tens of thousands of human annotators** under dedicated contracts. The
  DPO-on-UltraFeedback path in workstream B above is a toy next to this.
- **Chain-of-thought reasoning distillation** (o1/o3-style) — reasoning traces generated and
  filtered at a compute budget comparable to pretraining itself.
- **Red-teaming programs**, policy review, external audits before release.
- **Alignment research** (interpretability, scalable oversight, honesty) as ongoing work, not a
  checklist.

### Organizational scale

- **100–500+ research engineers** plus dedicated teams for data, infra, safety, deployment, policy.
- Multi-month release cycles with staged internal and external evaluation.
- Legal/compliance capacity for jurisdictional release decisions.

### What this means for pumice

Pumice's thesis — "reuse upstream choices faithfully" — stops working around the "shareable
personal" scale. Frontier quality requires custom work in kernels, data pipelines, and post-training
infrastructure that only labs with that budget can afford to build. If this project ever wanted to
aim higher, the honest path is not "scale pumice up" but "join a lab that already has the stack."
This section exists so that calibration is in writing before anyone is tempted to blur the line.

## Out of scope

- **Running this as a service for other people.** No production serving infra (vLLM / TGI / rate
  limits / observability), no red-teaming program, no content-moderation pipeline. All of that
  exists in a world where third parties depend on the model; pumice is a tool for people who want
  their own.
- **Frontier-model quality** (GPT-5 / Claude 4.X / Gemini 2 tier). Two orders of magnitude more
  compute and research than this plan contemplates — see the "Reference: the frontier gap" section
  above for the calibration.
- **Pure research questions** (new architectures, novel training recipes). Pumice's thesis is "reuse
  upstream choices faithfully"; that extends here.
- **Any new `pumice` CLI commands.** This work reuses existing pumice tooling for the training half,
  and external toolchains (`trl`, `lm-evaluation-harness`) for the post-training and eval half.
  Nothing new to wrap.
