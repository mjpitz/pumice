# 000 — Kickoff Plan: Edge-Optimized MoE Pre-Training

## Context

[docs/designs/001-proposal.md](../designs/001-proposal.md) and
[docs/designs/002-training.md](../designs/002-training.md) lay out a custom-architecture LLM
pre-training project: a ~1.7B-param MoE with Gemma-style embedding scaling, 16:1 GQA, 64k context,
streamed from `ibm-granite/GneissWeb`, with the final artifact exported to GGUF for Ollama.

The repo is currently empty scaffolding (one stub `__init__.py`, uv-managed, husky pre-commit).
Nothing has been built yet.

Reviewing the two design docs against the current upstream landscape surfaces four blockers that
reshape the approach:

1. **Three different model specs across the docs** (dense 3B/8B in 001 body, dense + bolted-on MoE
   in the 001 addendum, 1.5B MoE in 002). Resolved: **start at ~1.7B MoE, structure for easy scale
   to 16B/32B equivalents.**
2. **`head_dim` contradiction** — [001:49](../designs/001-proposal.md#L49) implies 96
   (hidden_size/num_heads), while the Gemma addendum at [001:452](../designs/001-proposal.md#L452)
   specifies 256. The code in `GroupedQueryAttention` hard-codes the former, violating the latter.
3. **GGUF/Ollama constraint not addressed** — `convert_hf_to_gguf.py` only supports architectures it
   has explicit support for. A truly custom `CustomTransparentForCausalLM` would need a custom
   converter + a C++ graph in llama.cpp, which is weeks of work and unlikely to upstream.
4. **Real bugs in proposal code** — `token_mask.num_tensor_elements()` isn't a torch API;
   `CustomGemmaStyleModel` references `DecoderLayer`/`RMSNorm` that aren't defined; training loop
   calls `model(inputs)` expecting logits the base model doesn't return; no RoPE applied in
   attention.

### The pivot

Gemma 4 was released April 2026 with a native MoE variant (`google/gemma-4-26B-A4B`: 25.2B total /
3.8B active, 128 routed experts + 1 shared, top-8). Both Hugging Face Transformers
(`Gemma4ForCausalLM`, `Gemma4TextConfig`) and llama.cpp (`convert_hf_to_gguf.py` as of b8637)
already support it end-to-end — including conversion to GGUF for Ollama.

**The strategic shift: stop designing a custom architecture. Instantiate `Gemma4ForCausalLM` with a
`Gemma4TextConfig` whose MoE fields are parameterized down to a ~1.7B shape, and scale up to the
26B-A4B shape by swapping config values.** This resolves every one of the four blockers above in a
single move:

- One source of truth for architecture (no `head_dim` conflict; `head_dim=256` is a Gemma4 field).
- Embed scaling, PLE, sliding-window interleave, p-RoPE on global layers, unified KV, logit
  soft-cap, top-k routing, load-balancing loss — all implemented upstream.
- GGUF conversion is a single command, no custom converter.
- Scale to 16B/32B-equivalent shapes by changing `num_hidden_layers`, `hidden_size`, `num_experts`,
  `moe_intermediate_size` — not by rewriting modules.

The training/budget/checkpoint/export flow from [002](../designs/002-training.md) carries over
largely intact; most of the arch code in [001](../designs/001-proposal.md) becomes unnecessary.

### Kickoff scope

Phase 2 (local shape verification) delivered **in achievable steps**, with docs/plans that can each
be picked up in a separate context. The plan below decomposes the full project into nine numbered
plan docs under `docs/plans/`, with the **first four** (001–004) constituting the Phase 2 kickoff
bundle. 005–009 are deferred follow-ups, pre-specified so the scope is visible but not blocking.

---

## Recommended approach

### Deliverable from this kickoff

A set of `docs/plans/00X-*.md` design docs in the repo plus a minimal working project scaffold such
that:

- `uv run python -m pumice.profile` instantiates a ~1.7B Gemma 4 MoE config, runs a forward+backward
  pass on a synthetic batch, prints param counts (total + active), peak memory, and per-step wall
  time on local hardware.
- The repo has a working lint/format/test pipeline.
- Every subsequent milestone (tokenizer, data pipeline, training loop, cloud run, export) has a plan
  doc that can be picked up in a fresh session without re-explaining context.

### Repo layout after kickoff

```
pumice/
├── docs/
│   ├── designs/
│   │   ├── 001-proposal.md            (existing, keep as historical)
│   │   └── 002-training.md            (existing, keep as historical)
│   └── plans/
│       ├── 000-kickoff.md             (this file)
│       ├── 001-project-scaffold.md    (new — kickoff bundle)
│       ├── 002-model-config.md        (new — kickoff bundle)
│       ├── 003-tokenizer-strategy.md  (new — kickoff bundle)
│       ├── 004-shape-profiler.md      (new — kickoff bundle)
│       ├── 005-data-pipeline.md       (new — deferred stub)
│       ├── 006-checkpoint-manager.md  (new — deferred stub)
│       ├── 007-training-loop.md       (new — deferred stub)
│       ├── 008-cloud-training.md      (new — deferred stub)
│       └── 009-export-and-ollama.md   (new — deferred stub)
└── src/pumice/
    ├── __init__.py                    (existing stub, extend)
    ├── config.py                      (new — Gemma4Config builder)
    └── profile.py                     (new — shape profiler entrypoint)
```

### Doc-by-doc contents (what each plan file will contain)

**`docs/plans/001-project-scaffold.md` — Repo housekeeping**

Scope: make `uv sync` + pre-commit work end-to-end before any model code.

- Add dependencies to [pyproject.toml](../../pyproject.toml): `torch`, `transformers>=4.50` (for
  Gemma 4 support — pin the exact minimum version that landed `Gemma4ForCausalLM`), `datasets`,
  `accelerate`, `safetensors`, `sentencepiece`. Dev deps: `ruff`, `pytest`.
- Verify Python 3.14 has torch wheels available; if not, drop to 3.12. (The existing
  [.python-version](../../.python-version) pins 3.14 but torch wheel coverage may lag.)
- Fix [package.json:10-11](../../package.json#L10-L11): `uv format` and `uv check` aren't real uv
  commands. Replace with `uv run ruff format .` / `uv run ruff check .`.
- Add `ruff.toml` or `[tool.ruff]` section with sensible defaults.
- Confirm [.husky/pre-commit](../../.husky/pre-commit) runs clean after the fixes.

**`docs/plans/002-model-config.md` — Parameterized Gemma 4 MoE config builder**

Scope: produce a `src/pumice/config.py` with a `build_config(size: str) -> Gemma4TextConfig` helper
that emits validated configs for "1.7B", "16B", "32B" presets.

- Document the knobs that change with scale: `hidden_size`, `num_hidden_layers`,
  `intermediate_size`, `moe_intermediate_size`, `num_experts`, `num_experts_per_tok`,
  `num_shared_experts`.
- Document the knobs that stay fixed across scales: `head_dim=256`, `vocab_size=262144` (match Gemma
  4 tokenizer — see 003), `rms_norm_eps=1e-6`, `hidden_activation='gelu_pytorch_tanh'`,
  `attention_bias=False`, `sliding_window=1024`, `max_position_embeddings` (pick 32k for v0, 256k
  for 26B).
- Target 1.7B config: back-solve `num_experts`, `num_experts_per_tok`, `hidden_size`,
  `num_hidden_layers` to land near 1.7B total / ~560M active. Likely something like
  `num_experts=16`, `top_k=2`, `num_hidden_layers=16`, `hidden_size=1536` — exact numbers to be
  fixed in the plan doc after a quick param-count script.
- Include a `pytest` unit that asserts the computed param count is within 10% of target for each
  preset.

**`docs/plans/003-tokenizer-strategy.md` — Tokenizer decision**

Scope: decide whether to reuse Gemma 4's SentencePiece tokenizer or train a custom BPE per
[001:237-298](../designs/001-proposal.md#L237-L298).

- **Strong recommendation: reuse `google/gemma-4-E2B` tokenizer** (262K vocab, SentencePiece).
  Reasons: (a) matches Gemma4Config defaults, (b) eliminates a day of tokenizer-training overhead,
  (c) keeps the "fully open auditable" pedigree since Gemma 4 is Apache 2.0, (d) makes upstream
  Gemma 4 pretrained weights a usable warm-start if the from-scratch run stalls.
- If the from-scratch tokenizer is non-negotiable, document the custom-BPE path as a v2 addendum
  with the bug in [001:275](../designs/001-proposal.md#L275) fixed (`initial_alphabet` as written is
  incomplete — use `tokenizers.pre_tokenizers.ByteLevel` for byte-level BPE instead).
- Deliverable from this plan: a one-liner in `pumice.config` that returns the loaded tokenizer; no
  training step required if reusing.

**`docs/plans/004-shape-profiler.md` — The kickoff deliverable**

Scope: `src/pumice/profile.py` runs end-to-end locally and proves the config instantiates and
backprops. No cloud spend. No real data.

- Load the 1.7B config from `pumice.config`, instantiate `Gemma4ForCausalLM(config)` on CPU or
  MPS/CUDA depending on availability.
- Generate a random `input_ids` batch of shape `(2, 512)`.
- Run forward, compute cross-entropy loss against shifted labels, backprop, step a dummy optimizer.
- Print: total params, active params (sum of always-on + top-k expert slice), peak memory, forward
  wall time, backward wall time, forward+backward tokens/sec.
- Add a `pytest` that runs a 1-step smoke on a tiny-config (`num_hidden_layers=2`,
  `hidden_size=128`, `num_experts=4`) so CI can exercise the forward pass without a GPU.
- Success criteria: shapes correct, loss is a finite scalar, backward completes without error.

### Deferred plan docs (write the stubs now, flesh out later)

Each of 005–009 gets a short plan doc now with scope + success criteria + known-unknowns, so the
project scope is visible without blocking kickoff.

- **`005-data-pipeline.md`** — Stream `ibm-granite/GneissWeb`, tokenize, pack to 4096-token blocks.
  Replace the buggy generator pattern at [001:100-109](../designs/001-proposal.md#L100-L109) with
  `datasets.IterableDataset.map(...).select_columns([...])` + a `DataCollator` for packing.
  Tiny-slice dry run on local hardware.
- **`006-checkpoint-manager.md`** — Carry forward
  [002:128-192](../designs/002-training.md#L128-L192) with changes: use `safetensors` instead of
  pickle, include RNG state + optimizer state + scheduler state + current dataloader step, atomic
  rename as already specified.
- **`007-training-loop.md`** — Single-GPU loop: grad accumulation, BF16 autocast, grad clip,
  warmup + cosine LR schedule, MoE load-balance auxiliary loss (HF returns it on the model output),
  wandb/tensorboard logging. No DDP yet.
- **`008-cloud-training.md`** — DDP wrap, spot-aware resume from checkpoint, provider choice (RunPod
  H100 spot per [002:21-26](../designs/002-training.md#L21-L26) but with a realistic throughput
  estimate from the Phase 2 profiler, not the optimistic numbers in the doc), budget gate before
  kicking off.
- **`009-export-and-ollama.md`** — `model.save_pretrained(...)` → `convert_hf_to_gguf.py` →
  `llama-quantize ... Q4_K_M` → Modelfile → `ollama create`. Mostly a sequence of commands since
  Gemma 4 conversion is already supported upstream.

### Critical files to create / modify

- Create: all nine `docs/plans/00X-*.md` files listed above (this file is 000; the others are
  001–009).
- Create: [src/pumice/config.py](../../src/pumice/config.py) — `Gemma4TextConfig` builder.
- Create: [src/pumice/profile.py](../../src/pumice/profile.py) — shape profiler entrypoint.
- Create: `tests/test_config.py`, `tests/test_profile.py`.
- Modify: [pyproject.toml](../../pyproject.toml) — add runtime + dev deps; verify Python version.
- Modify: [package.json](../../package.json) — fix the broken `uv format` / `uv check` scripts.
- Modify: [src/pumice/**init**.py](../../src/pumice/__init__.py) — make `pumice.main` dispatch
  subcommands (`profile`, later `train`, `export`).

### Reused existing pieces

- Everything in `transformers.models.gemma4` — config, model, attention, MoE routing, norm, RoPE. We
  import, we do not reimplement.
- `convert_hf_to_gguf.py` from llama.cpp as of b8637 — no custom converter needed.
- The streaming + checkpoint + export narrative from [002](../designs/002-training.md) — the design
  intent is correct, the code just needs updating to call stock HF APIs.
- Husky pre-commit infrastructure already in place.

---

## Verification

After executing the kickoff bundle (plans 001–004):

1. `uv sync` completes cleanly on this machine.
2. `pnpm prettier:check` and `uv run ruff check .` both pass.
3. `.husky/pre-commit` runs green on a staged change.
4. `uv run pytest` passes the tiny-config smoke test.
5. `uv run python -m pumice.profile` prints a param-count table and a successful forward+backward
   timing report on local hardware (CPU acceptable for v0; MPS/CUDA is a bonus).
6. `docs/plans/` contains ten plan docs (000 kickoff + 001–009); the first four implementation plans
   are detailed enough to execute, the last five contain scope + success criteria + known-unknowns.

If step 5 fails because the 1.7B config is too big to backward on local hardware, the tiny config
exercised by step 4 is sufficient to call the kickoff done — it proves the arch instantiates and
trains. The real 1.7B profiler run happens on the first cloud instance.

### Explicitly out of scope for kickoff

- Training a tokenizer (reuse Gemma 4's per plan 003).
- Any real data ingestion (plan 005, deferred).
- Any cloud spend (plan 008, deferred).
- GGUF export (plan 009, deferred — but Gemma 4 support upstream means this is low-risk).
- DDP / multi-GPU (plan 008, deferred).
