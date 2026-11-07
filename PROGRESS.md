# Progress

Per-plan implementation status. Each row links to the plan doc, which carries the full scope,
resolved findings, and known unknowns. Overview narrative lives in [README.md](README.md); this file
is the status matrix.

## Status legend

- **done** — code landed, tests pass, used in at least one end-to-end run.
- **ready** — code landed and tested, but a real-world execution gate hasn't fired yet.
- **deferred** — plan written, no implementation work started.
- **reference** — meta / strategic doc, not a buildable artifact.
- **living** — ongoing checklist with revisit cadence; never "done."

## Matrix

| #   | Plan                                                             | Status    | What exists                                                                                                                                                                                    |
| --- | ---------------------------------------------------------------- | --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 000 | [Kickoff](docs/plans/000-kickoff.md)                             | reference | strategic overview; sets the "reuse upstream faithfully" thesis                                                                                                                                |
| 001 | [Project scaffold](docs/plans/001-project-scaffold.md)           | done      | `uv sync` + `pnpm install` + `husky` + `ruff` + `prettier` all green                                                                                                                           |
| 002 | [Model config](docs/plans/002-model-config.md)                   | done      | [src/pumice/config.py](src/pumice/config.py) — 6 presets (tiny / 150m / 700m / 2b / 16b / 32b)                                                                                                 |
| 003 | [Tokenizer strategy](docs/plans/003-tokenizer-strategy.md)       | done      | `load_tokenizer()` reuses `google/gemma-4-E2B` (262k vocab, byte-fallback)                                                                                                                     |
| 004 | [Shape profiler](docs/plans/004-shape-profiler.md)               | done      | [src/pumice/profile.py](src/pumice/profile.py) — forward+backward timings + peak mem                                                                                                           |
| 005 | [Data pipeline](docs/plans/005-data-pipeline.md)                 | done      | [src/pumice/data.py](src/pumice/data.py) — FineWeb-Edu stream + local parquet via `--data-files`                                                                                               |
| 006 | [Checkpoint manager](docs/plans/006-checkpoint-manager.md)       | done      | [src/pumice/checkpoint.py](src/pumice/checkpoint.py) + [sync.py](src/pumice/sync.py) — atomic save/resume, S3 + HF Hub offload                                                                 |
| 007 | [Training loop](docs/plans/007-training-loop.md)                 | done      | [src/pumice/train.py](src/pumice/train.py) — DDP + SIGTERM + aux-loss collector + remote sync                                                                                                  |
| 008 | [Cloud training](docs/plans/008-cloud-training.md)               | ready     | code landed, 65 tests green; no paid cloud run has been executed yet                                                                                                                           |
| 009 | [Export + Ollama](docs/plans/009-export-and-ollama.md)           | done      | [export.py](src/pumice/export.py) + [gguf.py](src/pumice/gguf.py) + [gguf_setup.py](src/pumice/gguf_setup.py) + [ollama.py](src/pumice/ollama.py); tiny pipeline end-to-end verified on M2 Max |
| 010 | [Production model](docs/plans/010-production-model.md)           | deferred  | $5k-12k compute + 2-4 months calendar for SmolLM-Instruct tier                                                                                                                                 |
| 011 | [PEFT pipeline](docs/plans/011-peft-pipeline.md)                 | deferred  | LoRA / IA3 / prefix; depends on 009                                                                                                                                                            |
| 012 | [QLoRA pipeline](docs/plans/012-qlora-pipeline.md)               | deferred  | 4-bit NF4 + bf16 adapters + paged optim; depends on 011                                                                                                                                        |
| 013 | [MegaBlocks / DeepSpeed](docs/plans/013-megablocks-deepspeed.md) | deferred  | throughput multiplier for pretraining; MegaBlocks first                                                                                                                                        |
| 014 | [Unsloth](docs/plans/014-unsloth.md)                             | deferred  | consumer-GPU fine-tune backend; depends on 011/012                                                                                                                                             |
| 015 | [Benchmarks](docs/plans/015-benchmarks.md)                       | deferred  | `pumice eval` wrapping `lm-evaluation-harness`; MMLU / HellaSwag / ARC / GSM8K scorecard for HF + Ollama model cards                                                                           |
| 016 | [Optimizations](docs/plans/016-optimizations.md)                 | living    | tier-1 operator-level checklist (fused CE, grouped GEMM, torch.compile, fp8…) + tier-2 architectural horizon scan (MLA, fine-grained experts); revisit per run / quarterly                     |

## Rollup

- **Done (8):** 001–007 plus 009 as "implemented, tested, used"; the tiny pipeline is verified
  end-to-end on an M2 Max. 000 is a reference doc, not counted here.
- **Ready (1):** 008 — cloud training code + DDP + SIGTERM + remote sync all tested locally; the
  budget gate hasn't been pulled and no paid run has executed.
- **Deferred (6):** 010 (scale-to-shareable), 011 (PEFT), 012 (QLoRA), 013 (MegaBlocks/DeepSpeed),
  014 (Unsloth), 015 (Benchmarks). These are forward-looking; each has a plan doc so the next
  session can pick it up cold.
- **Living (1):** 016 (Optimizations) — a checklist to revisit, not a workstream to complete.

## What needs work next

- **008** — first paid cloud run. The gate is a go/no-go on a specific budget (see the plan doc);
  nothing in code should change, only execution.
- **010 workstream A** — scaling training beyond 10B tokens. Necessary prerequisite to anything
  "semi-usable". Depends on 008 having actually run.
- **011 + 012** — the cheap fine-tune path. Useful even if 010.A is never executed, because they
  work on top of a stock Gemma 4 checkpoint too.
- **013, 014** — throughput / memory multipliers. Only worth picking up if the budget or hardware
  constraints they address are actually biting; premature otherwise.
- **015** — benchmarks pipeline. Useful in parallel with any of the above: tells you whether
  training / fine-tuning is actually producing better models, and is prerequisite for publishing
  anywhere with credibility.

Update this file in the same PR as any plan whose status changes.
