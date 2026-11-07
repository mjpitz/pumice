# 015 — Benchmarks (the scorecard you see on HF and Ollama)

Parent: [000-kickoff.md](000-kickoff.md) Depends on:
[009-export-and-ollama.md](009-export-and-ollama.md) Related:
[007-training-loop.md](007-training-loop.md), [010-production-model.md](010-production-model.md),
[011-peft-pipeline.md](011-peft-pipeline.md)

**Status:** deferred — no work started. Captures what it would take to produce the standard
benchmark scorecard (MMLU, HellaSwag, ARC, GSM8K, etc.) that appears on every HuggingFace and Ollama
model card. Supersedes the single bullet in [010-production-model.md](010-production-model.md)
workstream C — benchmarks deserve their own plan because they are useful **during** training (is the
run working?) and **independently** of chasing "shareable personal" quality.

## Why benchmarks are their own plan

Without a scorecard you cannot:

- Tell if a training run is actually producing a better model as it progresses, vs. loss going down
  while quality plateaus or regresses on specific capabilities.
- Compare a pumice checkpoint against stock baselines (SmolLM, TinyLlama, Qwen2, Gemma-4-E2B) to
  calibrate where you actually land in the open-model landscape.
- Publish a model on HuggingFace or Ollama with the credibility readers expect — the scorecard is
  table stakes for anyone deciding whether to pull your model.

The mechanics are the same whether you're running on a 10B-token baseline, a 1T-token "shareable
personal" model (010.A), or a PEFT-adapted variant (011/012). One subcommand serves all three.

## What would land

New subcommand `pumice eval` that wraps `lm-evaluation-harness`:

- `pumice eval --checkpoint .tmp/pretrained-2b --suite small-base` — run a curated suite of small-
  base-model benchmarks against a HF-format checkpoint. Prints a table, writes JSON + markdown.
- `pumice eval --checkpoint ... --suite chat` — chat-model suite (adds IFEval, MT-Bench).
- `pumice eval --checkpoint ... --tasks mmlu,hellaswag,arc_easy` — explicit task list override.
- `pumice eval --baseline SmolLM-1.7B` — runs the same tasks against a reference model, outputs
  deltas in the markdown table. Baselines are stock HF repos; pumice pulls them on demand.

### Suite composition

The benchmarks that actually appear on HF and Ollama model cards for small-model class:

| Benchmark     | Measures                       | Needs SFT? | Cost (small model) |
| ------------- | ------------------------------ | ---------- | ------------------ |
| MMLU          | general knowledge (57 subj)    | no         | ~15-30 min / GPU   |
| MMLU-Pro      | harder MMLU variant            | no         | ~30-60 min         |
| HellaSwag     | common sense completion        | no         | ~10 min            |
| ARC-Easy      | grade-school science           | no         | ~5 min             |
| ARC-Challenge | harder science                 | no         | ~5 min             |
| PIQA          | physical common sense          | no         | ~5 min             |
| WinoGrande    | coreference                    | no         | ~10 min            |
| BoolQ         | yes/no reading                 | no         | ~5 min             |
| TruthfulQA    | factuality / truthfulness      | no         | ~10 min            |
| GSM8K         | grade-school math              | partial    | ~15 min            |
| HumanEval     | Python code, pass@1            | partial    | ~10 min            |
| HumanEval+    | HumanEval with stronger tests  | partial    | ~10 min            |
| MBPP          | basic Python problems (974)    | partial    | ~15 min            |
| MBPP+         | MBPP with stronger tests       | partial    | ~15 min            |
| LiveCodeBench | contamination-free coding      | partial    | ~30-60 min         |
| BigCodeBench  | library-use realistic problems | partial    | ~1 GPU-h           |
| MultiPL-E     | HumanEval across 18+ languages | partial    | ~2-4 GPU-h         |
| IFEval        | instruction following          | **yes**    | ~10 min            |
| MT-Bench      | multi-turn chat quality        | **yes**    | **paid judge**     |
| GPQA          | graduate-level reasoning       | partial    | ~15 min            |

Suite presets:

- `small-base` — MMLU, HellaSwag, ARC-E, ARC-C, PIQA, WinoGrande, BoolQ, TruthfulQA. ~1.5 GPU-h for
  a 2b model.
- `small-chat` — `small-base` + IFEval + GSM8K. Requires an SFT'd checkpoint.
- `small-code` — HumanEval, HumanEval+, MBPP, MBPP+, LiveCodeBench. ~1-2 GPU-h for a 2b model.
  Pass@1 (greedy) by default; `--pass-at 10` enables stochastic sampling at ~10× cost.
- `full` — everything in the table including BigCodeBench + MultiPL-E. Only run when publishing.
- `custom` — explicit `--tasks` list.

The `small-code` preset is opt-in rather than default because pumice's current corpus (FineWeb-Edu)
has no code — scoring on the baseline would be near-random and misleading. Turn it on once a
code-mixed corpus (010.A — The Stack v2) is in play. HumanEval/MBPP are the long-standing standard;
include LiveCodeBench alongside them to bound the contamination gap (see known unknowns). MultiPL-E
and BigCodeBench are heavier and belong in `full`, not the small suite.

MT-Bench requires a judge model (GPT-4-class API). Treat as opt-in; don't make it a default because
it costs real money per eval.

### Pumice-side changes

- `src/pumice/eval.py` — subcommand dispatch, suite definitions, result formatter
- `lm-eval>=0.4` added to pyproject (optional extra: `[project.optional-dependencies] eval = [...]`)
- JSON output schema compatible with HF's model-card autogeneration
- Markdown output in the shape HF's `open-llm-leaderboard` uses, so it drops into a model card
  verbatim
- Caching: results keyed by `(checkpoint hash, task name, harness version)` so re-runs during
  development are cheap
- Tests: suite dispatch, JSON schema round-trip, markdown formatter (mocked harness calls)

### Integration with the training loop

Optional mid-training eval hook:

- `pumice train --eval-every 2000 --eval-suite small-base` runs the suite against the latest
  checkpoint every N steps. Results stream to `.tmp/eval-history.jsonl` for curve plotting.
- Disabled by default — adds 1-2 GPU-hours per eval pass, which is expensive to pay repeatedly
  during pretraining. Use at checkpoint-decision points, not every save.

### Model-card integration

Downstream of `pumice export` ([009-export-and-ollama.md](009-export-and-ollama.md)):

- `pumice eval --checkpoint ... --write-model-card` appends the scorecard table to a `MODEL_CARD.md`
  in the export directory.
- The GGUF path (and the Ollama Modelfile generator in
  [src/pumice/ollama.py](../../src/pumice/ollama.py)) can embed the same table in the `DESCRIPTION`
  field so it surfaces on `ollama show`.

## Realistic effort

**1-2 weeks engineering** for the core subcommand + suite presets + markdown/JSON output + tests.
Add ~1 week if the mid-training eval hook and training-curve plotting land in the same batch.

No new training compute, but eval itself costs GPU time:

- `small-base` on a 2b model: ~1.5 GPU-hours per run (~$3-5 on RunPod spot per the pricing table in
  010.A).
- `full` on a 16b model: ~8-15 GPU-hours.
- MT-Bench: dominated by judge API costs; typically ~$2-10 per eval depending on API choice.

## Known unknowns

- **Prompt format sensitivity.** Several benchmarks (MMLU especially) are sensitive to exact prompt
  template. Published scores for the same model can differ by 2-5 points across harness versions.
  Pin `lm-eval` version in pyproject; document the version on every scorecard.
- **Base-model benchmarks are noisy at low token counts.** A 10B-token checkpoint will score at or
  near random baseline for MMLU regardless of architecture. Expect flat eval curves during early
  training; this is not a bug.
- **Memory profile differs from training.** Eval does batched generation at longer context than
  training; a model that fit in 24 GB for training may OOM for eval. Document minimum eval hardware
  per preset.
- **Chat template mismatch.** Chat benchmarks (IFEval, MT-Bench) assume the model speaks a specific
  chat format. If pumice's SFT pass uses Gemma 4 tokens and eval assumes Llama/ChatML, scores
  collapse. Match template at eval time.
- **MT-Bench judge variance.** GPT-4-as-judge is not deterministic; same model can score ±0.3 on
  rerun. Run once; don't chase the noise.
- **Contamination.** Benchmark questions sometimes leak into pretraining corpora. Not a blocker —
  everyone has the same problem — but worth noting on the scorecard that pumice makes no claim to
  decontaminate. Particularly acute for **HumanEval and MBPP**, both of which have been in training
  data since ~2022. Report LiveCodeBench alongside them to give readers a contamination-resistant
  reference point.
- **pass@k conventions for code.** HumanEval/MBPP scores depend on sampling temperature and k.
  pass@1 is greedy and deterministic; pass@10 needs 10 samples per problem (10× wall time) and
  reports a different number. Pin a convention (**pass@1 greedy by default**) and apply it uniformly
  across the suite so scorecards are comparable.
- **Code execution sandbox.** Code benchmarks execute generated code against test cases — a
  pathological generation can hang, OOM, or (in principle) damage the host. The wrapper must enforce
  per-problem timeouts + resource limits. Running inside a Docker container is the usual answer;
  `lm-eval` has sandbox support but confirm it's on for code tasks.
- **Language coverage.** HumanEval/MBPP are Python-only. MultiPL-E extends to 18+ languages at
  roughly 10× the cost — only worth running if the training corpus actually has that language mix.

## Success criteria

- `pumice eval --checkpoint ... --suite small-base` runs end-to-end on an exported 2b checkpoint and
  produces both a JSON file and a markdown table.
- The markdown table drops into an HF model card verbatim and renders correctly on the leaderboard.
- Baseline comparison (`--baseline SmolLM-1.7B`) shows per-task deltas against a reference model.
- Mid-training hook writes eval history that can be plotted alongside the loss curve.
- Full suite run against a stock Gemma-4-E2B matches that model's published scores within ±2 points
  per task (sanity check that our harness wiring is correct).

## Out of scope

- **New benchmarks pumice invents.** Use what the leaderboard uses; don't ship unique metrics nobody
  can compare against.
- **Benchmark training data generation.** Pumice does not produce SFT or eval datasets; it consumes
  what's published.
- **Eval-driven hyperparameter tuning.** Benchmark scores inform decisions, they don't drive
  automated search. Any HPO framework is out of scope here.
- **Private / held-out eval suite.** A internal eval regime that doesn't match the public
  leaderboard is a feature for a production serving project, not pumice.
- **Human eval.** Pumice is single-engineer scope; crowd-sourced human eval belongs in a lab
  context.
