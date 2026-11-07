# 005 — Data Pipeline

Parent: [000-kickoff.md](000-kickoff.md) Depends on: [002-model-config.md](002-model-config.md),
[003-tokenizer-strategy.md](003-tokenizer-strategy.md)

## Scope

Stream a public web-text corpus, tokenize with the Gemma 4 tokenizer, pack into fixed 4096-token
blocks, yield batches to the training loop.

## Corpus pivot: GneissWeb → FineWeb-Edu

The proposal in [002-training.md](../designs/002-training.md) assumed `ibm-granite/GneissWeb` could
be streamed from HuggingFace. **It can't.** That HF repo contains only the paper, 25 figure images,
fastText filters, and a 28 GB bloom filter of document IDs — no text data. GneissWeb is a _recipe_
IBM applies to FineWeb v1.1.0 (15T tokens, 44TB) to produce their filtered corpus; the output is not
published. Reproducing GneissWeb requires either running IBM's reproduction notebook (weeks of
compute at scale) or using their bloom filter to approximate it (adds a 28 GB disk cache + per-doc
membership check).

**Decision: use `HuggingFaceFW/fineweb-edu` as the default corpus.** Rationale:

- 1.3T tokens is >130× the proposal's 10B-token training budget — plenty of headroom even for the
  32b-total preset at 3B active params (~60B Chinchilla-optimal tokens).
- Quality-filtered for educational content — the standard choice for small-MoE pretrains in 2026.
- Zero-tooling swap-out: `HuggingFaceFW/fineweb` (15T tokens, raw) is one string change via the
  `dataset_repo` argument if we outgrow it or want broader register coverage.
- Apache 2.0, HF-streamable, no license-acceptance friction.

The default lives as the `_DATASET_REPO` module constant in
[src/pumice/data.py](../../src/pumice/data.py) — one line to swap.

## Implementation

Pure-function packing core in [src/pumice/data.py](../../src/pumice/data.py):

```python
def pack_tokens(token_lists, eos_id, block_size) -> list[list[int]]:
    """Concat per-doc tokens with <eos> separators, chunk into block_size, drop tail."""
    flat = []
    for ids in token_lists:
        flat.extend(ids)
        flat.append(eos_id)
    n_blocks = len(flat) // block_size
    return [flat[i * block_size : (i + 1) * block_size] for i in range(n_blocks)]
```

Wrapped by
`build_stream(tokenizer=None, *, dataset_repo=_DATASET_REPO, block_size=4096, shuffle_buffer=10_000, split="train", seed=42)`
which returns a torch-format HF `IterableDataset`.

## Resolved findings (from implementation)

- **FineWeb-Edu schema**: `text`, `id`, `dump`, `url`, `date`, `file_path`, `language`,
  `language_score`, `token_count`, `score`, `int_score`. Only `text` is needed; the rest get dropped
  via `remove_columns`.
- **Packing is simple concat-and-chop with `<eos>` separators between docs.** Standard Llama/Gemma
  pretraining pattern. Document-boundary attention masking was a listed known-unknown; deferring it
  — causal attention with no boundary masking is what Gemma 4 itself uses, so matching that is the
  right v0 default. Revisit if eval perplexity shows cross-doc contamination issues.
- **Tokenizer called with `add_special_tokens=False`.** Avoids per-doc `<bos>` noise; `<eos>`
  between docs is the only separator.
- **Tail tokens are dropped per `map` batch of 1000 docs.** With ~500 tokens/doc average, that's
  ~500k tokens per batch — losing <4096 tokens at the tail is a rounding error. Running-buffer
  across batches would recover them at the cost of state; not worth it.
- **DDP sharding not yet wired.** [plan 008](008-cloud-training.md) adds
  `datasets.distributed.split_dataset_by_node` when DDP goes in. Single-GPU/single-process works
  as-is.

## Success criteria

- `uv run python -m pumice.data --max-blocks 8` streams, tokenizes, packs, and prints a shape +
  throughput report. No real training.
- `uv run pytest tests/test_data.py` passes — three pure-function tests that don't hit the network.
- Tokens/sec through the pipeline ≥ 10× the training step rate from
  [004-shape-profiler.md](004-shape-profiler.md) — so data is not the bottleneck. To be measured
  once plan 007 lands.

## Known unknowns (for later)

- **Shuffle buffer sizing** currently defaults to 10 000. Too small → batch correlation; too large →
  startup lag. Tune when the training loop is running.
- **Dataloader resume on preemption.** `IterableDataset` doesn't resume cleanly — covered in
  [006-checkpoint-manager.md](006-checkpoint-manager.md) known-unknowns.

## Out of scope

- IBM's GneissWeb filter chain (see pivot section — reproducing it is multi-week work).
- Multi-corpus mixing (single corpus for v0).
- Document-boundary attention masking (standard causal attention for v0).
