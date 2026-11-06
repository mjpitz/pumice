# 005 — Data Pipeline (Deferred Stub)

Parent: [000-kickoff.md](000-kickoff.md) Depends on: [002-model-config.md](002-model-config.md),
[003-tokenizer-strategy.md](003-tokenizer-strategy.md)

Status: **deferred** — not part of the kickoff bundle. Flesh out when starting the first real
training run (needed before [007-training-loop.md](007-training-loop.md)).

## Scope

Stream `ibm-granite/GneissWeb`, tokenize with the Gemma 4 tokenizer, pack into fixed 4096-token
blocks, yield batches to the training loop. The design intent in
[001-proposal.md:63-114](../designs/001-proposal.md#L63-L114) is correct; the code is not.

## Target replacement

Replace the hand-written `group_texts` generator at
[001-proposal.md:100-109](../designs/001-proposal.md#L100-L109) with the stock HF pattern:

```python
from datasets import load_dataset
from torch.utils.data import DataLoader

def build_stream(tokenizer, block_size=4096, shuffle_buffer=10_000):
    ds = load_dataset("ibm-granite/GneissWeb", split="train", streaming=True)
    ds = ds.shuffle(buffer_size=shuffle_buffer, seed=42)

    def tokenize_and_pack(batch):
        # concatenate, then split into block_size chunks
        ...

    ds = ds.map(tokenize_and_pack, batched=True, batch_size=1000,
                remove_columns=ds.column_names)
    return ds.with_format("torch")
```

## Known unknowns

- **Packing strategy.** Simple concat-and-chop vs. document-boundary-aware packing (preserve `<eos>`
  boundaries). Gemma typically uses the latter.
- **Shuffle buffer sizing.** Too small → batch correlation. Too large → startup lag.
- **Sharding with DDP.** `IterableDataset` + `DataLoader(num_workers=N)` requires
  `split_dataset_ by_node` from `datasets` to avoid per-worker duplication.
- **GneissWeb column names and splits.** Verify at implementation time; the public card may list
  different field names than `text`/`id`/`url`.

## Success criteria

- `uv run python -m pumice.data --smoke` streams 1000 docs, tokenizes, prints token count and the
  first batch shape. No real training.
- Average tokens-per-second through the pipeline is at least 10× the training step time from
  [004-shape-profiler.md](004-shape-profiler.md) — so data is not the bottleneck.

## Out of scope

- Filtering / quality classification (GneissWeb is already filtered upstream).
- Multi-corpus mixing (single corpus for v0).
