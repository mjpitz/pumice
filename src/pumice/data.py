from collections.abc import Iterable, Iterator
from typing import Any

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

from pumice.config import load_tokenizer

_DATASET_REPO = "HuggingFaceFW/fineweb-edu"
_DEFAULT_BLOCK_SIZE = 4096
_DEFAULT_SHUFFLE_BUFFER = 10_000


def pack_tokens(token_lists: Iterable[list[int]], eos_id: int, block_size: int) -> list[list[int]]:
    """Concatenate per-document token lists with <eos> separators, then chunk into
    fixed-size blocks. Tail tokens that don't fill a block are dropped.

    This is standard pretraining packing — simple, lossy on the tail (negligible at
    batch sizes of 1000+ docs), produces a flat stream of training-ready blocks.
    """
    flat: list[int] = []
    for ids in token_lists:
        flat.extend(ids)
        flat.append(eos_id)
    n_blocks = len(flat) // block_size
    return [flat[i * block_size : (i + 1) * block_size] for i in range(n_blocks)]


def _tokenize_and_pack_batch(batch: dict[str, Any], tokenizer, block_size: int) -> dict:
    eos_id = tokenizer.eos_token_id
    token_lists = [tokenizer.encode(t, add_special_tokens=False) for t in batch["text"]]
    blocks = pack_tokens(token_lists, eos_id=eos_id, block_size=block_size)
    return {"input_ids": blocks}


def build_stream(
    tokenizer=None,
    *,
    dataset_repo: str = _DATASET_REPO,
    data_files: str | list[str] | None = None,
    block_size: int = _DEFAULT_BLOCK_SIZE,
    shuffle_buffer: int = _DEFAULT_SHUFFLE_BUFFER,
    split: str = "train",
    seed: int = 42,
):
    """Return a streaming HF IterableDataset yielding {"input_ids": tensor[block_size]}.

    Default corpus is FineWeb-Edu (see _DATASET_REPO). Swap to raw FineWeb
    ("HuggingFaceFW/fineweb") or another text corpus by passing dataset_repo.

    If data_files is provided (a glob or list of parquet paths), stream from local
    parquet files instead of the hub — useful when a run has been pre-downloaded.
    """
    if tokenizer is None:
        tokenizer = load_tokenizer()

    if data_files is not None:
        ds = load_dataset("parquet", data_files=data_files, split=split, streaming=True)
    else:
        ds = load_dataset(dataset_repo, split=split, streaming=True)
    ds = ds.shuffle(buffer_size=shuffle_buffer, seed=seed)

    remove_cols = [c for c in ds.column_names] if ds.column_names else None
    ds = ds.map(
        lambda b: _tokenize_and_pack_batch(b, tokenizer, block_size),
        batched=True,
        batch_size=1000,
        remove_columns=remove_cols,
    )
    return ds.with_format("torch")


def iter_blocks(stream) -> Iterator[torch.Tensor]:
    """Yield individual input_ids tensors from a packed stream."""
    for item in stream:
        yield item["input_ids"]


def main() -> None:
    import argparse
    import time

    parser = argparse.ArgumentParser(prog="pumice.data")
    parser.add_argument("--dataset", default=_DATASET_REPO)
    parser.add_argument(
        "--data-files",
        default=None,
        help="local parquet glob (e.g. .tmp/fineweb-edu/**/*.parquet); overrides --dataset",
    )
    parser.add_argument("--block-size", type=int, default=_DEFAULT_BLOCK_SIZE)
    parser.add_argument("--max-blocks", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    # Small default for the smoke so the first block comes out quickly. Training will
    # use the full _DEFAULT_SHUFFLE_BUFFER via build_stream()'s default.
    parser.add_argument("--shuffle-buffer", type=int, default=100)
    args = parser.parse_args()

    print(f"dataset:        {args.dataset}")
    print(f"block_size:     {args.block_size}")
    print(f"target blocks:  {args.max_blocks}")
    print(f"shuffle buffer: {args.shuffle_buffer}")
    print()

    stream = build_stream(
        dataset_repo=args.dataset,
        data_files=args.data_files,
        block_size=args.block_size,
        shuffle_buffer=args.shuffle_buffer,
    )
    loader = DataLoader(stream, batch_size=args.batch_size)

    t0 = time.perf_counter()
    blocks_seen = 0
    first_shape = None
    for batch in loader:
        ids = batch["input_ids"]
        if first_shape is None:
            first_shape = tuple(ids.shape)
        blocks_seen += ids.shape[0]
        if blocks_seen >= args.max_blocks:
            break
    elapsed = time.perf_counter() - t0

    tokens_seen = blocks_seen * args.block_size
    print(f"first batch shape: {first_shape}")
    print(f"blocks produced:   {blocks_seen}")
    print(f"tokens produced:   {tokens_seen:,}")
    print(f"elapsed:           {elapsed:.1f} s")
    print(f"tokens/sec:        {tokens_seen / elapsed:,.0f}")


if __name__ == "__main__":
    main()
