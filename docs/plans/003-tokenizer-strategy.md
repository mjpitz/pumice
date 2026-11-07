# 003 — Tokenizer Strategy

Parent: [000-kickoff.md](000-kickoff.md) Depends on:
[001-project-scaffold.md](001-project-scaffold.md)

## Goal

Decide the tokenizer and expose it via `pumice.config.load_tokenizer()`. Default: **reuse the
upstream Gemma 4 tokenizer**.

## Context

[001-proposal.md:237-298](../designs/001-proposal.md#L237-L298) proposes training a custom 49k-vocab
BPE from a 50GB slice of GneissWeb. Three problems:

1. Gemma 4's `Gemma4TextConfig` defaults to `vocab_size=262144`. A 49k custom vocab means a
   different `vocab_size`, different `vocab_size_per_layer_input` (PLE), and consequently a
   different-shaped model that still conforms structurally to Gemma 4 but can't warm-start from
   upstream weights.
2. Training a BPE on 50GB takes a day of local compute. For a kickoff milestone this is unnecessary.
3. The code at [001:275](../designs/001-proposal.md#L275) uses
   `tokenizers.pre_tokenizers.Whitespace` with a manual ASCII `initial_alphabet`. That's a
   non-byte-level BPE with an incomplete alphabet — any UTF-8 character outside the listed set
   collapses to `[UNK]`, including common punctuation (`—`, smart quotes), emoji, and all non-Latin
   scripts. GneissWeb is multilingual; this would drop a meaningful fraction of the corpus.

## Recommendation

**Reuse `google/gemma-4-E2B` tokenizer.** Reasons:

- Matches `Gemma4TextConfig` defaults with zero custom code.
- Apache-2.0 licensed — preserves the "fully open, auditable" story the proposal cares about.
- SentencePiece with byte-fallback — handles the full UTF-8 range cleanly.
- Opens the door to warm-starting from `google/gemma-4-E2B` or `E4B` checkpoints if the from-scratch
  pretraining run stalls or runs out of budget. (Not committing to this; keeping the option.)

## Implementation

```python
# src/pumice/config.py

from transformers import AutoTokenizer, PreTrainedTokenizerFast

_TOKENIZER_REPO = "google/gemma-4-E2B"

def load_tokenizer() -> PreTrainedTokenizerFast:
    return AutoTokenizer.from_pretrained(_TOKENIZER_REPO)
```

This requires `transformers>=4.56` + `sentencepiece` (both pulled in by
[001](001-project-scaffold.md)).

## If "fully from scratch" is non-negotiable (v2 addendum)

If the user later decides the custom tokenizer is required:

- Use byte-level BPE via `tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)`, which
  guarantees any byte sequence round-trips without `[UNK]`.
- Match Gemma 4's special tokens: `<bos>`, `<eos>`, `<pad>`, `<unk>`, plus the Gemma turn markers
  (`<start_of_turn>`, `<end_of_turn>`). Check
  `AutoTokenizer.from_pretrained( "google/gemma-4-E2B").special_tokens_map` for the full set.
- Pick `vocab_size` to match `Gemma4TextConfig.vocab_size` (keep the model shape unchanged). 262144
  is a lot for a 50GB sample; consider 65536 or 131072 as a middle ground, but then update
  `vocab_size` in [002](002-model-config.md).
- Training throughput: on a modern laptop, `BpeTrainer` on 50GB takes ~12–24h single-threaded. Use
  `datasets.load_dataset(..., streaming=True)` + `tokenizer.train_from_iterator` to avoid
  materializing the corpus.

## Verification

```python
# tests/test_tokenizer.py
def test_tokenizer_loads_and_roundtrips():
    tok = load_tokenizer()
    text = "The quick brown fox — Жэньшэнь — 日本語 — 🎯"
    ids = tok.encode(text)
    # encode() prepends <bos> by default; skip_special_tokens strips it on decode.
    decoded = tok.decode(ids, skip_special_tokens=True)
    assert decoded == text, f"round-trip mismatch: {decoded!r} != {text!r}"
    assert len(ids) > 0
    assert tok.vocab_size == 262144
```

## Resolved findings (from implementation)

- **`google/gemma-4-E2B` tokenizer is NOT gated.** Downloads without HF auth (unauthenticated
  warning only). First run fetches ~2–5 MB; subsequent runs hit the HF cache in
  `~/.cache/huggingface/`.
- **`encode()` prepends `<bos>` by default.** The plan's draft assertion `decoded.strip() == text`
  would fail; the real assertion uses `decode(ids, skip_special_tokens=True)`.
- **Special token set is multimodal.** Besides the four core tokens (`<bos>`, `<eos>`, `<pad>`,
  `<unk>`), the tokenizer ships with audio/image/tool-call/think markers for Gemma 4's full modality
  surface. Our text-only pretrain won't emit them, but they're present in the vocab — harmless.
- **Test cost at CI:** ~5s cold, <1s warm cache. Not marked `slow` — considered acceptable for a
  pretraining project.

## Out of scope

- Tokenizing the training corpus (that's plan 005).
- Any decision about warm-starting from upstream Gemma 4 weights (deferred; mentioned as an option,
  not a commitment).
- Custom tokenizer training (v2 addendum, only if explicitly requested).
