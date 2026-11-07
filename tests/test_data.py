from pumice.data import _tokenize_and_pack_batch, pack_tokens


class _FakeTokenizer:
    """Deterministic tokenizer: each character maps to its ord()."""

    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]


def test_pack_tokens_chunks_and_drops_tail():
    # Three docs of 3/5/4 tokens, plus one eos per doc = 15 tokens total.
    docs = [[1, 2, 3], [4, 5, 6, 7, 8], [9, 10, 11, 12]]
    blocks = pack_tokens(docs, eos_id=0, block_size=4)
    # Flat: [1,2,3,0, 4,5,6,7, 8,0, 9,10,11,12, 0] = 15 tokens → 3 blocks of 4, drop last 3.
    assert blocks == [[1, 2, 3, 0], [4, 5, 6, 7], [8, 0, 9, 10]]


def test_pack_tokens_empty_input_produces_no_blocks():
    assert pack_tokens([], eos_id=0, block_size=4) == []
    assert pack_tokens([[1, 2]], eos_id=0, block_size=4) == []  # 3 tokens < block_size


def test_tokenize_and_pack_batch_shape():
    batch = {"text": ["abc", "defgh", "ijkl"]}
    out = _tokenize_and_pack_batch(batch, _FakeTokenizer(), block_size=4)
    assert "input_ids" in out
    assert all(len(b) == 4 for b in out["input_ids"])
    # Flat: [97,98,99,0, 100,101,102,103, 104,0, 105,106,107,108, 0] = 15 → 3 blocks.
    assert out["input_ids"] == [
        [97, 98, 99, 0],
        [100, 101, 102, 103],
        [104, 0, 105, 106],
    ]
