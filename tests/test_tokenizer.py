from pumice.config import load_tokenizer


def test_tokenizer_loads_and_roundtrips():
    tok = load_tokenizer()
    assert tok.vocab_size == 262144  # matches Gemma4TextConfig default

    text = "The quick brown fox — Жэньшэнь — 日本語 — 🎯"
    ids = tok.encode(text)
    decoded = tok.decode(ids, skip_special_tokens=True)
    assert decoded == text, f"round-trip mismatch: {decoded!r} != {text!r}"
    assert len(ids) > 0


def test_tokenizer_has_gemma4_special_tokens():
    tok = load_tokenizer()
    specials = tok.special_tokens_map
    for name in ("bos_token", "eos_token", "unk_token", "pad_token"):
        assert name in specials, f"missing {name} in {sorted(specials)}"
    assert specials["bos_token"] == "<bos>"
    assert specials["eos_token"] == "<eos>"
