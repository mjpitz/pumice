import pytest
import torch
from transformers import Gemma4ForCausalLM

from pumice.checkpoint import CheckpointManager
from pumice.config import build_config
from pumice.export import export_pretrained


def test_export_raises_when_no_checkpoint_exists(tmp_path):
    with pytest.raises(RuntimeError, match="no checkpoint found"):
        export_pretrained(
            size="tiny",
            checkpoint_dir=str(tmp_path / "empty"),
            output_dir=str(tmp_path / "out"),
            include_tokenizer=False,
        )


def test_export_produces_hf_format_and_roundtrips(tmp_path):
    """Save a tiny checkpoint, export, reload via from_pretrained — weights must
    match the originals. Proves our export directory is actually consumable by HF."""
    # Save the known-good weights into a checkpoint.
    config = build_config("tiny")
    source_model = Gemma4ForCausalLM(config)
    cp = CheckpointManager(tmp_path / "ckpt")
    cp.save(source_model, step=1)

    # Export the checkpoint → pretrained/ directory. Skip tokenizer to keep
    # the test offline.
    out = export_pretrained(
        size="tiny",
        checkpoint_dir=str(tmp_path / "ckpt"),
        output_dir=str(tmp_path / "pretrained"),
        include_tokenizer=False,
    )

    # Structural: the directory contains what convert_hf_to_gguf.py expects.
    produced = {p.name for p in out.iterdir()}
    assert "config.json" in produced
    assert "model.safetensors" in produced

    # Semantic: HF can load it back and the embedding row matches the source.
    reloaded = Gemma4ForCausalLM.from_pretrained(out)
    assert torch.allclose(
        reloaded.model.embed_tokens.weight,
        source_model.model.embed_tokens.weight,
    )
    # Tied lm_head should alias embed_tokens post-load.
    assert torch.allclose(reloaded.lm_head.weight, reloaded.model.embed_tokens.weight)
