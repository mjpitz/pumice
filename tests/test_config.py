import pytest

from pumice.config import SIZES, build_config, count_params


def test_build_config_rejects_unknown_size():
    with pytest.raises(ValueError, match="unknown size"):
        build_config("bogus")


@pytest.mark.parametrize("size", list(SIZES))
def test_build_config_invariants(size):
    config = build_config(size)
    assert config.vocab_size == 262144
    assert config.tie_word_embeddings is True
    assert config.enable_moe_block is True
    # head_dim, rms_norm_eps, hidden_activation, attention_bias are per-layer attrs
    # in Gemma4TextConfig — they trigger AmbiguousGlobalPerLayerAttributeError
    # when read off the global config. Check via the first layer instead.
    layer = config.per_layer_config[0]
    assert layer.head_dim == 256
    assert layer.rms_norm_eps == 1e-6
    assert layer.hidden_activation == "gelu_pytorch_tanh"
    assert layer.attention_bias is False


def test_tiny_param_count_is_small():
    # Tiny keeps the full 262144 vocab (matches production shape) so the embedding
    # table dominates; what matters for CI is forward/backward wall time, not param count.
    total, active = count_params("tiny")
    assert total < 100_000_000, f"tiny total {total} unexpectedly large"
    assert active < total, "active should be strictly less than total for MoE"


@pytest.mark.parametrize(
    "size,low,high",
    [
        ("150m", 100_000_000, 250_000_000),
        ("700m", 550_000_000, 850_000_000),
        ("2b", 1_000_000_000, 2_500_000_000),
        ("16b", 10_000_000_000, 20_000_000_000),
        ("32b", 25_000_000_000, 40_000_000_000),
    ],
)
def test_param_count_in_range(size, low, high):
    total, active = count_params(size)
    assert low <= total <= high, (
        f"{size} total {total / 1e9:.2f}B outside [{low / 1e9}, {high / 1e9}]B"
    )
    assert active < total
