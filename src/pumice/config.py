import torch
from transformers import AutoTokenizer, Gemma4ForCausalLM, Gemma4TextConfig, PreTrainedTokenizerFast

_TOKENIZER_REPO = "google/gemma-4-E2B"

_FIXED: dict = dict(
    vocab_size=262144,
    head_dim=256,
    rms_norm_eps=1e-6,
    hidden_activation="gelu_pytorch_tanh",
    attention_bias=False,
    tie_word_embeddings=True,
)

_PRESETS: dict[str, dict] = {
    # ~53M params, used by the pytest smoke test — runs forward+backward on CPU in <1s.
    "tiny": dict(
        hidden_size=128,
        num_hidden_layers=2,
        intermediate_size=256,
        moe_intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        max_position_embeddings=128,
        sliding_window=32,
        vocab_size_per_layer_input=262144,
        hidden_size_per_layer_input=32,
    ),
    # ~162M total / ~138M active — biggest you can realistically iterate on locally
    # inside a few hours. Produces something marginally better than tiny on real data.
    "150m": dict(
        hidden_size=320,
        num_hidden_layers=8,
        intermediate_size=1024,
        moe_intermediate_size=512,
        num_attention_heads=2,
        num_key_value_heads=1,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
        max_position_embeddings=8192,
        sliding_window=512,
        vocab_size_per_layer_input=262144,
        hidden_size_per_layer_input=16,
    ),
    # ~665M total / ~240M active (~36% active ratio) — matches 2b's sparsity
    # profile so scaling behavior is comparable. Uses more small experts
    # (32 × top-2) rather than the Mixtral-style 8 × top-2 to push the ratio
    # down into the "proper MoE" regime despite the fixed embedding overhead.
    "700m": dict(
        hidden_size=384,
        num_hidden_layers=16,
        intermediate_size=1536,
        moe_intermediate_size=768,
        num_attention_heads=3,
        num_key_value_heads=1,
        enable_moe_block=True,
        num_experts=32,
        top_k_experts=2,
        max_position_embeddings=16384,
        sliding_window=512,
        vocab_size_per_layer_input=262144,
        hidden_size_per_layer_input=16,
    ),
    # ~1.7B total / ~0.56B active (33% active ratio) — rounds to 2b for naming.
    "2b": dict(
        hidden_size=768,
        num_hidden_layers=16,
        intermediate_size=2048,
        moe_intermediate_size=1024,
        num_attention_heads=6,
        num_key_value_heads=3,
        enable_moe_block=True,
        num_experts=32,
        top_k_experts=2,
        max_position_embeddings=32768,
        sliding_window=1024,
        vocab_size_per_layer_input=262144,
        hidden_size_per_layer_input=32,
    ),
    # ~16B total / ~3.6B active (22% active ratio).
    "16b": dict(
        hidden_size=1792,
        num_hidden_layers=26,
        intermediate_size=7168,
        moe_intermediate_size=1536,
        num_attention_heads=8,
        num_key_value_heads=4,
        enable_moe_block=True,
        num_experts=64,
        top_k_experts=4,
        max_position_embeddings=65536,
        sliding_window=1024,
        vocab_size_per_layer_input=262144,
        hidden_size_per_layer_input=128,
    ),
    # ~32B total / ~6.8B active (21% active ratio) — tracks google/gemma-4-26B-A4B shape
    # (num_layers, num_experts, top_k) but overshoots on total param count.
    "32b": dict(
        hidden_size=2304,
        num_hidden_layers=30,
        intermediate_size=9216,
        moe_intermediate_size=1024,
        num_attention_heads=8,
        num_key_value_heads=4,
        enable_moe_block=True,
        num_experts=128,
        top_k_experts=8,
        max_position_embeddings=262144,
        sliding_window=1024,
        vocab_size_per_layer_input=262144,
        hidden_size_per_layer_input=256,
    ),
}


SIZES = tuple(_PRESETS.keys())


def build_config(size: str) -> Gemma4TextConfig:
    if size not in _PRESETS:
        raise ValueError(f"unknown size {size!r}, expected one of {sorted(_PRESETS)}")
    return Gemma4TextConfig(**_FIXED, **_PRESETS[size])


def count_params(size: str) -> tuple[int, int]:
    """Return (total, active_per_token) for a preset.

    Active count follows Mixtral convention: all non-routed params plus
    (top_k / num_experts) × routed-expert params. Embedding tables are
    counted as active even though only one row is touched per token.
    """
    config = build_config(size)
    with torch.device("meta"):
        model = Gemma4ForCausalLM(config)
    total = sum(p.numel() for p in model.parameters())
    routed = sum(
        p.numel() for n, p in model.named_parameters() if ".experts." in n and "router" not in n
    )
    active = total - routed + (config.top_k_experts / config.num_experts) * routed
    return total, int(active)


def load_tokenizer() -> PreTrainedTokenizerFast:
    return AutoTokenizer.from_pretrained(_TOKENIZER_REPO)
