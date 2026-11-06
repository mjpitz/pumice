# 002 — Model Config Builder

Parent: [000-kickoff.md](000-kickoff.md) Depends on:
[001-project-scaffold.md](001-project-scaffold.md)

## Goal

Produce `src/pumice/config.py` with a single entry point:

```python
def build_config(size: str) -> Gemma4TextConfig
```

that returns a validated `transformers.Gemma4TextConfig` for
`size in {"tiny", "1.5B", "12B", "26B"}`. The "1.5B" preset is the training target; "26B" matches
the published `google/gemma-4-26B-A4B`; "tiny" is a 2-layer / 128-hidden config used by the pytest
smoke test in plan 004.

## Context

The published Gemma 4 text-base defaults from the HF docs are:

| field                       | default (text base) |
| --------------------------- | ------------------- |
| vocab_size                  | 262144              |
| hidden_size                 | 2304                |
| intermediate_size           | 9216                |
| num_hidden_layers           | 30                  |
| num_attention_heads         | 8                   |
| num_key_value_heads         | 4                   |
| head_dim                    | 256                 |
| hidden_activation           | `gelu_pytorch_tanh` |
| rms_norm_eps                | 1e-6                |
| max_position_embeddings     | 131072              |
| sliding_window              | 512                 |
| attention_bias              | False               |
| vocab_size_per_layer_input  | 262144 (PLE)        |
| hidden_size_per_layer_input | 256 (PLE)           |
| enable_moe_block            | False               |
| num_experts                 | Optional            |
| top_k_experts               | Optional            |
| moe_intermediate_size       | Optional            |

The 26B-A4B variant flips `enable_moe_block=True`, with `num_experts=128`, `top_k_experts=8`,
`num_shared_experts=1` (field name TBC — see known-unknowns).

## Scale knobs vs. invariants

**Changes with scale:**

- `hidden_size`
- `num_hidden_layers`
- `intermediate_size` (per-expert FFN width when MoE is on)
- `moe_intermediate_size`
- `num_experts`
- `top_k_experts`
- `num_shared_experts`
- `num_attention_heads`, `num_key_value_heads` (keep the 16:1 or 4:1 ratio)

**Stays fixed across scales:**

- `head_dim = 256`
- `vocab_size = 262144` (Gemma 4 tokenizer; see [003](003-tokenizer-strategy.md))
- `rms_norm_eps = 1e-6`
- `hidden_activation = "gelu_pytorch_tanh"`
- `attention_bias = False`
- `sliding_window = 1024` (Gemma 4's hybrid attention; local layers window, global layers full)
- `max_position_embeddings`: 32768 for "1.5B" preset (good enough for pretraining); 131072 for
  "12B"; 262144 for "26B".

## Preset starting points

Numbers below are first-pass guesses; the plan task is to **run a param counter** and tune these
until the totals land within 10% of target.

```python
# tiny — for pytest smoke, no training intent
tiny = dict(
    hidden_size=128, num_hidden_layers=2,
    intermediate_size=256, moe_intermediate_size=256,
    num_attention_heads=4, num_key_value_heads=2,
    num_experts=4, top_k_experts=2, num_shared_experts=0,
    enable_moe_block=True, max_position_embeddings=1024,
)

# 1.5B total / ~400M active — training target
small = dict(
    hidden_size=1536, num_hidden_layers=16,
    intermediate_size=4096, moe_intermediate_size=4096,
    num_attention_heads=12, num_key_value_heads=4,  # 3:1 GQA (Gemma 4 flavor, not 16:1)
    num_experts=16, top_k_experts=2, num_shared_experts=1,
    enable_moe_block=True, max_position_embeddings=32768,
)

# 12B-equivalent: active ~2B, total ~12B — stretch target
mid = dict(
    hidden_size=2304, num_hidden_layers=24,
    intermediate_size=6144, moe_intermediate_size=6144,
    num_attention_heads=16, num_key_value_heads=4,
    num_experts=32, top_k_experts=4, num_shared_experts=1,
    enable_moe_block=True, max_position_embeddings=65536,
)

# 26B — matches google/gemma-4-26B-A4B reported shape
large = dict(
    hidden_size=2304, num_hidden_layers=30,
    intermediate_size=9216, moe_intermediate_size=9216,
    num_attention_heads=8, num_key_value_heads=4,
    num_experts=128, top_k_experts=8, num_shared_experts=1,
    enable_moe_block=True, max_position_embeddings=262144,
)
```

Note: [001-proposal.md:26-27](../designs/001-proposal.md#L26-L27) specified 16:1 GQA (32 Q heads → 2
KV). Gemma 4's text base uses 2:1 (8 Q → 4 KV). **Drop the 16:1 target** — it's not how Gemma 4 is
shaped, and diverging means losing GGUF compat. Keep Gemma 4's native GQA ratios.

## Implementation sketch

```python
# src/pumice/config.py
from transformers import Gemma4TextConfig

_PRESETS = {
    "tiny": {...},
    "1.5B": {...},
    "12B": {...},
    "26B": {...},
}

_FIXED = dict(
    vocab_size=262144, head_dim=256, rms_norm_eps=1e-6,
    hidden_activation="gelu_pytorch_tanh", attention_bias=False,
    sliding_window=1024, tie_word_embeddings=True,
)

def build_config(size: str) -> Gemma4TextConfig:
    if size not in _PRESETS:
        raise ValueError(f"unknown size {size!r}, expected one of {list(_PRESETS)}")
    return Gemma4TextConfig(**_FIXED, **_PRESETS[size])


def count_params(size: str) -> tuple[int, int]:
    """(total_params, active_params_per_token)"""
    # instantiate Gemma4ForCausalLM(config) and sum .numel() for
    # all params + all shared-expert params + top_k_experts * one-routed-expert params
```

## Tests

```python
# tests/test_config.py

@pytest.mark.parametrize("size,target_total,target_active", [
    ("1.5B", 1_500_000_000, 400_000_000),
    ("26B",  25_200_000_000, 3_800_000_000),
])
def test_param_count_within_10pct(size, target_total, target_active):
    total, active = count_params(size)
    assert 0.9 * target_total <= total <= 1.1 * target_total
    assert 0.9 * target_active <= active <= 1.1 * target_active
```

## Known unknowns

- **Shared-expert config field name.** The HF docs I fetched don't name it explicitly. Likely
  candidates: `num_shared_experts`, `shared_expert_intermediate_size`, or `n_shared_experts`.
  Resolve by inspecting `Gemma4TextConfig.__init__` after installing the pinned
  `transformers>=4.56`.
- **Load-balancing loss coefficient.** Typically `router_aux_loss_coef`. Default is probably 0.01.
  Find the exact field name + default by inspection.
- **PLE memory cost at 262k vocab.** `vocab_size_per_layer_input=262144` + `num_hidden_layers`
  copies could be a non-trivial param count for the 1.5B preset. Include PLE in the param count
  check.

## Out of scope

- Instantiating or running the model (plan 004).
- Training-related config (optimizer, LR schedule — plan 007).
- Tokenizer loading (plan 003).
