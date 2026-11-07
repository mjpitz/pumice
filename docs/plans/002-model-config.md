# 002 — Model Config Builder

Parent: [000-kickoff.md](000-kickoff.md) Depends on:
[001-project-scaffold.md](001-project-scaffold.md)

## Goal

Produce `src/pumice/config.py` with a single entry point:

```python
def build_config(size: str) -> Gemma4TextConfig
```

that returns a validated `transformers.Gemma4TextConfig` for
`size in {"tiny", "1.7B", "16B", "32B"}`. The "1.7B" preset is the training target; "32B" tracks the
published `google/gemma-4-26B-A4B` shape; "tiny" is a 2-layer / 128-hidden config used by the pytest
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
- `max_position_embeddings`: 32768 for "1.7B" preset (good enough for pretraining); 131072 for
  "16B"; 262144 for "32B".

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

# 1.7B total / ~560M active — training target
small = dict(
    hidden_size=1536, num_hidden_layers=16,
    intermediate_size=4096, moe_intermediate_size=4096,
    num_attention_heads=12, num_key_value_heads=4,  # 3:1 GQA (Gemma 4 flavor, not 16:1)
    num_experts=16, top_k_experts=2, num_shared_experts=1,
    enable_moe_block=True, max_position_embeddings=32768,
)

# 16B-equivalent: active ~3.6B, total ~16B — stretch target
mid = dict(
    hidden_size=2304, num_hidden_layers=24,
    intermediate_size=6144, moe_intermediate_size=6144,
    num_attention_heads=16, num_key_value_heads=4,
    num_experts=32, top_k_experts=4, num_shared_experts=1,
    enable_moe_block=True, max_position_embeddings=65536,
)

# 32B — tracks google/gemma-4-26B-A4B shape (overshoots on total)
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
    "1.7B": {...},
    "16B": {...},
    "32B": {...},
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
    ("1.7B", 1_700_000_000, 560_000_000),
    ("32B",  32_000_000_000, 6_800_000_000),
])
def test_param_count_within_10pct(size, target_total, target_active):
    total, active = count_params(size)
    assert 0.9 * target_total <= total <= 1.1 * target_total
    assert 0.9 * target_active <= active <= 1.1 * target_active
```

## Resolved findings (from implementation)

- **No shared-expert config field.** The HF Gemma 4 implementation bakes the "+1 shared expert" into
  the architecture: every MoE layer has both a regular `Gemma4TextMLP` (always on) AND routed
  `Gemma4TextExperts`. So the "shared" slot is just the standard MLP path — you get it for free when
  `enable_moe_block=True`. No `num_shared_experts` knob.
- **No `router_aux_loss_coef` in the config. No `aux_loss` on the forward output.** HF's Gemma 4 MoE
  does not surface a routing load-balance loss. Plan 007 will need to hook the router manually
  (register a forward hook on `Gemma4TextRouter`) and compute aux loss outside the model if we want
  load balancing.
- **PLE table shape is
  `[vocab_size_per_layer_input, hidden_size_per_layer_input × num_hidden_layers]`.** For the 1.7B
  preset with 16 layers and hidden_size_per_layer_input=32, that's 262144 × 32 × 16 = 134M just for
  PLE. Shrinking `hidden_size_per_layer_input` from the 256 default to 32 is what makes the 1.7B
  budget workable. There's also a `model.per_layer_model_projection.weight` of size
  `hidden_size × hidden_size_per_layer_input × num_hidden_layers`.
- **Last-layer attention constraint.** `Gemma4TextConfig` auto-generates `layer_types` as
  alternating `sliding_attention` / `full_attention`, and the last layer is force-set to
  `full_attention` (warning logged if the generated pattern ends on sliding). An even
  `num_hidden_layers` produces a clean `[sliding, full] × (N/2)` pattern.
- **`head_dim`, `rms_norm_eps`, `hidden_activation`, `attention_bias` are per-layer attributes** in
  the HF 5.22 Gemma4 config. Reading them off the global config raises
  `AmbiguousGlobalPerLayerAttributeError`. Access via `config.per_layer_config[i]` instead, or set
  `allow_global_per_layer_attribute_access=True` on the config. The test in
  [tests/test_config.py](../../tests/test_config.py) uses per-layer access.

## Realism note on the ~400M-active target

The proposal in [002-training.md:5-11](../designs/002-training.md#L5-L11) aimed for "~400M active
params per token" at a 1.5B total budget — a 27% active ratio, matching the headline number for
Gemma 4 26B-A4B (15%).

At the ~1.5B scale this ratio is architecturally hard to hit without severely shrinking either the
hidden size or shared MLP:

| preset | total | active | ratio |
| ------ | ----- | ------ | ----- |
| 1.7B   | 1.69B | 0.56B  | 33%   |
| 12B    | 16.5B | 3.6B   | 22%   |
| 26B    | 32.3B | 6.8B   | 21%   |

The locked 1.7B preset lands at ~560M active rather than the ~400M the proposal targeted. The
attention + always-on shared MLP + embed + PLE paths consume ~700M of unavoidable always-on compute
at this scale, so shrinking active further means losing modeling capacity in places that matter more
than the routed experts. The 26B preset overshoots the published 25.2B figure — the real A4B
checkpoint likely uses a smaller `moe_intermediate_size` per expert, but that specific shape isn't
published. Acceptable for a scaling target placeholder.

## Out of scope

- Instantiating or running the model (plan 004).
- Training-related config (optimizer, LR schedule — plan 007).
- Tokenizer loading (plan 003).
