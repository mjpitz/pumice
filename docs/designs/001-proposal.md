markdown

# Technical Proposal: Pre-Training an Edge-Optimized LLM Using IBM Open Data

## 1. Project Vision

This project establishes a development pipeline to pre-train a custom, structurally efficient Large
Language Model (LLM) utilizing fully open-source, auditable data. By combining the data-transparency
principles of the IBM Granite initiative with the hyper-efficient memory mechanics found in modern
edge-optimized models (like Gemma), this project aims to create a highly accessible foundation model
that natively runs on local consumer hardware without massive KV cache overhead.

Rather than trying to adapt frozen weights, we will construct a custom computational graph
(architecture configuration) from scratch and execute a targeted pre-training run using IBM's fully
disclosed dataset pipelines.

---

## 2. Core Architectural Specifications

To prevent the severe memory bloat typical of deep native context scaling, we will implement
aggressive Grouped-Query Attention (GQA) ratios and tight internal dimension structures.

### Structural Comparison

- **Target Build (Edge-Optimized 3B/8B):** 32 Query Heads mapped to exactly 2 Key-Value Heads (16:1
  GQA Ratio).
- **Target KV Cache Footprint:** ~10-12 KB per 1,000 tokens (Down from Granite's standard dense 160
  KB per 1,000 tokens).
- **Native Context Window:** 64,536 tokens, managed via integrated FlashAttention-2 or
  Flash-Decoding layers.

### Configuration Payload (`config.json`)

This configuration dictionary establishes the structural bounds of our model inside PyTorch and the
Hugging Face Transformers initialization framework:

```json
{
  "architectures": ["CustomTransparentForCausalLM"],
  "bos_token_id": 1,
  "eos_token_id": 2,
  "hidden_act": "silu",
  "hidden_size": 3072,
  "initializer_range": 0.02,
  "intermediate_size": 9216,
  "max_position_embeddings": 65536,
  "model_type": "custom_transparent",
  "num_attention_heads": 32,
  "num_hidden_layers": 32,
  "num_key_value_heads": 2,
  "rms_norm_eps": 1e-5,
  "rope_scaling": null,
  "rope_theta": 500000.0,
  "tie_word_embeddings": true,
  "use_cache": true,
  "vocab_size": 49152
}
```

---

## 3. Data Ingestion & Pre-Processing Pipeline

We will utilize IBM's curated, 10+ trillion token open web dataset as our primary corpus.

- **Primary Corpus:** `ibm-granite/GneissWeb`
- **Tokenizer Strategy:** Byte-Pair Encoding (BPE) trained from scratch on a 50GB representative
  slice of GneissWeb to ensure structural token efficiency without relying on closed proprietary
  token maps.

### Streaming and Tokenization Implementation (`data_pipeline.py`)

```python
import os
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

def build_streaming_pipeline(tokenizer_path, block_size=4096):
    print("Initializing state-level tokenizer mapping...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    # Stream the open IBM GneissWeb dataset
    dataset = load_dataset(
        "ibm-granite/GneissWeb",
        split="train",
        streaming=True
    )

    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=False, return_attention_mask=False)

    tokenized_stream = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text", "id", "url"]
    )

    # Pack continuous tokens into fixed block sizes
    def group_texts(iterator):
        buffer = []
        for item in iterator:
            buffer.extend(item["input_ids"])
            while len(buffer) >= block_size:
                yield {"input_ids": torch.tensor(buffer[:block_size], dtype=torch.long)}
                buffer = buffer[block_size:]

    return group_texts(tokenized_stream)

if __name__ == "__main__":
    # Conceptual verification block
    print("Data processing node ready.")
```

---

## 4. Modeling & Attention Subsystem

To ensure the custom GQA logic compiles cleanly to hardware, we define the structural layout
explicitly using PyTorch blocks.

### Core Attention Block (`modeling_custom.py`)

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class GroupedQueryAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config["hidden_size"]
        self.num_heads = config["num_attention_heads"]
        self.num_kv_heads = config["num_key_value_heads"]
        self.head_dim = self.hidden_size // self.num_heads
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape

        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Expand K and V vectors to match Query head count along the GQA ratio
        k = torch.repeat_interleave(k, self.num_queries_per_kv, dim=1)
        v = torch.repeat_interleave(v, self.num_queries_per_kv, dim=1)

        # Compute scaled dot-product attention matrix
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(attn_weights, dim=-1)

        output = torch.matmul(attn_weights, v)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        return self.o_proj(output)
```

---

## 5. Training Execution Loop

The training loop utilizes mixed-precision operations (BFloat16) to maximize local hardware
throughput while preserving floating-point stability across long-sequence ingestions.

### Execution Wrapper (`train_orchestrator.py`)

```python
import torch
import torch.nn as nn
from torch.optim import AdamW

def run_pretrain_epoch(model, data_iterator, total_steps=10000, learning_rate=3e-4):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.train()

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.1)
    criterion = nn.CrossEntropyLoss()

    print(f"Beginning active pre-training run on device target: {device}")

    for step, batch in enumerate(data_iterator):
        if step >= total_steps:
            break

        inputs = batch["input_ids"].to(device)
        # Shift inputs for standard causal autoregressive prediction tasks
        labels = inputs[:, 1:].contiguous()
        inputs = inputs[:, :-1].contiguous()

        optimizer.zero_grad(set_to_none=True)

        # Mixed-precision context block
        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16):
            outputs = model(inputs)
            loss = criterion(outputs.view(-1, outputs.size(-1)), labels.view(-1))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step % 100 == 0:
            print(f"Pipeline Step: {step}/{total_steps} | Autoregressive Loss Metric: {loss.item():.4f}")

if __name__ == "__main__":
    print("Orchestration pipeline compiled. Awaiting execution cluster assignments.")
```

---

## 6. Execution Plan & Iterative Milestones

Use code with caution.

```
Phase 1: Tokenizer & Corpus Curation
└── Download a representative slice of GneissWeb
└── Build custom tokenizer vocabulary matrix
Phase 2: Graph Architecture Verification
└── Instantiation of GQA modeling modules inside target IDE
└── Validate tensor shapes through empty-pass tests
Phase 3: Deep Compute Execution
└── Setup DistributedDataParallel (DDP) cluster
└── Pre-train to baseline perplexity targets
Phase 4: Export & Ollama GGUF Quantization
└── Convert final checkpoint tensor layout to Safetensors
└── Quantize via llama.cpp to Q4_K_M layout for Ollama runtime tests
```

# Technical Proposal Addendum: Tokenizer Training & MoE Routing Subsystems

## 1. Automated BPE Tokenizer Training

This component uses Hugging Face's `tokenizers` library to construct a vocabulary matrix from a raw
text stream of the IBM GneissWeb dataset. This avoids closed, proprietary token definitions and
maximizes structural sequence efficiency.

### Code Module: `train_tokenizer.py`

```python
import os
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

def train_custom_tokenizer(vocab_size=49152, sample_size=500000):
    print(f"Streaming {sample_size} document samples from ibm-granite/GneissWeb...")
    dataset = load_dataset("ibm-granite/GneissWeb", split="train", streaming=True)

    # Text iterator generator for memory-safe execution
    def batch_iterator():
        for i, item in enumerate(dataset):
            if i >= sample_size:
                break
            yield item["text"]

    # Initialize blank Byte-Pair Encoding structural graph
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()

    # Configure production-ready special token layouts
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[PAD]", "[BOS]", "[EOS]", "[UNK]"],
        initial_alphabet=list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?-+=_@#$/%&*()[]{}<>:;\"' \n")
    )

    print("Beginning structural vocabulary optimization...")
    tokenizer.train_from_iterator(batch_iterator(), trainer=trainer)

    # Save raw configurations for serialization
    os.makedirs("./custom_tokenizer", exist_ok=True)
    tokenizer.save("./custom_tokenizer/tokenizer.json")

    # Wrap in Fast library interface to match Transformers orchestration loaders
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_file="./custom_tokenizer/tokenizer.json",
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]"
    )
    fast_tokenizer.save_pretrained("./custom_tokenizer_hf")
    print("Tokenizer configuration serialized to disc.")

if __name__ == "__main__":
    train_custom_tokenizer()
```

---

## 2. Sparse Mixture-of-Experts (MoE) Subsystem

This replaces standard dense feed-forward networks (FFN) with a top-2 routing mechanism. It allows
the model to scale its parameters while maintaining the runtime compute and VRAM overhead of a
smaller model.

### Code Module: `modeling_moe.py`

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ExpertLayer(nn.Module):
    """Standard Edge-Optimized SwiGLU Expert Block"""
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.w3 = nn.Linear(hidden_size, intermediate_size, bias=False)

    def forward(self, x):
        # Implement standard SwiGLU activation routine
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Top2Router(nn.Module):
    """Softmax Gating Mechanism with Top-2 Routing Activation"""
    def __init__(self, hidden_size, num_experts):
        super().__init__()
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)

    def forward(self, x):
        # Compute dynamic gating logits across active tokens
        logits = self.gate(x)
        scores = F.softmax(logits, dim=-1)

        # Isolate indices and probabilities of the top two experts
        top2_scores, top2_indices = torch.topk(scores, k=2, dim=-1)

        # Re-normalize scores to sum exactly to 1.0
        top2_scores = top2_scores / top2_scores.sum(dim=-1, keepdim=True)
        return top2_scores, top2_indices


class MixtureOfExperts(nn.Module):
    """Integrated MoE Block Replacing Core FFN Layer"""
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config["hidden_size"]
        self.num_experts = 8  # Global architectural parameter
        self.intermediate_size = config["intermediate_size"] // 4  # Scale intermediate size per expert

        self.router = Top2Router(self.hidden_size, self.num_experts)
        self.experts = nn.ModuleList([
            ExpertLayer(self.hidden_size, self.intermediate_size) for _ in range(self.num_experts)
        ])

    def forward(self, x):
        orig_shape = x.shape
        x = x.view(-1, self.hidden_size)  # Flatten sequence dimensions for dynamic batch processing

        router_scores, router_indices = self.router(x)
        output_buffer = torch.zeros_like(x)

        # Route tokens sequentially to their selected experts
        for expert_id in range(self.num_experts):
            # Locate all tokens that selected the current expert in top-1 or top-2 positions
            token_mask, expert_position = torch.where(router_indices == expert_id)

            if token_mask.num_tensor_elements() == 0:
                continue

            # Process target tokens through the active expert layer
            expert_input = x[token_mask]
            expert_output = self.experts[expert_id](expert_input)

            # Scale outputs by the router score and add to the output buffer
            gating_weight = router_scores[token_mask, expert_position].unsqueeze(-1)
            output_buffer[token_mask] += gating_weight * expert_output

        return output_buffer.view(orig_shape)
```

# Technical Proposal Addendum: Gemma-Specific Architectural Requirements

To fully match the training dynamics and stability of the Gemma framework, the custom computational
graph must implement two critical structural details: specific embedding normalization scaling and
unique attention embedding biases.

---

## 1. Input Embedding Root Mean Square (RMS) Scaling

Unlike standard transformer architectures (such as Llama or Granite), Gemma does not feed the raw
token embedding tensor straight into the first attention layer. Instead, it scales the input
embeddings by the square root of the hidden dimension size (\(\sqrt{d_{\text{model}}}\)).

\[\text{Scaled Input} = X \times \sqrt{\text{hidden\_size}}\]

This acts as a structural stabilizer when using a large vocabulary matrix, preventing variance
explosion before the first normalization block.

### Implementation Update (`modeling_custom.py`)

```python
import math
import torch
import torch.nn as nn

class CustomGemmaStyleModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config["hidden_size"]
        self.embed_tokens = nn.Embedding(config["vocab_size"], self.hidden_size)

        # Scaling multiplier calculation rule
        self.embed_scale = math.sqrt(self.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(config) for _ in range(config["num_hidden_layers"])])
        self.norm = RMSNorm(self.hidden_size, eps=config["rms_norm_eps"])

    def forward(self, input_ids):
        # Step 1: Extract standard continuous token vectors
        hidden_states = self.embed_tokens(input_ids)

        # Step 2: Apply Gemma-specific dimension scale amplification
        hidden_states = hidden_states * self.embed_scale

        for layer in self.layers:
            hidden_states = layer(hidden_states)

        return self.norm(hidden_states)
```

---

## 2. Head-Dim Attention Biases & Unit Normalization

Standard Grouped-Query Attention matrices divide the dot product of $Q$ and $K$ by the square root
of the head dimension ($\sqrt{d_{\text{head}}}$). Gemma takes this a step further: it implements
**no attention biases** on projections but strictly mandates that attention heads are scaled by a
fixed normalization factor to enforce absolute unit variance across high context spans.

Ensure your configuration file clearly reflects this variance normalization parameter so it
translates cleanly to down-stream compilers (`llama.cpp` and `Ollama` GGUF makers):

```json
{
  "attention_bias": false,
  "head_dim": 256,
  "rms_norm_eps": 1e-6
}
```
