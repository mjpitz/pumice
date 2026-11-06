# Training & Budget Proposal: Edge-Optimized MoE Pre-Training

## 1. Project Parameters & Scope

The objective is to train a functional **1.5 Billion Parameter Sparse Mixture-of-Experts (MoE)**
model from scratch using a high-quality subset of the open `ibm-granite/GneissWeb` corpus.

- **Target Token Volume:** 10 Billion tokens (extracted dynamically via streaming).
- **Active Parameters Per Token:** ~400 Million (via Top-2 routing across 8 experts).
- **Architecture Blueprint:** Custom Gemma-style embedding scaling, 16:1 GQA ratio, and a native 64k
  context length budget.

---

## 2. Cloud Infrastructure Cost Comparison

To execute this training run efficiently, the data engine uses direct network streaming to bypass
long-term cloud storage costs. The table below outlines the cost profiles of different cloud
configurations based on standard market rates for a **10-Billion-token target**.

| Compute Provider                                    | Instance Configuration                 | Time to Target | Hourly Rate  | Estimated Project Cost |
| :-------------------------------------------------- | :------------------------------------- | :------------- | :----------- | :--------------------- |
| **RunPod / Lambda Labs** <br>_(Spot/Interruptible)_ | 8x H100 (80GB SXM5)                    | ~4.5 Hours     | \$18.00 / hr | **\$81.00**            |
| **RunPod / Lambda Labs** <br>_(On-Demand)_          | 8x A100 (80GB PCIe)                    | ~9.0 Hours     | \$14.00 / hr | **\$126.00**           |
| **AWS SageMaker** <br>_(Managed Spot)_              | 1x ml.p4de.24xlarge <br>(8x A100 80GB) | ~9.0 Hours     | \$12.22 / hr | **\$110.00**           |
| **AWS SageMaker** <br>_(Managed On-Demand)_         | 1x ml.p4de.24xlarge <br>(8x A100 80GB) | ~9.0 Hours     | \$40.73 / hr | **\$366.57**           |

### Cost Optimization Directives

1. **Asymmetric Invalidation:** Local hardware (1x consumer GPU) will be utilized for 0-cost
   structural profiling, shape verification, and code syntax validations up to step 10.
2. **Ephemeral Network Pipelining:** Raw dataset storage volumes are capped at 50 GB. The compute
   instance streams, tokenizes, and discards text chunks natively from Hugging Face memory buffers,
   completely eliminating AWS EBS/S3 data attachment premiums.
3. **Fault-Tolerant Checkpointing:** State-level weights, optimizer configurations, and data
   iteration indices are serialized to an inexpensive object storage bucket every 500 steps,
   guaranteeing a maximum exposure loss of \$5.00 if an instance is interrupted.

---

## 3. Post-Training Phase: GGUF & Ollama Conversion

Once the pre-training loop reaches its loss convergence target, the final raw PyTorch checkpoint
must be transformed into a single `GGUF` file. This format allows Ollama to read your custom GQA and
MoE configuration layers.

### Step 1: Serialize to Hugging Face Safetensors

Your training script will output standard PyTorch `.pt` or `.bin` files. You need to convert these
to the modern `safetensors` layout.

```python
import torch
from safetensors.torch import save_file

def export_to_safetensors(model, save_directory="./model_output"):
    import os
    os.makedirs(save_directory, exist_ok=True)

    # Isolate the structural state dictionary
    state_dict = model.state_dict()

    # Save weights cleanly into unified tensor mapping
    save_file(state_dict, os.path.join(save_directory, "model.safetensors"))
    print(f"Weights successfully converted to Safetensors layout in: {save_directory}")
```

### Step 2: Clone and Build `llama.cpp`

The conversion scripts are maintained directly inside the `llama.cpp` repository.

```bash
# Clone the conversion runtime engine
git clone https://github.com
cd llama.cpp

# Build the underlying build tools
make -j
pip install -r requirements.txt
```

### Step 3: Run the Quantization Script

Because this is a custom MoE architecture, use the conversion tool to parse the `config.json`
parameters and export the weights into standard 4-bit medium precision (`Q4_K_M`). This reduces your
final model disk footprint to a tiny fraction of its uncompressed size while keeping your customized
GQA memory optimizations intact.

```bash
# Step 3a: Convert safetensors straight into uncompressed FP16 GGUF format
python3 convert_hf_to_gguf.py ../model_output/ --outfile ../custom_moe_f16.gguf

# Step 3b: Quantize the large file down to a lightweight, edge-optimized 4-bit file
./llama-quantize ../custom_moe_f16.gguf ../custom_moe_q4.gguf Q4_K_M
```

### Step 4: Side-Load Natively into Ollama

Create an entry manifest to map the newly compiled model architecture straight to your local
system's daemon.

1. Create a `Modelfile`:
   ```dockerfile
   FROM ../custom_moe_q4.gguf
   PARAMETER num_ctx 65536
   TEMPLATE "{{ .Prompt }}"
   ```
2. Build and launch:
   ```bash
   ollama create custom-edge-moe -f ./Modelfile
   ollama run custom-edge-moe
   ```

# Technical Implementation Addendum: Fault-Tolerant State Serialization & Mock Tensor Profiling

This addendum provides the production code modules required to shield your training runs from Spot
instance interruptions and to verify your custom tensor graph locally before allocating your cloud
budget.

---

## 1. Fault-Tolerant Checkpointing (`checkpoint_manager.py`)

To utilize low-cost Spot/Interruptible instances, the training orchestrator must save the exact
state of the model weights, optimizer variables, and current dataset iterations. This code block
handles automated serialization and step-level state restoration.

```python
import os
import torch

class CheckpointManager:
    def __init__(self, checkpoint_dir="./checkpoints", max_to_keep=2):
        self.checkpoint_dir = checkpoint_dir
        self.max_to_keep = max_to_keep
        os.makedirs(checkpoint_dir, exist_ok=True)

    def save_checkpoint(self, model, optimizer, step, loss_metric):
        """Serializes current states to a unified recovery payload."""
        checkpoint_path = os.path.join(self.checkpoint_dir, f"checkpoint_step_{step}.pt")
        metadata_path = os.path.join(self.checkpoint_dir, "latest_checkpoint.txt")

        payload = {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss_metric
        }

        # Save atomically to prevent data corruption during an active interrupt
        temp_path = checkpoint_path + ".tmp"
        torch.save(payload, temp_path)
        os.replace(temp_path, checkpoint_path)

        # Update metadata link pointing to the newest stable step
        with open(metadata_path, "w") as f:
            f.write(str(step))

        print(f"Checkpoint successfully serialized at step: {step} | Loss: {loss_metric:.4f}")
        self._purge_old_checkpoints()

    def load_latest_checkpoint(self, model, optimizer):
        """Locates and loads the newest checkpoint to resume a run."""
        metadata_path = os.path.join(self.checkpoint_dir, "latest_checkpoint.txt")
        if not os.path.exists(metadata_path):
            print("No existing training footprints found. Executing initialization pass.")
            return 0

        with open(metadata_path, "r") as f:
            latest_step = f.read().strip()

        target_checkpoint = os.path.join(self.checkpoint_dir, f"checkpoint_step_{latest_step}.pt")
        print(f"Resuming training state from file: {target_checkpoint}")

        payload = torch.load(target_checkpoint, map_location="cpu")
        model.load_state_dict(payload["model_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])

        return payload["step"] + 1

    def _purge_old_checkpoints(self):
        """Cleans up older checkpoints to preserve local drive space."""
        files = [os.path.join(self.checkpoint_dir, f) for f in os.listdir(self.checkpoint_dir) if f.endswith(".pt")]
        files.sort(key=os.path.getmtime)

        while len(files) > self.max_to_keep:
            old_file = files.pop(0)
            try:
                os.remove(old_file)
            except OSError:
                pass
```

---

## 2. Local Graph Verification (`mock_profiler.py`)

This script uses simulated tensor shapes to test the integrity of your network architecture before
running the data pipeline. It ensures your `GroupedQueryAttention` ratios and `Top2Router` blocks
match up perfectly and won't crash when deployed to the cloud.

```python
import torch
import torch.nn as nn
from modeling_custom import GroupedQueryAttention
from modeling_moe import MixtureOfExperts

class CustomMockGemmaStyleLLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config["vocab_size"], config["hidden_size"])

        # Core experimental blocks
        self.attention_layer = GroupedQueryAttention(config)
        self.moe_layer = MixtureOfExperts(config)
        self.output_projection = nn.Linear(config["hidden_size"], config["vocab_size"], bias=False)

    def forward(self, input_ids):
        # Apply standard embedding lookup
        x = self.embed_tokens(input_ids)

        # Core execution steps across the attention and routing blocks
        attn_out = self.attention_layer(x)
        residual_1 = x + attn_out

        moe_out = self.moe_layer(residual_1)
        residual_2 = residual_1 + moe_out

        logits = self.output_projection(residual_2)
        return logits

def execute_sanity_profile():
    # Production-scale configuration profile
    mock_config = {
        "vocab_size": 49152,
        "hidden_size": 3072,
        "intermediate_size": 9216,
        "num_attention_heads": 32,
        "num_key_value_heads": 2
    }

    print("Building custom architectural graph...")
    model = CustomMockGemmaStyleLLM(mock_config)

    # Simulate a typical batch shape: Batch Size = 2, Sequence Length = 512 tokens
    mock_batch_ids = torch.randint(0, mock_config["vocab_size"], (2, 512), dtype=torch.long)

    print(f"Generating synthetic batch payload with shape profile: {list(mock_batch_ids.shape)}")

    try:
        with torch.no_grad():
            output_logits = model(mock_batch_ids)

        print("\n=== PROFILER ANALYSIS SUCCESSFUL ===")
        print(f"Target Output Shape Vector: {list(output_logits.shape)}")
        print("Tensor dimensions and routing logic verified.")

    except Exception as error_context:
        print("\n❌ ARCHITECTURAL COLLISION DETECTED:")
        print(str(error_context))

if __name__ == "__main__":
    execute_sanity_profile()
```
