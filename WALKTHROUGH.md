# Walkthrough — Pretrain Your Own Model with Pumice

**Just want to see the pipeline work end to end in 10 minutes without spending money?** Go to
[QUICKSTART.md](QUICKSTART.md) — six commands, fully local, produces a loadable (if nonsensical)
model in Ollama.

This guide is the full version: how to actually pretrain a model worth running. No prior pretraining
experience assumed; some comfort with Python + the command line is.

**What you'll end up with:** a ~2b-parameter Mixture-of-Experts model with the Gemma 4 architecture,
trained on 10B tokens of FineWeb-Edu, quantized to Q4_K_M (~1 GB on disk), running locally through
Ollama.

**What it costs, end-to-end:** zero dollars to walk through phases 1–3 locally. Phases 4–7 (real
training) are where you commit money — expect **$80–$500** on a cloud GPU instance depending on
provider and how far you push the preset.

**How long it takes:** phases 1–3 fit in an evening. Phase 4 (the actual pretraining) runs
unattended for 4–24 hours on 8×H100. Phases 5–7 are a 30-minute wrap-up once you have a checkpoint.

---

## Phase 0 — Prerequisites

|              | Local-only (phases 1–3)              | Real training (phases 4+)                             |
| ------------ | ------------------------------------ | ----------------------------------------------------- |
| **CPU**      | any modern laptop                    | —                                                     |
| **GPU**      | optional (MPS or small NVIDIA works) | 8× H100 or A100 (80 GB)                               |
| **RAM**      | 16 GB+                               | 32 GB+ system                                         |
| **Disk**     | 30 GB free                           | 200 GB+ NVMe                                          |
| **Software** | Python 3.14, `uv`, `pnpm`, `git`     | Linux, CUDA toolchain, `ollama`, llama.cpp build deps |

You also need a cloud provider account for phase 4 (we recommend RunPod spot H100s — the cheapest
path, ~$18/hr). For phase 7 you'll need Ollama installed locally.

---

## Phase 1 — Install and smoke it locally

Goal: confirm the toolchain works on your machine. Zero cost, two minutes.

```bash
git clone https://github.com/mjpitz/pumice.git
cd pumice
uv sync                  # pulls torch, transformers, datasets, etc. (~5 min first time)
pnpm install             # prettier + husky for the pre-commit hook
uv run pytest -q         # 60 tests should pass
```

That's your toolchain check. Everything else in this walkthrough is a thin layer on top of the same
`pumice` CLI plus the standard cloud/Ollama tooling.

The shape profiler is the simplest end-to-end thing:

```bash
uv run pumice profile --size tiny
```

Expected output (on an M2 Max — your numbers will differ):

```
preset:         tiny
device / dtype: mps / float32
total params:   0.053B
active params:  0.052B
loss:           12.4921
forward:        29.6 ms
backward:       4.3 ms
tokens/sec:     30189.6
peak mem (GB):  nan
```

A `loss` near `ln(vocab_size)` (≈ 12.47 for the 262k Gemma tokenizer) means the model is freshly
initialised and the forward pass is sane. That's the whole point of the `tiny` preset.

---

## Phase 2 — Profile the real preset

Goal: see how the actual target shape (2b total / ~560M active) behaves on your hardware. Still zero
cost.

```bash
uv run pumice profile --size 2b
```

On an M2 Max (32 GB unified memory):

```
preset:         2b
device / dtype: mps / float32
total params:   1.688B
active params:  0.555B
loss:           12.6604
forward:        1610.9 ms
backward:       2221.8 ms
tokens/sec:     267.2
```

Three things to notice:

1. **`total` vs `active`.** This is an MoE — 32 experts total, 2 active per token. You pay for the
   full parameter count on disk, but inference and training cost scale with the active count. See
   [docs/plans/002-model-config.md](docs/plans/002-model-config.md) for the exact knobs.
2. **MPS fp32 is slow.** ~270 tok/s here. An 8×H100 node in BF16 will run this shape at **10 000–30
   000 tok/s** — 40–100× faster. The point of running locally first is to confirm the graph is
   valid, not to train seriously.
3. **If this OOMs on your machine**, that's fine — the only thing you need to verify locally is
   `pumice profile --size tiny`. Skip ahead.

If you want to see the shape budget for every preset:

```bash
uv run python -c "
from pumice.config import SIZES, count_params
for s in SIZES:
    t, a = count_params(s)
    print(f'{s:5s}  total={t/1e9:.2f}B  active={a/1e9:.2f}B')
"
```

---

## Phase 3 — Smoke the data pipeline

Goal: confirm FineWeb-Edu streams, tokenizes, and packs into 4096-token blocks on your hardware.
Zero cost, ~60 seconds cold cache.

```bash
uv run pumice data --max-blocks 8 --shuffle-buffer 100
```

Expected:

```
dataset:        HuggingFaceFW/fineweb-edu
block_size:     4096
first batch shape: (4, 4096)
blocks produced:   8
tokens produced:   32,768
elapsed:           57.8 s
tokens/sec:        567
```

The 567 tok/s number is misleading on a cold cache — most of that elapsed time is downloading the
first FineWeb-Edu parquet shard (~2 GB). Subsequent runs cache and are much faster. On a real
training run, the DataLoader prefetches while the GPU computes, so data is not the bottleneck.

**Why FineWeb-Edu and not GneissWeb** (which the original design doc specified): GneissWeb isn't
actually downloadable — IBM publishes the processing recipe but not the corpus. See
[docs/plans/005-data-pipeline.md](docs/plans/005-data-pipeline.md). Swap to raw FineWeb by passing
`--dataset HuggingFaceFW/fineweb`.

---

## Phase 4 — The money decision

Here's where you decide whether to actually train. Two paths:

### Path A: tiny training on your laptop (free, educational)

Mostly useful for experimenting with the training loop itself — hyperparameters, aux loss behavior,
resume. Don't expect a usable model.

```bash
uv run pumice train \
  --size tiny \
  --total-steps 1000 \
  --batch 2 \
  --seq 256 \
  --save-every 100 \
  --checkpoint-dir ./checkpoints
```

This runs on your laptop in minutes to an hour depending on hardware. The model will "learn" in the
sense that loss decreases, but it's a 52M-param model trained on 250k tokens — it won't generate
coherent text. The point is to see the training loop work end-to-end.

Skip ahead to **Phase 5** if you just want to understand the export flow.

### Path B: real pretraining on a cloud GPU (~$80–$500)

This is the actual pretraining run. Before provisioning anything, do the budget check.

#### Pilot the throughput

Spin up your chosen instance (RunPod spot H100 is our default — ~$18/hr for 8×H100), SSH in, install
pumice, and run the profile:

```bash
uv sync
uv run pumice profile --size 2b --batch 2 --seq 512
```

Note the `tokens/sec` number — call it X. On an 8×H100 BF16 node, expect **5 000–15 000**. If you
see dramatically lower, something's wrong (CPU-only, wrong dtype, memory pressure).

#### Estimate the full cost

```bash
uv run pumice estimate --tokens 10e9 --tps <X> --rate 18.00
```

You'll see something like:

```
tokens:              10,000,000,000
sustained tok/s:     8,000
hourly rate:         $18.00/hr
overhead factor:     1.30×
estimated hours:     451.4         # with the 30% headroom factor
estimated cost:      $8,125.29     # at that throughput you'd hit $8k — stop and rethink
```

Realistic numbers for a well-tuned 8×H100 run at ~15 000 tok/s put the full 10B-token run around
**$80–$150**. If your estimate comes back dramatically higher, the usual culprits are (a) small
batch size wasting GPU memory, (b) CPU data loader bottleneck, (c) too-frequent `save_every` causing
I/O stalls.

**Do not proceed if the estimate looks wrong.** It's much cheaper to debug the pilot than the full
run.

#### Launch training

```bash
torchrun \
  --nproc_per_node=8 \
  --standalone \
  -m pumice.train \
  --size 2b \
  --total-steps 20000 \
  --batch 4 \
  --accum 4 \
  --seq 4096 \
  --warmup 2000 \
  --save-every 500 \
  --checkpoint-dir /mnt/nvme/checkpoints \
  --remote s3://your-bucket/pumice/checkpoints \
  2>&1 | tee train.log
```

What each flag is doing:

- `nproc_per_node=8` — one process per GPU, DDP under the hood.
- `batch 4 × accum 4 × seq 4096 × 8 ranks` = **524k tokens per optimizer step**. 20 000 steps × 524k
  ≈ 10.5B tokens.
- `warmup 2000` — linear LR warmup; prevents early-step instability.
- `save-every 500` — a checkpoint every ~15 minutes at 8k tok/s. Survives spot preemption.
- `--remote s3://...` — every checkpoint is also uploaded to S3 so the trained model survives
  instance termination. You can also use `hf://user/repo` to push to the HuggingFace Hub.

Watch `train.log` for the first few minutes. Loss should drop from ~12.5 (random init) toward ~5
over the first few hundred steps. `aux` (MoE load-balance loss) should stay near 2.0 — that's the
healthy baseline for 32 experts × top-2 routing. If it starts drifting toward 32, experts are
collapsing and you need to raise `aux_loss_coef` (requires a code edit — see plan 007).

#### Survive preemption

If you're on spot instances, you **will** get preempted. The SIGTERM handler is built in — when
RunPod sends the 30s warning, the training loop finishes the current step, saves a checkpoint, and
exits cleanly. On restart, just re-run the same `torchrun` command — it auto-resumes from the latest
checkpoint.

If your remote offload is slower than the 30s grace window (~10 GB per checkpoint at 1 Gbps ≈ 80 s),
you'll lose the most recent remote checkpoint on preemption but keep the local one. Pre-signed URL
uploads to a colocated S3 bucket avoid this.

---

## Phase 5 — Export to HuggingFace format

Once training finishes (or you want to export a mid-run checkpoint), convert to HF format:

```bash
pumice export \
  --size 2b \
  --checkpoint-dir /mnt/nvme/checkpoints \
  --output-dir /mnt/nvme/pretrained
```

This produces a directory with everything `convert_hf_to_gguf.py` needs:

```
pretrained/
├── config.json
├── generation_config.json
├── model.safetensors
├── tokenizer.json
├── tokenizer.model          # SentencePiece
├── tokenizer_config.json
└── special_tokens_map.json
```

It's a stock HF checkpoint — you can also load it with
`transformers.Gemma4ForCausalLM.from_pretrained("/mnt/nvme/pretrained")` for direct inference or
fine-tuning without going through GGUF.

---

## Phase 6 — Convert to GGUF

Install llama.cpp at a pinned version:

```bash
pumice gguf-setup --prefix /opt/llama.cpp --pin b8637 --cuda
```

Takes ~5 min first time (clone + build). Idempotent — skips if already installed.

Convert + quantize in one shot:

```bash
LLAMACPP_HOME=/opt/llama.cpp pumice gguf \
  --input /mnt/nvme/pretrained \
  --output /tmp/pumice-1.7b-q4_k_m.gguf \
  --quantize Q4_K_M
```

Output is a ~1 GB GGUF file ready for Ollama.

Optional sanity check before Ollama:

```bash
/opt/llama.cpp/build/bin/llama-cli \
  -m /tmp/pumice-1.7b-q4_k_m.gguf \
  -p "The capital of France is" \
  -n 20
```

If this generates something that reads like text (not random characters, not repetitive loop), your
quantization is healthy.

---

## Phase 7 — Run it in Ollama

```bash
pumice ollama \
  --gguf /tmp/pumice-1.7b-q4_k_m.gguf \
  --name pumice-1.7b \
  --ctx 32768

ollama run pumice-1.7b
```

You now have your model loaded in Ollama with a 32k context window, ready to prompt. It's a base
model (pretrained only, no instruction tuning), so it continues text rather than chatting. Try it
with completions:

```
>>> The three rules of thermodynamics are
```

---

## Variations

### Swap the data corpus

FineWeb-Edu is the default because it's quality-filtered, but FineWeb raw (larger, more diverse) is
a one-arg swap:

```bash
pumice train ... # add nothing, uses FineWeb-Edu
pumice data --dataset HuggingFaceFW/fineweb --max-blocks 8  # test raw FineWeb streams
```

### Scale up or down

The preset system in [src/pumice/config.py](src/pumice/config.py) defines six shapes:

| preset | total | active | ratio | notes                                                |
| ------ | ----- | ------ | ----- | ---------------------------------------------------- |
| `tiny` | 53M   | 52M    | 99%   | CI smoke, not a real model                           |
| `150m` | 162M  | 138M   | 85%   | few-hour local iteration; embedding-floor-limited    |
| `700m` | 665M  | 240M   | 36%   | overnight-on-a-laptop; matches 2b's sparsity profile |
| `2b`   | 1.69B | 0.56B  | 33%   | the recommended v0 cloud target                      |
| `16b`  | 16.5B | 3.6B   | 22%   | stretch target; add nodes                            |
| `32b`  | 32.3B | 6.8B   | 21%   | matches google/gemma-4-26B-A4B shape                 |

All six produce valid Gemma 4 configs. `150m` and `700m` are the realistic local-training targets on
a laptop; `2b` needs a real GPU; `16b` and `32b` need multi-GPU VRAM. The `32b` preset needs FSDP or
ZeRO-3 to fit on a single node — that's a plan 008 extension, not yet in the repo.

**Why `150m`'s active ratio is high** (and can't be lowered): embeddings are counted as active
params in Mixtral-style accounting, and the Gemma 4 vocab of 262k × hidden_size means the embedding
table is ~50M params even at hidden=192 (the minimum reasonable size). That alone is 30% of a
150m-total budget. `700m` is the smallest preset where the ratio escapes the embedding floor.

### Write to the HuggingFace Hub instead of S3

```bash
export HF_TOKEN=<your write token>
pumice train ... --remote hf://<your-username>/<your-repo-name>
```

Each checkpoint becomes a commit to that repo. Useful if you want public, versioned checkpoints
without managing S3.

### Train a custom tokenizer

Current default reuses `google/gemma-4-E2B`'s 262k-vocab SentencePiece tokenizer. If you want to
train your own BPE on your corpus instead, see
[docs/plans/003-tokenizer-strategy.md](docs/plans/003-tokenizer-strategy.md) for the v2 addendum —
it's a day of extra tokenizer-training time and requires adjusting `vocab_size` in the config.

---

## Troubleshooting

**`pumice profile --size 2b` OOMs on my machine.** Expected. The 2b preset at fp32 needs ~16 GB
free. Use `--size tiny` for local verification; the real preset runs on your cloud GPU.

**`Last layer must use full_attention` warning.** Cosmetic. Gemma 4 auto-fixes the attention
pattern; the warning fires during config construction and can be ignored.

**DDP hangs on macOS during `torch.distributed` init.** Set
`MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 GLOO_SOCKET_IFNAME=lo0` before `torchrun`. macOS can't
resolve IPv6 hostnames for PyTorch's distributed init. This is only a local-dev concern; Linux
doesn't need it.

**`aux` loss drifts above 2.0 (and total loss stalls).** Experts are collapsing. Raise
`aux_loss_coef` in `TrainConfig` from 0.01 to 0.05 or higher, or lower peak LR by half. See
[docs/plans/007-training-loop.md](docs/plans/007-training-loop.md).

**`convert_hf_to_gguf.py` doesn't recognise our config.** Check `pumice gguf-setup --pin b8637`
installed correctly. If the conversion fails, the fix is usually a small patch to llama.cpp's
converter (not a Pumice bug) — pin to a newer Gemma-4-capable tag.

**Ollama generates garbage after quantization.** Try a less aggressive quant level: replace
`--quantize Q4_K_M` with `--quantize Q5_K_M` or `Q6_K`. MoEs are more sensitive to 4-bit
quantization than dense models.

---

## Next steps

- **Fine-tune for chat / instruction following.** Pumice ships a base model; chat formatting is a
  separate step. Standard approach: supervised fine-tuning on an instruction dataset (OpenAssistant,
  UltraChat) followed by DPO or RLHF. Out of scope for this project; use `trl` or `axolotl`.
- **Run eval benchmarks.** `lm-evaluation-harness` runs MMLU / HellaSwag / etc. on your HF
  checkpoint directly (no GGUF conversion needed).
- **Serve it at scale.** `vLLM` and `TGI` both load HF Gemma 4 checkpoints natively.
- **Contribute back.** If you hit a snag not covered here, open an issue — the gap probably belongs
  in this guide.

---

## Reference

| What                                     | Where                                                        |
| ---------------------------------------- | ------------------------------------------------------------ |
| Full plan docs (why decisions were made) | [docs/plans/](docs/plans/)                                   |
| Original architecture proposal           | [docs/designs/001-proposal.md](docs/designs/001-proposal.md) |
| Original training + budget proposal      | [docs/designs/002-training.md](docs/designs/002-training.md) |
| Source                                   | [src/pumice/](src/pumice/)                                   |
| Tests                                    | [tests/](tests/)                                             |
