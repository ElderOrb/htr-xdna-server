# Supporting Other Models (Beyond LFM3)

`htr-xdna-server` ships with pre-compiled AIE2P kernels and ready-to-run checkpoints for the **LFM3 family** (`LFM3-Omni-2B`, `LFM3-1.7B`, `d1-Omni-2B`). However, the **`SO4-3.00` codec**, **AIE2P GEMM kernel generators**, **paged INT8/BF16 KV cache**, **radix prefix cache**, and **continuous batching scheduler** are general-purpose linear-algebra building blocks that can run other dense LLMs on AMD XDNA2 NPUs.

This guide walks through the three tiers of bringing up a non-shipped model, from zero-code drop-in to full architecture bring-up.

---

## Quick Decision Matrix

| Tier | Model Family | What You Need to Do | Effort |
|---|---|---|---|
| **Tier 1: Drop-In** | Other LFM3 / LFM2-style GQA + ShortConv hybrids matching bundled `(N, K)` shapes (`D=2048`, `I=7680`, `QKV=3072`) | Quantize with `htr-quantize-xdna` -> launch with `--model-dir` | **~5 minutes, 0 code** |
| **Tier 2: New Shapes, Same Ops** | LFM3 / LFM2 hybrids or pure-Transformer GQA models (SwiGLU + RMSNorm + RoPE + QK-norm, e.g. **Qwen3**, **Olmo-2**) with different `D` / `I` / `V` | Quantize with `htr-quantize-xdna` -> compile `.xdna` kernels for the model's `(N, K)` shapes with `kernels/generators/` -> launch with `--model-dir` | **~15 minutes, 0–20 LOC** |
| **Tier 3: Architecture Extensions** | Models without QK-norm (**Llama-3**, **Mistral**, **SmolLM2**), models with QKV bias (**Qwen2.5**), GeGLU (**Gemma-3**), or new vision/audio towers | Same as Tier 2 + small targeted edits in `src/lfm3_so4_engine.c`, `src/so4_runner.py`, and `src/chat_protocol.py` | **~1–2 hours** |

---

## Hardware & Alignment Constraints to Check First

Before quantizing a new model, check its `config.json` against the AIE2P 32-core array tiling rules:

1. **Matrix alignment (`N % 512 == 0`, `K % 256 == 0`):**
   - The 8-column x 4-row AIE2P array processes `512` output rows (`8 cols x 64 rows`) and `256` input cols (`4 rows x 64 cols`) per tile pass.
   - `htr-quantize-xdna` already auto-pads `lm_head` (`vocab_size`) up to a multiple of `512` with zero rows.
   - For hidden/FFN matrices:
     - **Naturally aligned examples:**
       - `D=2048` (LFM3, Qwen3-1.7B/4B, Llama-3.2-1B), `D=2560` (Qwen3-4B), `D=3072` (Llama-3.2-3B), `D=4096` (Llama-3.1-8B, Qwen3-8B, Mistral-7B)
       - `I=6144`, `I=7680`, `I=8192`, `I=9216`, `I=9728` (pad to `10240`), `I=10240`, `I=12288`, `I=14336`
     - **If `I` or `QKV` is not a multiple of `512`/`256`** (for example, `I=8192` is aligned, whereas `I=5632` is `22*256` and `2*I=11264` is `22*512` — BOTH aligned! Whereas `I=6144` is exact, and `QKV = (H + 2*H_kv)*Dh` needs to be a multiple of `512`): pad the output rows of `W_qkv` / `W_13` (and matching input cols of `W_2`) with zero rows/cols during export.
2. **Attention head dimension (`head_dim`):**
   - `src/lfm3_so4_engine.c` has AVX-512 BF16/INT8 paged attention fast paths tuned for `head_dim == 64` and `head_dim == 128` (covering virtually all 1B–14B models including Qwen3, Llama-3, Mistral, Gemma-3, SmolLM2).
3. **Memory budget on Strix Halo:**
   - At `3.000 BPW` (`0.375 bytes/param`), a dense `4B` model takes **~1.5 GB** in `weights_so4.bin` and an `8B` model takes **~3.0 GB**, leaving >100 GB of unified memory free for your iGPU / ROCm workload!

---

## Step 1: Quantize Your Model with `HawgAuto/HTR`

The `SO4-3.00` quantizer lives in [`HawgAuto/HTR`](https://github.com/HawgAuto/HTR) (`htr/xdna_so4.py`, CLI `htr-quantize-xdna`). It runs **100% on CPU** (zero GPU touch) and already recognizes both LFM3 keys (`operator_norm`, `feed_forward.w1/w2/w3`, `layer_types`) and standard Hugging Face Transformer keys (`input_layernorm`, `post_attention_layernorm`, `mlp.gate_proj/up_proj/down_proj`, `q_norm`/`k_norm`, defaulting `layer_types` to all `full_attention`).

```bash
# 1. Install the HTR quantizer
git clone https://github.com/HawgAuto/HTR.git
cd HTR
pip install --no-build-isolation --no-deps .

# 2. Quantize any aligned dense checkpoint (CPU-only, ~1.3 GiB peak RAM)
htr-quantize-xdna \
  --model /path/to/MyModel-BF16 \
  --out /path/to/MyModel-HTR-SO4 \
  --calib /path/to/wiki.train.raw \
  --n-seq 16 --seq-len 256 --beta 0.5 \
  --export-unified
```

The output directory is a self-contained checkpoint containing:
- `weights_so4.bin`, `manifest_so4.json`, `params_so4.npz`, `embed_tokens.bf16.bin`, `lut_vldb4x32.bin`, `codebook_i8.npy`
- `config.json`, `tokenizer.json`, `tokenizer_config.json` (plus `omni_mm.safetensors` if multimodal)

---

## Step 2: Check Required `(N, K)` Shapes & Compile Any Missing `.xdna` Kernels

Inspect the unique matrix shapes in your newly generated `manifest_so4.json` and compare them against `kernels/so4/` and `kernels/i8/`:

```bash
python3 - /path/to/MyModel-HTR-SO4/manifest_so4.json <<'PYEOF'
import json, os, sys
m = json.load(open(sys.argv[1]))
shapes = sorted({tuple(v["shape"]) for v in m["matrices"].values()})
print("Unique (N, K) shapes in manifest:")
for N, K in shapes:
    dec = f"kernels/so4/so4_dec32_{N}x{K}.xdna"
    pf  = f"kernels/so4/so4_pf512_{N}x{K}.xdna"
    i8  = f"kernels/i8/i8_pf512_128_{N}x{K}.xdna"
    print(f"  ({N:6d}, {K:5d})  dec={os.path.exists(dec)}  pf512={os.path.exists(pf)}  i8_128={os.path.exists(i8)}")
PYEOF
```

For any `(N, K)` shape marked `False`, generate and compile the AIE2P kernel using `hrx-loom`'s `loom-compile` and the bundled generators in `kernels/generators/`:

```bash
# Example: compile decode + prefill kernels for a new shape (e.g. N=4096, K=2048)
# 1. Decode kernel (M=1..8, 32 tiles) -> kernels/so4/so4_dec32_<N>x<K>.xdna
python3 kernels/generators/gen_so4_decode_32t.py --N 4096 --K 2048 --out kernels/so4

# 2. SO4 Prefill kernel (M=512, fallback M=256) -> kernels/so4/so4_pf512_<N>x<K>.xdna
python3 kernels/generators/gen_so4_prefill_m512_v2.py --N 4096 --K 2048 --out kernels/so4
python3 kernels/generators/gen_so4_prefill_m256.py    --N 4096 --K 2048 --out kernels/so4

# 3. Turbo I8 Prefill kernel (K=128 tiled, for N <= 15360) -> kernels/i8/i8_pf512_128_<N>x<K>.xdna
python3 kernels/generators/gen_i8_prefill_128.py --N 4096 --K 2048 --out kernels/i8
```

> **Tip:** Check `--help` on each generator script in `kernels/generators/` for exact CLI flags and batch compile modes. Compiling a full model's unique `(N, K)` shapes typically takes ~60–120 seconds total on CPU and produces ~2–5 MB of reusable `.xdna` ELFs.

---

## Step 3: Launch Directly with `--model-dir`

Once `manifest_so4.json` and the `.xdna` kernels for its shapes exist, boot the OpenAI server directly against your directory:

```bash
python3 openai_server.py \
  --model-dir /path/to/MyModel-HTR-SO4 \
  --kv-dtype int8 \
  --port 8098
```

`--model-dir` automatically registers your checkpoint in the scheduler, detects `config.json` / `tokenizer.json`, and serves it at `POST /v1/chat/completions` and `POST /v1/completions`!

---

## Step 4: Checklist for Tier 3 Architecture Variations

If your model differs from LFM3's operator set, here are the exact places in the codebase to wire it in:

| Feature | Where to Edit | Notes |
|---|---|---|
| **Pure-Transformer (no ShortConv layers)** | Already handled! | `so4_runner.py` defaults `layer_types` to `["full_attention"] * n_layers`; `lfm3_so4_engine.c` skips conv buffers cleanly when all layers are attention. |
| **No QK-Norm (Llama-3 / Mistral / SmolLM2)** | `src/so4_runner.py` + `src/lfm3_so4_engine.c` | Pass a vector of `1.0`s for `q_norm` / `k_norm` or add a `has_qk_norm` flag around the per-head RMSNorm loop in `lfm3_so4_engine.c`. |
| **Attention QKV Bias (Qwen2.5)** | `htr/xdna_so4.py` + `src/lfm3_so4_engine.c` | Save `L{i}.qkv_bias` into `params_so4.npz` and add it right after the `qkv` GEMM before RoPE. |
| **GeGLU Activation (Gemma-3)** | `src/lfm3_so4_engine.c` | Swap `silu(gate) * up` for `gelu_tanh(gate) * up` in the CPU FFN epilogue (AVX-512 loop, ~10 lines). |
| **Chat Template / Stop Tokens / Tool Parser** | `src/chat_protocol.py` | Add a formatter branch for `<|begin_of_text|>` (Llama-3) or `<|im_start|>` (Qwen3 uses ChatML, very close to LFM3!). |
| **New Vision / Audio Encoders** | `src/omni_runtime.py` | Runs 100% on CPU BF16 via PyTorch, completely decoupled from the NPU C engine. Any encoder returning `[N_tokens, H]` float32 embeddings plugs straight into `so4_engine_prefill_slot(..., embed_override)`. |

---

## Contributing New Model Support

PRs adding kernel shapes, model presets in `src/engine_scheduler.py`, or chat-template adapters in `src/chat_protocol.py` are very welcome! If you publish a quantized checkpoint on Hugging Face, tag it with `htr-so4` and link back to `HawgAuto/htr-xdna-server`.
