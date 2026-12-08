---
language:
  - en
  - zh
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
tags:
  - quat-so4-v2
  - quaternion
  - quantum-inspired
  - matchgate
  - cptp
  - muon
  - cuda-graph
  - bilingual
  - lean4-verified
  - custom_code
---

# QuatSO4-General-350M

**`QuatSO4-General-350M`** (`353,193,912` parameters) is a bilingual (English & Chinese), code- and math-capable general language model built on the native, Lean-4-certified **`QuatSO4-v2`** quantum-geometric neural architecture, trained from scratch on **2.0002B tokens** (EN + ZH + 360M Python Code + 360M FineMath) on Google Cloud Vertex AI `NVIDIA A100-SXM4-40GB` GPUs using **`Muon + AdamW`**, followed by bilingual + MetaMathQA + GSM8K + Python Code instruction tuning with clean next-token pretraining replay.

- **Companion Quantum-Coupled Strong AI Agent**: [`makai891124/QuatSO4-QuantumAgent-350M`](https://huggingface.co/makai891124/QuatSO4-QuantumAgent-350M)
- **Full Open-Source Repository, Lean 4 Proofs, Fused CUDA Kernels & Monograph**: [github.com/makai891124-prog/quat-qft-sim](https://github.com/makai891124-prog/quat-qft-sim) (`v6.0.0-quatso4-v2-350m`)

---

## Architecture (`QuatSO4-v2`, 24 Layers, `d=1024`)

- **18/24 Layers (75%) — Fused `QuatSO4v2ScanLayer`**:
  - Causal depthwise `Conv1d(k=4) + SiLU` residual with $O(1)$ shift-register state
  - Single Tensor-Core-aligned `in_proj` GEMM + decoupled erase/write gate $w_t \in (0,1)$ preserving the Lean-4-proved ZOH energy Lyapunov bound
  - Exact paired-quaternion $\mathrm{SO}(4) \cong (S^3 \times S^3)/\mathbb{Z}_2$ parallel associative scan (`qcuda` v3 fused `sm_80`/`sm_89` kernels + exact PyTorch fallback)
  - Exact $\mathrm{Cl}(2d)$ **Matchgate** brick-wall Givens orthogonal mixers ($M^\top M = I$) in FFN, with **zero-axiom Lean-4-certified algebraic inference folding** (`fold_matchgate_for_inference()`) eliminating 100% of inference Matchgate kernel overhead
- **6/24 Layers (25%, indices `3, 7, 11, 15, 19, 23`) — Sparse RoPE Attention with Per-Head QK-Norm** (75% KV-cache reduction vs standard Transformer)
- **6/24 Layers (`2, 6, 10, 14, 18, 22`) — Physical `CPTPv2QuantumChannelLayer`**: Completely Positive Trace-Preserving single-qubit Bloch-vector evolution guaranteed to satisfy $\|\mathbf{r}_t\|_2 \le 1$ and zero scalar leakage
- **Zero-Allocation Static CUDA-Graph Decoding**: Built-in `model.create_graph_decoder()` replays all 24 layers in a single CUDA Graph launch per token

---

## Verified Benchmark Results

### 1. Strictly Parameter-Matched 2.0B-Token Pretraining (`Q20`: `353.19M` vs `353.69M`, identical batches & `Muon+AdamW`)

| Metric | `QuatSO4-v2-Hybrid-350M` (Base) | **`QuatSO4-General-350M` (This SFT Release)** | `RoPE-Transformer-350M` (Matched Control) |
|---|---:|---:|---:|
| Parameters | `353,193,912` | **`353,193,912`** | `353,685,504` |
| WikiText-103 Test BPB / PPL (`T=2048`) | **`0.94417 / 15.725`** | `1.01155 / 19.142` | `0.95123 / 16.052` |
| FineWeb-Edu Valid PPL | **`17.668`** | `21.143` | `17.999` |
| Python Code Valid PPL | **`3.272`** | `3.868` | `3.290` |
| FineMath Valid PPL | **`7.576`** | `9.200` | `7.672` |
| **Zero-Shot 8× Extrap (`T=16,384` WT103 PPL)** | **`16.673`** | **`21.080`** | `27.061` |
| **7-Task Zero-Shot Macro Avg** | **`0.4127`** | **`0.4094`** | `0.4092` |
| GSM8K-100 Exact Match (CoT) | — | **`4.0%` (`4/100`)** *(4× vs 125M `1.0%`)* | — |
| Python Executable Coding (`pass@1`, 15 unit tests) | — | **`20.0%` (`3/15`)** | — |
| **A100 CUDA-Graph `B=1, T=4096` Decode** | **`215.1 tok/s`** | **`215.1 tok/s`** | `89.2 tok/s` (`2.41×` slower) |
| **A100 CUDA-Graph `B=1, T=16,000` Decode** | **`104.5 tok/s`** | **`104.5 tok/s`** | `32.4 tok/s` (`3.23×` slower) |
| **RTX 4070 Ti SUPER CUDA-Graph `B=1, T=512 / 4096`** | — | **`377.6 / 273.1 tok/s` (`~1.0 GB` VRAM)** | — |

### 2. Zero-Trust Physicality & Formal Certification

- **Lean 4.36.0 Unconditional Proofs**: 24 theorems across 8 families verified with `lean -DwarningAsError=true` (`0` warnings, `0` `sorry`, `0` custom `axiom`, `0` `native_decide`).
- **Runtime Audit (`all_passed = True`)**: `causal_leak_max = 0.0`, `matchgate_orthogonality_max_err = 3.81e-6`, `matchgate_folding_max_err = 1.42e-5`, `cuda_graph_parity_max_err = 9.78e-6`, `CPTP max_bloch_norm = 0.99987 <= 1.0`, `max_scalar_leak = 7.14e-8`.

---

## Quick Start

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "makai891124/QuatSO4-General-350M"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True).cuda().eval()
model.fold_matchgate_for_inference()  # Zero-FLOP exact Matchgate folding!

prompt = (
    "<|system|>\nYou are QuatSO4-General-350M, a helpful bilingual AI assistant.\n"
    "<|user|>\nWrite a clean Python function `is_prime(n)` to test whether n is prime.\n"
    "<|assistant|>\n"
)
ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], device="cuda")
with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
    out = model.generate(
        input_ids=ids,
        max_new_tokens=160,
        do_sample=True,
        temperature=0.6,
        top_p=0.9,
        repetition_penalty=1.12,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        use_cache=True,
    )
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

### Ultra-Fast Static CUDA-Graph Decoding (`377+ tok/s` on RTX 4070 Ti SUPER)

```python
model_bf16 = model.to(dtype=torch.bfloat16)
decoder = model_bf16.create_graph_decoder(batch_size=1, max_cache_len=4096, dtype=torch.bfloat16)
out_ids = decoder.generate_greedy(ids, max_new_tokens=128, eos_token_id=tok.eos_token_id)
print(tok.decode(out_ids[0, ids.shape[1]:], skip_special_tokens=True))
```

---

## Honest Scope & Limitations

- At `353M` parameters and `2.0B` pretraining tokens (vs multi-trillion-token frontier LLMs), multi-step free-form arithmetic (`GSM8K-100 = 4.0%`) and complex algorithmic coding (`20.0% pass@1`) remain bounded by small-model capacity; for deterministic scientific/math verification, use the companion agent [`makai891124/QuatSO4-QuantumAgent-350M`](https://huggingface.co/makai891124/QuatSO4-QuantumAgent-350M).
- Greedy decoding on open-ended prose can repeat; `temperature=0.6–0.7, top_p=0.9, repetition_penalty=1.12–1.15` is recommended for chat.
