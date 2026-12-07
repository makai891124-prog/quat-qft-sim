---
license: mit
language:
  - en
  - zh
library_name: transformers
pipeline_tag: text-generation
datasets:
  - HuggingFaceFW/fineweb-edu
  - HuggingFaceTB/cosmopedia
  - wikimedia/wikipedia
  - Salesforce/wikitext
  - HuggingFaceTB/smol-smoltalk
  - openai/gsm8k
tags:
  - quantum-computing
  - quaternion
  - so4
  - ssm
  - matchgate
  - cptp
  - formal-verification
  - lean4
  - hybrid-ssm
  - bilingual
  - custom_code
---

# QuatSO4-General-125M

**A 124.35M-parameter bilingual (EN+ZH) general-purpose language model pretrained from scratch on 1.0B tokens on Google Cloud Vertex AI A100 GPUs using a native Lean-4-certified Quantum-Coupled Neural Backbone: Continuous-Time ZOH Non-Abelian $\mathrm{SO}(4) \cong (S^3 \times S^3)/\mathbb{Z}_2$ Quaternion Associative Scans, $\mathrm{Cl}(2d)$ Matchgate Orthogonal Mixers, Physical CPTP Quantum Channels, and Sparse RoPE Attention.**

- **GitHub Repository (full source, `sm_80`/`sm_89` fused CUDA kernels, Lean 4.36.0 proofs, raw JSON logs & Phase-V PDF monograph):** [makai891124-prog/quat-qft-sim](https://github.com/makai891124-prog/quat-qft-sim)
- **Sibling Quantum-Coupled Tool Agent (125M):** [makai891124/QuatSO4-QuantumAgent-125M](https://huggingface.co/makai891124/QuatSO4-QuantumAgent-125M)
- **Prior Local Consumer-GPU Agent (25M):** [makai891124/QuatSO4-QuantumAgent-25M](https://huggingface.co/makai891124/QuatSO4-QuantumAgent-25M)
- **Training Regime:** Pretrained **100% from scratch** on `1,000,079,360` tokens (`2x NVIDIA A100-SXM4-40GB`, Vertex AI `us-central1`, job `7487269367307042816`) + Stage-2 bilingual general instruction SFT (`1,800` steps on 15,000 EN+GSM8K+ZH instruction pairs, job `7250408174405025792`).

---

## 1. Architecture & Mathematical Guarantees

`QuatSO4-General-125M` (`124,350,588` parameters, `fp32` safetensors, `vocab_size=32,768` lossless EN+ZH ByteLevel BPE) replaces 75% of standard Transformer self-attention layers with exact Lie-group and open-quantum-system operators:

| Component | Configuration | Exact Mathematical / Physical Property |
|---|---|---|
| **Backbone** | 12 layers, $d_{\text{model}}=768$, `intermediate_size=2304`, tied embeddings | `124,350,588` params (strictly parameter-matched within `0.08%` of `RoPE-Transformer-125M` at `124,275,456` params) |
| **ZOH $\mathrm{SO}(4)$ Associative Scan** | 9 layers (`0,1,2,4,5,6,8,9,10`), $K=192$ quaternion channels ($192\times 4=768$) | Continuous-time Lie-algebra Zero-Order Hold discretization $\Delta_t = 1-\lambda_t$, $q_{L/R,t} = \exp(\Delta_t \omega_{L/R,t})$, variance-preserving injection $b_t \leftarrow \sqrt{1-\lambda_t^2}\,b_t$, log-uniform multi-timescale bias $\text{linspace}(0.0, 3.8)$; exact `fp32` quaternion arithmetic; `236.99x` fused CUDA `sm_80` speedup (`qcuda`) with automatic pure-PyTorch Blelloch fallback |
| **$\mathrm{Cl}(2d)$ Matchgate Orthogonal Mixer** | 18 mixers (`mg_in` & `mg_out` across all 9 `SO(4)` FFNs, `n_matchgate_givens=4`) | Exact $\mathrm{SO}(d)$ brick-wall Givens rotations ($M^\top M = I$ identically, measured max isometry error `3.81e-6`), accelerated via Tensor-Core GEMM ($B\cdot T > d$, max diff `1.43e-6`) |
| **Physical CPTP Quantum Channel Layer** | 3 layers (`2, 6, 10`), 96 single-qubit Bloch channels | Pure-imaginary Bloch encoding $(0,\vec{r})$ under $S^3$ unitary sandwich + Kraus amplitude/dephasing contraction; verified `max_bloch_norm = 0.9939 <= 1.0`, `max_scalar_leak = 5.44e-8` |
| **Sparse RoPE Attention** | 3 layers (`3, 7, 11`), 12 heads (`rope_theta=10000`) | Preserves exact content-addressable retrieval while slashing KV cache by **4.00x** (`144.59 MB` vs `578.25 MB` at `T=16,384`) |
| **O(1) Recurrent + Sparse KV Cache** | `QuatSO4Cache`, full `transformers` 4.x/5.x `generate()` support | Zero future causal leak (`0.0`), exact step-vs-full cache parity (`8.6e-6`), bit-exact `generate(use_cache=True)` parity |

All underlying algebraic invariants (unit-norm conservation on $S^3\times S^3$, segmented associative scan equivalence, reverse-mode adjoints, $4\pi$ spinor double cover, Matchgate orthogonality, non-abelian order separation vs $U(1)$) are formally kernel-checked in **Lean 4.36.0** (`formal/QAgentVerify.lean`, 15/15 theorems, `0 sorry`, `0 native_decide`).

---

## 2. Quickstart

No custom CUDA compilation is required to run inference — the model automatically dispatches to exact pure-PyTorch Blelloch parallel scan on CPU, CUDA, or Apple Silicon when `qcuda` is not installed.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "makai891124/QuatSO4-General-125M"
tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo_id, trust_remote_code=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device).eval()

prompt = (
    "<|system|>\nYou are QuatSO4-General-125M, a helpful and concise assistant.\n"
    "<|user|>\nExplain the difference between a classical bit and a quantum qubit.\n"
    "<|assistant|>\n"
)
inputs = tokenizer(prompt, return_tensors="pt").to(device)
with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=160,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.15,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )
print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
print("CPTP physicality stats:", model.get_cptp_stats())
```

> **Decoding tip:** For open-ended 125M chat generation, we recommend sampling with `temperature=0.7, top_p=0.9, repetition_penalty=1.15` (pure greedy `do_sample=False, repetition_penalty=1.0` can enter repetition loops at 125M scale). For deterministic tool-grounded quantum & mathematical verification, use [makai891124/QuatSO4-QuantumAgent-125M](https://huggingface.co/makai891124/QuatSO4-QuantumAgent-125M).

---

## 3. Pretraining Corpus & Compute Transparency

All Phase-V models were trained on an **identical deterministic token stream** (`train_tokens.u16`, `1,000,005,632` tokens, `32,768` ByteLevel BPE vocab, `block_size=8192`):

| Shard | Tokens | Share | Notes |
|---|---:|---:|---|
| `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | `620,019,712` | `62.00%` | `579,993,600` primary + `40,026,112` top-up replacing gated Python code datasets (`python_code: 0`) |
| `HuggingFaceTB/cosmopedia` (`stories` + `web_samples_v2`) | `179,994,624` | `18.00%` | Synthetic educational & STEM prose |
| `wikimedia/wikipedia` (`20231101.zh`) | `139,993,088` | `14.00%` | Chinese encyclopedia corpus |
| `Salesforce/wikitext` (`wikitext-103-raw-v1` train) | `59,998,208` | `6.00%` | Standard LM benchmark domain (held-out `valid`/`test` strictly disjoint) |
| **Total** | **`1,000,005,632`** | **`100.00%`** | Plus disjoint `wt103_valid` (`264K`), `wt103_test` (`302K`), `fineweb_valid` (`1M`), `zh_valid` (`1M`) |

---

## 4. Verified Strictly Parameter-Matched Scaling & Ablation Results

All models below were trained from scratch on Vertex AI A100-SXM4-40GB GPUs on **identical token batches** (`T=1024`, `262,144` tok/step) and evaluated under the identical zero-shot harness (`results/q16_gcp_scale_pretrain.json`, `results/q17_general_and_agent_eval.json`):

### A. 1.0B-Token Flagship Pretraining (`QuatSO4-Hybrid-125M-1B` vs `RoPE-Transformer-125M-1B`) & Stage-2 General SFT

| Model | Params | Tokens | WT103 Val PPL (BPB) | WT103 Test PPL | FineWeb PPL | ZH Val PPL | 8x Extrap PPL (`T=8192`) | 7-Task Macro `acc_norm` | Cache @ 16K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RoPE-Transformer-125M-1B` (control) | 124,275,456 | 1.00B | 25.66 (1.0776) | 24.72 | 26.64 | 66.14 | 226.31 | 38.31% | 578.25 MB |
| **`QuatSO4-Hybrid-125M-1B` (base)** | **124,350,588** | **1.00B** | **24.44 (1.0615)** | **23.54** | **25.39** | **64.58** | **27.96 (8.09x better)** | **38.69%** | **144.59 MB (4.00x smaller)** |
| **`QuatSO4-General-125M` (this repo, +SFT)** | **124,350,588** | **1.00B + SFT** | 31.43 (1.1450) | 30.07 | 31.96 | 152.57 | **34.37** | 38.21% | **144.59 MB** |

- **Sample efficiency:** `QuatSO4-Hybrid-125M-1B` reaches `WT103_valid PPL = 25.244` by step `3,200` (`838.9M` tokens), already surpassing `RoPE-Transformer-125M-1B`'s final 1.00B-token perplexity (`25.660`) with **`~1.19x` sample efficiency** (`161M` fewer tokens).
- **Zero-shot 8x length extrapolation (`WT103_test`, trained strictly at `T=1024`):**
  - `RoPE-Transformer-125M-1B`: `24.72 (1K) -> 44.20 (2K) -> 114.40 (4K) -> 226.31 (8K)`
  - `QuatSO4-Hybrid-125M-1B`: **`23.54 (1K) -> 22.80 (2K) -> 23.33 (4K) -> 27.96 (8K)`** (**8.09x lower PPL at 8K**)
  - `QuatSO4-General-125M` (post-SFT): **`30.07 (1K) -> 29.18 (2K) -> 30.11 (4K) -> 34.37 (8K)`**

### B. 3-Way Strictly Parameter-Matched Controlled Ablation at 300.2M Tokens

| Model (300.2M Identical Tokens) | Params | Attention Layers | WT103 Test PPL | 8K Extrap PPL | 7-Task Macro `acc_norm` | Cache @ 16K |
|---|---:|---:|---:|---:|---:|---:|
| `RoPE-Transformer-125M-300M` | 124,275,456 | 12 / 12 | 40.76 | 142.59 | 35.78% | 578.25 MB |
| `QuatSO4-Hybrid-125M-300M` | 124,350,588 | 3 / 12 | **39.45** | **40.23** (3.54x better) | 35.92% | 144.59 MB (4.00x smaller) |
| `QuatSO4-Pure-125M-300M` | 124,373,040 | **0 / 12** | 51.34 | **50.28** (monotonic!) | **36.33%** | **0.04 MB (14,456x smaller!)** |

### C. Per-Task Zero-Shot Breakdown (7 Benchmarks, 10,453 Prompts)

| Benchmark (`n`) | `RoPE-125M-1B` (`acc_norm`) | `QuatSO4-Hybrid-125M-1B` (`acc_norm`) | `QuatSO4-General-125M` (`acc_norm` / raw `acc`) |
|---|---:|---:|---:|
| HellaSwag (`2000`) | 34.25% | **35.00%** | 33.80% / 29.80% |
| PIQA (`1838`) | 58.54% | **58.92%** | 58.49% / 60.12% |
| ARC-Easy (`2376`) | **40.32%** | 39.48% | 37.88% / 40.45% |
| ARC-Challenge (`1172`) | **24.15%** | 23.46% | 24.06% / 19.71% |
| SciQ (`1000`) | **41.80%** | 40.60% | 40.60% / 40.30% |
| WinoGrande (`1267`) | 49.25% | **50.51%** | 49.49% / 50.20% |
| MMLU-STEM (`800`) | 19.88% | **22.88%** (+3.00 pp) | **23.13%** / **25.12%** |
| **Macro Average** | 38.31% | **38.69%** | 38.21% |

---

## 5. Honest Limitations & Engineering Trade-offs

1. **Scale-bounded arithmetic & open-ended chat:** At 125M parameters / 1.0B tokens, tool-free GSM8K-100 exact match is `1.0%` (`1/100`), and pure greedy decoding (`do_sample=False, repetition_penalty=1.0`) exhibits repetition loops. Use sampling (`temperature=0.7, top_p=0.9, repetition_penalty=1.15`) for chat, and use [QuatSO4-QuantumAgent-125M](https://huggingface.co/makai891124/QuatSO4-QuantumAgent-125M) whenever exact calculation or quantum verification is needed.
2. **Eager single-token decode latency:** While A100 prefill throughput matches RoPE (`220.6k tok/s` vs `225.1k tok/s` at `T=16K`) and KV cache is `4.00x` smaller, eager `B=1` single-token decode runs at `22.4-23.5 tok/s` vs RoPE's `51.0 tok/s` due to Python dispatch overhead across 9 scan layers; fusing the `B=1` step via CUDA Graphs or a single C++ step kernel is straightforward future work.
3. **No Python code shard in pretraining:** Gated code datasets were intentionally skipped rather than substituted silently (`python_code: 0`), with the 40M-token allocation topped up cleanly from `FineWeb-Edu`.

## Citation

```bibtex
@misc{quatso4_phase5_2026,
  title={QuatSO4-125M: Large-Scale Continuous-Time ZOH Non-Abelian SO(4) Quantum-Coupled Language Models and Continually Evolving Agents},
  author={makai891124-prog},
  year={2026},
  url={https://github.com/makai891124-prog/quat-qft-sim}
}
```
