---
license: mit
language:
  - en
  - zh
library_name: transformers
pipeline_tag: text-generation
datasets:
  - wikitext
tags:
  - quantum-computing
  - quaternion
  - so4
  - ssm
  - matchgate
  - cptp
  - formal-verification
  - lean4
  - tool-use
  - self-evolution
  - custom_code
---

# QuatSO4-QuantumAgent-25M

**A standalone, 100%-from-scratch Quantum-Coupled Tool-Using & Online Self-Evolving AI Agent built natively on Lean-4-certified non-abelian $\mathrm{SO}(4) \cong (S^3 \times S^3)/\mathbb{Z}_2$ Quaternion State-Space Operators, $\mathrm{Cl}(2d)$ Matchgate Orthogonal Mixers, Physical CPTP Quantum Channels, and Verifier-Gated Lie-Group `Q-EvoEngine`.**

- **GitHub Repository (full source, CUDA `sm_89` kernels, Lean 4.36.0 proofs, raw JSON data & PDF monograph):** [makai891124-prog/quat-qft-sim](https://github.com/makai891124-prog/quat-qft-sim)
- **Model Weights & Runtime (this repository):** [makai891124/QuatSO4-QuantumAgent-25M](https://huggingface.co/makai891124/QuatSO4-QuantumAgent-25M)
- **Training Regime:** Trained **from scratch** on a single consumer GPU (NVIDIA RTX 4070 Ti SUPER, 16 GB) — **not** a LoRA wrapper or fine-tune of a standard Transformer.

---

## 1. Architecture Overview

`QuatSO4-QuantumAgent-25M` (`25,732,200` parameters, `fp32` safetensors, `vocab_size=8192` lossless EN+ZH Byte-BPE) embeds formally certified quantum-algebraic primitives directly inside its causal sequence backbone:

| Component | Configuration | Mathematical & Physical Guarantee |
|---|---|---|
| **Backbone** | 8 layers, $d_{\text{model}}=512$, `intermediate_size=896`, `tie_word_embeddings=true` | Total `25,732,200` params (1.02M *fewer* than the matched `RoPE-Transformer-25M` baseline) |
| **Non-Abelian $\mathrm{SO}(4)$ Associative Scan** | 6 layers (`layers 0,1,2,4,5,6`), $K=128$ quaternion channels ($128 \times 4 = 512$) | Exact double-sided $S^3 \times S^3$ recurrence $h_t = \lambda_t (q_{L,t} h_{t-1} \bar{q}_{R,t}) + b_t$ with Taylor-stabilized `qexp` in `fp32`; O(1) cached decoding (`QuatSO4Cache`); auto-accelerated by fused `sm_89` CUDA scan (`qcuda`) with exact pure-PyTorch Blelloch fallback |
| **$\mathrm{Cl}(2d)$ Matchgate Orthogonal Mixer** | Inside all 6 `SO(4)` FFN blocks (`n_matchgate_givens=4`) | Exact orthogonal Givens rotations preserving channel $\ell_2$ norm to machine precision |
| **Physical CPTP Quantum Channel Layer** | 2 layers (`layers 2, 5`), $64$ single-qubit Bloch channels | Pure-imaginary Bloch encoding $(0, \vec{r})$ under $S^3$ unitary sandwich + Kraus amplitude/dephasing contraction; empirically `max_bloch_norm = 0.9980 <= 1.0`, `max_scalar_leak = 8.10e-8` |
| **Sparse RoPE Attention** | 2 layers (`layers 3, 7`), 8 heads (`rope_theta=10000`) | Provides exact associative token retrieval while keeping 75% of layers $O(T)$ recurrent |
| **Deterministic Quantum Tool Sandbox** | 6 zero-dependency NumPy physics/algebraic verifiers bundled in `qagent_tools.py` | Closed-loop `<|thought|> -> <|tool_call|> -> <|tool_result|> -> <|verified|>` grounding with exact numerical execution |
| **Real-Time Lie-Group `Q-EvoEngine`** | Built-in `model.evolve_online(...)` with `LieGroupFastAdapter` (`so(4)` tangent space) | Freezes base weights, adapts only `0.669%` tangent-space parameters with anchor-orthogonal regularization + atomic rollback on held-out anchor violation |

All core algebraic invariants — unit-norm conservation on $S^3 \times S^3$, segmented parallel-scan associativity, exact reverse-mode adjoint gradients, $4\pi$ spinor double cover, Matchgate Givens orthogonality, non-abelian order separation vs abelian $U(1)$, and inductive zero-hallucination/monotonicity of `Q-EvoEngine` — are kernel-checked in pure **Lean 4.36.0** (`formal/QAgentVerify.lean`, 15/15 theorems, `0 sorry`, `0 native_decide`).

---

## 2. Quickstart

### A. Standard Hugging Face `AutoModelForCausalLM`

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "makai891124/QuatSO4-QuantumAgent-25M"
tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo_id, trust_remote_code=True)
model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

prompt = "<|system|>\nYou are QuatSO4-QuantumAgent-25M.\n<|user|>\nSimulate an exact 3-qubit GHZ state circuit and verify its norm and entanglement entropy.\n<|assistant|>\n"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
print(tokenizer.decode(out[0], skip_special_tokens=False))
```

### B. Closed-Loop Verified Quantum Agent (`QuantumCoupledAgent`)

The repository ships the complete self-contained closed-loop agent runtime (`agent_cli.py`) and 6 deterministic quantum physics & algebraic verification tools (`qagent_tools.py`):

```python
from huggingface_hub import snapshot_download
import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

local_dir = snapshot_download("makai891124/QuatSO4-QuantumAgent-25M")
sys.path.insert(0, local_dir)
from agent_cli import QuantumCoupledAgent

tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(local_dir, trust_remote_code=True)
agent = QuantumCoupledAgent(model=model, tokenizer=tok, device="cuda" if torch.cuda.is_available() else "cpu")

res = agent.chat("请验证[[5,1,3]]五比特纠错码在逻辑态|0_L>下承受均匀相干RX(0.12 rad)误差后的逻辑失真度与抑制倍率。")
print(res["response"])
print("Verified:", res["verified"], "| CPTP stats:", res["cptp_stats"])
```

Or run the interactive CLI directly from the downloaded snapshot folder:

```bash
python agent_cli.py --model makai891124/QuatSO4-QuantumAgent-25M --query "Simulate an exact 4-qubit GHZ state circuit and verify its norm and entanglement entropy."
```

### C. Built-in Real-Time Lie-Group Self-Evolution (`evolve_online`)

```python
# Adapts only so(4) Lie-algebra tangent adapters (~0.67% params) with atomic rollback
# if a held-out anchor evaluator exceeds anchor_tol:
report = model.evolve_online(
    target_batches=novel_tool_batches,
    anchor_eval_fn=anchor_loss_fn,
    anchor_reg_batches=disjoint_anchor_reg_batches,
    anchor_reg_weight=0.45,
    n_steps=24,
    lr=2.5e-3,
    anchor_tol=0.05,
    rank=16,
)
print(report["accepted_steps"], report["rejected_steps"], report["anchor_violations"])
```

---

## 3. Verified Experimental Benchmarks

Every number below is reported verbatim from reproducible experiments run on a single NVIDIA RTX 4070 Ti SUPER (`results/q14_agent_pretrain.json`, `results/q15_agent_eval.json`).

### 3.1 Pretraining & Zero-Shot Context Extrapolation (WikiText-103, $T_{\text{train}}=512$)

All three matched models were trained from scratch on identical `32.77M` WikiText-103 tokens (`B=32, T=512`, lossless BPE-8192); the flagship foundation continued to `98.30M` tokens (`6,000` steps).

| Model | Params | Tokens | Valid PPL ($T=512$) | Test PPL ($T=512$) | Test PPL ($T=1024$) | Test PPL ($T=2048$, $4\times$ OOD) | CPTP $\|\vec{r}\|_{\max}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `RoPE-Transformer-25M` (baseline) | 26.75M | 32.77M | **33.83** (1.253 BPB) | **32.71** (1.266 BPB) | 42.86 (+31.0%) | 72.45 (+121.5% collapse) | N/A |
| `QuatSO4-Pure-25M` (0 attention) | 26.14M | 32.77M | 61.52 (1.466 BPB) | 61.38 (1.494 BPB) | 60.98 (-0.65%) | 60.80 (**-0.94%**, beats RoPE) | 0.9998 ($\le 1$) |
| `QuatSO4-Hybrid-25M` (6 SO4 + 2 Attn) | **25.73M** | 32.77M | 40.65 (1.318 BPB) | 40.18 (1.340 BPB) | **41.48** (beats RoPE) | **45.50** (**-37.2%** vs RoPE) | 0.9973 ($\le 1$) |
| **`QuatSO4-Hybrid-25M-98Mtok`** (Flagship Base) | **25.73M** | **98.30M** | **26.68** (1.168 BPB) | **26.26** (1.186 BPB) | **28.08** | **33.37** | **0.9988** ($\le 1$) |

Key finding: `RoPE-Transformer-25M` suffers severe `+121.5%` zero-shot length collapse at $4\times$ training context ($T=2048$), whereas attention-free `QuatSO4-Pure-25M` monotonically *improves* (`61.38 -> 60.98 -> 60.80`) with flat $O(T)$ prefill throughput (`350.6k -> 349.5k tok/s`), and `QuatSO4-Hybrid-25M` outperforms RoPE at both $T=1024$ and $T=2048$ using **1.02M fewer parameters**.

### 3.2 Stage-2 SFT & 180-Prompt Held-Out Bilingual Quantum Tool Evaluation

Evaluated on **180 unseen held-out test prompts** (`30` per tool across all 6 tools, zero exact tool-query overlap with the `22,000`-dialogue training corpus, English + Chinese).

| Model | Params | Post-SFT Test PPL ($T=512 / 1024 / 2048$) | Valid JSON | Right Tool | Exact Args | Grounded Answer | EN Grounded | ZH Grounded | `qsv_simulate` Grounded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RoPE-Transformer-25M-SFT` (32.8M + 1.2k SFT) | 26.75M | 34.76 / 43.34 / 72.84 | 96.67% | 96.67% | 92.22% | 92.22% | 95.20% | 85.45% | 53.33% |
| `QuatSO4-Hybrid-25M-32M-SFT` (matched 32.8M + 1.2k SFT) | **25.73M** | 42.80 / 43.95 / **48.02** | **100.00%** | **100.00%** | **95.56%** | **95.56%** | **96.80%** | **92.73%** | **73.33%** |
| **`QuatSO4-QuantumAgent-25M` (Flagship, released)** | **25.73M** | **29.87 / 31.63 / 37.08** | **99.44%** | **99.44%** | **98.33%** | **97.78%** | **99.20%** | **94.55%** | **86.67%** |

- On **5 of 6 tools** (`qec513_verify`, `a5_word_reduce`, `so4_group_eval`, `clifford_t_bloch`, `matchgate_lightcone`), the released flagship achieves **`100.0%` valid JSON, `100.0%` exact args, and `100.0%` grounded answer accuracy** on held-out test prompts.
- Under strictly matched pretraining and SFT compute (`32.8M` tok + `1,200` SFT steps), `QuatSO4-Hybrid-25M` beats `RoPE-Transformer-25M` across **every single tool-use metric** (`+3.34%` overall grounded accuracy, `+7.28%` Chinese grounded accuracy, `+20.0%` on multi-gate `qsv_simulate`) while retaining `-34.1%` lower $T=2048$ perplexity and 1.02M fewer parameters.
- Runtime integrity audit on the released weights: `causal_leak = 0.0`, `rf_t0_to_t63 = 3759.37`, `CPTP max_bloch_norm = 0.9980 <= 1.0`, `max_scalar_leak = 8.10e-8`, prefill `380,074 (T=512) / 382,026 (T=2048) tok/s`, cached decode `46.8 tok/s` (`21.38 ms/tok`).

### 3.3 Real-Time Online Lie-Group Self-Evolution (`Q-EvoEngine`)

Task: Adapt the released `QuatSO4-QuantumAgent-25M` online to an **unseen 7th tool schema** (`pauli_commutator`, 24 training dialogues, 16 held-out evaluation dialogues, 24 online steps) subject to a strict held-out anchor ceiling (`anchor_loss <= 1.60933`).

| Online Regime | Tunable Params | Novel Eval Loss | Novel Tool Acc (16 held-out) | Held-Out Anchor Loss | Post-Evo WikiText-103 Valid PPL | Anchor Violations |
|---|---:|---:|---:|---:|---:|---:|
| Static Flagship (no evolution) | 0 (0.00%) | 3.6361 | 0.00% | 1.5593 | 30.45 | 0 / 24 (0.0%) |
| Unverified Full-Weight Online SGD | 25.73M (100%) | 0.0161 | 87.50% | 2.9809 (catastrophic) | 39.57 (**+30.0%** forgetting) | **24 / 24 (100.0%)** |
| **`Q-EvoEngine` (`so(4)` Lie-Group Tangent Adapters)** | **172,032 (0.669%)** | **0.0709** (`51.3×` drop) | **68.75%** | **1.6088** ($\le 1.6093$) | **32.34** | **0 / 24 (0.0%)** |

`Q-EvoEngine` accepted `18` verified tangent steps, atomically rolled back `6` unsafe steps, preserved CPTP physicality (`max_bloch_norm = 0.8763 <= 1.0`, `scalar_leak = 1.28e-7`), and achieved `0/24` anchor violations.

---

## 4. Live Verified Transcripts (Verbatim from `q15_agent_eval.json`)

**1. 4-Qubit GHZ State Simulation (English):**
```text
User: Simulate an exact 4-qubit GHZ state circuit and verify its norm and entanglement entropy.
Assistant:
<|thought|>Invoke qsv_simulate with n_qubits=4 and preset='ghz'.<|/thought|>
<|tool_call|>{"tool":"qsv_simulate","args":{"n_qubits":4,"preset":"ghz"}}<|/tool_call|>
<|tool_result|>{"tool":"qsv_simulate","n_qubits":4,"n_gates":4,"norm_err":0.0,"z_expectations":[-0.0,-0.0,-0.0,-0.0],"entanglement_entropy_bits":1.0,"top_probabilities":{"0000":0.5,"1111":0.5},"verified":true}<|/tool_result|>
Exact 4-qubit simulation verified: Z expectations=[-0.0, -0.0, -0.0, -0.0], bipartite entropy=1.0 bits, top probabilities={'0000': 0.5, '1111': 0.5}, norm_err=0.0.<|verified|>
```

**2. `[[5,1,3]]` Five-Qubit QEC Coherent Error Verification (Chinese):**
```text
User: 请验证[[5,1,3]]五比特纠错码在逻辑态|0_L>下承受均匀相干RX(0.12 rad)误差后的逻辑失真度与抑制倍率。
Assistant:
<|thought|>Call qec513_verify with theta_rad=0.12, axis='X', logical_state='0'.<|/thought|>
<|tool_call|>{"tool":"qec513_verify","args":{"theta_rad":0.12,"axis":"X","logical_state":"0"}}<|/tool_call|>
<|tool_result|>{"tool":"qec513_verify","code":"[[5,1,3]]","theta_rad":0.12,"axis":"X","logical_state":"0","physical_infidelity":0.00359568,"logical_infidelity":6.41814e-05,"suppression_factor":56.02,"cptp_trace_err":0.0,"verified":true}<|/tool_result|>
[[5,1,3]]纠错验证完成（theta=0.12 rad, 轴=X, 逻辑态=|0_L>）：物理失真度=0.00359568，逻辑失真度=6.41814e-05，错误抑制倍率=56.02x，CPTP保迹误差=0.0。<|verified|>
```

**3. 512-Qubit Free-Fermion $\mathrm{Cl}(2N)$ Matchgate Lightcone ($\dim \approx 10^{154.13}$):**
```text
User: Run an exact 512-qubit free-fermion Cl(2N) Matchgate simulation with depth=4 and theta=0.35 rad.
Assistant:
<|thought|>Use matchgate_lightcone for exact O(N*depth) Cl(2N) SO(2N) simulation on 512 qubits.<|/thought|>
<|tool_call|>{"tool":"matchgate_lightcone","args":{"n_qubits":512,"depth":4,"theta_rad":0.35}}<|/tool_call|>
<|tool_result|>{"tool":"matchgate_lightcone","n_qubits":512,"depth":4,"theta_rad":0.35,"hilbert_dim_log10":154.13,"z_expectations":{"Z_0":0.791654,"Z_256":0.632155,"Z_511":0.791654},"majorana_orthogonality_err":0.0,"verified":true}<|/tool_result|>
Exact 512-qubit (Hilbert dim ~10^154.13) Cl(2N) Matchgate simulation verified (depth=4, theta=0.35 rad): local Z expectations={'Z_0': 0.791654, 'Z_256': 0.632155, 'Z_511': 0.791654}, Majorana orthogonality error=0.0.<|verified|>
```

---

## 5. Honest Scope & Limitations

1. **Compact 25.73M Specialist vs Frontier LLMs:** This model was trained from scratch on `98.3M` WikiText-103 tokens plus `22,000` live-verified bilingual quantum-tool dialogues on a single 16 GB desktop GPU. It excels at **bilingual quantum-circuit simulation, QEC verification, non-abelian $A_5/2I$ & $\mathrm{SO}(4)$ algebraic evaluation, Clifford+T tracking, free-fermion Matchgate dynamics, zero-shot length extrapolation, and verifier-gated online skill acquisition**. It is **not** a general encyclopedic chatbot and will not match 7B–70B+ web-scale LLMs on open-domain trivia, multi-file software engineering, or creative writing.
2. **Complexity-Theoretic Boundary:** `QuatSO4-QuantumAgent-25M` leverages exact classical-tractable algebraic structures ($\mathrm{SO}(4)$ parallel scan, $\mathrm{Cl}(2N)$ Matchgates, `[[5,1,3]]` CPTP density matrices, small-$n$ exact state vectors). It does **not** claim to dequantize universal `#P`-hard random quantum circuit sampling or arbitrary BQP problems on classical hardware.
3. **Custom Code Security:** Loading via `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` executes `configuration_quat_so4.py` and `modeling_quat_so4.py` directly from this repository. Both files are concise, auditable, pure PyTorch + standard library code with zero network calls or shell execution.

---

## 6. Citation & License

- **License:** MIT (`LICENSE` in [quat-qft-sim](https://github.com/makai891124-prog/quat-qft-sim)).
- **Software & Technical Report:** Please cite `makai891124-prog/quat-qft-sim` (`v4.0.0-hf-quantum-agent`) and `makai891124/QuatSO4-QuantumAgent-25M`.
