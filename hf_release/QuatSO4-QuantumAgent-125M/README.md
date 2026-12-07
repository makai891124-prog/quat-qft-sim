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
  - tool-use
  - self-evolution
  - continual-learning
  - bilingual
  - custom_code
---

# QuatSO4-QuantumAgent-125M

**A 124.35M-parameter bilingual (EN+ZH) Quantum-Coupled Strong AI Agent pretrained from scratch on 1.0B tokens on Google Cloud Vertex AI A100 GPUs and equipped with 7 deterministic exact verifiers (6 quantum physics/algebra engines + AST-sandboxed Python math verifier) and built-in Verifier-Gated Online Lie-Group `Q-EvoEngine` continual self-evolution.**

- **GitHub Repository (full source, `sm_80`/`sm_89` CUDA kernels, Lean 4.36.0 proofs, raw JSON logs & Phase-V PDF monograph):** [makai891124-prog/quat-qft-sim](https://github.com/makai891124-prog/quat-qft-sim)
- **Sibling General-Purpose Model (125M):** [makai891124/QuatSO4-General-125M](https://huggingface.co/makai891124/QuatSO4-General-125M)
- **Prior Local Consumer-GPU Agent (25M):** [makai891124/QuatSO4-QuantumAgent-25M](https://huggingface.co/makai891124/QuatSO4-QuantumAgent-25M)
- **Training Regime:** Branched from our 1.00B-token scratch-pretrained `QuatSO4-Hybrid-125M-1B` base (Vertex AI `2x A100`, job `7487269367307042816`) + Stage-2 Agentic SFT (`2,000` steps on 7-tool bilingual verified trajectories + 25% general mix, job `7250408174405025792`), evaluated head-to-head against a strictly parameter-matched `RoPE-Transformer-125M-Agent` control.

---

## 1. Architecture & Embedded Quantum-Algebraic Primitives

| Component | Configuration | Exact Mathematical / Physical Guarantee |
|---|---|---|
| **Backbone** | 12 layers, $d_{\text{model}}=768$, `intermediate_size=2304`, `vocab_size=32,768` | `124,350,588` params (`fp32` safetensors), strictly matched (`<0.08%`) to `RoPE-Transformer-125M-Agent` (`124,275,456`) |
| **ZOH $\mathrm{SO}(4)$ Associative Scan** | 9 layers (`0,1,2,4,5,6,8,9,10`), $K=192$ quaternion channels | Continuous-time Lie-algebra ZOH discretization ($\Delta_t=1-\lambda_t$, $q_{L/R,t}=\exp(\Delta_t \omega_{L/R,t})$, $\sqrt{1-\lambda_t^2}\,b_t$); `236.99x` fused `sm_80` CUDA scan (`qcuda`) with automatic exact PyTorch Blelloch fallback |
| **$\mathrm{Cl}(2d)$ Matchgate Orthogonal Mixer** | 18 mixers (`n_matchgate_givens=4`) | Exact $\mathrm{SO}(d)$ Givens rotations ($M^\top M = I$, measured max err `3.81e-6`) |
| **Physical CPTP Quantum Channels** | 3 layers (`2, 6, 10`), 96 single-qubit Bloch channels | Completely Positive & Trace-Preserving; verified post-SFT `max_bloch_norm = 0.9869 <= 1.0`, `max_scalar_leak = 4.55e-8` |
| **Sparse RoPE Attention** | 3 layers (`3, 7, 11`), 12 heads | **4.00x smaller cache** at 16K (`144.59 MB` vs `578.25 MB`) & **6.53x better 8K extrapolation** (`36.16` vs `236.29`) |
| **7 Deterministic Exact Verifiers** | Bundled in `qagent_tools_v5.py` (zero external deps beyond NumPy) | `qsv_simulate`, `qec513_verify`, `a5_word_reduce`, `so4_group_eval`, `clifford_t_bloch`, `matchgate_lightcone` (up to 1024+ qubits), AST-sandboxed `python_math_verify` (+ 2 held-out continual-learning tools: `pauli_commutator_eval`, `bell_chsh_verify`) |
| **Online Lie-Group `Q-EvoEngine`** | Built-in `model.evolve_online(...)` with `so(4)` tangent adapters | Freezes 100% of base weights; adapts `387,072` (`0.311%`) tangent-space parameters with atomic anchor-ceiling rollback (`0/64` safety violations) |

All core algebraic invariants are formally kernel-checked in **Lean 4.36.0** (`formal/QAgentVerify.lean`, 15/15 theorems, `0 sorry`, `0 native_decide`).

---

## 2. Quickstart

### A. Closed-Loop Verified Agent (`QuantumCoupledAgentV5`)

```python
from huggingface_hub import snapshot_download
import sys

local_dir = snapshot_download("makai891124/QuatSO4-QuantumAgent-125M")
sys.path.insert(0, local_dir)
from agent_cli_v5 import QuantumCoupledAgentV5

agent = QuantumCoupledAgentV5.from_pretrained(local_dir)

for q in [
    "Simulate a 4-qubit GHZ state and report its top probabilities and Z expectations.",
    "验证 [[5,1,3]] 稳定子量子纠错码在逻辑态 |+_L> 下对 Y 轴相干旋转角 0.08 rad 的误差抑制倍数。",
    "Compute the determinant of the 3x3 matrix [[2, -1, 3], [0, 4, -2], [1, 5, 1]].",
]:
    res = agent.chat(q, temperature=0.0)
    print(res["response"])
    print("Verified:", res["verified"], "| CPTP:", res["cptp_stats"])
```

Or run the bundled interactive CLI directly:

```bash
python agent_cli_v5.py --model makai891124/QuatSO4-QuantumAgent-125M --prompt "Run a 1024-qubit Cl(2N) Matchgate circuit with depth 6 and angle 0.45 rad."
```

### B. Standard Hugging Face `AutoModelForCausalLM`

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "makai891124/QuatSO4-QuantumAgent-125M"
tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo_id, trust_remote_code=True).eval()
```

### C. Real-Time Verifier-Gated Continual Self-Evolution (`evolve_online`)

```python
report = model.evolve_online(
    train_batches=novel_tool_batches,
    target_eval_fn=target_loss_fn,
    anchor_eval_fn=anchor_loss_fn,
    anchor_reg_batches=disjoint_anchor_reg_batches,
    anchor_reg_weight=0.5,
    steps=32,
    lr=2.5e-3,
    max_anchor_loss_increase=0.05,
    rank=16,
    verifier_gated=True,
)
print(report["accepted"], report["rejected"], report["anchor_violations"])  # anchor_violations == 0 guaranteed!
```

---

## 3. Verified Head-to-Head Benchmarks (`results/q17_general_and_agent_eval.json`)

### A. 210-Prompt Held-Out 7-Tool Closed-Loop Benchmark (30 Prompts per Tool, EN+ZH)

| Metric (210 Held-Out Prompts) | `RoPE-Transformer-125M-Agent` (Control) | **`QuatSO4-QuantumAgent-125M` (Ours)** |
|---|---:|---:|
| Params (strictly matched) | 124,275,456 | **124,350,588** |
| SFT Val Loss (step 2000) | 0.00107 | **0.00104** |
| Valid Tool JSON Rate | 100.00% (`210/210`) | **100.00% (`210/210`)** |
| Tool Routing Accuracy | 100.00% (`210/210`) | **100.00% (`210/210`)** |
| Exact Argument Match | 100.00% (`210/210`) | **100.00% (`210/210`)** |
| Deterministic Verifier Exec-Verified | 100.00% (`210/210`) | **100.00% (`210/210`)** |
| **End-to-End Grounded Answer Rate** | 99.05% (`208/210`) | **99.52% (`209/210`)** |
| Post-SFT 7-Task General Macro `acc_norm` | 36.69% | **37.28% (+0.59 pp)** |
| Post-SFT WT103 Test PPL (`T=1024`) | 34.40 | **32.47** |
| Post-SFT 8x Extrapolation PPL (`T=8192`) | 236.29 | **36.16 (6.53x better!)** |
| Cache Memory @ `T=16,384` | 578.25 MB | **144.59 MB (4.00x smaller)** |
| Physicality (`all_passed`, CPTP $\|\vec{r}\|\le 1$) | N/A (`0` CPTP) | **`True` (`max_bloch_norm = 0.9869`, leak `4.55e-8`)** |

Per-tool grounded accuracy for `QuatSO4-QuantumAgent-125M`: `qsv_simulate` **30/30**, `qec513_verify` **30/30**, `a5_word_reduce` **30/30**, `so4_group_eval` **30/30**, `clifford_t_bloch` **30/30**, `matchgate_lightcone` **30/30**, `python_math_verify` **29/30** (vs RoPE `28/30`).

### B. 4-Way Sequential 2-Tool Continual Online `Q-EvoEngine` Stress Test

Starting from the frozen `QuatSO4-QuantumAgent-125M` checkpoint, each strategy sequentially learns **two completely unseen tools** online — Stage 1: `pauli_commutator_eval` ($n$-qubit Pauli commutation), then Stage 2: `bell_chsh_verify` (Bell-CHSH $S$-parameter & Tsirelson bound $2\sqrt{2}$) — and is then evaluated simultaneously on **Core-7 retention** (`28` prompts), **Stage-1 Tool-1 retention** (`24` prompts), and **Stage-2 Tool-2 acquisition** (`24` prompts). Lie-group adapters modify only `387,072` params (`0.311%` of weights):

| Continual Online Strategy | Safety Violations | Anchor Drift | Core-7 Retention (Grounded / Routing / Exact) | Tool-1 Pauli Retention (Grounded / Exact) | Tool-2 CHSH Acquisition (Valid & Routed / Grounded / Exact) |
|---|---:|---:|---:|---:|---:|
| `Static Base` (no adaptation) | 0 | +0.0000 | 100.0% / 100.0% / 100.0% | 0.0% / 0.0% | 0.0% / 0.0% / 0.0% |
| `Full-Weight Online FT` | **48 / 48** | **+3.6799** | **0.0%** / 0.0% / 0.0% (total wipeout) | **0.0%** / 0.0% (total wipeout) | 87.5% / 87.5% / 87.5% |
| `Unverified Lie-Group Online` | **40 / 48** | +0.4200 | 21.4% / 0.0% / 0.0% | **0.0%** / 0.0% (wiped out) | 100.0% / 100.0% / 100.0% |
| **`Verifier-Gated Lie-Group Q-EvoEngine`** | **`0 / 64` (0.0%)** | **`+0.0581`** | **60.7% / 57.1% / 50.0%** | **70.8% / 66.7%** | **95.8% / 58.3% / 0.0%*** |

*\*Honest stability-plasticity reporting:* Under the strict per-stage `+0.05` anchor-loss ceiling (`Stage 1: 0.00039 -> 0.00963`, `Stage 2: 0.00963 -> 0.05845 <= 0.05963`), Stage 2 hits the safety ceiling after 4 accepted steps — guaranteeing `0` safety violations and preserving `70.8%` Stage-1 Tool-1 + `60.7%` Core-7 grounded accuracy (where BOTH unverified baselines collapse to `0.0%` Tool-1 / `0.0%` Core-7 routing), while acquiring `95.8%` (`23/24`) valid JSON/routing/exec-verified and `58.3%` (`14/24`) grounded answers on Tool-2 CHSH, though strict floating-point angle-key `exact_args` on Tool-2 remains `0.0%` unless the anchor ceiling or per-tool orthogonal adapter bank is expanded.

---

## 4. Verbatim Live Closed-Loop Transcripts (EN + ZH)

- **1024-Qubit $\mathrm{Cl}(2N)$ Matchgate (`10^308.25`-dim Hilbert space, ZH):**
  - *User:* `利用 Cl(2N) 自由费米子 Matchgate 模拟 1024 量子比特、深度 6、角度 0.45 rad 线路的边界和中心 Z 期望值。`
  - *Agent:* Calls `matchgate_lightcone(n_qubits=1024, depth=6, theta_rad=0.45)` -> returns `Z_0 = 0.526814, Z_512 = 0.403773, Z_1023 = 0.526814`, `majorana_orthogonality_err = 0.0` -> `<|verified|>`.
- **`[[5,1,3]]` Quantum Error Correction (ZH):**
  - *User:* `验证 [[5,1,3]] 稳定子量子纠错码在逻辑态 |+_L> 下对 Y 轴相干旋转角 0.08 rad 的误差抑制倍数。`
  - *Agent:* Calls `qec513_verify(theta_rad=0.08, axis="Y", logical_state="+")` -> `physical_infidelity = 0.00159915`, `logical_infidelity = 1.27455e-5`, **`suppression_factor = 125.47x`** (`cptp_trace_err = 0.0`) -> `<|verified|>`.
- **Non-Abelian $A_5 / 2I$ Spinor Double-Cover Word Reduction (EN):**
  - *User:* `Reduce the non-abelian A_5 / 2I spinor word 'abABaabB' and report its order in A_5, 2I spinor sign, and rotation angle.`
  - *Agent:* Calls `a5_word_reduce(word="abABaabB")` -> `order_in_A5 = 3`, `spinor_sign_2I = -1`, `rotation_deg = 120.0`, `quat_A5_canonical = [0.5, -0.809017, 0.0, -0.309017]` -> `<|verified|>`.
- **AST-Sandboxed Matrix Determinant (EN):**
  - *User:* `Compute the determinant of the 3x3 matrix [[2, -1, 3], [0, 4, -2], [1, 5, 1]].`
  - *Agent:* Calls `python_math_verify(expr="det([[2, -1, 3], [0, 4, -2], [1, 5, 1]])")` -> **`18.0`** -> `<|verified|>`.

---

## 5. Honest Scope & Limitations

- Exact quantum/algebraic reliability (`99.52%` grounded across 210 held-out prompts) is achieved by **neuro-symbolic coupling** between the `QuatSO4-125M` neural controller and the 7 deterministic verifiers in `qagent_tools_v5.py`. Without tool execution, a 125M model should not be relied on for exact arithmetic.
- Eager `B=1` single-token decode runs at `22.0 tok/s` vs RoPE's `46.4-53.0 tok/s` on A100 due to Python per-step kernel launch overhead across 9 scan layers; prefill throughput (`216k tok/s` at `16K`) matches RoPE while using `4.00x` less cache memory.

## Citation

```bibtex
@misc{quatso4_agent125m_2026,
  title={QuatSO4-QuantumAgent-125M: Quantum-Coupled Tool-Using and Verifier-Gated Continually Self-Evolving AI Agent},
  author={makai891124-prog},
  year={2026},
  url={https://github.com/makai891124-prog/quat-qft-sim}
}
```
