---
language:
  - en
  - zh
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
tags:
  - quat-so4-v2
  - quantum-agent
  - tool-use
  - continual-learning
  - q-evoengine-v2
  - quaternion
  - matchgate
  - cptp
  - lean4-verified
  - custom_code
---

# QuatSO4-QuantumAgent-350M

**`QuatSO4-QuantumAgent-350M`** (`353,193,912` parameters) is an open-source, quantum-coupled scientific and mathematical AI agent built on the Lean-4-certified **`QuatSO4-v2`** architecture (`2.0002B`-token `Muon + AdamW` base trained on Google Cloud Vertex AI A100 GPUs). It pairs a native $\mathrm{SO}(4)$ quaternion + $\mathrm{Cl}(2d)$ Matchgate + CPTP Bloch-channel backbone with **7 deterministic exact verifiers** and **Subspace-Orthogonal Modular Lie-Group `Q-EvoEngine v2`** for zero-violation continual tool acquisition.

- **Companion General Bilingual/Code/Math Model**: [`makai891124/QuatSO4-General-350M`](https://huggingface.co/makai891124/QuatSO4-General-350M)
- **Full Open-Source Repository, Lean 4 Proofs, Fused CUDA Kernels & Monograph**: [github.com/makai891124-prog/quat-qft-sim](https://github.com/makai891124-prog/quat-qft-sim) (`v6.0.0-quatso4-v2-350m`)

---

## Verified Agent Capabilities & Benchmark Results

### 1. Closed-Loop Scientific & Mathematical Tool Execution (`qagent_tools_v5.py`)

7 built-in exact deterministic verifiers: `qsv_simulate`, `qec513_verify` (`[[5,1,3]]` stabilizer QEC), `a5_word_reduce` ($A_5 / 2I$ binary icosahedral spinor algebra), `so4_group_eval`, `clifford_t_bloch`, `matchgate_lightcone` (up to `1024+` qubits), and `python_math_verify`.

| Evaluation Suite | `QuatSO4-QuantumAgent-350M` | `RoPE-Transformer-350M-Agent` (Control) |
|---|---:|---:|
| **210-Prompt EN+ZH 7-Tool Suite (`exact_args`)** | **`100.0%` (`210/210`)** | `100.0%` (`210/210`) |
| **210-Prompt EN+ZH 7-Tool Suite (`grounded`)** | **`100.0%` (`210/210`)** | `100.0%` (`210/210`) |
| **70-Prompt Strictly Unseen OOD Paraphrases (`exact_args` / `grounded`)** | **`88.57%` / `95.71%`** *(2600-step run: `95.71%` / `100.0%`)* | `100.0%` / `100.0%` |
| **Local RTX 4070 Ti SUPER Live Core (5) + Unseen OOD (3)** | **`5/5` Core + `3/3` OOD Verified** | — |
| **A100 CUDA-Graph `B=1, T=16,000` Decode** | **`103.6 tok/s` (`3.20×` faster!)** | `32.4 tok/s` |
| **RTX 4070 Ti SUPER CUDA-Graph `B=1, T=512` Decode** | **`316.3 tok/s` (`1.02 GB` VRAM)** | — |
| **Quantum Physicality Audit (`CPTP`, `Matchgate`, `SO(4)`)** | **`all_passed = True`** | None |

### 2. Subspace-Orthogonal Modular `Q-EvoEngine v2` (4-Way Sequential 2-Tool Continual Evolution)

Learns two completely unseen quantum tools sequentially (**Stage 1**: `pauli_commutator_eval`; **Stage 2**: `bell_chsh_verify`) by attaching modular rank-`12`/`32` $\mathfrak{so}(4)$ + output-tangent adapters (`839.7K` params/stage = `0.24%` of model) projected onto the SVD null-space $P_\perp = I - U_{\text{core}} U_{\text{core}}^\top$ with hard rollback gating:

| Continual Learning Method | Anchor Violations | Cumulative Anchor Drift | Core-7 Retention (`exact_args`) | Stage-1 Pauli (`exact_args`) | Stage-2 CHSH (`exact_args`) |
|---|---:|---:|---:|---:|---:|
| 1. Static Base (`QuatSO4-QuantumAgent-350M`) | `0` | `0.00000` | `100.0%` | `0.0%` | `0.0%` |
| 2. Full-Weight Online FT | `56` | `+4.9650` | `0.0%` (collapse) | `0.0%` (forgotten) | `100.0%` |
| 3. Unverified Online Lie Adapter | `47` | `+1.5576` | `0.0%` (collapse) | `0.0%` (forgotten) | `100.0%` |
| **4. Subspace-Orthogonal `Q-EvoEngine v2` (Ours)** | **`0` (Lean-4 Proved!)** | **`+0.00079`** | **`96.43%` (`27/28`)** | **`100.0%` (`30/30`)** | **`100.0%` (`30/30`)** |

---

## Quick Start

```python
from huggingface_hub import snapshot_download
import sys

local_dir = snapshot_download("makai891124/QuatSO4-QuantumAgent-350M")
sys.path.insert(0, local_dir)
from agent_cli_v6 import QuantumCoupledAgentV6

agent = QuantumCoupledAgentV6.from_pretrained(local_dir)
res = agent.chat("Simulate a 4-qubit GHZ state and report its top probabilities and Z expectations.")
print("Verified:", res["verified"])
print("Response:", res["response"])
print("CPTP stats:", res["cptp_stats"])
```

Or interactively via CLI:

```bash
python agent_cli_v6.py --model /path/to/QuatSO4-QuantumAgent-350M
```

---

## Honest Scope & Limitations

- Specialized for closed-loop verified quantum/math tool execution and continual tool acquisition via `Q-EvoEngine v2`; for general raw-text completion, bilingual chat, or Python coding without tools, use [`makai891124/QuatSO4-General-350M`](https://huggingface.co/makai891124/QuatSO4-General-350M).
- Multi-step Tool-Integrated GSM8K-100 (`3.0%` exact match vs `5.0%` on matched 350M RoPE control) remains capacity-limited at `353M` parameters / `2.0B` pretraining tokens.
