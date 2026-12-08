# quat-qft-sim — Quaternion-matrix QFT: correspondence, folding and classical emergence

**四元数矩阵量子场论：对应、折叠与经典涌现**（单机确定性浮点仿真，无外部噪声）

📄 **Phase-VI 350M Monograph (Chinese):** [`report/phase6_quatso4_v2_350m_report.pdf`](report/phase6_quatso4_v2_350m_report.pdf) · 🤗 **HF 350M General:** [`makai891124/QuatSO4-General-350M`](https://huggingface.co/makai891124/QuatSO4-General-350M) · 🤗 **HF 350M QuantumAgent:** [`makai891124/QuatSO4-QuantumAgent-350M`](https://huggingface.co/makai891124/QuatSO4-QuantumAgent-350M) · 📄 **Phase-V 125M Report:** [`report/phase5_gcp_scale_report.pdf`](report/phase5_gcp_scale_report.pdf) · 🤗 **HF 125M General:** [`makai891124/QuatSO4-General-125M`](https://huggingface.co/makai891124/QuatSO4-General-125M) · 🤗 **HF 125M QuantumAgent:** [`makai891124/QuatSO4-QuantumAgent-125M`](https://huggingface.co/makai891124/QuatSO4-QuantumAgent-125M) · 🤗 **HF 25M Agent:** [`makai891124/QuatSO4-QuantumAgent-25M`](https://huggingface.co/makai891124/QuatSO4-QuantumAgent-25M) · **Phase-IV Report:** [`report/phase4_agent_report.pdf`](report/phase4_agent_report.pdf) · **Phase-III Monograph:** [`report/phase3_report.pdf`](report/phase3_report.pdf) · **Phase-II Monograph:** [`report/phase2_report.pdf`](report/phase2_report.pdf) · **Volume I:** [`report/report.pdf`](report/report.pdf) · **Interactive 3D Topological Explorer:** [`results/topo3d_viewer.html`](results/topo3d_viewer.html) · TeX sources in [`report/`](report/)

This repository contains the code, raw data, figures and report for a reproducible numerical
study of one idea: *rewrite standard quantum field theory in quaternion-matrix form
(`M_n(H)`), combine it with Clifford geometric algebra and category-theoretic structure, and ask
whether "symmetry folding" or a "self cross-product" can tame the exponential cost of quantum
simulation while letting classical particle physics emerge.*

Everything runs on one workstation (one consumer GPU) in deterministic fp64/fp32 floating
point. **No external noise is injected.** Pseudo-random numbers are used only for Monte Carlo
sampling and random-gate choice, always with fixed seeds. Every claim is checked against an
independent reference path: complex matrices, closed-form solutions, series expansions,
published tables, or a second code that shares nothing with the quaternion one.

> Companion project: [quat-qec-sim](https://github.com/makai891124-prog/quat-qec-sim) — the
> quaternion state-vector engine (`qsv.py`, `quat_prims.py`) reused here comes from it.

## Follow-up: Fröberg, certified folding and time reuse

📄 **New report (Chinese):** [`report/froberg.pdf`](report/froberg.pdf) ·
[TeX](report/froberg.tex) · [raw data](results/froberg.json) ·
[Lean proofs and audit instructions](formal/README.md)

This extension studies the [four-variable Fröberg formalization](https://github.com/Vlado-V/froberg-four-variables)
at commit `255230722f3e8cb60f96525d80324a3a09ad1d80`. It does **not** infer a universal
polynomial-time QFT algorithm from a Hilbert-series theorem. Four commuting polynomial
variables are not the four noncommuting quaternion basis elements.

- Four exact rational Macaulay-rank examples agree with the positive-prefix formula;
  a repeated-generator control fails the generic prediction.
- Eight independent, locally kernel-checked Lean lemmas certify **conditional**
  composition, powers, symmetry transport, compatible segment boundaries and quotient
  descent. **Separately, the pinned upstream Fröberg Solution was rebuilt successfully
  (3892 jobs)**; actual axiom queries of its main theorem and two corollaries returned
  only `propext`, `Classical.choice`, and `Quot.sound`. See the explicit
  [audit record and limits](formal/upstream_verification.txt).
- Real-valued periodic reuse in a Dicke sector agrees with the quaternion gate engine
  to `7.24e-14` at six spins / 32 periods. Free-fermion covariance reuse agrees with
  independent full-spin evolution to `3.15e-13` in the small checks.
- Repeating a compact period `10^6` times needs 26 matrix products; `10^12` needs 52.
  **Precision is not free:** the latter's fp64 orthogonality residual reaches `6.17e-3`.
  We report the failure rather than renormalizing it away.
- Negative controls cover unstable quotient relations, nonunitary nilpotent
  multiplication, local symmetry breaking, incompatible equal-dimensional segment
  spaces, omitted moving-frame transfers (50% infidelity even with physical H=0),
  and a quartic term leaving the Gaussian closure.

这是“计数 → 闭合 → 分段兼容 → 精度”的可核验通路，不是把任意量子场论或量子优势
实验去量子化。新报告包含跨领域原始文献、版本差异、形式化边界与未解决问题。
原 Q1–Q6 数据及原报告保持不变。

```text
python exp_froberg.py
python make_froberg_figs.py
python -m unittest discover -s tests -v
```

These new experiments are CPU-only and use the existing dependencies. Then, in
`formal`, run `lean -DwarningAsError=true Fold.lean` (Lean 4.36.0); in `report`, run
`tectonic -X compile froberg.tex`.

## Phase-VI: `QuatSO4-v2-350M` — Unconditional Lean 4 Proofs, Fused CUDA Graph Inference, Multi-GPU Quantum Superiority, 2.0B-Token Scaling & `Q-EvoEngine v2` (`v6.0.0-quatso4-v2-350m`)

🤗 **Hugging Face General Model (350M):** [makai891124/QuatSO4-General-350M](https://huggingface.co/makai891124/QuatSO4-General-350M) ·
🤗 **Hugging Face Strong AI Agent (350M):** [makai891124/QuatSO4-QuantumAgent-350M](https://huggingface.co/makai891124/QuatSO4-QuantumAgent-350M) ·
📄 **Phase-VI Monograph (Chinese):** [`report/phase6_quatso4_v2_350m_report.pdf`](report/phase6_quatso4_v2_350m_report.pdf) ·
[TeX](report/phase6_quatso4_v2_350m_report.tex) ·
[Unconditional Lean 4 Proofs](formal/QuatSO4v2Unconditional.lean) ·
[Lean 4 Certificate](formal/quatso4_v2_unconditional_verification.txt) ·
[Q18–Q21 Raw JSONs](results/)

Phase VI resolves **all three Phase-V limitations** while preserving exact quantum-geometric invariants and proving every core algebraic/dynamical/continual-evolution theorem unconditionally in Lean 4.36.0:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("makai891124/QuatSO4-General-350M", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("makai891124/QuatSO4-General-350M", trust_remote_code=True).cuda().eval()
model.fold_matchgate_for_inference()  # Zero-axiom Lean-4-certified exact Matchgate folding!
```

1. **Unconditional Lean 4.36.0 Certification (`formal/QuatSO4v2Unconditional.lean`)**: 24 theorems across 8 families compiled with `lean -DwarningAsError=true` (`0` warnings, `0` `sorry`, `0` custom `axiom`, `0` `native_decide`), certifying `SO(4)` norm conservation, decoupled write-gate ZOH Lyapunov bounds, CPTP Bloch invariance, **zero-axiom** arbitrary-dim Matchgate inference folding, `qcuda` v2 adjoints, and multi-stage `Q-EvoEngine v2` zero anchor violations.
2. **Solving Limitation #1 — 19 Fused `qcuda` v3 Kernels + Algebraic Matchgate Folding + Static CUDA-Graph (`results/q18_gcp_2xa100_superiority.json`, `results/q21_local_rtx4070_verify.json`)**:
   - **A100-40GB 353M CUDA-Graph Decode**: `B=1, T=16,384` reaches **`104.5 tok/s` (`3.22×` RoPE `32.5`)** on `v2-Hybrid` and flat $O(1)$ **`404.4 tok/s` (`12.44×` RoPE)** on `v2-PureSO4`; at `B=32, T=4096`, `v2-Hybrid` reaches **`3,870.1 tok/s`** and `v2-PureSO4` reaches **`10,238.2 tok/s`** while matched `RoPE-353M` **OOMs (>40 GB)**.
   - **Local RTX 4070 Ti SUPER (`sm_89`) on trained `QuatSO4-General-350M`**: **`377.6 tok/s` (`T=512`, `0.99 GB` VRAM)** and **`273.1 tok/s` (`T=4096`, `1.08 GB` VRAM)** — **`17.2×` faster** than Phase V (`22 tok/s`).
3. **Multi-GPU `2× A100-SXM4-40GB` NVLink Quantum Computational Superiority (`Q18`)**: `n=24` 2-GPU vs 1-GPU `max_amp_err = 0.0`; `n=30` fp64 strong scaling **`1.72×` (`2.521 TB/s`)**; breaks single-A100 40 GiB HBM limit at **`n=32` fp64 (`64 GiB`, `20.22 s`, `norm_err=2.66e-15`)** and **`n=33` fp32 (`8.59B` amps, `20.84 s`)**; A100 FP64 Tensor-Core `n=8192` Matchgate lightcone (`10^2466` Hilbert space) in **`0.905 s`** (`orth_err=3.80e-16`).
4. **Solving Limitation #2 — `Q19` 5-Way 353M Ablation & `Q20` 2.0B-Token Crossover Victory (`results/q19_v2_muon_ablations.json`, `results/q20_350m_2b_pretrain.json`)**:
   - **5-Way Controlled Ablation (`250.1M` tokens)**: `v1 -> v2` (`Conv1d(k=4)` + write gate + QK-Norm) lowers PPL across all domains; `AdamW -> Muon+AdamW` slashes WT103 PPL **`-21.6%`**, Math **`-23.0%`**, ZH **`-38.0%`**, and 16K extrap **`-20.3%`** with zero inference overhead.
   - **2.0002B-Token Head-to-Head (`353.19M` vs `353.69M` matched `RoPE-Transformer-350M-2B`, identical batches + `Muon+AdamW`, EN+ZH+`360M` Python Code+`360M` FineMath)**: `QuatSO4-v2-Hybrid-350M-2B` **beats RoPE across WT103 test (`15.725` / `0.94417 BPB` vs `16.052`), FineWeb (`17.668` vs `17.999`), Python Code (`3.272` vs `3.290`), FineMath (`7.576` vs `7.672`), 7-task zero-shot macro (`0.4127` vs `0.4092`, SciQ `+3.1 pp`, WinoGrande `+2.9 pp`, MMLU-STEM `+2.3 pp`), zero-shot 8× extrapolation at `T=16,384` (`16.673` vs `27.061`, `-38.4%`!), and `1.81×–3.23×` faster decode**.
5. **Solving Limitation #3 — Dual 350M Post-Training, Replay Bug Root-Cause Fix & Subspace-Orthogonal `Q-EvoEngine v2` (`results/q21_350m_sft_qevo_v2.json`)**:
   - **`QuatSO4-General-350M`**: Fixing a pretraining-replay double-shift bug cut post-SFT `WT103 PPL` `324.8 -> 19.14` (`17×`) and boosted `7-task Macro` `0.3670 -> 0.4094` (still beating Base RoPE `0.4092` and `16K` `21.08` vs `27.06`!), while delivering `GSM8K-100 = 4.0%` (`4×` vs 125M) and `Python Code pass@1 = 20.0%` (`3/15` executable unit tests).
   - **`QuatSO4-QuantumAgent-350M`**: **`100.0%` (`210/210`)** on EN+ZH 7-tool benchmark, **`88.57%` exact / `95.71%` grounded** on strictly unseen OOD-70 paraphrases (`95.71% / 100.0%` in 2600-step run), `5/5` core + `3/3` OOD live verified on local RTX 4070 Ti SUPER (`316.3 tok/s`), and **`3.20×` faster** A100 16K decode than matched `RoPE-Transformer-350M-Agent`.
   - **4-Way Sequential 2-Tool `Q-EvoEngine v2` (`pauli_commutator_eval` $\to$ `bell_chsh_verify`, `0.24%` added params/stage in SVD null-space $P_\perp = I - U_{\text{core}} U_{\text{core}}^\top$)**: **`0` violations** (`drift +0.00079`), **`96.43%` Core-7 retention**, **`100.0%` Stage-1 Pauli**, AND **`100.0%` Stage-2 CHSH** simultaneously (vs `56`/`47` violations and `0.0%` Core-7/Stage-1 collapse on Full-FT & Unverified-Lie).

---

## Phase-V: `QuatSO4-125M` — Google Cloud Vertex AI A100 Scaling, ZOH Lie-Algebra Discretization & Dual 125M Open-Source Release (`v5.0.0-gcp-a100-scale`)

🤗 **Hugging Face General Model (125M):** [makai891124/QuatSO4-General-125M](https://huggingface.co/makai891124/QuatSO4-General-125M) ·
🤗 **Hugging Face Strong AI Agent (125M):** [makai891124/QuatSO4-QuantumAgent-125M](https://huggingface.co/makai891124/QuatSO4-QuantumAgent-125M) ·
📄 **Phase-V Report (Chinese):** [`report/phase5_gcp_scale_report.pdf`](report/phase5_gcp_scale_report.pdf) ·
[TeX](report/phase5_gcp_scale_report.tex) ·
[DDP / SFT / Eval Suite `gcp_train/`](gcp_train/) ·
[Master Pretrain JSON](results/q16_gcp_scale_pretrain.json) ·
[Master SFT / Agent / Q-EvoEngine JSON](results/q17_general_and_agent_eval.json)

Scaling **5× in parameters (`124.35M`)** and **10× in corpus (`1.00B` EN+ZH tokens)** on Google Cloud Vertex AI `NVIDIA A100-SXM4-40GB` clusters (zero preemptions across all 8 formal jobs), Phase V establishes strictly parameter-matched (`<0.08%` delta) architectural superiority over a modern `RoPE-Transformer-125M` baseline and releases **two** standalone open-source 125M models:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("makai891124/QuatSO4-General-125M", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("makai891124/QuatSO4-General-125M", trust_remote_code=True)
# Or launch the 7-tool verified QuantumAgent-125M CLI:
# python hf_release/QuatSO4-QuantumAgent-125M/agent_cli_v5.py --model makai891124/QuatSO4-QuantumAgent-125M
```

1. **A100 `sm_80` Fused CUDA Kernel & Continuous-Time Lie-Algebra ZOH Breakthrough (`results/probe_a100_sm80.json`, `results/phase5_zoh_diagnosis.json`)**:
   - Compiled `qcuda` natively for `sm_80`: at `[B=16, T=1024, K=192]`, fwd+bwd runs in **`0.838 ms`** (**`236.99×` faster** than PyTorch parallel scan `198.595 ms`, `fwd err 5.96e-7`, `bwd err 4.29e-6`).
   - Diagnosed $O(1/(1-\lambda))$ gradient amplification at 12-layer $T=1024$ scale and introduced **Continuous-Time ZOH Lie-Algebra Discretization** ($\Delta_t=1-\lambda_t$, $q_{L/R,t}=\exp(\Delta_t \omega_{L/R,t})$, $\tilde{b}_t=\sqrt{1-\lambda_t^2}\,b_t$, multi-timescale bias `linspace(0.0, 3.8)`) + **Exact Tensor-Core Matchgate GEMM** (`F.linear(x, M^T)` when $B\cdot T>d$, `err=1.431e-6`), slashing grad norm by 1–2 orders of magnitude and accelerating A100 training throughput `+37%` to `+49%`.
2. **Strictly Parameter-Matched 300.2M 3-Way Ablation & 1.00B 2-Way Flagship Pretraining (`results/q16_gcp_scale_pretrain.json`)**:
   - Corpus transparency (`results/phase5_corpus_meta.json`, `1,000,005,632` tokens, `32,768` ByteLevel BPE): `62.00%` FineWeb-Edu (including `40.03M` top-up replacing gated Python code repos, `python_code: 0`), `18.00%` Cosmopedia, `14.00%` Chinese Wikipedia, `6.00%` WikiText-103 train.
   - **1.00B Flagship (`QuatSO4-Hybrid-125M-1B`, `124.35M` vs `RoPE-Transformer-125M-1B`, `124.28M`, identical `1,000,079,360` tokens)**: sweeps **all 4 held-out LM splits** (`WT103_val 24.44 (1.0615 BPB)` vs `25.66`, `WT103_test 23.54` vs `24.72`, `FineWeb 25.39` vs `26.64`, `ZH 64.58` vs `66.14`), hits **`~1.19×` sample efficiency** (beats RoPE's 1.0B WT103 valid PPL at `838.9M` tokens — `161M` fewer tokens), achieves **`8.09×` better zero-shot 8× length extrapolation** at `T=8192` (**`27.96`** vs `226.31`), leads 7-task zero-shot macro `acc_norm` (**`38.69%`** vs `38.31%`, MMLU-STEM `+3.00 pp`), and cuts `16K` cache memory **`4.00×`** (`144.59 MB` vs `578.25 MB`).
   - **Attention-Free Control (`QuatSO4-Pure-125M-300M`, `0` attention layers)**: monotonically *improves* from `1K -> 8K` (`51.34 -> 50.86 -> 50.49 -> 50.28`), holds **`0.04 MB` constant cache (`14,456×` smaller than RoPE)**, and scores the highest 300M 7-task macro `acc_norm` (`36.33%`).
3. **Dual Stage-2 125M Models & Sequential 2-Tool Continual `Q-EvoEngine` (`results/q17_general_and_agent_eval.json`)**:
   - **`QuatSO4-General-125M`**: `38.21%` 7-task macro `acc_norm` (MMLU-STEM raw `25.12%` / norm `23.13%`), `34.37` PPL at `8K`, `CPTP max_bloch_norm = 0.9939 <= 1.0`. Honest note: tool-free GSM8K-100 is `1.0%` and sampling (`temperature=0.7, top_p=0.9, repetition_penalty=1.15`) is recommended for open-ended chat.
   - **`QuatSO4-QuantumAgent-125M` vs matched `RoPE-Transformer-125M-Agent`**: **`100.0%`** valid JSON / routing / exact args / exec-verified and **`99.52%` (`209/210`) grounded answer** on the 210-prompt 7-tool benchmark (beating RoPE-Agent `99.05%`, `208/210`), plus higher post-SFT macro `acc_norm` (`37.28%` vs `36.69%`), **`6.53×` better `8K` extrapolation** (`36.16` vs `236.29`), and `4.00×` smaller cache.
   - **4-Way Sequential 2-Tool Continual Online `Q-EvoEngine` (`pauli_commutator_eval` $\to$ `bell_chsh_verify`, `0.311%` Lie adapter params)**: **`0/64` safety violations** (`drift +0.0581`), retaining **`70.8%` Stage-1 Tool-1** & **`60.7%` Core-7** grounded accuracy while acquiring **`95.8%` routing / `58.3%` grounded** on Stage-2 CHSH (honest trade-off: `0.0%` strict angle-key `exact_args` under the tight `+0.05` anchor ceiling), whereas `Full-Weight Online FT` (`48/48` violations, `drift +3.6799`) and `Unverified Lie-Group Online` (`40/48` violations) both collapse Tool-1 and Core-7 routing to **`0.0%`**.
4. **Full Local Verification & Public HF Round-Trip**:
   - `66/66` unit tests pass (`tests/test_phase5_scale.py` adds 9 Phase-V tests); both 125M packages independently verified on local RTX 4070 Ti SUPER (`results/q17_local_rtx4070_verify.json`) and via fresh public Hugging Face Hub downloads (`results/phase5_hf_publish_verify.json`).

---

## Phase-IV: `QuatSO4-QuantumAgent-25M` — Standalone From-Scratch Quantum-Coupled AI Agent (`v4.0.0`, Hugging Face + GitHub)

🤗 **Hugging Face Model & Runtime:** [makai891124/QuatSO4-QuantumAgent-25M](https://huggingface.co/makai891124/QuatSO4-QuantumAgent-25M) ·
📄 **Phase-IV Report (Chinese):** [`report/phase4_agent_report.pdf`](report/phase4_agent_report.pdf) ·
[TeX](report/phase4_agent_report.tex) ·
[Self-Contained HF Release Package `hf_release/QuatSO4-QuantumAgent-25M/`](hf_release/QuatSO4-QuantumAgent-25M/) ·
[Raw Q14/Q15 JSONs](results/)

Trained **100% from scratch** on a single NVIDIA RTX 4070 Ti SUPER (no base Transformer weights, no LoRA wrapper), **`QuatSO4-QuantumAgent-25M`** (`25,732,200` params, lossless EN+ZH Byte-BPE `vocab=8192`) natively combines 6 non-abelian $SO(4) \cong (S^3\times S^3)/\mathbb{Z}_2$ associative parallel-scan layers (`sm_89` CUDA + PyTorch Blelloch fallback), $\mathrm{Cl}(2d)$ Matchgate orthogonal FFN mixers, 2 physically-certified CPTP single-qubit Bloch Kraus channel layers ($\|\vec{r}\|_{\max} \le 1$), 2 sparse RoPE attention layers, $O(1)$ recurrent `QuatSO4Cache`, 6 deterministic NumPy quantum verification tools (`qagent_tools.py`), and built-in real-time `so(4)` Lie-group online self-evolution (`model.evolve_online(...)`):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("makai891124/QuatSO4-QuantumAgent-25M", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("makai891124/QuatSO4-QuantumAgent-25M", trust_remote_code=True)
```

1. **Q14 Zero-Shot Context Extrapolation (`exp_q14_agent_pretrain.py`, WikiText-103 $T_{\text{train}}=512$)**:
   - Matched `32.77M` tokens: `RoPE-Transformer-25M` (`26.75M`) collapses **`+121.5%`** at $4\times$ context ($T=512\to 2048$: `32.71 -> 72.45`), whereas attention-free `QuatSO4-Pure-25M` (`26.14M`) monotonically *improves* (`61.38 -> 60.98 -> 60.80`, beating RoPE by `11.65` PPL with flat $O(T)$ prefill `350.6k -> 349.5k tok/s`), and `QuatSO4-Hybrid-25M` (`25.73M`, **1.02M fewer params**) beats RoPE at both $T=1024$ (`41.48` vs `42.86`) and $T=2048$ (`45.50` vs `72.45`, **`-37.2%`**).
   - Flagship `98.30M`-token base (`6,000` steps): `valid_T512 = 26.68 (1.1684 BPB)`, `test_T512 = 26.26 (1.1860 BPB)`, `test_T1024 = 28.08`, `test_T2048 = 33.37`, `CPTP max_bloch_norm = 0.9988`, `causal_leak = 0.0`.
2. **Q15 Stage-2 SFT & 180-Prompt Held-Out Bilingual Tool Evaluation (`exp_q15_agent_sft_and_eval.py`)**:
   - Under matched `32.8M` pretraining + `1,200`-step SFT, `QuatSO4-Hybrid-25M` (`25.73M`) beats `RoPE-Transformer-25M` (`26.75M`) on **every tool-use metric** (`100.0%` vs `96.67%` valid JSON, `95.56%` vs `92.22%` grounded answer, `92.73%` vs `85.45%` Chinese, `73.33%` vs `53.33%` multi-gate `qsv_simulate`) while holding `-34.1%` lower $T=2048$ PPL (`48.02` vs `72.84`).
   - Released **`QuatSO4-QuantumAgent-25M`** (`98.3M` base + `1,600`-step SFT) achieves **`99.44%` valid JSON, `98.33%` exact args, `97.78%` grounded answer (`99.20%` EN, `94.55%` ZH)** — hitting **`100.0%`** on 5 of 6 tools (`qec513_verify`, `a5_word_reduce`, `so4_group_eval`, `clifford_t_bloch`, `matchgate_lightcone`) and `86.67%` on `qsv_simulate`, with `CPTP max_bloch_norm = 0.9980 <= 1.0`, `scalar_leak = 8.10e-8`, `causal_leak = 0.0`.
3. **Real-Time Online Lie-Group `Q-EvoEngine` on Unseen 7th Tool (`pauli_commutator`)**:
   - Freezing base weights and adapting only `0.669%` (`172,032`) `so(4)` tangent parameters with disjoint anchor-orthogonal regularization + atomic rollback cuts unseen-tool loss **`51.3×`** (`3.6361 -> 0.0709`), raises held-out accuracy `0.0% -> 68.75%`, accepts `18` / rolls back `6` steps, and holds **`0/24 (0.0%)` anchor violations** (`WT PPL 30.45 -> 32.34`), whereas unverified full-weight online SGD incurs **`24/24 (100.0%)` violations** and `+30.0%` forgetting (`PPL 39.57`).
4. **Full Verification & Live HF Hub Round-Trip**:
   - `57/57` unit tests pass (`tests/test_hf_agent.py` adds 8 HF/cache/CPTP/tool/online-evo tests); `15/15` Lean 4.36.0 theorems; verified live public `AutoModelForCausalLM.from_pretrained("makai891124/QuatSO4-QuantumAgent-25M", trust_remote_code=True)` download and 3-qubit GHZ tool execution (`verified=True`).

---

## Phase-III: Local Quantum-Advantage Certification & Quantum-Coupled Strong AI Self-Evolution Engine (`v3.0.0`)

📄 **Phase-III Monograph (Chinese):** [`report/phase3_report.pdf`](report/phase3_report.pdf) ·
[TeX](report/phase3_report.tex) ·
[Lean 4.36.0 Phase-III Proofs](formal/QAgentVerify.lean) ·
[Axiom Audit Log](formal/qagent_verification.txt) ·
[Core AI & Quantum Engine `qagent/`](qagent/)

Phase-III bridges local quantum-advantage/utility verification directly into a **Quantum-Coupled Strong AI & Verifier-Gated Real-Time Self-Evolution Engine (`Q-EvoEngine`)**, fusing 2025–2026 frontier research (`Icosian SO(4)`, `CPTP-SSM`, `DeltaProduct`, `Doped Clifford Sampling`, `PADO-Pauli`, `Darwin Gödel Machine` / `AlphaEvolve` / `TTT-Discover`) with the author's full ecosystem (`quat-qec-sim`, `DAS-AGI`, `H2Q-Transformer`, `HyperSSM`) while eliminating all historical prototype pitfalls via zero-trust automated integrity audits:

1. **Lean 4.36.0 Formal Certification (`formal/QAgentVerify.lean`, 0 `sorry`, 0 `native_decide`, `-DwarningAsError=true`)**:
   15 pure-core kernel-checked theorems certifying exact $SO(4) \cong (S^3 \times S^3)/\mathbb{Z}_2$ unit-norm preservation across arbitrary horizon $T$, segmented parallel-scan associativity (`qcuda/qscan_kernels.cu`), exact analytical reverse-mode adjoint gradient identities ($\partial \mathcal{L}/\partial q_L, \partial \mathcal{L}/\partial q_R$), $SO(3)$ sandwich Bloch-scalar invariance, $4\pi$ Dirac spinor double cover, $Cl(2d)$ Matchgate Givens orthogonality, abelian $U(1)$ order-blindness vs non-abelian $SO(4)$ order separation, and inductive **zero-hallucination** + **monotonicity** theorems for `Q-EvoEngine`.
2. **Upgraded Fused `sm_89` CUDA v2 Extension (`qcuda/qscan_kernels.cu`, `qcuda/qsv_kernels.cu`)**:
   - Adds `quat_2q_rzz_fused`, `batched_quat_1q`, `batched_quat_rzz` (verified to `<= 1.1e-16` vs `QuatSV`) and 3-phase segmented parallel `so4_scan` (forward + exact analytical backward) + Taylor-stabilized `qexp` (passing `fp64` finite-difference `torch.autograd.gradcheck`, including `w=(0,0,0)`).
   - **Q11A Speedup**: Fused `sm_89` `so4_scan` executes `B=32, K=16, T=4096` fwd+bwd in **`2.377 ms`** (**`882.1 M-quat/s`**, **`170.5×`** faster than PyTorch parallel scan; **`2,935.2×`** vs sequential at `T=256`).
3. **Q10 Local Quantum-Advantage & Complexity Boundary Suite (`exp_q10_advantage.py`)**:
   - **10A 2D Grid RCS**: Single-GPU `n=28 fp64` in `4.831 s` at **`526.4 GB/s`** (`78.3%` peak DRAM BW, `PT=2.0219`, `XEB=1.0219`, `norm_err=1.89e-15`); `n=30 fp32` (`2^30` states) in `17.618 s` (`XEB=1.1123`).
   - **10B 2026 Doped Clifford Sampling (DCS)**: `n=16` exact matches `QuatSV` to `10^-18..10^-17` as $T$-doping ($N_T=0\to 24$) explodes Pauli terms `1 -> 612` and operator magic $M_2: 0.00 \to 7.18$ bits; `n=64` truncated (`w<=6`) exhibits sharp transition from `0.00%` ($N_T=0$) to `74.2%` relative discarded weight.
   - **10C `[[5,1,3]]` QEC CPTP Channel**: Cross-checked vs `quat-qec-sim` (`Tr(PTM)` max diff `8.882e-16`, `TP_err <= 1.1e-15`), achieving **`16,523.58×`** coherent error suppression at $\epsilon=0.005$ rad.
   - **10D 1,024-Qubit `SO(2048)` Isotropic Matchgate Lightcone**: Verified to `1.654e-14` vs `QuatSV` at `n=12`; 1,024Q quench `T=50` runs in **`74.2 ms`** (`orth_err=9.33e-15`) with linear Lieb–Robinson causal cone `{0:0, 5:6, 15:16, 30:30, 50:48}`.
   - **10E MPS Wall & 10F `DiffPauliPropLayer`**: Maps `n=14` depth-12 entanglement wall ($S_{\text{mid}}=4.398$b, `6,800×` slowdown to reach $\chi=64$) and achieves **`4,269`** (`n=8`) to **`2,282`** (`n=16`) batched GPU fwd+bwd circuits/s (`kept_L2=1.0000`).
4. **Q11 Parameter-Matched 6-Architecture $\mathsf{NC}^1$ / $SO(3)$ / Clifford+T Ablations (`exp_q11_ablation_nc1.py`, 3 seeds)**:
   - Baselines are given **25%–80% more parameters** and all models pass full causal receptive-field & zero-dead-branch audits.
   - **$A_5 \cong 2I/\{\pm 1\}$ (`T_train=32 -> 32× OOD T=1024`)**: `QuatSO4-QuantumAgent` (`53.2k` params) achieves **`100.0% ± 0.0%`** (and `QuatSU2-SSM` `41.7k` gets `99.05%`), whereas `RoPE-Transformer` (`1.71%`), `Diag-SSM` (`1.54%`), `Complex-U1-SSM` (`1.77%`), and `DeltaProduct-SSM` (`2.66%`) all collapse to chance (`1.67%`).
   - **Continuous $SO(3) + 4\pi$ Dirac Spinor & Clifford+T (`T=512`, `16×` OOD)**: `QuatSU2`/`QuatSO4` hold **`100.0%`** $4\pi$ spinor sign accuracy (`29.5°–29.9°` vs `89°` random baselines) and **`0.9943–1.0000`** quantum state fidelity (vs `0.50–0.56` baselines).
5. **Q12 Verifier-Gated Real-Time Self-Evolution (`exp_q12_evolution.py`)**:
   - **12A Real-Time `[[5,1,3]]` QEC Coherent Drift**: Under identical interference loss across 4 non-stationary drift regimes, `Q-EvoEngine` suppresses logical infidelity **`41.7×`** (`2.22e-2 -> 5.32e-4`), preserves anchor retention **`+0.9829`** and $S^3$ norm (`6.92e-8`) with **`0.0%` violation rate** (`259.5 ms`), whereas unverified `Naive SGD` and `Unverified Lie-TTT` both suffer **`100.0%` violation rates**.
   - **12B Autonomous 4-Qubit Magic W-State Circuit Discovery**: Exposes genuine **reward hacking** in unverified evolution (`57.1%` illegal archive commits, `all_best_verified=False`), while `Q-EvoEngine` maintains **`0.0%` illegal commits**, `100%` monotonicity, and breaks the 4-qubit separable-state ceiling (`27/64 = 0.4219`) to **`0.6347 ± 0.1029`** (vs matched Random Search `0.4498 ± 0.0093`).
6. **Q13 Real 538 MB WikiText-103 Lossless UTF-8 Byte-Level LM Ablation (`exp_q13_wikitext_lm.py`)**:
   - With the **fewest parameters (`846k`, `-15.1%` vs baselines)**, `QuatSO4-QuantumAgent` achieves the **#1 valid/test BPB (`2.1347 / 2.1749`)** vs `RoPE-Transformer` (`2.3247`), `DeltaProduct-SSM` (`2.2165`, `12.3×` slower & `3.55×` more VRAM), and `Diag-SSM` (`2.1874`), while keeping its active CPTP quantum channel strictly physical (`max_bloch_norm = 0.9984 <= 1.0`). `Hybrid-QuatSO4+Attn` (`861k` params) leads `T=512` inference throughput at **`1,222,643 tok/s`** (`test_BPB = 2.1847`).

---

## Phase-II: Formal Verification, 3D/4D Topological Obstructions, Roofline CUDA & 127-Qubit Utility Dynamics

📄 **Phase-II standalone report (Chinese):** [`report/phase2_report.pdf`](report/phase2_report.pdf) ·
[Unified report §12](report/sec12_phase2.tex) ·
[Interactive 3D HTML viewer](results/topo3d_viewer.html) ·
[Lean 4 quaternion physics proofs](formal/QuatPhysics.lean)

Phase-II resolves the open problems from Volume I, hardens edge cases, formalizes the core
algebraic/topological identities in Lean 4, builds a 3D/4D spatial topological obstruction suite,
and scales local verification to hardware-roofline `n = 30` exact state vectors and `n = 127`
Heavy-Hex Pauli backpropagation:

1. **Lean 4.36.0 Formal Verification (`formal/QuatPhysics.lean`, 0 `sorry`, 0 `native_decide`)**:
   16 kernel-checked theorems in pure Lean core (`import Init`), proving Euler's four-square norm
   multiplicativity, Hamilton associativity, Lie–Poisson `[B, s] = 2(B × s)`, Hopf fibration
   `S^3 -> S^2` norm and right-`U(1)_k` gauge invariance, `(M_2(H), H)` bimodule commutativity,
   all 15 Dirac `Cl(1, 3)` / `I_5^2 = -I` relations, and the **Chiral Weyl `SU(2)_L` Obstruction
   Theorem** (`chirality(X · j) = -chirality(X) · j`: right multiplication by `j, k` swaps chiral
   sectors, requiring spinor column doubling for electroweak `SU(2)_L`).
2. **Q2 FHK Table 8 Resolution & Gauge-Covariant Quaternion APE Smearing (`exp_q2_supplement.py`)**:
   Asymmetric finite-temperature `N_τ × L_s³` (`L_s` up to 24) GPU heatbath+OR shows `N_τ = 3`
   plaquettes converge back toward the zero-`T` value `0.56121` as `L_s -> 24` (`0.56204(25)`),
   consistent with a continuous 3D-Ising deconfinement transition (`Δ<P> ∝ N_τ^-4`). Gauge-covariant
   Quaternion APE smearing (`q / |q|` radial `S^3` projection) suppresses UV Coulomb contamination
   to extract asymptotic string tension `√σ a` matching FHK Table 3, while hybrid Creutz+KP sampling
   eliminates pure KP's `O(a^{3/2})` strong-coupling stall (`>350×` speedup at `β = 0.10`).
3. **Q7: 3D/4D Quaternion Spatial Operators & Topological Obstructions (`exp_q7_topo3d.py`)**:
   - **7A (`π_1(SO(3)) = Z_2` Dirac Belt)**: Concentric 3D shell relaxation locks `2π` and `6π`
     rotations at the `2π² ≈ 19.74` topological barrier while `4π` and `8π` untwist smoothly over
     `S^3` to `E -> 0`.
   - **7B (3D Stereographic Hopf Fibration)**: Pairwise Gauss linking integral of distinct Bloch
     phase fibers gives `|Link| = 1.0000` (`err <= 8.3e-5` vs `0.0` unlinked control) and FHS
     lattice Berry Chern number `c_1 = +1.000000`.
   - **7C (3D Biaxial Nematic `Q_8` Vortex Braiding)**: Reconstructs spinor frames purely from a
     single-valued smooth 3D tensor field `Q(x)` around two disclination rings; orthogonal `π`-rings
     yield Pochhammer commutator holonomy `q_w = -1.000000` (Poénaru–Toulouse topological rung
     obstruction) vs `+1.000000` for coaxial abelian rings.
   - **7D (4D BPST Instanton & Chiral Zero Mode)**: Luscher/Laursen gauge-patched quaternion
     instantons (`Q_top = ±0.858`, pure-gauge control `-3.2e-34`) exhibit exact integer
     Atiyah–Singer spectral index jumps `Δn_- = ∓1` in the `6^4` (`10,368 × 10,368`) Hermitian
     Wilson–Dirac operator `H_W(m_0)`.
4. **Q4 Roofline CUDA Kernel (`qcuda/`) & SIMD `FastTableau` (`exp_q4_accel.py`)**:
   In-place register butterfly `quat_2q_cz_fused` achieves **`28×` speedup** (`521.5 GB/s` = `77.6%`
   of RTX 4070 Ti SUPER's `672 GB/s` peak DRAM bandwidth), pushing single-GPU exact state-vector
   simulation to **`n = 28, 29` (`fp64`, 8 GiB)** and **`n = 30` (`fp32`, `2^30 > 10^9` states,
   8 GiB)**, certified by `n = 28` mirror-circuit inversion (`1 - p(0^28) = 1.55e-15`) and 2D `4×7`
   Porter–Thomas convergence (`2.0011`). Word-packed `uint64` `FastTableau` computes the exact
   `n = 4096` (`0.19 s`) and `n = 8192` (`0.91 s` rank) half-chain stabilizer entropies.
5. **Q8 & Q9: 127-Qubit Heavy-Hex Pauli Propagation & Theoretical Extensions (`exp_q8_utility.py`, `exp_q9_extensions.py`)**:
   - **127-Qubit IBM Eagle Heavy-Hex (`144` edges, girth `12`)**: 256-bit symplectic
     `QuatPauliProp` certified to `5.44e-15` against `QuatSV(20)` and to `1.55e-13` against
     `FastTableau(127)` on 60-layer scrambling Clifford circuits, mapping the 30-layer non-Clifford
     Kicked-Ising phase diagram with explicit Parseval `kept_L2` and `discarded_L2` budgets.
   - **4th-Order Yoshida Lie–Poisson + Quaternionic dTWA**: Cuts `Δt = 0.01` splitting error by
     `3,925×` and reduces post-quench `m_z` and connected `C_zz` errors by `2.7×–5.3×` across
     coordinations `z ∈ {2, 4, 6, 8, 15}`.
   - **`O(n^3)` Schur–Weyl Open Lindblad Solver**: Certified to `4.4e-16` vs exact `4^6` density
     matrix under `J^2`-breaking local dissipation, scaling `n = 48` (`4^48 ≈ 7.9e28 -> 20,825`)
     to `0.83 s`.
   - **Finite Quaternion Subgroup `TC^0 -> NC^1` Transition**: Proves and demonstrates via GPU
     `parallel_quat_scan` that solvable subgroups up to single-qubit Clifford `2O` collapse at
     derived depth `<= 4`, whereas perfect `2I ≅ SL(2, 5)` evaluates 32-input Barrington Boolean
     AND trees cleanly.

---

## Key results / 主要结论

| | Question | Result |
|---|---|---|
| **Q1** | Can QFT objects be written in `M_n(H)`? | Yes, term by term: 15 Clifford algebras, Dirac/Weyl/Maxwell, Lorentz group, lattice Wilson–Dirac, Higgs doublet — residuals ≤ 3.6e-14, all negative controls fail as expected. It is a **faithful encoding**, natural only for pseudoreal representations (SU(2), half-integer spin, T² = −1). QCD colour is complex; many-body tensor products need one shared global complex structure *J*. |
| **Q2** | Does it work for a non-trivial interacting QFT? | 4-D SU(2) Yang–Mills with unit-quaternion links (Kennedy–Pendleton heat bath + overrelaxation, GPU). Plaquette within 0.33 % of strong coupling, ≤ 0.05 % of weak coupling (β ≥ 3.5), ≤ 0.06 % of Fingberg–Heller–Karsch (FHK) Table 8 for β ≥ 2.37; 12⁴/16⁴, hot start and fp32 agree. **Open problem:** three FHK points (β_c for N_τ = 4, 3, 2) lie 0.13 %, 1.3 %, 2.0 % above our zero-T values; an independent complex-matrix Metropolis code reproduces our numbers. The deviation tracks N_τ and is partly explained by finite-temperature lattices (N_τ = 4 matches FHK at +1σ), N_τ = 3 remains unexplained. Reported transparently, no data adjusted. |
| **Q3** | Geometric algebra as a solver | Transverse-field Ising chain via `Cl(2N)` Majorana covariance up to N = 2048 (Hilbert dimension 2²⁰⁴⁸) in 11 s; central charge c = 0.50001, consistent with quaternion state-vector Lanczos (N ≤ 20) and the exact solution. |
| **Q4** | Does "symmetry folding" control exponential growth? | Different restricted structures work: Gaussian covariance and stabilizer tableaux (n = 4096), or dynamics inside a permutation-symmetric sector. Small DLA alone is not a universal simulation criterion; initialization and the chosen observables matter. Adding nearest-neighbour ZZ terms to the tested Gaussian generator set gives DLA dimension 510 at n = 5; the tested quaternion-symmetric set gives 528 vs 1023 — **about a factor of 2 in dimension, still exponential**. The sampled Clifford+T Pauli expansion grows as 2^{αt}, α ≈ 0.45–0.48, not a lower bound on every simulator. Exact random circuits to n = 26 reproduce Page entropy and Porter–Thomas. Volume-law entanglement alone is *not* the hardness criterion. |
| **Q5** | Does a "self cross-product" suppress long-range entanglement? | `ṡ = bs − sb = 2 b × s` is exactly the zero-entanglement mean-field flow. Error ∝ n^−1.03 for all-to-all models (5.6e-5 at n = 4096), but it fails at t ≈ 1 for 1-D chaotic chains. MPS truncation of random circuits follows F ≈ f_χ^{N_gate}. Folded models run 10⁵ steps with no energy drift. Suppressing entanglement costs fidelity to the true dynamics — what survives is precisely the classical limit. |
| **Q6** | Does classical particle physics emerge? | Yes, as a limit, in a fully closed system: Ehrenfest time (∝ ln j chaotic, ∝ j^0.52 regular, up to j = 2048); self-environment decoherence and a quantum-Darwinism plateau I = ln 2; Zitterbewegung of `M_2(H)` Dirac wave packets vanishing as 1/m². |

**Bottom line.** The tested quaternion-matrix dictionaries are faithful encodings, not a new
theory or a proof of equivalence for every QFT. **There is no single tensor-to-direct-sum
functor established here.** Gaussian and stabilizer simulation use compact update rules;
Dicke simulation restricts to an invariant symmetric sector; mean field is generally an
approximation. Each method requires appropriate initial states, dynamics and efficiently
readable observables. These are examples, not an exhaustive classification of efficient
simulation. The random circuits studied here do not preserve those exact restrictions;
their full-state simulation costs ∝ 2ⁿ. This is compatible with quantum-advantage experiments,
not a lower bound against all classical algorithms.

**结论（中文）**：已检验的四元数字典是忠实编码，不是新理论，也没有证明所有 QFT 的普遍等价。本报告**没有建立把张量积统一变成直和的函子**。Gaussian/稳定子使用紧凑更新，Dicke 使用不变对称扇区，平均场通常是近似；必须分别说明初态、门集与读出条件。这些是已验证实例，不是高效模拟方法的穷尽分类。“自交叉乘积”平均场压住纠缠的代价是偏离真实动力学。所测随机线路的完整态矢法仍有指数代价，与量子优越性实验相容，但不构成所有经典算法的下界。FHK 表 8 三点偏差仍作为开放问题保留。

### Correction: Dicke composition / 更正：Dicke 复合规则

For `K_n = Sym^n(C²)`, combining two separately symmetric blocks gives `K_n ⊗ K_m`,
of dimension `(n+1)(m+1)`. Clebsch–Gordan decomposition gives
`K_n ⊗ K_m ≅ K_(n+m) ⊕ K_(n+m-2) ⊕ ... ⊕ K_|n-m|`.
The globally symmetric sector `K_(n+m)` has dimension `n+m+1`, **not**
`dim(K_n ⊕ K_m) = n+m+2`. Selecting the highest-spin sector is a projection, not an
invertible tensor-to-direct-sum rule. For two spins it discards the singlet, and `|01⟩`
has projection probability 1/2. A local Z on `|D₂¹⟩` leaves the symmetric sector completely.

归一化 Dicke 分块嵌入的系数为
`sqrt(C(n,a) C(m,b) / C(n+m,a+b))`。它满足 `V†V = I`，但 `VV†` 只是投影。
Q5/Q6 的集体动力学保持全对称扇区，且初态位于其中，所以原有降维实验仍有效；
任意初态或局部门不满足这一保证。原版 §10、摘要与 README 的“统一指数函子”
结论已撤回。更正不改变 Q2–Q6 原始数据。

Reproduce the new checks with `python exp_q1_dict.py` (section `K_dicke_composition` in
`results/q1_dict.json`) or the tests below. They compare the split isometry with an independent
computational-basis construction, check lost sectors, and verify collective-Hamiltonian
evolution inside the symmetric subspace.

---

## Repository layout / 文件

| File | Purpose |
|---|---|
| `qsv.py` | Quaternion state-vector engine: n qubits stored as a real tensor `(2,)^n × 2`, one shared complex structure *J*; single-qubit gates are unit quaternions. Taken from quat-qec-sim (only a `cuda_sync` helper added). fp64/fp32, CPU or CUDA. |
| `quat_prims.py` | Quaternion multiply / exp / associative scan (torch), used for Q2 link products. |
| `qmat.py` | `M_n(H)` matrices: left/right regular representations, products, conjugate transpose, complex adjoint χ, `Cl(p,q)` generator search and relation residuals. |
| `exp_q1_dict.py` | Q1: Clifford periodic table, Dirac/Maxwell/Wilson–Dirac/Lorentz, Spin(4)/Higgs, Frobenius–Schur indicators, random-matrix threefold way, realification, ZX calculus, Dicke composition/projection checks. |
| `exp_q2_lgt.py` | Q2: 4-D SU(2) lattice gauge theory, unit-quaternion links. Options: `--shard k/K`, `--merge`, `--quick` (20+40 sweeps smoke test, a few minutes). **Requires CUDA.** |
| `exp_q2_indep.py` | Q2 independent cross-check: numpy complex 2×2 matrices, CPU Metropolis, no shared code. Options: `--L`, `--Nt`, `--betas`, `--therm`, `--meas`. |
| `exp_q3_ising.py` | Q3: transverse-field Ising — quaternion Lanczos and `Cl(2N)` Majorana covariance. |
| `exp_q4_fold.py` | Q4: matchgate/Gaussian, DLA closure, stabilizer tableau, Clifford+T Pauli paths, random circuits. |
| `exp_q4f_depth.py` | Q4 supplement: collision probability vs depth → Porter–Thomas. |
| `exp_q5_trunc.py` | Q5: self cross-product (mean field), all-to-all Dicke, MPS truncation, long-run stability. Option `--sections ABCD`. |
| `exp_q6_emerge.py` | Q6: kicked top Ehrenfest time, closed-system decoherence & quantum Darwinism, `M_2(H)` Dirac packets. |
| `make_figs.py` | Builds all figures from `results/*.json` into `results/fig/` and `report/fig/`. |
| `tests/test_qft.py` | 13 regression tests, including Dicke composition, information loss and invariant-sector evolution. |
| `qcuda/` | Fused in-place CUDA C++ extension (`quat_1q`, `quat_cphase`, `quat_2q_cz_fused`) reaching `77.6%` peak GPU DRAM bandwidth. |
| `fast_tableau.py` | Column-packed `uint64` SIMD CHP stabilizer tableau + packed GF(2) rank & destabilizer Pauli expectation up to `n = 8192`. |
| `quat_pauli_prop.py` | 256-bit symplectic Quaternion-Rotor Sparse Pauli Backpropagation engine (`n <= 128`) with exact Parseval truncation accounting. |
| `exp_q2_supplement.py` | Q2 supplement: asymmetric `N_τ × L_s³` FHK scan, Quaternion APE smearing string tension, hybrid Creutz+KP hardening. |
| `exp_q4_accel.py` | Q4 roofline benchmark (`28×` speedup), exact `n = 28..30` state-vector RCS + mirror check, `n = 8192` stabilizer entropy. |
| `exp_q7_topo3d.py` | Q7 3D/4D topological obstruction suite + standalone interactive 3D viewer `results/topo3d_viewer.html`. |
| `exp_q8_utility.py` | Q8 127-qubit Heavy-Hex Kicked-Ising & 60-layer Clifford multi-anchor verification. |
| `exp_q9_extensions.py` | Q9 Yoshida-4 Lie–Poisson, Quaternionic dTWA, `O(n^3)` Schur–Weyl open Lindblad, `2O` vs `2I` Barrington scan. |
| `make_phase2_figs.py` | Generates Phase-II publication PDF figures (`fig_q2_supp.pdf`, `fig_q4_accel.pdf`, `fig_q7_topo3d.pdf`, `fig_q8_q9.pdf`). |
| `formal/QuatPhysics.lean` | 16 pure-Lean-4.36.0 formal theorems (Euler 4-square, Hopf `U(1)`, Dirac `M_2(H)`, chiral Weyl obstruction, `Q_8`). |
| `tests/test_phase2.py` | 13 Phase-II verification and static Lean audit tests (full suite: 33 tests across `tests/`). |
| `qagent/` | Phase-III Quantum-Coupled Strong AI & Real-Time Self-Evolution package (`operators.py`, `models.py`, `quantum_advantage.py`, `evo_engine.py`). |
| `qcuda/qscan_kernels.cu` | Fused `sm_89` segmented parallel `so4_scan` (forward + exact analytical backward) and Taylor-stabilized `qexp` CUDA kernels (`170.5×` speedup at `T=4096`). |
| `formal/QAgentVerify.lean` | 15 pure-core Lean 4.36.0 formal theorems certifying `SO(4)` scan norm conservation, associativity, CUDA adjoints, `4π` double cover, Matchgate Givens, non-abelian separation, and verified archive evolution. |
| `exp_q10_advantage.py` | Q10: 2D Grid RCS (`n=28..30`), 2026 Doped Clifford Sampling, `[[5,1,3]]` QEC CPTP, 1,024Q isotropic `SO(2048)` lightcone, Adaptive MPS wall, GPU `DiffPauliProp`. |
| `exp_q11_ablation_nc1.py` | Q11: CUDA `so4_scan` speedup + 6-model parameter-matched 3-seed ablations on $A_5$ ($\mathsf{NC}^1$, `T=1024`), $SO(3)+4\pi$ spinor (`T=512`), and Clifford+T (`T=512`). |
| `exp_q12_evolution.py` | Q12: 4-way real-time `[[5,1,3]]` QEC drift control + autonomous 4-qubit Magic W-state circuit discovery (verified vs unverified reward-hacking ablation). |
| `exp_q13_wikitext_lm.py` | Q13: Real 538 MB WikiText-103 lossless UTF-8 byte-level LM ablation across 5 parameter-matched architectures (with automatic local fallback corpus). |
| `make_phase3_figs.py` | Generates Phase-III publication PDF figures (`fig_p3_1..4.pdf`) into `results/fig/` and `report/fig/`. |
| `tests/test_qagent.py` | 16 Phase-III verification, gradcheck, zero-trust audit, and Lean static check tests. |
| `hf_release/QuatSO4-QuantumAgent-25M/` | Self-contained Hugging Face package (`configuration_quat_so4.py`, `modeling_quat_so4.py`, `qagent_tools.py`, `agent_cli.py`, lossless BPE-8192 tokenizer, config & HF Model Card; 103 MB `model.safetensors` hosted on HF Hub). |
| `qagent/build_tokenizer.py`, `qagent/build_sft_corpus.py` | Lossless EN+ZH Byte-BPE-8192 trainer, WikiText-103 binary shard builder, and 24,000 live-verified zero-overlap bilingual SFT dialogue generator. |
| `exp_q14_agent_pretrain.py` | Q14: 25M 3-way from-scratch WikiText-103 pretraining ablation (`RoPE` vs `QuatSO4-Pure` vs `QuatSO4-Hybrid`), 98.3M flagship base, and $T=512\to 2048$ zero-shot length extrapolation. |
| `exp_q15_agent_sft_and_eval.py` | Q15: Controlled Stage-2 SFT ablation, HF flagship export, 180-prompt 5-axis bilingual tool evaluation, and 24-step online `Q-EvoEngine` unseen-tool benchmark. |
| `make_phase4_figs.py`, `publish_to_hf.py` | Phase-IV PDF figure generator (`fig_p4_1..2.pdf`) and Hugging Face Hub upload + live public round-trip verifier. |
| `tests/test_hf_agent.py` | 8 Phase-IV unit tests (full suite: **57 tests** across `tests/`). |
| `results/` | All JSON data and logs used by the report (Q2 has per-shard logs `q2_log_s0..s3.txt`). |
| `report/` | LaTeX sources, figures and the compiled `report.pdf`. |

## Reproduce / 复现

Requirements: Python ≥ 3.10, `pip install -r requirements.txt`. A CUDA GPU is required for
`exp_q2_lgt.py`. Q3–Q6 use the quaternion engine `qsv.py`, which runs on CUDA when available
and otherwise on CPU (slower); Q1 and `exp_q2_indep.py` are CPU-only.

| Command | Time on the reference machine (RTX 4070 Ti SUPER) |
|---|---|
| `python -m unittest discover -s tests -v` | ~53 s (**57 tests** across Q1–Q15, Fröberg, CUDA v2, 3D topology, `qagent`, HF `QuatSO4ForCausalLM`, & Lean static audits) |
| `python qagent/build_tokenizer.py && python qagent/build_sft_corpus.py` | ~95 s (trains lossless BPE-8192, tokenizes WikiText-103, generates 24,000 live-verified SFT dialogues) |
| `python exp_q14_agent_pretrain.py` | ~2,017 s GPU (3-way 32.8M ablation + 98.3M flagship base + $T=512..2048$ extrapolation) |
| `python exp_q15_agent_sft_and_eval.py` | ~2,400 s GPU (3-way SFT + HF export + 180-prompt 5-axis eval + 24-step online `Q-EvoEngine`) |
| `python make_phase4_figs.py` | ~2 s (writes `results/fig/fig_p4_*.pdf` & copies to `report/fig/`) |
| `cd report && tectonic -X compile phase4_agent_report.tex` | ~10 s (builds `report/phase4_agent_report.pdf`) |
| `python publish_to_hf.py` | ~45 s (publishes `makai891124/QuatSO4-QuantumAgent-25M` & verifies live HF round-trip) |
| `cd formal && lean -DwarningAsError=true QAgentVerify.lean` | ~22 s (15 Phase-III formal theorems, 0 `sorry`, 0 `native_decide`) |
| `python exp_q10_advantage.py` | 47 s GPU (2D RCS `n=28..30`, DCS, `[[5,1,3]]` QEC, 1024Q lightcone, MPS wall, `DiffPauliProp`) |
| `python exp_q11_ablation_nc1.py` | ~680 s GPU (CUDA `so4_scan` bench + 6-model × 3-seed $A_5$ / $SO(3)+4\pi$ / Clifford+T ablations) |
| `python exp_q12_evolution.py` | 28 s GPU (4-way real-time `[[5,1,3]]` QEC drift + 200-gen 4Q Magic W-state circuit discovery) |
| `python exp_q13_wikitext_lm.py` | ~292 s GPU (5-model parameter-matched real WikiText-103 lossless UTF-8 byte-LM ablation) |
| `python make_phase3_figs.py` | ~3 s (writes `results/fig/fig_p3_*.pdf` & copies to `report/fig/`) |
| `cd report && tectonic -X compile phase3_report.tex` | ~10 s (builds `report/phase3_report.pdf`) |
| `python exp_q1_dict.py` | 38 s (includes signed sourced Maxwell & chiral Weyl `SU(2)_L` checks) |
| `python exp_q2_supplement.py` | ~380 s GPU (`N_τ × 24³` FHK scan + Quaternion APE string tension) |
| `python exp_q4_accel.py` | 96 s GPU (`n = 28..30` exact RCS + `n = 8192` `FastTableau`) |
| `python exp_q7_topo3d.py` | 77 s GPU (writes `results/q7_topo3d.json` + `results/topo3d_viewer.html`) |
| `python exp_q8_utility.py` | 32 s (`n = 127` Heavy-Hex Kicked-Ising + multi-anchor checks) |
| `python exp_q9_extensions.py` | 80 s GPU (Yoshida-4, Quaternionic dTWA, `n = 48` Schur–Weyl, `2I/2O` scan) |
| `python make_phase2_figs.py` | ~4 s |
| `cd formal && lean -DwarningAsError=true QuatPhysics.lean` | ~18 s |
| `cd report && tectonic -X compile phase2_report.tex` | ~15 s |
| `python exp_q2_lgt.py` | 8201 s GPU in total; or run `--shard 0/4` … `--shard 3/4` in parallel (~50 min wall) and then `--merge` |
| `python exp_q2_indep.py ...` (5 commands listed in its docstring) | 603 s CPU in total |
| `python exp_q3_ising.py` | 60 s |
| `python exp_q4_fold.py` | 612 s |
| `python exp_q4f_depth.py` | 26 s |
| `python exp_q5_trunc.py` | 2235 s (`--sections B` alone: 370 s) |
| `python exp_q6_emerge.py` | 172 s |
| `python make_figs.py` | ~5 s |
| `cd report && tectonic -X compile report.tex` | ~40 s |

All randomness comes from fixed seeds (`numpy.random.default_rng`, and `torch.Generator` for
Q2), written in each script's `main()`. Re-running a script overwrites its file in `results/`.
The report is typeset with XeLaTeX/xeCJK using the Windows fonts Microsoft YaHei and Segoe UI;
on other systems replace them in `report/report.tex` (lines 6–9), e.g. with Noto Sans CJK SC.

## What this is *not* / 适用边界

- Not a claim of a new physical theory or of beating quantum hardware: the quaternion form is an
  encoding, and the study finds no fold beyond the known efficiently-simulable classes.
- No noise models, no fitting to experimental device data: comparisons with published quantum
  experiments are made at the level of complexity classes and statistics (Page entropy,
  Porter–Thomas), as discussed in the report.
- Private local prototypes used during exploration are **not** included; only public components
  are referenced (see report §2).

## License / 许可

- Code: [MIT](LICENSE)
- Report and figures: [CC BY 4.0](LICENSE-REPORT.md)

Please cite via [`CITATION.cff`](CITATION.cff).
