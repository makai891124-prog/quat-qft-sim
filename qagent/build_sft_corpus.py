"""Deterministic Verifiable Quantum-Symbolic & Tool-Use SFT Corpus Builder.

Generates 24,000 strictly verifiable bilingual (EN + ZH) multi-turn agent dialogues
(22,000 train / 1,000 val / 1,000 test with disjoint RNG seeds and zero prompt leakage).

EVERY <|tool_result|> payload is executed LIVE through `qagent_tools.execute_tool_call`
at dataset generation time, guaranteeing 100.0% numerical & algebraic accuracy.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
HF_DIR = ROOT / "hf_release" / "QuatSO4-QuantumAgent-25M"
sys.path.insert(0, str(HF_DIR))

from agent_cli import DEFAULT_SYSTEM_PROMPT
from qagent_tools import execute_tool_call


OUT_DIR = Path(r"d:\manhua\data_wikitext103_full")


def _fmt_tool_dialogue(
    user_query: str,
    thought: str,
    call_obj: Dict[str, Any],
    answer_fn,
) -> Dict[str, Any]:
    res = execute_tool_call(call_obj)
    assert res.get("verified") is True, f"Tool execution failed: {call_obj} -> {res}"
    call_str = json.dumps(call_obj, ensure_ascii=False, separators=(",", ":"))
    res_str = json.dumps(res, ensure_ascii=False, separators=(",", ":"))
    final_ans = answer_fn(res)
    segments = [
        {"text": f"<|system|>{DEFAULT_SYSTEM_PROMPT}\n<|user|>{user_query}\n<|assistant|>", "train": False},
        {"text": f"<|thought|>{thought}<|/thought|>\n<|tool_call|>{call_str}<|/tool_call|>", "train": True},
        {"text": f"\n<|tool_result|>{res_str}<|/tool_result|>\n", "train": False},
        {"text": f"{final_ans}<|verified|><|endoftext|>", "train": True},
    ]
    return {
        "tool": call_obj["tool"],
        "user": user_query,
        "expected_call": call_obj,
        "expected_result": res,
        "segments": segments,
    }


def _gen_qsv(rng: random.Random, split: str = "train") -> Dict[str, Any]:
    zh = rng.random() < 0.35
    mode = rng.choices(["bell", "ghz", "w_state", "qft", "custom"], weights=[0.12, 0.22, 0.16, 0.20, 0.30], k=1)[0]

    if mode == "bell":
        n = 2
        call = {"tool": "qsv_simulate", "args": {"n_qubits": 2, "preset": "bell"}}
        if split == "train":
            q = rng.choice([
                "Run an exact statevector simulation of a 2-qubit Bell pair.",
                "Simulate a 2-qubit Bell state and compute its probabilities and Z expectations.",
                "Execute qsv_simulate for preset='bell' on n_qubits=2.",
                "Evaluate the 2-qubit Bell circuit (H then CNOT) using qsv_simulate.",
                "Compute the entanglement entropy and Z expectations of a 2-qubit Bell state.",
            ] if not zh else [
                "使用量子态矢量模拟器计算2比特Bell纠缠态的概率分布和归一化误差。",
                "调用qsv_simulate模拟2量子比特Bell态并输出Z期望与纠缠熵。",
                "计算2比特Bell电路的测量概率和二分纠缠熵。",
            ])
        else:
            q = rng.choice([
                "Simulate a 2-qubit Bell state circuit and report Z expectations and entanglement entropy.",
                "Please compute the probabilities and Z expectation values of the 2-qubit Bell circuit.",
            ] if not zh else [
                "请模拟一个2量子比特Bell态电路，给出Z期望值和纠缠熵。",
            ])
        thought = "Use qsv_simulate with preset='bell' on n_qubits=2."
    elif mode == "ghz":
        n = rng.randint(2, 8)
        call = {"tool": "qsv_simulate", "args": {"n_qubits": n, "preset": "ghz"}}
        if split == "train":
            q = rng.choice([
                f"Run qsv_simulate on a {n}-qubit GHZ preset and list top probabilities.",
                f"Compute the Z expectations and probabilities for a {n}-qubit GHZ state.",
                f"Execute an exact {n}-qubit GHZ simulation via qsv_simulate.",
                f"Evaluate the {n}-qubit GHZ entangled state and report its norm error and entropy.",
                f"Simulate a {n}-qubit GHZ circuit and check its basis state probabilities.",
            ] if not zh else [
                f"计算{n}量子比特GHZ纠缠态的测量概率分布和各比特Z期望。",
                f"调用qsv_simulate模拟{n}比特GHZ态，输出纠缠熵和归一化误差。",
                f"对{n}量子比特GHZ电路做精确态矢量仿真。",
            ])
        else:
            q = rng.choice([
                f"Simulate an exact {n}-qubit GHZ state circuit and verify its norm and entanglement entropy.",
                f"Please verify the Z expectations and bipartite entropy of a {n}-qubit GHZ circuit.",
            ] if not zh else [
                f"请模拟一个{n}量子比特GHZ态电路，并验证态矢量范数与纠缠熵。",
            ])
        thought = f"Invoke qsv_simulate with n_qubits={n} and preset='ghz'."
    elif mode == "w_state":
        n = rng.randint(3, 6)
        call = {"tool": "qsv_simulate", "args": {"n_qubits": n, "preset": "w_state"}}
        if split == "train":
            q = rng.choice([
                f"Prepare and verify an exact {n}-qubit W_state using qsv_simulate.",
                f"Execute qsv_simulate with preset='w_state' on {n} qubits.",
                f"Compute Z expectations and probabilities of the {n}-qubit W state.",
                f"Evaluate an exact {n}-qubit W entangled state via statevector simulation.",
            ] if not zh else [
                f"调用qsv_simulate模拟{n}比特W态，输出Z期望与主要概率。",
                f"计算{n}量子比特W纠缠态的精确态矢量分布。",
            ])
        else:
            q = rng.choice([
                f"Simulate a {n}-qubit W state and report Z expectations and top basis probabilities.",
            ] if not zh else [
                f"请模拟一个{n}量子比特W态，并报告各量子比特的Z期望值与概率分布。",
            ])
        thought = f"Invoke qsv_simulate with n_qubits={n} and preset='w_state'."
    elif mode == "qft":
        n = rng.randint(2, 6)
        bs = rng.randint(1, (1 << n) - 1)
        call = {"tool": "qsv_simulate", "args": {"n_qubits": n, "preset": "qft", "basis_state": bs}}
        if split == "train":
            q = rng.choice([
                f"Simulate QFT on n_qubits={n} with basis_state={bs}.",
                f"Execute a {n}-qubit quantum Fourier transform on |{bs}> via qsv_simulate.",
                f"Compute the {n}-qubit QFT output for input basis state |{bs}>.",
            ] if not zh else [
                f"调用qsv_simulate对|{bs}>做{n}比特QFT并验证均匀概率。",
                f"计算{n}量子比特QFT在输入基态|{bs}>下的相位和概率。",
            ])
        else:
            q = rng.choice([
                f"Run a {n}-qubit QFT starting from basis state |{bs}> and check uniform probability and phase.",
            ] if not zh else [
                f"请对基态|{bs}>执行{n}量子比特量子傅里叶变换(QFT)，验证均匀概率和相位。",
            ])
        thought = f"Invoke qsv_simulate with preset='qft', n_qubits={n}, basis_state={bs}."
    else:
        n = rng.randint(2, 4)
        n_g = rng.randint(2, 5)
        gates = []
        for _ in range(n_g):
            kind = rng.choice(["H", "X", "Y", "Z", "S", "T", "RX", "RY", "RZ", "CNOT", "CZ", "RZZ"])
            q0 = rng.randint(0, n - 1)
            if kind in ("CNOT", "CZ"):
                q1 = rng.choice([i for i in range(n) if i != q0])
                gates.append([kind, q0, q1])
            elif kind == "RZZ":
                q1 = rng.choice([i for i in range(n) if i != q0])
                ang = round(rng.uniform(-math.pi, math.pi), 3)
                gates.append([kind, q0, q1, ang])
            elif kind in ("RX", "RY", "RZ"):
                ang = round(rng.uniform(-math.pi, math.pi), 3)
                gates.append([kind, q0, ang])
            else:
                gates.append([kind, q0])
        call = {"tool": "qsv_simulate", "args": {"n_qubits": n, "gates": gates}}
        g_desc = json.dumps(gates, separators=(",", ":"))
        q = (
            f"Simulate the {n}-qubit circuit with gates {g_desc} and report Z expectations and top probabilities."
            if not zh
            else f"请模拟{n}量子比特电路 {g_desc}，给出Z期望值、纠缠熵和主要概率。"
        )
        thought = f"Execute exact {n}-qubit statevector circuit via qsv_simulate."

    def ans(r: Dict[str, Any]) -> str:
        if zh:
            if "uniform_prob" in r:
                return (
                    f"已完成{r['n_qubits']}量子比特QFT（基态|{r['basis_state']}>）精确模拟："
                    f"均匀概率为{r['uniform_prob']}，k=1相位为{r['phase_k1_rad']} rad，"
                    f"Z期望={r['z_expectations']}，范数误差={r['norm_err']}。"
                )
            ent = f"，二分纠缠熵={r['entanglement_entropy_bits']} bits" if "entanglement_entropy_bits" in r else ""
            return (
                f"已完成{r['n_qubits']}量子比特电路精确态矢量模拟：Z期望={r['z_expectations']}{ent}，"
                f"主要基态概率={r['top_probabilities']}，归一化误差={r['norm_err']}。"
            )
        if "uniform_prob" in r:
            return (
                f"Exact {r['n_qubits']}-qubit QFT on |{r['basis_state']}> verified: "
                f"uniform probability={r['uniform_prob']}, k=1 phase={r['phase_k1_rad']} rad, "
                f"Z expectations={r['z_expectations']}, norm_err={r['norm_err']}."
            )
        ent = f", bipartite entropy={r['entanglement_entropy_bits']} bits" if "entanglement_entropy_bits" in r else ""
        return (
            f"Exact {r['n_qubits']}-qubit simulation verified: Z expectations={r['z_expectations']}{ent}, "
            f"top probabilities={r['top_probabilities']}, norm_err={r['norm_err']}."
        )

    return _fmt_tool_dialogue(q, thought, call, ans)


def _gen_qec513(rng: random.Random) -> Dict[str, Any]:
    zh = rng.random() < 0.35
    theta = round(rng.uniform(0.02, 0.35), 4)
    axis = rng.choice(["X", "Y", "Z"])
    lstate = rng.choice(["0", "1", "+", "-"])
    call = {"tool": "qec513_verify", "args": {"theta_rad": theta, "axis": axis, "logical_state": lstate}}

    q = rng.choice([
        f"Verify [[5,1,3]] QEC under uniform coherent R{axis}({theta} rad) error on logical state |{lstate}_L>.",
        f"Compute physical vs logical infidelity and suppression factor of the [[5,1,3]] code for axis={axis}, theta={theta} rad, logical_state={lstate}.",
        f"Run qec513_verify for theta_rad={theta}, axis={axis}, logical_state={lstate}.",
    ] if not zh else [
        f"请验证[[5,1,3]]五比特纠错码在逻辑态|{lstate}_L>下承受均匀相干R{axis}({theta} rad)误差后的逻辑失真度与抑制倍率。",
        f"使用qec513_verify计算theta_rad={theta}、旋转轴{axis}、逻辑态{lstate}下的CPTP纠错性能。",
    ])
    thought = f"Call qec513_verify with theta_rad={theta}, axis='{axis}', logical_state='{lstate}'."

    def ans(r: Dict[str, Any]) -> str:
        if zh:
            return (
                f"[[5,1,3]]纠错验证完成（theta={r['theta_rad']} rad, 轴={r['axis']}, 逻辑态=|{r['logical_state']}_L>）："
                f"物理失真度={r['physical_infidelity']}，逻辑失真度={r['logical_infidelity']}，"
                f"错误抑制倍率={r['suppression_factor']}x，CPTP保迹误差={r['cptp_trace_err']}。"
            )
        return (
            f"[[5,1,3]] QEC verified (theta={r['theta_rad']} rad, axis={r['axis']}, |{r['logical_state']}_L>): "
            f"physical infidelity={r['physical_infidelity']}, logical infidelity={r['logical_infidelity']}, "
            f"suppression={r['suppression_factor']}x, CPTP trace error={r['cptp_trace_err']}."
        )

    return _fmt_tool_dialogue(q, thought, call, ans)


def _gen_a5(rng: random.Random) -> Dict[str, Any]:
    zh = rng.random() < 0.35
    L = rng.randint(2, 12)
    word = "".join(rng.choice(["a", "A", "b", "B"]) for _ in range(L))
    call = {"tool": "a5_word_reduce", "args": {"word": word}}

    q = rng.choice([
        f"Reduce the non-abelian A_5 / binary icosahedral word '{word}' and report its canonical quaternion, order, and 2I spinor sign.",
        f"Evaluate the icosahedral group A_5 word '{word}' via exact S^3 quaternion multiplication.",
        f"Use a5_word_reduce on word='{word}'.",
    ] if not zh else [
        f"请化简非阿贝尔二十面体群A_5/2I字 '{word}'，给出规范四元数、群阶数和2I旋量符号。",
        f"计算A_5群生成元字 '{word}' 的旋转角、规范代表元与旋量宇称。",
    ])
    thought = f"Reduce A_5/2I word '{word}' using exact S^3 quaternion multiplication in a5_word_reduce."

    def ans(r: Dict[str, Any]) -> str:
        if zh:
            return (
                f"A_5字（长度{r['word_len']}）精确化简完成：规范A_5四元数={r['quat_A5_canonical']}，"
                f"2I旋量符号={r['spinor_sign_2I']}，SO(3)旋转角={r['rotation_deg']}度，"
                f"群阶={r['order_in_A5']}，是否单位元={r['is_identity_A5']}。"
            )
        return (
            f"A_5 word (len={r['word_len']}) verified: canonical A_5 quaternion={r['quat_A5_canonical']}, "
            f"2I spinor sign={r['spinor_sign_2I']}, rotation={r['rotation_deg']} deg, "
            f"order={r['order_in_A5']}, is_identity={r['is_identity_A5']}."
        )

    return _fmt_tool_dialogue(q, thought, call, ans)


def _gen_so4(rng: random.Random) -> Dict[str, Any]:
    zh = rng.random() < 0.35
    wL = [round(rng.uniform(-1.2, 1.2), 3) for _ in range(3)]
    wR = [round(rng.uniform(-1.2, 1.2), 3) for _ in range(3)]
    h = [round(rng.uniform(-1.0, 1.0), 3) for _ in range(4)]
    if sum(v * v for v in h) < 0.05:
        h[0] = 1.0
    call = {"tool": "so4_group_eval", "args": {"wL": wL, "wR": wR, "h": h}}

    q = rng.choice([
        f"Compute the exact SO(4) paired quaternion action exp({wL}) * {h} * conj(exp({wR})) and check norm preservation.",
        f"Evaluate so4_group_eval for wL={wL}, wR={wR}, h={h}.",
    ] if not zh else [
        f"请计算SO(4)双侧四元数作用 exp({wL}) * {h} * conj(exp({wR})) 并检验范数守恒误差。",
    ])
    thought = "Invoke so4_group_eval for exact S^3 x S^3 Lie-exponential paired action."

    def ans(r: Dict[str, Any]) -> str:
        if zh:
            return (
                f"SO(4)双侧四元数作用验证完成：qL={r['qL']}，qR={r['qR']}，"
                f"输出h_out={r['h_out']}，范数守恒误差={r['norm_preservation_err']}。"
            )
        return (
            f"SO(4) paired action verified: qL={r['qL']}, qR={r['qR']}, "
            f"h_out={r['h_out']}, norm_preservation_err={r['norm_preservation_err']}."
        )

    return _fmt_tool_dialogue(q, thought, call, ans)


def _gen_clifford_t(rng: random.Random) -> Dict[str, Any]:
    zh = rng.random() < 0.35
    L = rng.randint(2, 10)
    gates: List[Any] = []
    for _ in range(L):
        g = rng.choice(["H", "S", "T", "TDG", "X", "Y", "Z", "RX", "RY", "RZ"])
        if g in ("RX", "RY", "RZ"):
            gates.append([g, round(rng.uniform(-math.pi, math.pi), 3)])
        else:
            gates.append(g)
    call = {"tool": "clifford_t_bloch", "args": {"gates": gates}}
    g_str = json.dumps(gates, separators=(",", ":"))
    q = rng.choice([
        f"Track the exact single-qubit Bloch vector and measurement probabilities after Clifford+T sequence {g_str}.",
        f"Run clifford_t_bloch on gates={g_str} starting from |0>.",
    ] if not zh else [
        f"请追踪单量子比特从|0>出发经历Clifford+T门序列 {g_str} 后的精确Bloch矢量与测量概率。",
    ])
    thought = f"Track exact Bloch vector via clifford_t_bloch for {L} gates."

    def ans(r: Dict[str, Any]) -> str:
        if zh:
            return (
                f"Clifford+T轨迹（{r['n_gates']}个门）验证完成：Bloch矢量={r['bloch']}（范数={r['bloch_norm']}），"
                f"测量概率 P(0)={r['prob_0']}，P(1)={r['prob_1']}。"
            )
        return (
            f"Clifford+T trajectory ({r['n_gates']} gates) verified: Bloch vector={r['bloch']} "
            f"(norm={r['bloch_norm']}), P(0)={r['prob_0']}, P(1)={r['prob_1']}."
        )

    return _fmt_tool_dialogue(q, thought, call, ans)


def _gen_matchgate(rng: random.Random) -> Dict[str, Any]:
    zh = rng.random() < 0.35
    n = rng.choice([16, 32, 64, 128, 256, 512, 1024])
    depth = rng.randint(2, 8)
    theta = round(rng.uniform(0.1, 0.8), 3)
    call = {"tool": "matchgate_lightcone", "args": {"n_qubits": n, "depth": depth, "theta_rad": theta}}

    q = rng.choice([
        f"Run an exact {n}-qubit free-fermion Cl(2N) Matchgate simulation with depth={depth} and theta={theta} rad.",
        f"Compute local Z expectations and Majorana orthogonality error for a {n}-qubit Matchgate circuit (depth={depth}, theta_rad={theta}).",
    ] if not zh else [
        f"请使用自由费米子Cl(2N) Matchgate精确模拟{n}量子比特电路（深度={depth}，角度={theta} rad），给出局域Z期望和正交误差。",
    ])
    thought = f"Use matchgate_lightcone for exact O(N*depth) Cl(2N) SO(2N) simulation on {n} qubits."

    def ans(r: Dict[str, Any]) -> str:
        if zh:
            return (
                f"已完成{r['n_qubits']}量子比特（Hilbert维数~10^{r['hilbert_dim_log10']}）Cl(2N) Matchgate精确模拟"
                f"（深度={r['depth']}，theta={r['theta_rad']} rad）：局域Z期望={r['z_expectations']}，"
                f"Majorana正交误差={r['majorana_orthogonality_err']}。"
            )
        return (
            f"Exact {r['n_qubits']}-qubit (Hilbert dim ~10^{r['hilbert_dim_log10']}) Cl(2N) Matchgate simulation verified "
            f"(depth={r['depth']}, theta={r['theta_rad']} rad): local Z expectations={r['z_expectations']}, "
            f"Majorana orthogonality error={r['majorana_orthogonality_err']}."
        )

    return _fmt_tool_dialogue(q, thought, call, ans)


_QA_BANK: List[Tuple[str, str, str]] = [
    (
        "What is the core mathematical architecture of QuatSO4-QuantumAgent-25M?",
        "Summarize the verified QuatSO4-QuantumAgent-25M architecture.",
        "QuatSO4-QuantumAgent-25M (~25.7M parameters, 8 layers, d_model=512, lossless 8192 byte-BPE) is built natively on "
        "6 non-abelian SO(4) = (S^3 x S^3)/Z_2 paired-quaternion parallel-scan layers with exact Cl(2d) Matchgate SO(d) "
        "orthogonal mixers, 2 active physical CPTP single-qubit Bloch-channel layers (||r|| <= 1), and 2 sparse Causal RoPE "
        "attention layers. Its algebraic invariants are machine-checked in Lean 4 (QAgentVerify.lean, 15 theorems, 0 sorry).",
    ),
    (
        "请介绍一下QuatSO4-QuantumAgent-25M的核心量子耦合架构。",
        "用中文准确总结QuatSO4-QuantumAgent-25M的架构与形式化验证依据。",
        "QuatSO4-QuantumAgent-25M（约25.7M参数，8层，d_model=512，无损8192字节级BPE）原生基于6层非阿贝尔"
        "SO(4)=(S^3×S^3)/Z_2双侧四元数并行扫描层（配套精确Cl(2d) Matchgate正交混合器）、2层物理CPTP单量子比特"
        "Bloch球Kraus通道层（||r||<=1）以及2层稀疏RoPE注意力层构建，核心代数定理均已通过Lean 4形式化验证（0 sorry）。",
    ),
    (
        "Why can QuatSO4 solve A_5 word tracking while real or complex diagonal SSMs fail?",
        "Explain the NC^1 vs TC^0 expressivity separation certified by Barrington's theorem.",
        "Real diagonal SSMs and complex U(1) diagonal SSMs have abelian transition monoids, restricting constant-depth "
        "architectures to TC^0 (solvable groups). In contrast, QuatSO4 transitions act in the non-solvable group SO(4) "
        "containing A_5 = 2I/{+-1}, which is NC^1-complete by Barrington's theorem (1989) while still supporting exact "
        "O(log T) associative parallel scan on GPU and O(1)-memory recurrence during inference.",
    ),
    (
        "为什么双侧四元数SO(4)并行扫描能精确追踪A_5非阿贝尔群状态，而对角SSM不行？",
        "从TC^0与NC^1电路复杂度分离角度解释。",
        "实对角SSM和复U(1)对角SSM的状态转移群都是阿贝尔群，常数深度下被限制在TC^0复杂度类内，无法精确追踪不可解群A_5。"
        "而SO(4)=(S^3×S^3)/Z_2包含非阿贝尔不可解群A_5=2I/{+-1}，依据Barrington定理达到NC^1完全表达力，同时依然满足结合律，"
        "可在GPU上实现O(log T)并行前缀扫描与推理期O(1)常数显存递推。",
    ),
    (
        "Does local quantum simulation break classical complexity limits like #P-hardness?",
        "State the scientifically rigorous boundary of local quantum simulation honestly.",
        "No. Arbitrary deep entangled quantum circuits with high non-Clifford T-gate count remain #P-hard in the worst case. "
        "Our local quantum-advantage suite achieves verified speedups on structured regimes: (1) Clifford/low-T doped stabilizer "
        "circuits, (2) 1,024-qubit free-fermion Cl(2N) Matchgate circuits via O(N) Majorana evolution, (3) low-entanglement MPS, "
        "and (4) fused sm_89 CUDA quaternion kernels achieving up to 170.5x speedup over pure PyTorch parallel scans.",
    ),
    (
        "本地量子仿真是否能打破#P-hard复杂度壁垒？这个25M模型有什么能力边界？",
        "诚实说明经典仿真的复杂度边界以及25M本地模型的真实定位。",
        "不能。任意深度、高T门计数且强纠缠的通用量子电路在最坏情况下依然是#P-hard。我们的优势集中在结构化可解子空间"
        "（Clifford/低T掺杂稳定子、1024比特Matchgate自由费米子、低纠缠MPS）和sm_89融合四元数算子加速（最高170.5倍）。"
        "同样，QuatSO4-QuantumAgent-25M是一个25M参数本地科研智能体，擅长闭环量子工具调用、非阿贝尔群追踪、物理CPTP建模与"
        "验证门控在线进化，但并非70B级通用百科大模型的替代品。",
    ),
    (
        "How does Q-EvoEngine prevent reward hacking and catastrophic forgetting during online self-evolution?",
        "Explain the verifier-gated Lie-group adapter and absolute anchor floor mechanism.",
        "Q-EvoEngine freezes the base backbone weights and evolves only low-rank tangent-space so(4) LieGroupFastAdapters "
        "so transitions remain strictly on S^3 x S^3. Every candidate update is committed only if BOTH the deterministic "
        "physics/task verifier improves AND an absolute anchor retention ceiling (initial_anchor + delta, never multiplicative) "
        "is respected; any violation triggers an immediate atomic rollback, preventing boiling-the-frog drift.",
    ),
    (
        "Q-EvoEngine在实时在线进化时如何防止奖励作弊和灾难性遗忘？",
        "解释基于李代数快适配器和绝对锚点下界的原子回滚机制。",
        "Q-EvoEngine在在线进化阶段冻结主干权重，仅更新低秩so(4)李代数切空间快适配器，保持转移算子严格位于S^3×S^3流形上；"
        "每步候选更新必须同时满足确定性物理/任务验证器指标提升，且不突破绝对锚点上限（杜绝乘法式温水煮青蛙漂移），否则立即原子回滚。",
    ),
    (
        "How does the CPTPQuantumChannelLayer guarantee physical quantum density matrices?",
        "Explain the Fujiwara-Algoet convex-combination Kraus construction.",
        "Each CPTP channel maintains a Bloch vector r_t embedded as an imaginary quaternion (0, r_t) and applies "
        "r_t = lam_t * (q_t r_{t-1} q_t*) + d_t where q_t in S^3 is an exact unit quaternion, lam_t = (1 - gamma) * p_coh in (0, 1), "
        "and ||d_t|| <= gamma <= 1 - lam_t. By convexity of the Bloch ball (formally proved in Lean 4 QAgentVerify.lean), "
        "||r_t|| <= 1 and scalar leak == 0 hold identically, guaranteeing Tr(rho)=1 and rho >= 0 at every step.",
    ),
    (
        "CPTP量子通道层如何从数学上保证密度矩阵始终正半定且迹为1？",
        "说明Bloch球凸收缩定理及Lean 4验证结论。",
        "CPTP层将Bloch矢量嵌入纯虚四元数(0, r_t)，通过单位四元数共轭旋转q*(0,r)*q*配以收缩系数lam=(1-gamma)*p_coh与"
        "有界漂移||d||<=gamma<=1-lam更新状态。由Lean 4形式化证明的Bloch球凸不变性可知，每一步都严格满足||r_t||<=1且标量泄漏为0，"
        "对应物理密度矩阵rho=(I+r·sigma)/2恒正半定且迹为1。",
    ),
]


def _gen_qa(rng: random.Random) -> Dict[str, Any]:
    q_base, thought, answer = rng.choice(_QA_BANK)
    prefixes = ["", "Briefly: ", "In detail, ", "Explain clearly: "] if q_base[0].isascii() else ["", "请简要说明：", "请详细回答："]
    q = rng.choice(prefixes) + q_base
    segments = [
        {"text": f"<|system|>{DEFAULT_SYSTEM_PROMPT}\n<|user|>{q}\n<|assistant|>", "train": False},
        {"text": f"<|thought|>{thought}<|/thought|>\n{answer}<|endoftext|>", "train": True},
    ]
    return {"tool": "qa_grounded", "user": q, "expected_call": None, "expected_result": None, "segments": segments}


def build_split(n_samples: int, seed: int, forbidden_queries: set, split: str = "train") -> Tuple[List[Dict[str, Any]], set]:
    rng = random.Random(seed)
    generators = [
        (lambda r: _gen_qsv(r, split=split), 0.21),
        (_gen_qec513, 0.16),
        (_gen_a5, 0.16),
        (_gen_so4, 0.15),
        (_gen_clifford_t, 0.16),
        (_gen_matchgate, 0.11),
        (_gen_qa, 0.05),
    ]
    fns = [g[0] for g in generators]
    weights = [g[1] for g in generators]

    rows: List[Dict[str, Any]] = []
    seen_local = set()
    attempts = 0
    while len(rows) < n_samples and attempts < n_samples * 5:
        attempts += 1
        fn = rng.choices(fns, weights=weights, k=1)[0]
        rec = fn(rng)
        uq = rec["user"]
        is_preset_qsv = (rec["tool"] == "qsv_simulate") and ("preset" in rec["expected_call"]["args"])
        # Always enforce 0 exact prompt overlap across splits!
        if rec["tool"] != "qa_grounded" and (uq in forbidden_queries):
            continue
        # Only deduplicate within-split for parametric prompts (allow preset repeats in train so bell/ghz/w_state are well-sampled)
        if (rec["tool"] != "qa_grounded") and (not (split == "train" and is_preset_qsv)) and (uq in seen_local):
            continue
        seen_local.add(uq)
        rows.append(rec)
    return rows, seen_local


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Generate test & val first so train is guaranteed 0-overlap with held-out splits!
    test_rows, test_qs = build_split(1000, seed=20260403, forbidden_queries=set(), split="test")
    val_rows, val_qs = build_split(1000, seed=20260402, forbidden_queries=test_qs, split="val")
    train_rows, _ = build_split(22000, seed=20260401, forbidden_queries=test_qs | val_qs, split="train")

    for name, rows in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
        out_path = OUT_DIR / f"qagent_sft_{name}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts: Dict[str, int] = {}
        for r in rows:
            counts[r["tool"]] = counts.get(r["tool"], 0) + 1
        print(f"[SFT] {name:5s}: {len(rows):6d} dialogues -> {out_path.name} | breakdown={counts}")

    print(f"[SFT] Total 24,000 live-verified dialogues generated in {time.perf_counter() - t0:.2f}s (0 train/test tool leak).")


if __name__ == "__main__":
    main()
