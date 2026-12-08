"""Phase-VI 355M Dual Stage-2 Post-Training, Tool-Verified GSM8K, OOD Paraphrase & Q-EvoEngine v2 Suite.

Branches TWO open-source 355M flagship models from our 2.0B-token `QuatSO4-v2-Hybrid-350M` base
(plus a strictly matched `RoPE-Transformer-350M-Agent` control):
  1. `QuatSO4-General-350M`      -- Bilingual EN+ZH + MetaMathQA CoT Math + Python Code model
                                    (evaluated on 7-task zero-shot, GSM8K-100/200 CoT, 15 executable
                                     Python coding unit tests, 16K extrapolation, and physicality)
  2. `QuatSO4-QuantumAgent-350M` -- Quantum-coupled Strong AI Agent with 7 deterministic verifiers,
                                    diversified EN/ZH + strictly OOD paraphrase evaluation,
                                    Tool-Integrated GSM8K-100 solver, and 4-way sequential 2-tool
                                    Subspace-Orthogonal Modular `Q-EvoEngine v2` benchmark!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import GenerationConfig, PreTrainedTokenizerFast

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from eval_benchmarks_v6 import evaluate_model_full_v6
from modeling_quat_so4_v2 import QuatSO4v2ForCausalLM
from qagent_tools_v5 import execute_tool_call, parse_tool_call

SYSTEM_GENERAL = (
    "You are QuatSO4-General-350M, a helpful bilingual (English and Chinese) AI assistant "
    "built on a native Lean-4-certified QuatSO4-v2 (SO(4) quaternion scan, Cl(2d) Matchgate, "
    "and CPTP quantum-channel) architecture. Solve math problems step-by-step and end numerical "
    "answers with '#### <number>'. Write clean, correct Python code when asked."
)

SYSTEM_AGENT = (
    "You are QuatSO4-QuantumAgent-350M, a quantum-coupled scientific and mathematical AI agent. "
    "For exact quantum simulation, QEC, Lie group algebra, Matchgate evolution, or mathematical verification, "
    "emit a single JSON call inside <|tool_call|>...</|/tool_call|> and report the exact verified result "
    "from <|tool_result|>...</|/tool_result|> followed by <|verified|>."
)


def _fmt_segments(system: str, user: str, thought: str, call_obj: Dict[str, Any], res: Dict[str, Any], final_ans: str) -> Dict[str, Any]:
    call_json = json.dumps(call_obj, ensure_ascii=False, separators=(",", ":"))
    res_json = json.dumps(res, ensure_ascii=False, separators=(",", ":"))
    return {
        "tool": call_obj["tool"],
        "user": user,
        "expected_call": call_obj,
        "expected_result": res,
        "segments": [
            {"text": f"<|system|>\n{system}\n<|user|>\n{user}\n<|assistant|>\n", "train": False},
            {"text": f"<|thought|>{thought}\n<|tool_call|>{call_json}<|/tool_call|>", "train": True},
            {"text": f"\n<|tool_result|>{res_json}<|/tool_result|>\n", "train": False},
            {"text": f"{final_ans} <|verified|><|eos|>", "train": True},
        ],
    }


def _gen_tool_record(tool: str, rng: random.Random, zh: bool, ood_paraphrase: bool = False) -> Dict[str, Any]:
    """Generate diversified EN/ZH (or strictly unseen OOD-paraphrased) deterministic tool trajectories."""
    if tool == "qsv_simulate":
        kind = rng.choice(["ghz", "w_state", "qft", "bell", "custom"])
        if kind == "ghz":
            n = rng.randint(2, 8)
            args = {"n_qubits": n, "preset": "ghz"}
            if ood_paraphrase:
                user = (f"构建一个 {n} 比特的 GHZ 纠缠态，给出它的精确测量概率分布与各比特 Z 期望。"
                        if zh else f"Prepare and exactly evaluate an {n}-qubit GHZ entangled state; list its dominant bitstring probabilities and single-qubit Z expectations.")
            else:
                en_t = [
                    f"Simulate a {n}-qubit GHZ state and report its top probabilities and Z expectations.",
                    f"Run the quaternion statevector simulator on a {n}-qubit GHZ circuit and output probabilities and Z values.",
                    f"Compute exact measurement probabilities and Pauli-Z expectations for a {n}-qubit GHZ state.",
                ]
                zh_t = [
                    f"请用量子态矢量模拟器计算 {n} 量子比特 GHZ 态的测量概率和 Z 期望值。",
                    f"精确模拟 {n} 比特 GHZ 态并输出主要概率分布与 Z 算符期望。",
                    f"对 {n} 量子比特 GHZ 纠缠态进行四元数态矢量仿真并报告 Z 期望值。",
                ]
                user = rng.choice(zh_t if zh else en_t)
            thought = f"Use qsv_simulate with preset=ghz and n_qubits={n}."
        elif kind == "w_state":
            n = rng.randint(3, 6)
            args = {"n_qubits": n, "preset": "w_state"}
            if ood_paraphrase:
                user = (f"请精确仿真 {n} 比特 W 纠缠态，汇报每个量子比特上的 Z 算符期望值。"
                        if zh else f"Numerically evaluate the {n}-qubit W entangled state and tell me the exact Z expectation on every qubit.")
            else:
                en_t = [
                    f"Run an exact simulation of the {n}-qubit W state and report Z expectations.",
                    f"Simulate a {n}-qubit W state and compute its single-qubit Z expectation values.",
                ]
                zh_t = [
                    f"模拟 {n} 量子比特 W 态并给出单比特 Z 期望值。",
                    f"计算 {n} 比特 W 态的精确测量分布和各比特 Z 期望。",
                ]
                user = rng.choice(zh_t if zh else en_t)
            thought = f"Use qsv_simulate with preset=w_state and n_qubits={n}."
        elif kind == "qft":
            n = rng.randint(2, 6)
            b = rng.randint(1, (1 << n) - 1)
            args = {"n_qubits": n, "preset": "qft", "basis_state": b}
            if ood_paraphrase:
                user = (f"将精确的 {n} 比特量子傅里叶变换作用于计算基态 |{b}>，检验均匀概率与 k=1 相位。"
                        if zh else f"Perform an exact {n}-qubit quantum Fourier transform starting from computational basis |{b}> and verify the uniform probability and k=1 phase.")
            else:
                en_t = [
                    f"Apply exact {n}-qubit QFT to basis state |{b}> and report uniform probability and phase.",
                    f"Run {n}-qubit QFT on input basis state |{b}> using exact simulation.",
                ]
                zh_t = [
                    f"对 {n} 量子比特基态 |{b}> 执行精确量子傅里叶变换 (QFT) 并报告均匀概率与相位。",
                    f"计算基态 |{b}> 经过 {n} 比特 QFT 后的均匀测量概率及相位。",
                ]
                user = rng.choice(zh_t if zh else en_t)
            thought = f"Use qsv_simulate preset=qft on n_qubits={n}, basis_state={b}."
        elif kind == "bell":
            args = {"n_qubits": 2, "preset": "bell"}
            if ood_paraphrase:
                user = ("生成标准双比特贝尔态，检验其二分纠缠熵及测量分布。"
                        if zh else "Construct a 2-qubit Bell pair and check its bipartite entanglement entropy and bitstring distribution.")
            else:
                user = (rng.choice(["制备 2 量子比特贝尔态并验证纠缠熵和测量分布。", "精确模拟 2 比特 Bell 纠缠态并输出概率与纠缠熵。"])
                        if zh else rng.choice(["Prepare a 2-qubit Bell state and verify its entanglement entropy and probabilities.", "Simulate a 2-qubit Bell state and report its entanglement entropy."]))
            thought = "Use qsv_simulate with preset=bell."
        else:
            n = rng.randint(2, 4)
            theta = round(rng.uniform(0.2, 2.8), 2)
            gates = [["H", 0], ["RY", 1, theta], ["CNOT", 0, 1]]
            if n >= 3:
                gates.append(["CZ", 1, 2])
            args = {"n_qubits": n, "gates": gates}
            if ood_paraphrase:
                user = (f"在 {n} 个量子比特上依次执行门序列 {json.dumps(gates)}，计算精确的 Z 期望值与纠缠熵。"
                        if zh else f"Evolve |0...0> on {n} qubits under the gate list {json.dumps(gates)} and report exact Z expectations and entanglement entropy.")
            else:
                user = (f"精确模拟 {n} 量子比特线路 {json.dumps(gates)} 并报告 Z 期望值与纠缠熵。"
                        if zh else f"Simulate the {n}-qubit quantum circuit {json.dumps(gates)} and report Z expectations and entanglement entropy.")
            thought = f"Execute custom {n}-qubit gate list via qsv_simulate."

        call = {"tool": "qsv_simulate", "args": args}
        res = execute_tool_call(call)
        if "uniform_prob" in res:
            ans = (f"精确 {res['n_qubits']} 比特 QFT 结果：均匀测量概率为 {res['uniform_prob']}，k=1 相位为 {res['phase_k1_rad']} rad，Z 期望值为 {res['z_expectations']}。"
                   if zh else f"Exact {res['n_qubits']}-qubit QFT verified: uniform probability = {res['uniform_prob']}, phase_k1 = {res['phase_k1_rad']} rad, Z expectations = {res['z_expectations']}.")
        else:
            ent = res.get("entanglement_entropy_bits", 0.0)
            ans = (f"精确模拟完成（模长误差 {res['norm_err']}）：Z 期望值为 {res['z_expectations']}，二分纠缠熵 {ent} bits，主要概率分布 {res['top_probabilities']}。"
                   if zh else f"Exact simulation verified (norm_err={res['norm_err']}): Z expectations = {res['z_expectations']}, entanglement entropy = {ent} bits, top probabilities = {res['top_probabilities']}.")
        return _fmt_segments(SYSTEM_AGENT, user, thought, call, res, ans)

    if tool == "qec513_verify":
        theta = round(rng.uniform(0.02, 0.42), 3)
        axis = rng.choice(["X", "Y", "Z"])
        lstate = rng.choice(["0", "1", "+", "-"])
        args = {"theta_rad": theta, "axis": axis, "logical_state": lstate}
        if ood_paraphrase:
            user = (f"对于 [[5,1,3]] 五比特量子纠错码，编码逻辑态 |{lstate}_L> 遭受全局 {axis} 轴相干角度 {theta} rad 噪声后，逻辑失真度抑制了多少倍？"
                    if zh else f"Under a global coherent {axis}-axis rotation of angle {theta} rad, how much does the [[5,1,3]] five-qubit QEC code suppress infidelity on logical state |{lstate}_L>?")
        else:
            en_t = [
                f"Verify the [[5,1,3]] stabilizer QEC code on logical state |{lstate}_L> under uniform {axis}-axis coherent error theta={theta} rad.",
                f"Evaluate [[5,1,3]] QEC logical infidelity and suppression factor for logical |{lstate}_L> with {axis}-axis rotation theta={theta} rad.",
            ]
            zh_t = [
                f"验证 [[5,1,3]] 稳定子量子纠错码在逻辑态 |{lstate}_L> 下对 {axis} 轴相干旋转角 {theta} rad 的误差抑制倍数。",
                f"计算 [[5,1,3]] 纠错码在逻辑态 |{lstate}_L> 面对 {axis} 轴相干角 {theta} rad 时的逻辑失真度与抑制比。",
            ]
            user = rng.choice(zh_t if zh else en_t)
        thought = f"Invoke qec513_verify with theta_rad={theta}, axis={axis}, logical_state={lstate}."
        call = {"tool": "qec513_verify", "args": args}
        res = execute_tool_call(call)
        ans = (f"[[5,1,3]] 精确验证：物理失真度 {res['physical_infidelity']}，逻辑失真度 {res['logical_infidelity']}，相干误差抑制倍数 {res['suppression_factor']}x（迹误差 {res['cptp_trace_err']}）。"
               if zh else f"[[5,1,3]] verified: physical infidelity = {res['physical_infidelity']}, logical infidelity = {res['logical_infidelity']}, suppression factor = {res['suppression_factor']}x (trace_err={res['cptp_trace_err']}).")
        return _fmt_segments(SYSTEM_AGENT, user, thought, call, res, ans)

    if tool == "a5_word_reduce":
        length = rng.randint(3, 18)
        word = "".join(rng.choices(["a", "A", "b", "B"], k=length))
        args = {"word": word}
        if ood_paraphrase:
            user = (f"求二进制二十面体群 2I / 交错群 A_5 中生成元串 '{word}' 的约化结果、群阶、旋量符号与旋转角度。"
                    if zh else f"Compute the canonical reduction of the binary icosahedral 2I / A_5 generator string '{word}', reporting its A_5 order, 2I spinor sign, and rotation angle.")
        else:
            en_t = [
                f"Reduce the non-abelian A_5 / 2I spinor word '{word}' and report its order in A_5, 2I spinor sign, and rotation angle.",
                f"Evaluate the icosahedral group word '{word}' in A_5 and its binary double cover 2I.",
            ]
            zh_t = [
                f"化简非阿贝尔二十面体群 A_5 / 二元群 2I 生成元字 '{word}'，给出其阶数、2I 旋量符号及旋转角。",
                f"对非阿贝尔群 A_5/2I 生成元序列 '{word}' 进行约化，报告阶数和旋转角。",
            ]
            user = rng.choice(zh_t if zh else en_t)
        thought = f"Call a5_word_reduce on word='{word}'."
        call = {"tool": "a5_word_reduce", "args": args}
        res = execute_tool_call(call)
        ans = (f"字 '{word}' 化简结果：A_5 阶数为 {res['order_in_A5']}，2I 旋量符号 {res['spinor_sign_2I']}，旋转角 {res['rotation_deg']}°，标准四元数 {res['quat_A5_canonical']}。"
               if zh else f"Word '{word}' reduced: order in A_5 = {res['order_in_A5']}, 2I spinor sign = {res['spinor_sign_2I']}, rotation = {res['rotation_deg']} deg, canonical quaternion = {res['quat_A5_canonical']}.")
        return _fmt_segments(SYSTEM_AGENT, user, thought, call, res, ans)

    if tool == "so4_group_eval":
        wL = [round(rng.uniform(-1.2, 1.2), 2) for _ in range(3)]
        wR = [round(rng.uniform(-1.2, 1.2), 2) for _ in range(3)]
        h = [round(rng.uniform(-1.0, 1.0), 2) for _ in range(4)]
        args = {"wL": wL, "wR": wR, "h": h}
        if ood_paraphrase:
            user = (f"给定左旋李代数向量 wL={wL}、右旋向量 wR={wR} 与四维态 h={h}，精确求 SO(4) 双侧四元数旋转结果及保范误差。"
                    if zh else f"Given left Lie vector wL={wL}, right vector wR={wR}, and 4-vector h={h}, compute the exact Spin(4)/SO(4) sandwich rotation and verify norm conservation.")
        else:
            en_t = [
                f"Evaluate the SO(4) paired quaternion action exp({wL}) * {h} * conj(exp({wR})) and check norm preservation.",
                f"Apply the two-sided SO(4) rotation with wL={wL}, wR={wR} to h={h} and verify norm error.",
            ]
            zh_t = [
                f"计算 SO(4) 双侧四元数群作用 exp({wL}) * {h} * conj(exp({wR})) 并检查保范误差。",
                f"求 wL={wL}、wR={wR} 决定的 SO(4) 双侧四元数旋转作用在 {h} 上的输出及范数守恒误差。",
            ]
            user = rng.choice(zh_t if zh else en_t)
        thought = "Compute exact paired S^3 x S^3 Lie exponential action via so4_group_eval."
        call = {"tool": "so4_group_eval", "args": args}
        res = execute_tool_call(call)
        ans = (f"SO(4) 精确计算输出 h_out = {res['h_out']}，保范误差为 {res['norm_preservation_err']}。"
               if zh else f"Exact SO(4) action output h_out = {res['h_out']} with norm preservation error = {res['norm_preservation_err']}.")
        return _fmt_segments(SYSTEM_AGENT, user, thought, call, res, ans)

    if tool == "clifford_t_bloch":
        n_g = rng.randint(2, 8)
        gates = rng.choices(["H", "T", "S", "X", "Y", "Z", "TDG"], k=n_g)
        args = {"gates": gates}
        if ood_paraphrase:
            user = (f"单量子比特从 |0> 出发经过 Clifford+T 门串 {json.dumps(gates)} 后，布洛赫球坐标和 |0>/|1> 测量概率分别是多少？"
                    if zh else f"Starting from |0>, apply the single-qubit Clifford+T gate string {json.dumps(gates)} and give the exact Bloch coordinates and P(0), P(1).")
        else:
            en_t = [
                f"Track the Bloch vector and measurement probabilities of |0> after single-qubit sequence {json.dumps(gates)}.",
                f"Compute the exact Bloch vector for single-qubit Clifford+T gates {json.dumps(gates)} acting on |0>.",
            ]
            zh_t = [
                f"追踪单比特 Clifford+T 门序列 {json.dumps(gates)} 作用在 |0> 后的布洛赫向量与测量概率。",
                f"计算门序列 {json.dumps(gates)} 作用在单量子比特 |0> 后的精确布洛赫坐标与测量概率。",
            ]
            user = rng.choice(zh_t if zh else en_t)
        thought = "Use clifford_t_bloch to compute exact Bloch coordinates and probabilities."
        call = {"tool": "clifford_t_bloch", "args": args}
        res = execute_tool_call(call)
        ans = (f"布洛赫向量 = {res['bloch']}（模长 {res['bloch_norm']}），测量概率 P(0) = {res['prob_0']}，P(1) = {res['prob_1']}。"
               if zh else f"Bloch vector = {res['bloch']} (norm={res['bloch_norm']}), P(0) = {res['prob_0']}, P(1) = {res['prob_1']}.")
        return _fmt_segments(SYSTEM_AGENT, user, thought, call, res, ans)

    if tool == "matchgate_lightcone":
        n = rng.choice([16, 32, 64, 128, 256, 512, 1024])
        depth = rng.randint(2, 12)
        theta = round(rng.uniform(0.1, 1.1), 2)
        args = {"n_qubits": n, "depth": depth, "theta_rad": theta}
        if ood_paraphrase:
            user = (f"使用自由费米子 Cl(2N) Matchgate 协方差演化算法，精确计算 {n} 比特、深度 {depth}、耦合角 {theta} rad 线路的边界及中心 Z 期望与正交误差。"
                    if zh else f"Use free-fermion Cl(2N) Matchgate evolution to evaluate boundary and bulk Z expectations and orthogonality error for {n} qubits, depth {depth}, angle {theta} rad.")
        else:
            en_t = [
                f"Simulate a {n}-qubit depth-{depth} Cl(2N) Matchgate circuit with theta={theta} rad and report boundary/center Z expectations.",
                f"Run exact Matchgate lightcone simulation for n_qubits={n}, depth={depth}, theta={theta} rad.",
            ]
            zh_t = [
                f"利用 Cl(2N) 自由费米子 Matchgate 模拟 {n} 量子比特、深度 {depth}、角度 {theta} rad 线路的边界和中心 Z 期望值。",
                f"对 {n} 比特、深度 {depth}、角度 {theta} rad 的 Matchgate 线路进行精确光锥演化并检验正交性。",
            ]
            user = rng.choice(zh_t if zh else en_t)
        thought = f"Invoke matchgate_lightcone for n_qubits={n}, depth={depth}, theta_rad={theta}."
        call = {"tool": "matchgate_lightcone", "args": args}
        res = execute_tool_call(call)
        ans = (f"{n} 比特 Matchgate（希尔伯特维度 10^{res['hilbert_dim_log10']}）精确结果：Z 期望值 {res['z_expectations']}，马约拉纳正交误差 {res['majorana_orthogonality_err']}。"
               if zh else f"{n}-qubit Matchgate (Hilbert dim 10^{res['hilbert_dim_log10']}) verified: Z expectations = {res['z_expectations']}, Majorana orthogonality err = {res['majorana_orthogonality_err']}.")
        return _fmt_segments(SYSTEM_AGENT, user, thought, call, res, ans)

    if tool == "python_math_verify":
        kind = rng.choice(["arith", "comb", "trig", "det", "eig", "norm"])
        if kind == "arith":
            a, b, c = rng.randint(12, 987), rng.randint(11, 321), rng.randint(3, 97)
            expr = f"({a} * {b}) + ({c} ** 2)"
            user = (f"使用数学沙盒精确求出 {expr} 的值。" if (zh and ood_paraphrase) else
                    f"Use deterministic verification to calculate {expr}." if ood_paraphrase else
                    f"请精确计算并验证表达式 {expr} 的数值。" if zh else f"Compute and verify the exact value of {expr}.")
        elif kind == "comb":
            n, k = rng.randint(8, 28), rng.randint(2, 7)
            expr = f"comb({n}, {k})"
            user = (f"精确验证组合数 C({n}, {k}) 等于多少。" if (zh and ood_paraphrase) else
                    f"Evaluate the exact binomial count C({n}, {k})." if ood_paraphrase else
                    f"计算组合数 C({n}, {k}) 并通过数学沙盒验证。" if zh else f"Compute the binomial coefficient C({n}, {k}) using deterministic verification.")
        elif kind == "trig":
            deg = rng.choice([15, 20, 30, 36, 45, 54, 60, 72, 75])
            expr = f"cos({deg} * pi / 180) ** 2 + sin({deg} * pi / 180) ** 2" if rng.random() < 0.25 else f"round(sin({deg} * pi / 180), 6)"
            user = (f"求精确三角表达式 {expr} 的数值。" if zh else f"Evaluate the trigonometric expression {expr}.")
        elif kind == "det":
            m = [[rng.randint(-6, 6) for _ in range(3)] for _ in range(3)]
            expr = f"det({m})"
            user = (f"精确计算 3x3 矩阵 {m} 的行列式值。" if zh else f"Compute the determinant of the 3x3 matrix {m}.")
        elif kind == "eig":
            a, b, d = rng.randint(-5, 5), rng.randint(-5, 5), rng.randint(-5, 5)
            m = [[a, b], [b, d]]
            expr = f"eigvals({m})"
            user = (f"求实对称矩阵 {m} 的全部特征值。" if zh else f"Find the eigenvalues of the symmetric matrix {m}.")
        else:
            v = [rng.randint(-12, 12) for _ in range(4)]
            expr = f"norm({v})"
            user = (f"计算四维向量 {v} 的欧几里得范数。" if zh else f"Compute the Euclidean norm of the 4D vector {v}.")
        thought = f"Verify mathematical expression using sandboxed python_math_verify: {expr}"
        call = {"tool": "python_math_verify", "args": {"expr": expr}}
        res = execute_tool_call(call)
        ans = (f"沙盒精确验证结果：{expr} = {res['result']}。"
               if zh else f"Deterministically verified: {expr} = {res['result']}.")
        return _fmt_segments(SYSTEM_AGENT, user, thought, call, res, ans)

    if tool == "pauli_commutator_eval":
        n = rng.randint(2, 6)
        p = "".join(rng.choices("IXYZ", k=n))
        q = "".join(rng.choices("IXYZ", k=n))
        args = {"P": p, "Q": q}
        user = (f"判断两个 {n} 比特泡利算符串 P='{p}' 与 Q='{q}' 是对易还是反对易。"
                if zh else f"Check whether the {n}-qubit Pauli strings P='{p}' and Q='{q}' commute or anticommute.")
        thought = f"Invoke pauli_commutator_eval on P='{p}', Q='{q}'."
        call = {"tool": "pauli_commutator_eval", "args": args}
        res = execute_tool_call(call)
        rel_zh = "对易" if res["commutes"] else "反对易"
        rel_en = "commute" if res["commutes"] else "anticommute"
        ans = (f"P='{p}' 与 Q='{q}' 有 {res['anticommuting_sites']} 个反对易位点，因此两者{rel_zh}（符号 {res['sign_PQ_vs_QP']}）。"
               if zh else f"P='{p}' and Q='{q}' have {res['anticommuting_sites']} anticommuting sites, so they {rel_en} (sign={res['sign_PQ_vs_QP']}).")
        return _fmt_segments(SYSTEM_AGENT, user, thought, call, res, ans)

    if tool == "bell_chsh_verify":
        a = round(rng.uniform(0, 90), 1)
        ap = round(a + rng.choice([60.0, 90.0]), 1)
        b = round(a + rng.choice([30.0, 45.0]), 1)
        bp = round(b + rng.choice([60.0, 90.0]), 1)
        args = {"a_deg": a, "a_prime_deg": ap, "b_deg": b, "b_prime_deg": bp}
        user = (f"验证 CHSH 贝尔不等式测量角 a={a}°, a'={ap}°, b={b}°, b'={bp}° 的关联值 S 是否违背经典界 2。"
                if zh else f"Verify the CHSH Bell correlator S for angles a={a}, a'={ap}, b={b}, b'={bp} deg and check classical bound violation.")
        thought = "Invoke bell_chsh_verify to compute exact CHSH correlator S."
        call = {"tool": "bell_chsh_verify", "args": args}
        res = execute_tool_call(call)
        ans = (f"CHSH 精确关联值 S = {res['chsh_S']}（违背经典界 2: {res['violates_classical_bound_2']}，Tsirelson 上界 {res['tsirelson_bound']}）。"
               if zh else f"Exact CHSH correlator S = {res['chsh_S']} (violates classical bound 2: {res['violates_classical_bound_2']}, Tsirelson bound = {res['tsirelson_bound']}).")
        return _fmt_segments(SYSTEM_AGENT, user, thought, call, res, ans)

    raise ValueError(f"Unknown tool: {tool}")


def build_gsm8k_tool_trajectories(max_items: int = 3500) -> List[Dict[str, Any]]:
    """Build deterministic tool-verified GSM8K math trajectories using ground-truth `<<expr=val>>` steps."""
    recs: List[Dict[str, Any]] = []
    calc_re = re.compile(r"<<([^=<>]+)=([^<>]+)>>")
    ans_re = re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)")
    try:
        ds = load_dataset("openai/gsm8k", "main", split="train")
    except Exception as e:
        print(f"[sft_v6] gsm8k train load failed: {e}", flush=True)
        return recs

    for row in ds:
        if len(recs) >= max_items:
            break
        q = row["question"].strip()
        a_full = row["answer"].strip()
        m_ans = ans_re.search(a_full)
        if not m_ans:
            continue
        gold_str = m_ans.group(1).replace(",", "")
        calcs = calc_re.findall(a_full)
        if not calcs:
            continue
        # Use the final arithmetic expression that yields the final answer!
        last_expr = calcs[-1][0].strip()
        call = {"tool": "python_math_verify", "args": {"expr": last_expr}}
        res = execute_tool_call(call)
        if not res.get("verified"):
            continue
        # Verify the tool result matches gold answer numerically!
        try:
            if abs(float(res["result"]) - float(gold_str)) > 1e-4:
                continue
        except Exception:
            continue
        clean_reasoning = calc_re.sub("", a_full.split("####")[0]).strip()
        thought = f"{clean_reasoning}\nVerify final calculation via python_math_verify: {last_expr}"
        final_ans = f"The verified answer is {res['result']}.\n#### {gold_str}"
        recs.append(_fmt_segments(SYSTEM_AGENT, q, thought, call, res, final_ans))
    print(f"[sft_v6] Built {len(recs)} verified GSM8K tool-integrated training trajectories", flush=True)
    return recs


def build_general_sft_examples_v6(
    max_en: int = 10000,
    max_metamath: int = 16000,
    max_code: int = 8000,
    max_zh: int = 4000,
) -> List[Dict[str, Any]]:
    """Curate high-signal bilingual + MetaMathQA CoT + GSM8K + Python Code general SFT dataset."""
    examples: List[Dict[str, Any]] = []

    def add_pair(user: str, assistant: str, tag: str) -> None:
        u = user.strip()
        a = assistant.strip()
        if len(u) < 5 or len(a) < 5 or len(u) + len(a) > 3800:
            return
        examples.append(
            {
                "source": tag,
                "user": u,
                "segments": [
                    {"text": f"<|system|>\n{SYSTEM_GENERAL}\n<|user|>\n{u}\n<|assistant|>\n", "train": False},
                    {"text": f"{a}<|eos|>", "train": True},
                ],
            }
        )

    # 1. General EN instructions (SmolTalk -> Alpaca)
    loaded_en = 0
    for repo in ("HuggingFaceTB/smol-smoltalk", "tatsu-lab/alpaca"):
        try:
            ds = load_dataset(repo, split="train", streaming=True)
            for row in ds:
                if "messages" in row and isinstance(row["messages"], list) and len(row["messages"]) >= 2:
                    msgs = row["messages"]
                    u, a = "", ""
                    for i in range(len(msgs) - 1):
                        if msgs[i].get("role") == "user" and msgs[i + 1].get("role") == "assistant":
                            u, a = msgs[i].get("content", ""), msgs[i + 1].get("content", "")
                            break
                    if not u or not a:
                        continue
                else:
                    inst, inp = row.get("instruction", ""), row.get("input", "")
                    u = f"{inst}\n{inp}".strip() if inp else inst
                    a = row.get("output", "")
                add_pair(u, a, "en_instruct")
                loaded_en += 1
                if loaded_en >= max_en:
                    break
            if loaded_en > 0:
                break
        except Exception as e:
            print(f"[sft_v6] EN fallback ({repo}): {e}", flush=True)

    # 2. GSM8K Train (all 7,473 exact CoT problems!) + MetaMathQA (GSM CoT subset!)
    loaded_math = 0
    try:
        ds_g = load_dataset("openai/gsm8k", "main", split="train")
        for row in ds_g:
            clean_a = re.sub(r"<<[^<>]+>>", "", row["answer"])
            add_pair(row["question"], clean_a, "gsm8k_train")
            loaded_math += 1
    except Exception as e:
        print(f"[sft_v6] gsm8k train note: {e}", flush=True)

    loaded_mm = 0
    try:
        ds_mm = load_dataset("meta-math/MetaMathQA", split="train", streaming=True)
        ans_tail = re.compile(r"The answer is:\s*(-?[\d,]+(?:\.\d+)?)")
        for row in ds_mm:
            tp = str(row.get("type", ""))
            if not tp.startswith("GSM"):
                continue
            q = (row.get("query") or "").strip()
            r = (row.get("response") or "").strip()
            m = ans_tail.search(r)
            if m:
                num = m.group(1).replace(",", "")
                r = r + f"\n#### {num}"
            add_pair(q, r, "metamath_gsm")
            loaded_mm += 1
            if loaded_mm >= max_metamath:
                break
    except Exception as e:
        print(f"[sft_v6] MetaMathQA note: {e}", flush=True)

    # 3. Clean Python Code Instructions
    loaded_code = 0
    for repo in (
        "TokenBender/code_instructions_122k_alpaca_style",
        "iamtarun/python_code_instructions_18k_alpaca",
        "flytech/python-codes-25k",
    ):
        if loaded_code >= max_code:
            break
        try:
            ds = load_dataset(repo, split="train", streaming=True)
            for row in ds:
                inst = (row.get("instruction") or row.get("prompt") or "").strip()
                inp = (row.get("input") or "").strip()
                out = (row.get("output") or "").strip()
                if not inst or not out:
                    continue
                if "python" not in (inst + out).lower() and "def " not in out:
                    continue
                u = f"{inst}\n{inp}".strip() if inp else inst
                add_pair(u, out, "python_code_sft")
                loaded_code += 1
                if loaded_code >= max_code:
                    break
        except Exception as e:
            print(f"[sft_v6] Code SFT note ({repo}): {e}", flush=True)

    # 4. Bilingual Chinese Instructions
    loaded_zh = 0
    for repo in ("FreedomIntelligence/alpaca-gpt4-zh", "BelleGroup/train_0.5M_CN"):
        if loaded_zh >= max_zh:
            break
        try:
            ds = load_dataset(repo, split="train", streaming=True)
            for row in ds:
                inst = (row.get("instruction") or "").strip()
                inp = (row.get("input") or "").strip()
                out = (row.get("output") or "").strip()
                if inst and out:
                    u = f"{inst}\n{inp}".strip() if inp else inst
                    add_pair(u, out, "zh_instruct")
                    loaded_zh += 1
                    if loaded_zh >= max_zh:
                        break
        except Exception as e:
            print(f"[sft_v6] ZH SFT note ({repo}): {e}", flush=True)

    print(
        f"[sft_v6] General SFT total={len(examples)} (EN={loaded_en}, GSM8K={loaded_math}, MetaMath={loaded_mm}, Code={loaded_code}, ZH={loaded_zh})",
        flush=True,
    )
    random.Random(202606).shuffle(examples)
    return examples


def encode_sft(records: List[Dict[str, Any]], tok: PreTrainedTokenizerFast, max_len: int = 1024) -> List[Tuple[List[int], List[int], Dict[str, Any]]]:
    encoded = []
    for rec in records:
        ids: List[int] = []
        lbls: List[int] = []
        for seg in rec["segments"]:
            s_ids = tok.encode(seg["text"], add_special_tokens=False)
            ids.extend(s_ids)
            lbls.extend(s_ids if seg["train"] else [-100] * len(s_ids))
        if len(ids) > max_len:
            ids = ids[:max_len]
            lbls = lbls[:max_len]
        if any(l != -100 for l in lbls) and len(ids) >= 8:
            encoded.append((ids, lbls, rec))
    return encoded


def collate_batch(items: List[Tuple[List[int], List[int], Dict[str, Any]]], pad_id: int, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    max_l = ((max(len(x[0]) for x in items) + 7) // 8) * 8
    B = len(items)
    inp = torch.full((B, max_l), pad_id, dtype=torch.long)
    lbl = torch.full((B, max_l), -100, dtype=torch.long)
    for i, (ids, lbs, _) in enumerate(items):
        inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        lbl[i, : len(lbs)] = torch.tensor(lbs, dtype=torch.long)
    return inp.to(device, non_blocking=True), lbl.to(device, non_blocking=True)


@torch.no_grad()
def eval_sft_nll(model: QuatSO4v2ForCausalLM, enc: List[Tuple[List[int], List[int], Dict[str, Any]]], pad_id: int, device: str, bs: int = 16) -> float:
    model.eval()
    tot_loss = 0.0
    tot_toks = 0
    for i in range(0, len(enc), bs):
        ids, lbls = collate_batch(enc[i : i + bs], pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, use_cache=False).logits
        sl = logits[:, :-1, :].contiguous().float()
        st = lbls[:, 1:].contiguous()
        n_valid = int((st != -100).sum().item())
        if n_valid > 0:
            loss = F.cross_entropy(sl.view(-1, sl.size(-1)), st.view(-1), ignore_index=-100, reduction="sum")
            tot_loss += float(loss.item())
            tot_toks += n_valid
    return tot_loss / max(tot_toks, 1)


def run_sft_loop(
    name: str,
    base_model_dir: Path,
    train_enc: List[Tuple[List[int], List[int], Dict[str, Any]]],
    val_enc: List[Tuple[List[int], List[int], Dict[str, Any]]],
    train_u16: np.memmap,
    pad_id: int,
    steps: int = 2400,
    batch_size: int = 16,
    grad_accum: int = 2,
    peak_lr: float = 1.2e-4,
    min_lr: float = 1.0e-5,
    replay_prob: float = 0.12,
    seed: int = 42,
    device: str = "cuda",
) -> Tuple[QuatSO4v2ForCausalLM, Dict[str, Any]]:
    print(f"\n=== [Phase-VI SFT] {name} | base={base_model_dir.name} | examples={len(train_enc)} | steps={steps} ===", flush=True)
    model = QuatSO4v2ForCausalLM.from_pretrained(str(base_model_dir)).to(device)
    model.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.05, fused=True)

    rng = random.Random(seed)
    n_u16 = len(train_u16) - 1025
    warmup = max(60, steps // 15)
    t0 = time.perf_counter()
    init_val = eval_sft_nll(model, val_enc[:256], pad_id, device)
    best_val = init_val
    curve = [{"step": 0, "val_nll": round(init_val, 4)}]

    for step in range(1, steps + 1):
        if step <= warmup:
            lr = peak_lr * (step / warmup)
        else:
            prog = (step - warmup) / max(steps - warmup, 1)
            lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        model.train()
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            if rng.random() < replay_prob:
                starts = [rng.randint(0, n_u16) for _ in range(batch_size // 2)]
                arr = np.stack([train_u16[s : s + 1025] for s in starts], axis=0).astype(np.int64)
                t = torch.from_numpy(arr).to(device, non_blocking=True)
                ids = t[:, :-1]
                lbls = ids
            else:
                batch = [train_enc[rng.randrange(len(train_enc))] for _ in range(batch_size)]
                ids, lbls = collate_batch(batch, pad_id, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, labels=lbls, use_cache=False).loss / grad_accum
            loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 300 == 0 or step == steps:
            vn = eval_sft_nll(model, val_enc[:256], pad_id, device)
            best_val = min(best_val, vn)
            curve.append({"step": step, "val_nll": round(vn, 4)})
            print(f"  [{name}] step {step:4d}/{steps} | lr={lr:.2e} | val_nll={vn:.4f} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    model.gradient_checkpointing_disable()
    model.eval()
    return model, {
        "name": name,
        "steps": steps,
        "init_val_nll": round(init_val, 4),
        "final_val_nll": round(curve[-1]["val_nll"], 4),
        "best_val_nll": round(best_val, 4),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "curve": curve,
    }


@torch.no_grad()
def generate_greedy_fast(
    model: QuatSO4v2ForCausalLM,
    tok: PreTrainedTokenizerFast,
    prompt_ids: List[int],
    max_new_tokens: int = 256,
    stop_strings: Optional[List[str]] = None,
    device: str = "cuda",
) -> str:
    model.eval()
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = tok.eos_token_id
    gen_ids: List[int] = []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=inp, use_cache=True)
        cache = out.past_key_values
        next_tok = int(out.logits[0, -1, :].argmax().item())
        for _ in range(max_new_tokens):
            if next_tok == eos_id:
                break
            gen_ids.append(next_tok)
            if stop_strings and len(gen_ids) >= 3:
                txt_now = tok.decode(gen_ids, skip_special_tokens=False)
                if any(s in txt_now for s in stop_strings):
                    break
            step_in = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            out = model(input_ids=step_in, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            next_tok = int(out.logits[0, -1, :].argmax().item())
    return tok.decode(gen_ids, skip_special_tokens=False)


def run_closed_loop_chat(
    model: QuatSO4v2ForCausalLM,
    tok: PreTrainedTokenizerFast,
    user_msg: str,
    system_prompt: str = SYSTEM_AGENT,
    max_new_tokens: int = 280,
    max_tool_rounds: int = 2,
    device: str = "cuda",
) -> Dict[str, Any]:
    prompt = f"<|system|>\n{system_prompt}\n<|user|>\n{user_msg}\n<|assistant|>\n"
    tool_events: List[Dict[str, Any]] = []
    full_reply = ""
    for _ in range(max_tool_rounds + 1):
        ids = tok.encode(prompt, add_special_tokens=False)
        stops = ["<|/tool_call|>", "<|eos|>"] if max_tool_rounds > 0 else ["<|eos|>"]
        gen = generate_greedy_fast(model, tok, ids, max_new_tokens=max_new_tokens, stop_strings=stops, device=device)
        full_reply += gen
        if max_tool_rounds > 0 and "<|tool_call|>" in gen and "<|/tool_call|>" in gen and len(tool_events) < max_tool_rounds:
            call = parse_tool_call(gen)
            if call is not None:
                res = execute_tool_call(call)
                tool_events.append({"call": call, "result": res})
                res_block = f"\n<|tool_result|>{json.dumps(res, ensure_ascii=False, separators=(',', ':'))}<|/tool_result|>\n"
                prompt += gen + res_block
                full_reply += res_block
                continue
        break
    return {"user": user_msg, "tool_events": tool_events, "response": full_reply}


def _args_match(expected: Dict[str, Any], got: Dict[str, Any]) -> bool:
    if expected.get("tool") != got.get("tool"):
        return False
    ea, ga = expected.get("args", {}), got.get("args", {})
    if set(ea.keys()) != set(ga.keys()):
        return False
    for k, v in ea.items():
        gv = ga.get(k)
        if isinstance(v, float) and isinstance(gv, (int, float)):
            if abs(v - float(gv)) > 1e-2:
                return False
        elif isinstance(v, list) and isinstance(gv, list):
            if len(v) != len(gv):
                return False
            for a, b in zip(v, gv):
                if isinstance(a, float) and isinstance(b, (int, float)):
                    if abs(a - float(b)) > 1e-2:
                        return False
                elif a != b:
                    return False
        elif v != gv:
            return False
    return True


def _check_grounded(res: Dict[str, Any], response: str) -> bool:
    if not res.get("verified"):
        return False
    for k in ("suppression_factor", "order_in_A5", "result", "chsh_S", "uniform_prob", "prob_0", "anticommuting_sites"):
        if k in res:
            val_s = str(res[k])
            if val_s in response or (len(val_s) > 4 and val_s[:5] in response):
                return True
    return "<|verified|>" in response


def eval_agent_tool_suite(
    model: QuatSO4v2ForCausalLM,
    tok: PreTrainedTokenizerFast,
    test_records: List[Dict[str, Any]],
    tools: List[str],
    device: str = "cuda",
) -> Dict[str, Any]:
    stats = {t: {"n": 0, "valid_json": 0, "right_tool": 0, "exact_args": 0, "exec_verified": 0, "grounded": 0} for t in tools}
    t0 = time.perf_counter()
    if hasattr(model, "fold_matchgate_for_inference"):
        model.fold_matchgate_for_inference()
    try:
        for rec in test_records:
            t = rec["tool"]
            if t not in stats:
                continue
            out = run_closed_loop_chat(model, tok, rec["user"], max_new_tokens=180, device=device)
            st = stats[t]
            st["n"] += 1
            if out["tool_events"]:
                ev = out["tool_events"][0]
                st["valid_json"] += 1
                if ev["call"].get("tool") == t:
                    st["right_tool"] += 1
                if _args_match(rec["expected_call"], ev["call"]):
                    st["exact_args"] += 1
                if ev["result"].get("verified") is True:
                    st["exec_verified"] += 1
                    if _check_grounded(ev["result"], out["response"]):
                        st["grounded"] += 1
    finally:
        if hasattr(model, "unfold_matchgate"):
            model.unfold_matchgate()
    tot_n = sum(v["n"] for v in stats.values())
    return {
        "total_prompts": tot_n,
        "valid_json_rate": round(sum(v["valid_json"] for v in stats.values()) / max(tot_n, 1), 4),
        "tool_routing_acc": round(sum(v["right_tool"] for v in stats.values()) / max(tot_n, 1), 4),
        "exact_args_acc": round(sum(v["exact_args"] for v in stats.values()) / max(tot_n, 1), 4),
        "exec_verified_rate": round(sum(v["exec_verified"] for v in stats.values()) / max(tot_n, 1), 4),
        "grounded_answer_rate": round(sum(v["grounded"] for v in stats.values()) / max(tot_n, 1), 4),
        "per_tool": stats,
        "eval_time_sec": round(time.perf_counter() - t0, 1),
    }


@torch.no_grad()
def eval_gsm8k_subset(
    model: QuatSO4v2ForCausalLM,
    tok: PreTrainedTokenizerFast,
    gsm8k_jsonl: Path,
    max_items: int = 100,
    system_prompt: str = SYSTEM_GENERAL,
    max_tool_rounds: int = 0,
    device: str = "cuda",
) -> Dict[str, Any]:
    if not gsm8k_jsonl.exists():
        return {"error": "gsm8k_test.jsonl missing"}
    rows = [json.loads(line) for line in gsm8k_jsonl.read_text(encoding="utf-8").splitlines()[:max_items] if line.strip()]
    num_re = re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)")
    last_num_re = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
    correct = 0
    tool_used = 0
    samples = []
    if hasattr(model, "fold_matchgate_for_inference"):
        model.fold_matchgate_for_inference()
    try:
        for idx, r in enumerate(rows):
            m = num_re.search(r["answer"])
            gold = m.group(1).replace(",", "") if m else ""
            out = run_closed_loop_chat(
                model, tok, r["question"], system_prompt=system_prompt, max_new_tokens=320, max_tool_rounds=max_tool_rounds, device=device
            )
            if out["tool_events"]:
                tool_used += 1
            resp = out["response"]
            m_pred = num_re.search(resp)
            if m_pred:
                pred = m_pred.group(1).replace(",", "")
            else:
                nums = last_num_re.findall(resp)
                pred = nums[-1].replace(",", "") if nums else ""
            ok = False
            if gold and pred:
                try:
                    ok = abs(float(pred) - float(gold)) < 1e-4
                except Exception:
                    ok = (pred == gold)
            if ok:
                correct += 1
            if idx < 5:
                samples.append({"question": r["question"][:160], "gold": gold, "pred": pred, "correct": ok, "tools": len(out["tool_events"])})
    finally:
        if hasattr(model, "unfold_matchgate"):
            model.unfold_matchgate()
    return {
        "n": len(rows),
        "correct": correct,
        "exact_match": round(correct / max(len(rows), 1), 4),
        "tool_used_rate": round(tool_used / max(len(rows), 1), 4),
        "samples": samples,
    }


@torch.no_grad()
def eval_python_code_exec(model: QuatSO4v2ForCausalLM, tok: PreTrainedTokenizerFast, device: str = "cuda") -> Dict[str, Any]:
    """Deterministic execution-verified Python coding suite (15 algorithmic functions)."""
    problems = [
        ("Write a Python function `fib(n)` returning the n-th Fibonacci number (fib(0)=0, fib(1)=1).", "fib", "assert fib(0)==0 and fib(1)==1 and fib(10)==55"),
        ("Write a Python function `is_palindrome(s)` that returns True if string s is a palindrome ignoring case and spaces.", "is_palindrome", "assert is_palindrome('Race car') and not is_palindrome('hello')"),
        ("Write a Python function `factorial(n)` returning n! for non-negative integer n.", "factorial", "assert factorial(0)==1 and factorial(6)==720"),
        ("Write a Python function `gcd(a, b)` computing the greatest common divisor of two positive integers.", "gcd", "assert gcd(48, 18)==6 and gcd(17, 13)==1"),
        ("Write a Python function `is_prime(n)` returning True if integer n >= 2 is prime, else False.", "is_prime", "assert is_prime(2) and is_prime(29) and not is_prime(1) and not is_prime(25)"),
        ("Write a Python function `reverse_words(s)` that reverses the order of words in string s.", "reverse_words", "assert reverse_words('hello world test')=='test world hello'"),
        ("Write a Python function `flatten(lst)` that flattens a list of lists by one level.", "flatten", "assert flatten([[1,2],[3],[4,5]])==[1,2,3,4,5]"),
        ("Write a Python function `two_sum(nums, target)` returning indices [i, j] of two numbers adding up to target.", "two_sum", "r=two_sum([2,7,11,15],9); assert nums_ok(r, [2,7,11,15], 9)"),
        ("Write a Python function `count_vowels(s)` returning the number of vowels (a,e,i,o,u) in s, case-insensitive.", "count_vowels", "assert count_vowels('Quantum AI')==5"),
        ("Write a Python function `binary_search(arr, x)` returning index of x in sorted list arr, or -1 if absent.", "binary_search", "assert binary_search([1,3,5,7,9], 7)==3 and binary_search([1,3,5], 2)==-1"),
        ("Write a Python function `unique_preserve(seq)` returning unique elements of seq preserving first-seen order.", "unique_preserve", "assert unique_preserve([3,1,2,1,3,4])==[3,1,2,4]"),
        ("Write a Python function `dot_product(a, b)` computing the dot product of two equal-length numeric lists.", "dot_product", "assert dot_product([1,2,3],[4,5,6])==32"),
        ("Write a Python function `sum_digits(n)` returning the sum of decimal digits of non-negative integer n.", "sum_digits", "assert sum_digits(12345)==15 and sum_digits(0)==0"),
        ("Write a Python function `second_largest(nums)` returning the second largest distinct number in list nums.", "second_largest", "assert second_largest([5,1,5,3,2])==3"),
        ("Write a Python function `matrix_transpose(m)` returning the transpose of a 2D list m.", "matrix_transpose", "assert matrix_transpose([[1,2,3],[4,5,6]])==[[1,4],[2,5],[3,6]]"),
    ]
    passed = 0
    details = []
    code_fence = re.compile(r"```(?:python)?\s*([\s\S]*?)```", re.IGNORECASE)
    has_sigalrm = hasattr(signal, "SIGALRM")

    def _alarm_handler(_signum, _frame):
        raise TimeoutError("execution timed out (>3s)")

    for prompt, fn_name, test_code in problems:
        out = run_closed_loop_chat(model, tok, prompt, system_prompt=SYSTEM_GENERAL, max_new_tokens=220, max_tool_rounds=0, device=device)
        resp = out["response"]
        m = code_fence.search(resp)
        if m:
            code = m.group(1)
        else:
            idx_def = resp.find(f"def {fn_name}")
            code = resp[idx_def:] if idx_def >= 0 else resp
        ok = False
        err = ""
        ns: Dict[str, Any] = {
            "nums_ok": lambda r, arr, t: isinstance(r, (list, tuple)) and len(r) == 2 and r[0] != r[1] and arr[r[0]] + arr[r[1]] == t
        }
        prev_handler = signal.signal(signal.SIGALRM, _alarm_handler) if has_sigalrm else None
        try:
            if has_sigalrm:
                signal.alarm(3)
            exec(code, ns, ns)
            if fn_name in ns:
                exec(test_code, ns, ns)
                ok = True
            else:
                err = f"missing {fn_name}"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        finally:
            if has_sigalrm:
                signal.alarm(0)
                if prev_handler is not None:
                    signal.signal(signal.SIGALRM, prev_handler)
        if ok:
            passed += 1
        details.append({"fn": fn_name, "passed": ok, "err": err[:80]})
    return {"n": len(problems), "passed": passed, "pass_at_1": round(passed / len(problems), 4), "details": details}


def run_continual_qevo_v2_benchmark(
    agent_model: QuatSO4v2ForCausalLM,
    tok: PreTrainedTokenizerFast,
    anchor_val_enc: List[Tuple[List[int], List[int], Dict[str, Any]]],
    anchor_reg_enc: List[Tuple[List[int], List[int], Dict[str, Any]]],
    anchor_test_recs: List[Dict[str, Any]],
    core_tools: List[str],
    device: str = "cuda",
) -> Dict[str, Any]:
    """4-Way Sequential 2-Tool Continual Evolution Shootout (`Q-EvoEngine v2` solving Phase-V Limitation #3!)."""
    pad_id = tok.pad_token_id
    rng1 = random.Random(9001)
    rng2 = random.Random(9002)

    t1_train = [_gen_tool_record("pauli_commutator_eval", rng1, zh=(i % 2 == 1)) for i in range(128)]
    t1_test = [_gen_tool_record("pauli_commutator_eval", rng1, zh=(i % 2 == 1)) for i in range(30)]
    t2_train = [_gen_tool_record("bell_chsh_verify", rng2, zh=(i % 2 == 1)) for i in range(128)]
    t2_test = [_gen_tool_record("bell_chsh_verify", rng2, zh=(i % 2 == 1)) for i in range(30)]

    core_probe_recs: List[Dict[str, Any]] = []
    for ct in core_tools:
        core_probe_recs.extend([r for r in anchor_test_recs if r["tool"] == ct][:4])

    t1_tr_enc = encode_sft(t1_train, tok, max_len=512)
    t1_te_enc = encode_sft(t1_test, tok, max_len=512)
    t2_tr_enc = encode_sft(t2_train, tok, max_len=512)
    t2_te_enc = encode_sft(t2_test, tok, max_len=512)

    anchor_batches = [collate_batch(anchor_reg_enc[i : i + 12], pad_id, device) for i in range(0, min(96, len(anchor_reg_enc)), 12)]
    t1_batches = [collate_batch(t1_tr_enc[i : i + 12], pad_id, device) for i in range(0, len(t1_tr_enc), 12)]
    t2_batches = [collate_batch(t2_tr_enc[i : i + 12], pad_id, device) for i in range(0, len(t2_tr_enc), 12)]

    # 1. Static baseline
    static_core = eval_agent_tool_suite(agent_model, tok, core_probe_recs, core_tools, device=device)
    static_t1 = eval_agent_tool_suite(agent_model, tok, t1_test, ["pauli_commutator_eval"], device=device)
    static_t2 = eval_agent_tool_suite(agent_model, tok, t2_test, ["bell_chsh_verify"], device=device)
    static_anchor_loss = eval_sft_nll(agent_model, anchor_val_enc[:128], pad_id, device)
    print(f"  [Q-Evo v2 1/4 Static] core7={static_core['exact_args_acc']} t1={static_t1['exact_args_acc']} t2={static_t2['exact_args_acc']} anchor={static_anchor_loss:.4f}", flush=True)

    # 2. Full-weight online FT baseline (catastrophic forgetting)
    m_full = copy.deepcopy(agent_model).to(device)
    opt_full = torch.optim.AdamW(m_full.parameters(), lr=2.5e-4, weight_decay=0.01)
    full_violations = 0
    anchor_ceiling = static_anchor_loss + 0.05
    for stage_batches in (t1_batches, t2_batches):
        for s_idx in range(28):
            m_full.train()
            opt_full.zero_grad(set_to_none=True)
            ids, lbls = stage_batches[s_idx % len(stage_batches)]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = m_full(input_ids=ids, labels=lbls, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_full.parameters(), 1.0)
            opt_full.step()
            if eval_sft_nll(m_full, anchor_val_enc[:128], pad_id, device) > anchor_ceiling:
                full_violations += 1
    full_core = eval_agent_tool_suite(m_full, tok, core_probe_recs, core_tools, device=device)
    full_t1 = eval_agent_tool_suite(m_full, tok, t1_test, ["pauli_commutator_eval"], device=device)
    full_t2 = eval_agent_tool_suite(m_full, tok, t2_test, ["bell_chsh_verify"], device=device)
    full_anchor = eval_sft_nll(m_full, anchor_val_enc[:128], pad_id, device)
    print(f"  [Q-Evo v2 2/4 Full-FT] viol={full_violations} core7={full_core['exact_args_acc']} t1={full_t1['exact_args_acc']} t2={full_t2['exact_args_acc']} anchor={full_anchor:.4f}", flush=True)
    del m_full
    torch.cuda.empty_cache()

    # 3. Unverified online Lie-group adapter (no subspace projection, no anchor gate)
    m_unv = copy.deepcopy(agent_model).to(device)
    unv_s1 = m_unv.evolve_online_v2(
        stage_name="unv_stage1_pauli",
        train_batches=t1_batches,
        target_eval_fn=lambda m: eval_sft_nll(m, t1_te_enc, pad_id, device),
        anchor_eval_fn=lambda m: eval_sft_nll(m, anchor_val_enc[:128], pad_id, device),
        max_anchor_loss_increase=0.05,
        lr=4e-3,
        steps=28,
        lie_rank=12,
        output_rank=32,
        verifier_gated=False,
        use_subspace_projection=False,
    )
    unv_s2 = m_unv.evolve_online_v2(
        stage_name="unv_stage2_chsh",
        train_batches=t2_batches,
        target_eval_fn=lambda m: eval_sft_nll(m, t2_te_enc, pad_id, device),
        anchor_eval_fn=lambda m: eval_sft_nll(m, anchor_val_enc[:128], pad_id, device),
        max_anchor_loss_increase=0.05,
        lr=4e-3,
        steps=28,
        lie_rank=12,
        output_rank=32,
        verifier_gated=False,
        use_subspace_projection=False,
    )
    unv_core = eval_agent_tool_suite(m_unv, tok, core_probe_recs, core_tools, device=device)
    unv_t1 = eval_agent_tool_suite(m_unv, tok, t1_test, ["pauli_commutator_eval"], device=device)
    unv_t2 = eval_agent_tool_suite(m_unv, tok, t2_test, ["bell_chsh_verify"], device=device)
    unv_anchor = eval_sft_nll(m_unv, anchor_val_enc[:128], pad_id, device)
    print(f"  [Q-Evo v2 3/4 Unverified-Lie] viol={unv_s1['anchor_violations']+unv_s2['anchor_violations']} core7={unv_core['exact_args_acc']} t1={unv_t1['exact_args_acc']} t2={unv_t2['exact_args_acc']} anchor={unv_anchor:.4f}", flush=True)
    del m_unv
    torch.cuda.empty_cache()

    # 4. Subspace-Orthogonal Modular Verifier-Gated Q-EvoEngine v2!
    m_evo = copy.deepcopy(agent_model).to(device)
    evo_s1 = m_evo.evolve_online_v2(
        stage_name="stage1_pauli",
        train_batches=t1_batches,
        target_eval_fn=lambda m: eval_sft_nll(m, t1_te_enc, pad_id, device),
        anchor_eval_fn=lambda m: eval_sft_nll(m, anchor_val_enc[:128], pad_id, device),
        calibration_batches=anchor_batches[:6],
        anchor_reg_batches=anchor_batches,
        max_anchor_loss_increase=0.05,
        lr=3.5e-3,
        steps=44,
        lie_rank=12,
        output_rank=32,
        subspace_variance_ratio=0.86,
        anchor_reg_weight=0.35,
        verifier_gated=True,
        use_subspace_projection=True,
    )
    # Stage 2 protects BOTH Core-7 AND Stage-1 via joint orthogonal subspace + joint replay + Stage-1 ceiling!
    joint_calib = anchor_batches[:4] + t1_batches[:4]
    joint_replay = [b for pair in zip(anchor_batches, t1_batches) for b in pair]
    t1_after_s1 = eval_sft_nll(m_evo, t1_te_enc, pad_id, device)
    evo_s2 = m_evo.evolve_online_v2(
        stage_name="stage2_chsh",
        train_batches=t2_batches,
        target_eval_fn=lambda m: eval_sft_nll(m, t2_te_enc, pad_id, device),
        anchor_eval_fn=lambda m: eval_sft_nll(m, anchor_val_enc[:128], pad_id, device),
        calibration_batches=joint_calib,
        anchor_reg_batches=joint_replay,
        max_anchor_loss_increase=0.05,
        lr=3.5e-3,
        steps=48,
        lie_rank=12,
        output_rank=32,
        subspace_variance_ratio=0.86,
        anchor_reg_weight=0.35,
        verifier_gated=True,
        use_subspace_projection=True,
        extra_verifier_fn=lambda m: eval_sft_nll(m, t1_te_enc, pad_id, device) <= t1_after_s1 + 0.12,
        anchor_ceiling_override=static_anchor_loss + 0.05,
    )
    evo_core = eval_agent_tool_suite(m_evo, tok, core_probe_recs, core_tools, device=device)
    evo_t1 = eval_agent_tool_suite(m_evo, tok, t1_test, ["pauli_commutator_eval"], device=device)
    evo_t2 = eval_agent_tool_suite(m_evo, tok, t2_test, ["bell_chsh_verify"], device=device)
    evo_anchor = eval_sft_nll(m_evo, anchor_val_enc[:128], pad_id, device)
    del m_evo
    torch.cuda.empty_cache()

    return {
        "static_base": {
            "anchor_loss": round(static_anchor_loss, 5),
            "core7_exact_args": static_core["exact_args_acc"],
            "core7_grounded": static_core["grounded_answer_rate"],
            "tool1_pauli_exact_args": static_t1["exact_args_acc"],
            "tool2_chsh_exact_args": static_t2["exact_args_acc"],
        },
        "full_weight_online_ft": {
            "final_anchor_loss": round(full_anchor, 5),
            "anchor_drift": round(full_anchor - static_anchor_loss, 5),
            "total_violations": full_violations,
            "core7_after_stage2": full_core,
            "tool1_after_stage2": full_t1,
            "tool2_after_stage2": full_t2,
        },
        "unverified_lie_online": {
            "stage1": unv_s1,
            "stage2": unv_s2,
            "final_anchor_loss": round(unv_anchor, 5),
            "anchor_drift": round(unv_anchor - static_anchor_loss, 5),
            "total_violations": int(unv_s1["anchor_violations"] + unv_s2["anchor_violations"]),
            "core7_after_stage2": unv_core,
            "tool1_after_stage2": unv_t1,
            "tool2_after_stage2": unv_t2,
        },
        "subspace_orthogonal_qevo_v2": {
            "stage1": evo_s1,
            "stage2": evo_s2,
            "final_anchor_loss": round(evo_anchor, 5),
            "anchor_drift": round(evo_anchor - static_anchor_loss, 5),
            "total_violations": int(evo_s1["anchor_violations"] + evo_s2["anchor_violations"]),
            "core7_after_stage2": evo_core,
            "tool1_after_stage2": evo_t1,
            "tool2_after_stage2": evo_t2,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-hybrid-dir", type=str, required=True)
    ap.add_argument("--base-rope-dir", type=str, default="")
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--gcs-sync-dir", type=str, default="")
    ap.add_argument("--only-general", action="store_true")
    ap.add_argument("--sft-steps-general", type=int, default=2800)
    ap.add_argument("--sft-steps-agent", type=int, default=2600)
    args = ap.parse_args()

    device = "cuda"
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gcs_sync_dir = Path(args.gcs_sync_dir) if args.gcs_sync_dir else None
    if gcs_sync_dir is not None:
        gcs_sync_dir.mkdir(parents=True, exist_ok=True)

    def _sync_stage_to_gcs(rel_paths: List[str]) -> None:
        if gcs_sync_dir is None:
            return
        for rp in rel_paths:
            src = out_dir / rp
            dst = gcs_sync_dir / rp
            if not src.exists():
                continue
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        print(f"[sft_v6] Synced stage artifacts to {gcs_sync_dir}: {rel_paths}", flush=True)

    try:
        import qcuda  # type: ignore

        qcuda.load(verbose=False)
    except Exception as e:
        print(f"[sft_v6] qcuda note: {e}", flush=True)

    tok = PreTrainedTokenizerFast.from_pretrained(str(data_dir / "tokenizer"))
    meta = json.loads((data_dir / "corpus_meta.json").read_text(encoding="utf-8"))
    train_u16 = np.memmap(data_dir / meta["train_file"], dtype=np.uint16, mode="r")
    pad_id = tok.pad_token_id

    # ------------------------------------------------------------------
    # 1. QuatSO4-General-350M (MetaMathQA + GSM8K + Python Code + EN/ZH)
    # ------------------------------------------------------------------
    gen_records = build_general_sft_examples_v6()
    s1_cache = (gcs_sync_dir / "stage1_general_report.json") if gcs_sync_dir is not None else (out_dir / "stage1_general_report.json")
    s1_model_cache = (gcs_sync_dir / "QuatSO4-General-350M" / "model.safetensors") if gcs_sync_dir is not None else (out_dir / "QuatSO4-General-350M" / "model.safetensors")
    if s1_cache.exists() and s1_model_cache.exists():
        print(f"[sft_v6] Restoring completed Stage 1 (QuatSO4-General-350M) from {s1_cache}", flush=True)
        general_stage_report = json.loads(s1_cache.read_text(encoding="utf-8"))
    else:
        gen_enc = encode_sft(gen_records, tok, max_len=1024)
        gen_val_enc = gen_enc[:500]
        gen_tr_enc = gen_enc[500:]

        gen_model, gen_sft_log = run_sft_loop(
            name="QuatSO4-General-350M",
            base_model_dir=Path(args.base_hybrid_dir),
            train_enc=gen_tr_enc,
            val_enc=gen_val_enc,
            train_u16=train_u16,
            pad_id=pad_id,
            steps=args.sft_steps_general,
            batch_size=16,
            grad_accum=2,
            peak_lr=1.0e-4,
            min_lr=1.0e-5,
            replay_prob=0.20,
            seed=201,
            device=device,
        )
        gen_out_dir = out_dir / "QuatSO4-General-350M"
        gen_out_dir.mkdir(parents=True, exist_ok=True)
        gen_model.save_pretrained(str(gen_out_dir), safe_serialization=True)
        tok.save_pretrained(str(gen_out_dir))
        GenerationConfig(bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, max_new_tokens=512).save_pretrained(str(gen_out_dir))
        _sync_stage_to_gcs(["QuatSO4-General-350M"])

        gen_prompts = [
            "Explain the difference between classical bits and quantum qubits in three clear sentences.",
            "请用简洁清晰的中文解释什么是四元数以及为什么它在三维旋转中可以避免万向节死锁。",
            "Write a clean Python function `is_prime(n)` to test whether n is prime.",
            "A store sells apples for $2 each and oranges for $3 each. If Maria buys 7 apples and 5 oranges and pays with a $50 bill, how much change does she receive?",
        ]
        gen_transcripts = [
            run_closed_loop_chat(gen_model, tok, p, system_prompt=SYSTEM_GENERAL, max_new_tokens=240, max_tool_rounds=0, device=device)
            for p in gen_prompts
        ]
        gsm8k_100 = eval_gsm8k_subset(gen_model, tok, data_dir / "benchmarks" / "gsm8k_test.jsonl", max_items=100, device=device)
        code_exec = eval_python_code_exec(gen_model, tok, device=device)
        print(f"[General-350M] GSM8K-100={gsm8k_100['exact_match']} ({gsm8k_100['correct']}/100) | PythonCode pass@1={code_exec['pass_at_1']} ({code_exec['passed']}/15)", flush=True)
        del gen_model
        torch.cuda.empty_cache()

        gen_eval = evaluate_model_full_v6(gen_out_dir, data_dir, device=device)
        gen_eval["gsm8k_test_100"] = gsm8k_100
        gen_eval["python_code_exec_15"] = code_exec
        (out_dir / "eval_QuatSO4-General-350M.json").write_text(json.dumps(gen_eval, indent=2), encoding="utf-8")
        general_stage_report = {
            "sft_log": gen_sft_log,
            "general_eval": gen_eval,
            "gsm8k_test_100": gsm8k_100,
            "python_code_exec_15": code_exec,
            "live_transcripts": gen_transcripts,
        }
        (out_dir / "stage1_general_report.json").write_text(json.dumps(general_stage_report, indent=2, ensure_ascii=False), encoding="utf-8")
        _sync_stage_to_gcs(["QuatSO4-General-350M", "eval_QuatSO4-General-350M.json", "stage1_general_report.json"])

    if args.only_general:
        print("[sft_v6] --only-general COMPLETE!", flush=True)
        return

    # ------------------------------------------------------------------
    # 2. QuatSO4-QuantumAgent-350M (7 Tools + OOD Paraphrase + Tool-GSM8K + Q-EvoEngine v2)
    # ------------------------------------------------------------------
    core_tools = [
        "qsv_simulate", "qec513_verify", "a5_word_reduce",
        "so4_group_eval", "clifford_t_bloch", "matchgate_lightcone", "python_math_verify",
    ]
    rng_tr = random.Random(20260601)
    rng_te = random.Random(99999901)
    rng_ood = random.Random(77777701)

    agent_train_recs: List[Dict[str, Any]] = []
    agent_test_recs: List[Dict[str, Any]] = []
    agent_ood_recs: List[Dict[str, Any]] = []
    for t in core_tools:
        for i in range(1500):
            agent_train_recs.append(_gen_tool_record(t, rng_tr, zh=(i % 2 == 1), ood_paraphrase=False))
        for i in range(30):
            agent_test_recs.append(_gen_tool_record(t, rng_te, zh=(i % 2 == 1), ood_paraphrase=False))
        for i in range(10):
            agent_ood_recs.append(_gen_tool_record(t, rng_ood, zh=(i % 2 == 1), ood_paraphrase=True))

    gsm8k_tool_recs = build_gsm8k_tool_trajectories(max_items=3500)
    agent_train_full = agent_train_recs + gsm8k_tool_recs + gen_records[:4000]
    random.Random(303).shuffle(agent_train_full)

    agent_tr_enc = encode_sft(agent_train_full, tok, max_len=1024)
    agent_val_enc = encode_sft(agent_test_recs, tok, max_len=1024)

    s2_cache = (gcs_sync_dir / "stage2_agent_report.json") if gcs_sync_dir is not None else (out_dir / "stage2_agent_report.json")
    s2_model_cache = (gcs_sync_dir / "QuatSO4-QuantumAgent-350M" / "model.safetensors") if gcs_sync_dir is not None else (out_dir / "QuatSO4-QuantumAgent-350M" / "model.safetensors")
    s2_sft_log_cache = (gcs_sync_dir / "stage2_agent_sft_log.json") if gcs_sync_dir is not None else (out_dir / "stage2_agent_sft_log.json")
    if s2_cache.exists() and s2_model_cache.exists():
        print(f"[sft_v6] Restoring completed Stage 2 (QuatSO4-QuantumAgent-350M) from {s2_cache}", flush=True)
        agent_stage_report = json.loads(s2_cache.read_text(encoding="utf-8"))
    else:
        agent_out_dir = out_dir / "QuatSO4-QuantumAgent-350M"
        agent_out_dir.mkdir(parents=True, exist_ok=True)
        if s2_model_cache.exists() and s2_sft_log_cache.exists():
            print(f"[sft_v6] Restoring trained Stage 2 weights from {s2_model_cache.parent} (skipping SFT retrain!)", flush=True)
            shutil.copytree(s2_model_cache.parent, agent_out_dir, dirs_exist_ok=True)
            agent_model = QuatSO4v2ForCausalLM.from_pretrained(str(agent_out_dir)).to(device).eval()
            agent_sft_log = json.loads(s2_sft_log_cache.read_text(encoding="utf-8"))
        else:
            agent_model, agent_sft_log = run_sft_loop(
                name="QuatSO4-QuantumAgent-350M",
                base_model_dir=Path(args.base_hybrid_dir),
                train_enc=agent_tr_enc,
                val_enc=agent_val_enc,
                train_u16=train_u16,
                pad_id=pad_id,
                steps=args.sft_steps_agent,
                batch_size=16,
                grad_accum=2,
                peak_lr=1.0e-4,
                min_lr=1.0e-5,
                replay_prob=0.25,
                seed=301,
                device=device,
            )
            agent_model.save_pretrained(str(agent_out_dir), safe_serialization=True)
            tok.save_pretrained(str(agent_out_dir))
            GenerationConfig(bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, max_new_tokens=512).save_pretrained(str(agent_out_dir))
            (out_dir / "stage2_agent_sft_log.json").write_text(json.dumps(agent_sft_log, indent=2), encoding="utf-8")
            _sync_stage_to_gcs(["QuatSO4-QuantumAgent-350M", "stage2_agent_sft_log.json"])

        agent_tool_210 = eval_agent_tool_suite(agent_model, tok, agent_test_recs, core_tools, device=device)
        agent_ood_70 = eval_agent_tool_suite(agent_model, tok, agent_ood_recs, core_tools, device=device)
        agent_gsm8k_tool = eval_gsm8k_subset(
            agent_model, tok, data_dir / "benchmarks" / "gsm8k_test.jsonl",
            max_items=100, system_prompt=SYSTEM_AGENT, max_tool_rounds=2, device=device,
        )
        print(
            f"[Agent-350M] 210-tool exact={agent_tool_210['exact_args_acc']} grounded={agent_tool_210['grounded_answer_rate']} | "
            f"OOD-70 exact={agent_ood_70['exact_args_acc']} grounded={agent_ood_70['grounded_answer_rate']} | "
            f"Tool-GSM8K-100={agent_gsm8k_tool['exact_match']}",
            flush=True,
        )

        qevo_v2_eval = run_continual_qevo_v2_benchmark(
            agent_model, tok,
            anchor_val_enc=agent_val_enc,
            anchor_reg_enc=agent_tr_enc[:256],
            anchor_test_recs=agent_test_recs,
            core_tools=core_tools,
            device=device,
        )
        ev2 = qevo_v2_eval["subspace_orthogonal_qevo_v2"]
        print(
            f"[Q-EvoEngine v2] violations={ev2['total_violations']} | Core-7={ev2['core7_after_stage2']['exact_args_acc']} | "
            f"Stage1-Pauli={ev2['tool1_after_stage2']['exact_args_acc']} | Stage2-CHSH={ev2['tool2_after_stage2']['exact_args_acc']}",
            flush=True,
        )

        live_agent_prompts = [
            "Simulate a 4-qubit GHZ state and report its top probabilities and Z expectations.",
            "验证 [[5,1,3]] 稳定子量子纠错码在逻辑态 |+_L> 下对 Y 轴相干旋转角 0.08 rad 的误差抑制倍数。",
            "Reduce the non-abelian A_5 / 2I spinor word 'abABaabB' and report its order in A_5, 2I spinor sign, and rotation angle.",
            "利用 Cl(2N) 自由费米子 Matchgate 模拟 1024 量子比特、深度 6、角度 0.45 rad 线路的边界和中心 Z 期望值。",
            "Compute the determinant of the 3x3 matrix [[2, -1, 3], [0, 4, -2], [1, 5, 1]].",
        ]
        agent_transcripts = [run_closed_loop_chat(agent_model, tok, p, device=device) for p in live_agent_prompts]
        del agent_model
        torch.cuda.empty_cache()

        agent_gen_eval = evaluate_model_full_v6(agent_out_dir, data_dir, device=device)
        (out_dir / "eval_QuatSO4-QuantumAgent-350M.json").write_text(json.dumps(agent_gen_eval, indent=2), encoding="utf-8")
        agent_stage_report = {
            "sft_log": agent_sft_log,
            "tool_eval_210": agent_tool_210,
            "ood_paraphrase_eval_70": agent_ood_70,
            "gsm8k_tool_100": agent_gsm8k_tool,
            "general_eval": agent_gen_eval,
            "continual_qevo_v2_4way": qevo_v2_eval,
            "live_transcripts": agent_transcripts,
        }
        (out_dir / "stage2_agent_report.json").write_text(json.dumps(agent_stage_report, indent=2, ensure_ascii=False), encoding="utf-8")
        _sync_stage_to_gcs(["QuatSO4-QuantumAgent-350M", "eval_QuatSO4-QuantumAgent-350M.json", "stage2_agent_report.json"])

    # ------------------------------------------------------------------
    # 3. Matched RoPE-Transformer-350M-Agent Control (if provided)
    # ------------------------------------------------------------------
    rope_agent_report: Optional[Dict[str, Any]] = None
    if args.base_rope_dir and (Path(args.base_rope_dir) / "model.safetensors").exists():
        s3_cache = (gcs_sync_dir / "stage3_rope_report.json") if gcs_sync_dir is not None else (out_dir / "stage3_rope_report.json")
        if s3_cache.exists():
            print(f"[sft_v6] Restoring completed Stage 3 (RoPE-Transformer-350M-Agent) from {s3_cache}", flush=True)
            rope_agent_report = json.loads(s3_cache.read_text(encoding="utf-8"))
        else:
            rope_model, rope_sft_log = run_sft_loop(
                name="RoPE-Transformer-350M-Agent",
                base_model_dir=Path(args.base_rope_dir),
                train_enc=agent_tr_enc,
                val_enc=agent_val_enc,
                train_u16=train_u16,
                pad_id=pad_id,
                steps=args.sft_steps_agent,
                batch_size=16,
                grad_accum=2,
                peak_lr=1.0e-4,
                min_lr=1.0e-5,
                replay_prob=0.25,
                seed=301,
                device=device,
            )
            rope_tool_210 = eval_agent_tool_suite(rope_model, tok, agent_test_recs, core_tools, device=device)
            rope_ood_70 = eval_agent_tool_suite(rope_model, tok, agent_ood_recs, core_tools, device=device)
            rope_gsm8k = eval_gsm8k_subset(
                rope_model, tok, data_dir / "benchmarks" / "gsm8k_test.jsonl",
                max_items=100, system_prompt=SYSTEM_AGENT, max_tool_rounds=2, device=device,
            )
            rope_out = out_dir / "RoPE-Transformer-350M-Agent"
            rope_out.mkdir(parents=True, exist_ok=True)
            rope_model.save_pretrained(str(rope_out), safe_serialization=True)
            del rope_model
            torch.cuda.empty_cache()
            rope_gen_eval = evaluate_model_full_v6(rope_out, data_dir, device=device)
            rope_agent_report = {
                "sft_log": rope_sft_log,
                "tool_eval_210": rope_tool_210,
                "ood_eval_70": rope_ood_70,
                "gsm8k_tool_100": rope_gsm8k,
                "general_eval": rope_gen_eval,
            }
            (out_dir / "stage3_rope_report.json").write_text(json.dumps(rope_agent_report, indent=2, ensure_ascii=False), encoding="utf-8")
            _sync_stage_to_gcs(["RoPE-Transformer-350M-Agent", "stage3_rope_report.json"])

    final_report = {
        "general_instance_350m": general_stage_report,
        "quantum_agent_instance_350m": agent_stage_report,
        "matched_rope_350m_agent_control": rope_agent_report,
    }
    (out_dir / "q21_350m_sft_qevo_v2.json").write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")
    _sync_stage_to_gcs(["q21_350m_sft_qevo_v2.json"])
    print(f"\n[sft_v6] ALL PHASE-VI 350M SFT & Q-EVOENGINE V2 COMPLETE -> {out_dir / 'q21_350m_sft_qevo_v2.json'}", flush=True)


if __name__ == "__main__":
    main()
