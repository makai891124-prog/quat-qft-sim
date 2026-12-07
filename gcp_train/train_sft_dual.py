"""Phase-V Stage-2 Dual Post-Training & Evaluation Suite (125M Scale).

Branches TWO open-source flagship models from our 1B-token QuatSO4-Hybrid-125M base
(plus a matched RoPE-Transformer-125M control for rigorous architectural comparison):
  1. QuatSO4-General-125M      -- General-purpose bilingual (EN+ZH) instruction, STEM, math & code model
  2. QuatSO4-QuantumAgent-125M -- Quantum-coupled Strong AI Agent with 7 deterministic exact verifiers
                                  (6 quantum physics/algebra engines + AST-sandboxed python_math_verify)
                                  and sequential multi-tool online Lie-group Q-EvoEngine self-evolution.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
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

from eval_benchmarks import evaluate_model_full
from modeling_quat_so4 import QuatSO4ForCausalLM
from qagent_tools_v5 import execute_tool_call, parse_tool_call

SYSTEM_GENERAL = (
    "You are QuatSO4-General-125M, a helpful bilingual (English and Chinese) AI assistant "
    "built on a native Lean-4-certified SO(4) quaternion, Cl(2d) Matchgate, and CPTP quantum-channel architecture. "
    "Answer clearly, concisely, and accurately."
)

SYSTEM_AGENT = (
    "You are QuatSO4-QuantumAgent-125M, a quantum-coupled scientific and mathematical AI agent. "
    "For exact quantum simulation, QEC, Lie group algebra, Matchgate evolution, or mathematical verification, "
    "emit a single JSON call inside <|tool_call|>...</|/tool_call|> and report the exact verified result "
    "from <|tool_result|>...</|/tool_result|> followed by <|verified|>."
)


# ---------------------------------------------------------------------------
# Deterministic Tool Trajectory Generator (7 Core Tools + 2 Unseen Online Tools)
# ---------------------------------------------------------------------------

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


def _gen_tool_record(tool: str, rng: random.Random, zh: bool) -> Dict[str, Any]:
    if tool == "qsv_simulate":
        kind = rng.choice(["ghz", "w_state", "qft", "bell", "custom"])
        if kind == "ghz":
            n = rng.randint(2, 8)
            args = {"n_qubits": n, "preset": "ghz"}
            user = (f"请用量子态矢量模拟器计算 {n} 量子比特 GHZ 态的测量概率和 Z 期望值。"
                    if zh else f"Simulate a {n}-qubit GHZ state and report its top probabilities and Z expectations.")
            thought = f"Use qsv_simulate with preset=ghz and n_qubits={n}."
        elif kind == "w_state":
            n = rng.randint(3, 6)
            args = {"n_qubits": n, "preset": "w_state"}
            user = (f"模拟 {n} 量子比特 W 态并给出单比特 Z 期望值。"
                    if zh else f"Run an exact simulation of the {n}-qubit W state and report Z expectations.")
            thought = f"Use qsv_simulate with preset=w_state and n_qubits={n}."
        elif kind == "qft":
            n = rng.randint(2, 6)
            b = rng.randint(1, (1 << n) - 1)
            args = {"n_qubits": n, "preset": "qft", "basis_state": b}
            user = (f"对 {n} 量子比特基态 |{b}> 执行精确量子傅里叶变换 (QFT) 并报告均匀概率与相位。"
                    if zh else f"Apply exact {n}-qubit QFT to basis state |{b}> and report uniform probability and phase.")
            thought = f"Use qsv_simulate preset=qft on n_qubits={n}, basis_state={b}."
        elif kind == "bell":
            args = {"n_qubits": 2, "preset": "bell"}
            user = ("制备 2 量子比特贝尔态并验证纠缠熵和测量分布。"
                    if zh else "Prepare a 2-qubit Bell state and verify its entanglement entropy and probabilities.")
            thought = "Use qsv_simulate with preset=bell."
        else:
            n = rng.randint(2, 4)
            theta = round(rng.uniform(0.2, 2.8), 2)
            gates = [["H", 0], ["RY", 1, theta], ["CNOT", 0, 1]]
            if n >= 3:
                gates.append(["CZ", 1, 2])
            args = {"n_qubits": n, "gates": gates}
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
        user = (f"验证 [[5,1,3]] 稳定子量子纠错码在逻辑态 |{lstate}_L> 下对 {axis} 轴相干旋转角 {theta} rad 的误差抑制倍数。"
                if zh else f"Verify the [[5,1,3]] stabilizer QEC code on logical state |{lstate}_L> under uniform {axis}-axis coherent error theta={theta} rad.")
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
        user = (f"化简非阿贝尔二十面体群 A_5 / 二元群 2I 生成元字 '{word}'，给出其阶数、2I 旋量符号及旋转角。"
                if zh else f"Reduce the non-abelian A_5 / 2I spinor word '{word}' and report its order in A_5, 2I spinor sign, and rotation angle.")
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
        user = (f"计算 SO(4) 双侧四元数群作用 exp({wL}) * {h} * conj(exp({wR})) 并检查保范误差。"
                if zh else f"Evaluate the SO(4) paired quaternion action exp({wL}) * {h} * conj(exp({wR})) and check norm preservation.")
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
        user = (f"追踪单比特 Clifford+T 门序列 {json.dumps(gates)} 作用在 |0> 后的布洛赫向量与测量概率。"
                if zh else f"Track the Bloch vector and measurement probabilities of |0> after single-qubit sequence {json.dumps(gates)}.")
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
        user = (f"利用 Cl(2N) 自由费米子 Matchgate 模拟 {n} 量子比特、深度 {depth}、角度 {theta} rad 线路的边界和中心 Z 期望值。"
                if zh else f"Simulate a {n}-qubit depth-{depth} Cl(2N) Matchgate circuit with theta={theta} rad and report boundary/center Z expectations.")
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
            user = (f"请精确计算并验证表达式 {expr} 的数值。" if zh else f"Compute and verify the exact value of {expr}.")
        elif kind == "comb":
            n, k = rng.randint(8, 28), rng.randint(2, 7)
            expr = f"comb({n}, {k})"
            user = (f"计算组合数 C({n}, {k}) 并通过数学沙盒验证。" if zh else f"Compute the binomial coefficient C({n}, {k}) using deterministic verification.")
        elif kind == "trig":
            deg = rng.choice([15, 20, 30, 36, 45, 54, 60, 72, 75])
            expr = f"cos({deg} * pi / 180) ** 2 + sin({deg} * pi / 180) ** 2" if rng.random() < 0.25 else f"round(sin({deg} * pi / 180), 6)"
            user = (f"精确计算三角函数表达式 {expr}。" if zh else f"Evaluate the trigonometric expression {expr}.")
        elif kind == "det":
            m = [[rng.randint(-6, 6) for _ in range(3)] for _ in range(3)]
            expr = f"det({m})"
            user = (f"计算 3x3 矩阵 {m} 的行列式。" if zh else f"Compute the determinant of the 3x3 matrix {m}.")
        elif kind == "eig":
            a, b, d = rng.randint(-5, 5), rng.randint(-5, 5), rng.randint(-5, 5)
            m = [[a, b], [b, d]]
            expr = f"eigvals({m})"
            user = (f"求对称矩阵 {m} 的特征值。" if zh else f"Find the eigenvalues of the symmetric matrix {m}.")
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


def build_general_sft_examples(max_en: int = 8000, max_math: int = 4000, max_zh: int = 3000) -> List[Dict[str, Any]]:
    """Load clean open general instruction + GSM8K train + bilingual ZH instruction datasets."""
    examples: List[Dict[str, Any]] = []

    def add_pair(user: str, assistant: str, tag: str) -> None:
        u = user.strip()
        a = assistant.strip()
        if len(u) < 5 or len(a) < 5 or len(u) + len(a) > 3500:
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

    # 1. Open English instruction (SmolTalk -> Alpaca fallback)
    loaded_en = 0
    for repo, cfg in (("HuggingFaceTB/smol-smoltalk", None), ("tatsu-lab/alpaca", None)):
        try:
            ds = load_dataset(repo, cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
            for row in ds:
                if "messages" in row and isinstance(row["messages"], list) and len(row["messages"]) >= 2:
                    msgs = row["messages"]
                    u, a = "", ""
                    for m_idx in range(len(msgs) - 1):
                        if msgs[m_idx].get("role") == "user" and msgs[m_idx + 1].get("role") == "assistant":
                            u = msgs[m_idx].get("content", "")
                            a = msgs[m_idx + 1].get("content", "")
                            break
                    if not u or not a:
                        continue
                else:
                    inst = row.get("instruction", "")
                    inp = row.get("input", "")
                    u = f"{inst}\n{inp}".strip() if inp else inst
                    a = row.get("output", "")
                add_pair(u, a, "en_instruct")
                loaded_en += 1
                if loaded_en >= max_en:
                    break
            if loaded_en > 1000:
                break
        except Exception as e:
            print(f"[sft_data] EN instruct fallback ({repo}): {e}", flush=True)
    print(f"[sft_data] Loaded {loaded_en} EN general instruction pairs", flush=True)

    # 2. GSM8K train ONLY (test strictly held out!)
    loaded_math = 0
    try:
        ds = load_dataset("openai/gsm8k", "main", split="train")
        for row in ds:
            add_pair(row["question"], row["answer"], "gsm8k_train")
            loaded_math += 1
            if loaded_math >= max_math:
                break
    except Exception as e:
        print(f"[sft_data] GSM8K train error: {e}", flush=True)
    print(f"[sft_data] Loaded {loaded_math} GSM8K math train pairs", flush=True)

    # 3. Chinese instruction QA
    loaded_zh = 0
    for repo in ("shibing624/alpaca-zh", "silk-road/alpaca-data-gpt4-chinese", "BelleGroup/train_0.5M_CN"):
        try:
            ds = load_dataset(repo, split="train", streaming=True)
            for row in ds:
                inst = row.get("instruction") or row.get("instruction_zh") or ""
                inp = row.get("input") or row.get("input_zh") or ""
                out = row.get("output") or row.get("output_zh") or ""
                u = f"{inst}\n{inp}".strip() if inp else inst
                add_pair(u, out, "zh_instruct")
                loaded_zh += 1
                if loaded_zh >= max_zh:
                    break
            if loaded_zh > 500:
                break
        except Exception as e:
            print(f"[sft_data] ZH instruct fallback ({repo}): {e}", flush=True)
    print(f"[sft_data] Loaded {loaded_zh} ZH instruction pairs", flush=True)

    random.Random(2026).shuffle(examples)
    return examples


def encode_sft(records: List[Dict[str, Any]], tok: PreTrainedTokenizerFast, max_len: int = 1024) -> List[Tuple[List[int], List[int], Dict[str, Any]]]:
    encoded = []
    for rec in records:
        ids: List[int] = []
        lbls: List[int] = []
        for seg in rec["segments"]:
            t = tok.encode(seg["text"], add_special_tokens=False)
            ids.extend(t)
            lbls.extend(t if seg["train"] else [-100] * len(t))
        if len(ids) > max_len:
            ids = ids[:max_len]
            lbls = lbls[:max_len]
        if any(x != -100 for x in lbls[1:]):
            encoded.append((ids, lbls, rec))
    return encoded


def collate_batch(batch: List[Tuple[List[int], List[int], Dict[str, Any]]], pad_id: int, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    ml = max(len(x[0]) for x in batch)
    ml = ((ml + 15) // 16) * 16
    B = len(batch)
    ids = torch.full((B, ml), pad_id, dtype=torch.long)
    lbls = torch.full((B, ml), -100, dtype=torch.long)
    for i, (si, sl, _) in enumerate(batch):
        ids[i, : len(si)] = torch.tensor(si, dtype=torch.long)
        lbls[i, : len(sl)] = torch.tensor(sl, dtype=torch.long)
    return ids.to(device, non_blocking=True), lbls.to(device, non_blocking=True)


@torch.no_grad()
def eval_sft_nll(model: QuatSO4ForCausalLM, val_enc: List[Tuple[List[int], List[int], Dict[str, Any]]], pad_id: int, device: str = "cuda") -> float:
    model.eval()
    tot_l = 0.0
    tot_t = 0
    for i in range(0, len(val_enc), 16):
        ids, lbls = collate_batch(val_enc[i : i + 16], pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, use_cache=False).logits
        sl = logits[:, :-1, :].contiguous().float()
        st = lbls[:, 1:].contiguous()
        m = st != -100
        if m.any():
            tot_l += float(F.cross_entropy(sl.view(-1, sl.size(-1)), st.view(-1), ignore_index=-100, reduction="sum").item())
            tot_t += int(m.sum().item())
    return tot_l / max(tot_t, 1)


def run_sft_loop(
    name: str,
    base_model_dir: Path,
    train_enc: List[Tuple[List[int], List[int], Dict[str, Any]]],
    val_enc: List[Tuple[List[int], List[int], Dict[str, Any]]],
    train_u16: np.memmap,
    pad_id: int,
    steps: int = 1600,
    batch_size: int = 24,
    peak_lr: float = 1.5e-4,
    min_lr: float = 1.5e-5,
    replay_prob: float = 0.15,
    seed: int = 101,
    device: str = "cuda",
) -> Tuple[QuatSO4ForCausalLM, Dict[str, Any]]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed + 77)
    n_seqs = (len(train_u16) - 1) // 1024

    model = QuatSO4ForCausalLM.from_pretrained(str(base_model_dir)).to(device)
    pre_val = eval_sft_nll(model, val_enc[:256], pad_id, device)

    decay, no_decay = [], []
    seen = set()
    for pname, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim < 2 or "norm" in pname or "bias" in pname or "embed" in pname or "thetas" in pname or pname.endswith(".h0"):
            no_decay.append(p)
        else:
            decay.append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0.0}], lr=peak_lr, betas=(0.9, 0.95), fused=True)

    t0 = time.perf_counter()
    warmup = max(50, steps // 15)
    curve = []
    run_l = 0.0
    run_c = 0

    print(f"\n=== [SFT {name}] steps={steps} | bs={batch_size} | pre_val_loss={pre_val:.4f} ===", flush=True)
    for step in range(1, steps + 1):
        if step <= warmup:
            lr = peak_lr * step / warmup
        else:
            prog = (step - warmup) / max(steps - warmup, 1)
            lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        model.train()
        opt.zero_grad(set_to_none=True)
        if rng.random() < replay_prob:
            idxs = np_rng.integers(0, n_seqs, size=batch_size)
            arr = np.stack([train_u16[int(i) * 1024 : int(i) * 1024 + 1025] for i in idxs], axis=0).astype(np.int64)
            t = torch.from_numpy(arr).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=t[:, :-1], labels=t[:, :-1], use_cache=False).loss
        else:
            batch = rng.sample(train_enc, min(batch_size, len(train_enc)))
            ids, lbls = collate_batch(batch, pad_id, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, labels=lbls, use_cache=False).loss
            run_l += float(loss.item())
            run_c += 1

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 200 == 0 or step == steps:
            vl = eval_sft_nll(model, val_enc[:256], pad_id, device)
            tr = run_l / max(run_c, 1)
            run_l = 0.0
            run_c = 0
            rec = {"step": step, "train_loss": round(tr, 4), "val_loss": round(vl, 4), "elapsed_s": round(time.perf_counter() - t0, 1)}
            curve.append(rec)
            print(f"  [SFT {name}] step {step:4d}/{steps} | train={tr:.4f} | val={vl:.4f} ({rec['elapsed_s']:.0f}s)", flush=True)

    post_val = eval_sft_nll(model, val_enc, pad_id, device)
    return model, {
        "name": name,
        "steps": steps,
        "pre_val_loss": round(pre_val, 5),
        "post_val_loss": round(post_val, 5),
        "train_time_sec": round(time.perf_counter() - t0, 1),
        "curve": curve,
    }


@torch.no_grad()
def run_closed_loop_chat(
    model: QuatSO4ForCausalLM,
    tok: PreTrainedTokenizerFast,
    user_prompt: str,
    system_prompt: str = SYSTEM_AGENT,
    max_new_tokens: int = 220,
    max_tool_rounds: int = 1,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Deterministic greedy closed-loop generation with exact tool interception & execution."""
    model.eval()
    eos_id = tok.eos_token_id
    close_tool_id = tok.convert_tokens_to_ids("<|/tool_call|>")
    prompt = f"<|system|>\n{system_prompt}\n<|user|>\n{user_prompt}\n<|assistant|>\n"
    cur_text = prompt
    tool_events: List[Dict[str, Any]] = []

    for _round in range(max_tool_rounds + 1):
        ids = torch.tensor([tok.encode(cur_text, add_special_tokens=False)], dtype=torch.long, device=device)
        stop_ids: Any = eos_id
        if _round < max_tool_rounds and isinstance(close_tool_id, int) and close_tool_id >= 0 and close_tool_id != tok.unk_token_id:
            stop_ids = [eos_id, close_tool_id]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(
                input_ids=ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=stop_ids,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
        gen_ids = out[0, ids.shape[1] :].tolist()
        gen_txt = tok.decode(gen_ids, skip_special_tokens=False)

        # Truncate cleanly at <|eos|> if present
        if "<|eos|>" in gen_txt:
            gen_txt = gen_txt.split("<|eos|>", 1)[0]

        if "<|/tool_call|>" in gen_txt and _round < max_tool_rounds:
            prefix = gen_txt.split("<|/tool_call|>", 1)[0] + "<|/tool_call|>"
            call_obj = parse_tool_call(prefix)
            if call_obj is not None:
                res = execute_tool_call(call_obj)
                res_json = json.dumps(res, ensure_ascii=False, separators=(",", ":"))
                tool_events.append({"call": call_obj, "result": res})
                cur_text = cur_text + prefix + f"\n<|tool_result|>{res_json}<|/tool_result|>\n"
                continue
        cur_text = cur_text + gen_txt
        break

    assistant_reply = cur_text[len(prompt) :]
    return {"user": user_prompt, "response": assistant_reply, "tool_events": tool_events}


def _args_match(exp: Dict[str, Any], act: Dict[str, Any]) -> bool:
    if exp.get("tool") != act.get("tool"):
        return False
    ea, aa = exp.get("args", exp), act.get("args", act)
    if not isinstance(aa, dict):
        return False
    for k, v in ea.items():
        if k not in aa:
            return False
        av = aa[k]
        if isinstance(v, (int, float)) and isinstance(av, (int, float)):
            if abs(float(v) - float(av)) > 1e-2:
                return False
        elif isinstance(v, list) and isinstance(av, list):
            if len(v) != len(av):
                return False
            for x, y in zip(v, av):
                if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                    if abs(float(x) - float(y)) > 1e-2:
                        return False
                elif str(x) != str(y):
                    return False
        else:
            if str(v).strip() != str(av).strip():
                return False
    return True


def _check_grounded(res: Dict[str, Any], response: str) -> bool:
    tail = response.split("<|/tool_result|>", 1)[1] if "<|/tool_result|>" in response else response
    t = res.get("tool", "")
    if t == "qec513_verify":
        return str(res["suppression_factor"]) in tail
    if t == "a5_word_reduce":
        return str(res["order_in_A5"]) in tail and str(res["spinor_sign_2I"]) in tail
    if t == "so4_group_eval":
        return str(res["h_out"][0]) in tail
    if t == "clifford_t_bloch":
        return str(res["prob_0"]) in tail
    if t == "matchgate_lightcone":
        return str(res["z_expectations"]["Z_0"]) in tail
    if t == "qsv_simulate":
        return str(res.get("uniform_prob", res["z_expectations"][0])) in tail
    if t == "python_math_verify":
        return str(res["result"]) in tail
    if t == "pauli_commutator_eval":
        return str(res["anticommuting_sites"]) in tail
    if t == "bell_chsh_verify":
        return str(res["chsh_S"]) in tail
    return True


def eval_agent_tool_suite(
    model: QuatSO4ForCausalLM,
    tok: PreTrainedTokenizerFast,
    test_records: List[Dict[str, Any]],
    tools: List[str],
    device: str = "cuda",
) -> Dict[str, Any]:
    stats = {t: {"n": 0, "valid_json": 0, "right_tool": 0, "exact_args": 0, "exec_verified": 0, "grounded": 0} for t in tools}
    t0 = time.perf_counter()
    for rec in test_records:
        t = rec["tool"]
        if t not in stats:
            continue
        out = run_closed_loop_chat(model, tok, rec["user"], device=device)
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

    tot_n = sum(v["n"] for v in stats.values())
    summary = {
        "total_prompts": tot_n,
        "valid_json_rate": round(sum(v["valid_json"] for v in stats.values()) / max(tot_n, 1), 4),
        "tool_routing_acc": round(sum(v["right_tool"] for v in stats.values()) / max(tot_n, 1), 4),
        "exact_args_acc": round(sum(v["exact_args"] for v in stats.values()) / max(tot_n, 1), 4),
        "exec_verified_rate": round(sum(v["exec_verified"] for v in stats.values()) / max(tot_n, 1), 4),
        "grounded_answer_rate": round(sum(v["grounded"] for v in stats.values()) / max(tot_n, 1), 4),
        "per_tool": stats,
        "eval_time_sec": round(time.perf_counter() - t0, 1),
    }
    return summary


@torch.no_grad()
def eval_gsm8k_subset(
    model: QuatSO4ForCausalLM,
    tok: PreTrainedTokenizerFast,
    gsm8k_jsonl: Path,
    max_items: int = 100,
    device: str = "cuda",
) -> Dict[str, Any]:
    if not gsm8k_jsonl.exists():
        return {"error": "gsm8k_test.jsonl missing"}
    rows = [json.loads(line) for line in gsm8k_jsonl.read_text(encoding="utf-8").splitlines()[:max_items] if line.strip()]
    num_re = re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)")
    last_num_re = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
    correct = 0
    for r in rows:
        m = num_re.search(r["answer"])
        gold = m.group(1).replace(",", "") if m else ""
        out = run_closed_loop_chat(model, tok, r["question"], system_prompt=SYSTEM_GENERAL, max_new_tokens=192, max_tool_rounds=0, device=device)
        resp = out["response"]
        m_pred = num_re.search(resp)
        if m_pred:
            pred = m_pred.group(1).replace(",", "")
        else:
            nums = last_num_re.findall(resp)
            pred = nums[-1].replace(",", "") if nums else ""
        if gold and pred == gold:
            correct += 1
    return {"n": len(rows), "exact_match": round(correct / max(len(rows), 1), 4), "correct": correct}


def run_continual_qevo_benchmark(
    agent_model: QuatSO4ForCausalLM,
    tok: PreTrainedTokenizerFast,
    anchor_val_enc: List[Tuple[List[int], List[int], Dict[str, Any]]],
    anchor_reg_enc: List[Tuple[List[int], List[int], Dict[str, Any]]],
    anchor_test_recs: List[Dict[str, Any]],
    core_tools: List[str],
    device: str = "cuda",
) -> Dict[str, Any]:
    """Sequential Multi-Tool Online Lie-Group Q-EvoEngine on 2 strictly unseen tools:
    Stage 1: pauli_commutator_eval -> Stage 2: bell_chsh_verify
    Compares Static vs Full-Weight Online FT vs Unverified Online vs Verifier-Gated Lie-Group Q-EvoEngine!
    """
    pad_id = tok.pad_token_id
    rng1 = random.Random(9001)
    rng2 = random.Random(9002)

    t1_train = [_gen_tool_record("pauli_commutator_eval", rng1, zh=(i % 2 == 1)) for i in range(96)]
    t1_test = [_gen_tool_record("pauli_commutator_eval", rng1, zh=(i % 2 == 1)) for i in range(24)]
    t2_train = [_gen_tool_record("bell_chsh_verify", rng2, zh=(i % 2 == 1)) for i in range(96)]
    t2_test = [_gen_tool_record("bell_chsh_verify", rng2, zh=(i % 2 == 1)) for i in range(24)]

    # Balanced 28-prompt core-tool retention probe (4 held-out prompts per each of the 7 core tools)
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

    # 1. Static baseline (zero-shot on unseen tools)
    static_core = eval_agent_tool_suite(agent_model, tok, core_probe_recs, core_tools, device=device)
    static_t1 = eval_agent_tool_suite(agent_model, tok, t1_test, ["pauli_commutator_eval"], device=device)
    static_t2 = eval_agent_tool_suite(agent_model, tok, t2_test, ["bell_chsh_verify"], device=device)
    static_anchor_loss = eval_sft_nll(agent_model, anchor_val_enc[:128], pad_id, device)

    # 2. Unverified online evolution (no verifier gate, no anchor regularization)
    m_unv = copy.deepcopy(agent_model).to(device)
    unv_s1 = m_unv.evolve_online(
        train_batches=t1_batches,
        target_eval_fn=lambda m: eval_sft_nll(m, t1_te_enc, pad_id, device),
        anchor_eval_fn=lambda m: eval_sft_nll(m, anchor_val_enc[:128], pad_id, device),
        max_anchor_loss_increase=0.05,
        lr=4e-3,
        steps=24,
        rank=16,
        verifier_gated=False,
    )
    unv_s2 = m_unv.evolve_online(
        train_batches=t2_batches,
        target_eval_fn=lambda m: eval_sft_nll(m, t2_te_enc, pad_id, device),
        anchor_eval_fn=lambda m: eval_sft_nll(m, anchor_val_enc[:128], pad_id, device),
        max_anchor_loss_increase=0.05,
        lr=4e-3,
        steps=24,
        rank=16,
        verifier_gated=False,
    )
    unv_core_after = eval_agent_tool_suite(m_unv, tok, core_probe_recs, core_tools, device=device)
    unv_t1_after = eval_agent_tool_suite(m_unv, tok, t1_test, ["pauli_commutator_eval"], device=device)
    unv_t2_after = eval_agent_tool_suite(m_unv, tok, t2_test, ["bell_chsh_verify"], device=device)
    unv_anchor_final = eval_sft_nll(m_unv, anchor_val_enc[:128], pad_id, device)
    del m_unv
    torch.cuda.empty_cache()

    # 2b. Full-weight online fine-tuning baseline (classic catastrophic forgetting)
    m_full = copy.deepcopy(agent_model).to(device)
    opt_full = torch.optim.AdamW(m_full.parameters(), lr=3e-4, weight_decay=0.01)
    full_violations = 0
    anchor_ceiling = static_anchor_loss + 0.05
    for stage_batches in (t1_batches, t2_batches):
        for s_idx in range(24):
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
    full_core_after = eval_agent_tool_suite(m_full, tok, core_probe_recs, core_tools, device=device)
    full_t1_after = eval_agent_tool_suite(m_full, tok, t1_test, ["pauli_commutator_eval"], device=device)
    full_t2_after = eval_agent_tool_suite(m_full, tok, t2_test, ["bell_chsh_verify"], device=device)
    full_anchor_final = eval_sft_nll(m_full, anchor_val_enc[:128], pad_id, device)
    del m_full
    torch.cuda.empty_cache()

    # 3. Verifier-Gated Continual Lie-Group Q-EvoEngine (with anchor orthogonal regularization + Stage-1 replay!)
    m_evo = copy.deepcopy(agent_model).to(device)
    added_params = m_evo.attach_lie_adapters(rank=16)
    evo_s1 = m_evo.evolve_online(
        train_batches=t1_batches,
        target_eval_fn=lambda m: eval_sft_nll(m, t1_te_enc, pad_id, device),
        anchor_eval_fn=lambda m: eval_sft_nll(m, anchor_val_enc[:128], pad_id, device),
        max_anchor_loss_increase=0.05,
        lr=4e-3,
        steps=32,
        rank=16,
        verifier_gated=True,
        anchor_reg_batches=anchor_batches,
        anchor_reg_weight=0.45,
    )
    # Stage 2 protects BOTH original anchor AND newly acquired Stage-1 skill!
    combined_anchor_reg = [b for pair in zip(anchor_batches, t1_batches) for b in pair]
    evo_s2 = m_evo.evolve_online(
        train_batches=t2_batches,
        target_eval_fn=lambda m: eval_sft_nll(m, t2_te_enc, pad_id, device),
        anchor_eval_fn=lambda m: eval_sft_nll(m, anchor_val_enc[:128], pad_id, device),
        max_anchor_loss_increase=0.05,
        lr=4e-3,
        steps=32,
        rank=16,
        verifier_gated=True,
        anchor_reg_batches=combined_anchor_reg,
        anchor_reg_weight=0.45,
    )
    evo_core_after = eval_agent_tool_suite(m_evo, tok, core_probe_recs, core_tools, device=device)
    evo_t1_after = eval_agent_tool_suite(m_evo, tok, t1_test, ["pauli_commutator_eval"], device=device)
    evo_t2_after = eval_agent_tool_suite(m_evo, tok, t2_test, ["bell_chsh_verify"], device=device)
    evo_anchor_final = eval_sft_nll(m_evo, anchor_val_enc[:128], pad_id, device)
    del m_evo
    torch.cuda.empty_cache()

    return {
        "lie_adapter_params": added_params,
        "static_base": {
            "anchor_loss": round(static_anchor_loss, 5),
            "core7_exact_args": static_core["exact_args_acc"],
            "core7_grounded": static_core["grounded_answer_rate"],
            "unseen_tool1_exact_args": static_t1["exact_args_acc"],
            "unseen_tool2_exact_args": static_t2["exact_args_acc"],
        },
        "full_weight_online_ft": {
            "final_anchor_loss": round(full_anchor_final, 5),
            "anchor_drift": round(full_anchor_final - static_anchor_loss, 5),
            "total_violations": full_violations,
            "core7_after_stage2": full_core_after,
            "tool1_after_stage2": full_t1_after,
            "tool2_after_stage2": full_t2_after,
        },
        "unverified_online": {
            "stage1": unv_s1,
            "stage2": unv_s2,
            "final_anchor_loss": round(unv_anchor_final, 5),
            "anchor_drift": round(unv_anchor_final - static_anchor_loss, 5),
            "total_violations": int(unv_s1["anchor_violations"] + unv_s2["anchor_violations"]),
            "core7_after_stage2": unv_core_after,
            "tool1_after_stage2": unv_t1_after,
            "tool2_after_stage2": unv_t2_after,
        },
        "verifier_gated_qevo": {
            "stage1": evo_s1,
            "stage2": evo_s2,
            "final_anchor_loss": round(evo_anchor_final, 5),
            "anchor_drift": round(evo_anchor_final - static_anchor_loss, 5),
            "total_violations": int(evo_s1["anchor_violations"] + evo_s2["anchor_violations"]),
            "core7_after_stage2": evo_core_after,
            "tool1_after_stage2": evo_t1_after,
            "tool2_after_stage2": evo_t2_after,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-hybrid-dir", type=str, required=True)
    ap.add_argument("--base-rope-dir", type=str, default="")
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--sft-steps-general", type=int, default=1600)
    ap.add_argument("--sft-steps-agent", type=int, default=1800)
    args = ap.parse_args()

    device = "cuda"
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Compile qcuda once cleanly
    try:
        import qcuda  # type: ignore

        qcuda.load(verbose=False)
    except Exception as e:
        print(f"[sft] qcuda note: {e}", flush=True)

    tok = PreTrainedTokenizerFast.from_pretrained(str(data_dir / "tokenizer"))
    meta = json.loads((data_dir / "corpus_meta.json").read_text(encoding="utf-8"))
    train_u16 = np.memmap(data_dir / meta["train_file"], dtype=np.uint16, mode="r")
    pad_id = tok.pad_token_id

    # ------------------------------------------------------------------
    # 1. Build General SFT Dataset & Train QuatSO4-General-125M
    # ------------------------------------------------------------------
    gen_records = build_general_sft_examples(max_en=8000, max_math=4000, max_zh=3000)
    gen_enc = encode_sft(gen_records, tok, max_len=1024)
    gen_val_enc = gen_enc[:400]
    gen_tr_enc = gen_enc[400:]

    gen_model, gen_sft_log = run_sft_loop(
        name="QuatSO4-General-125M",
        base_model_dir=Path(args.base_hybrid_dir),
        train_enc=gen_tr_enc,
        val_enc=gen_val_enc,
        train_u16=train_u16,
        pad_id=pad_id,
        steps=args.sft_steps_general,
        batch_size=24,
        peak_lr=1.5e-4,
        min_lr=1.5e-5,
        replay_prob=0.15,
        seed=201,
        device=device,
    )
    gen_out_dir = out_dir / "QuatSO4-General-125M"
    gen_out_dir.mkdir(parents=True, exist_ok=True)
    gen_model.save_pretrained(str(gen_out_dir), safe_serialization=True)
    tok.save_pretrained(str(gen_out_dir))
    GenerationConfig(bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, max_new_tokens=512).save_pretrained(str(gen_out_dir))

    # Sample live general transcripts
    gen_prompts = [
        "Explain the difference between classical bits and quantum qubits in three clear sentences.",
        "请用简洁清晰的中文解释什么是四元数以及为什么它在三维旋转中可以避免万向节死锁。",
        "Write a clean Python function to compute the n-th Fibonacci number iteratively.",
        "If a train travels 240 km in 3 hours, what is its average speed in km/h and m/s?",
    ]
    gen_transcripts = [
        run_closed_loop_chat(gen_model, tok, p, system_prompt=SYSTEM_GENERAL, max_new_tokens=200, max_tool_rounds=0, device=device)
        for p in gen_prompts
    ]
    gsm8k_res = eval_gsm8k_subset(gen_model, tok, data_dir / "benchmarks" / "gsm8k_test.jsonl", max_items=100, device=device)
    print(f"[General Eval] GSM8K-100 test exact_match={gsm8k_res}", flush=True)
    del gen_model
    torch.cuda.empty_cache()

    gen_eval = evaluate_model_full(gen_out_dir, data_dir, out_dir / "eval_QuatSO4-General-125M.json", device=device)
    gen_eval["gsm8k_test_100"] = gsm8k_res

    # ------------------------------------------------------------------
    # 2. Build 7-Tool Verifiable Agentic Dataset (EN+ZH + General Mix)
    # ------------------------------------------------------------------
    core_tools = [
        "qsv_simulate",
        "qec513_verify",
        "a5_word_reduce",
        "so4_group_eval",
        "clifford_t_bloch",
        "matchgate_lightcone",
        "python_math_verify",
    ]
    rng_tr = random.Random(202605)
    rng_te = random.Random(999999)
    agent_train_recs: List[Dict[str, Any]] = []
    agent_test_recs: List[Dict[str, Any]] = []
    for t in core_tools:
        for i in range(1400):
            agent_train_recs.append(_gen_tool_record(t, rng_tr, zh=(i % 2 == 1)))
        for i in range(30):
            agent_test_recs.append(_gen_tool_record(t, rng_te, zh=(i % 2 == 1)))

    # Mix 25% general bilingual dialogues so the Agent stays conversationally strong too!
    agent_train_full = agent_train_recs + gen_records[:3200]
    random.Random(303).shuffle(agent_train_full)

    agent_tr_enc = encode_sft(agent_train_full, tok, max_len=1024)
    agent_val_enc = encode_sft(agent_test_recs, tok, max_len=1024)

    # Train flagship QuatSO4-QuantumAgent-125M
    agent_model, agent_sft_log = run_sft_loop(
        name="QuatSO4-QuantumAgent-125M",
        base_model_dir=Path(args.base_hybrid_dir),
        train_enc=agent_tr_enc,
        val_enc=agent_val_enc,
        train_u16=train_u16,
        pad_id=pad_id,
        steps=args.sft_steps_agent,
        batch_size=24,
        peak_lr=2.0e-4,
        min_lr=1.5e-5,
        replay_prob=0.15,
        seed=301,
        device=device,
    )
    agent_out_dir = out_dir / "QuatSO4-QuantumAgent-125M"
    agent_out_dir.mkdir(parents=True, exist_ok=True)
    agent_model.save_pretrained(str(agent_out_dir), safe_serialization=True)
    tok.save_pretrained(str(agent_out_dir))
    GenerationConfig(bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, max_new_tokens=512).save_pretrained(str(agent_out_dir))

    # Closed-loop 210-prompt held-out 7-tool evaluation
    agent_tool_eval = eval_agent_tool_suite(agent_model, tok, agent_test_recs, core_tools, device=device)
    print(f"[Agent Eval] QuatSO4-QuantumAgent-125M: {json.dumps({k: v for k, v in agent_tool_eval.items() if k != 'per_tool'})}", flush=True)

    # Sequential 2-tool continual online Lie-group Q-EvoEngine evaluation
    qevo_eval = run_continual_qevo_benchmark(
        agent_model,
        tok,
        anchor_val_enc=agent_val_enc,
        anchor_reg_enc=agent_tr_enc[:256],
        anchor_test_recs=agent_test_recs,
        core_tools=core_tools,
        device=device,
    )
    print(f"[Q-EvoEngine] Verifier-gated violations={qevo_eval['verifier_gated_qevo']['total_violations']} vs Unverified={qevo_eval['unverified_online']['total_violations']}", flush=True)

    # Verbatim live agent transcripts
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

    agent_gen_eval = evaluate_model_full(agent_out_dir, data_dir, out_dir / "eval_QuatSO4-QuantumAgent-125M.json", device=device)

    # ------------------------------------------------------------------
    # 3. Matched RoPE-Transformer-125M Agent SFT Control (if provided)
    # ------------------------------------------------------------------
    rope_agent_report: Optional[Dict[str, Any]] = None
    if args.base_rope_dir and Path(args.base_rope_dir).exists():
        rope_model, rope_sft_log = run_sft_loop(
            name="RoPE-Transformer-125M-Agent",
            base_model_dir=Path(args.base_rope_dir),
            train_enc=agent_tr_enc,
            val_enc=agent_val_enc,
            train_u16=train_u16,
            pad_id=pad_id,
            steps=args.sft_steps_agent,
            batch_size=24,
            peak_lr=2.0e-4,
            min_lr=1.5e-5,
            replay_prob=0.15,
            seed=301,
            device=device,
        )
        rope_tool_eval = eval_agent_tool_suite(rope_model, tok, agent_test_recs, core_tools, device=device)
        rope_out = out_dir / "RoPE-Transformer-125M-Agent"
        rope_out.mkdir(parents=True, exist_ok=True)
        rope_model.save_pretrained(str(rope_out), safe_serialization=True)
        del rope_model
        torch.cuda.empty_cache()
        rope_gen_eval = evaluate_model_full(rope_out, data_dir, out_dir / "eval_RoPE-Transformer-125M-Agent.json", device=device)
        rope_agent_report = {"sft_log": rope_sft_log, "tool_eval": rope_tool_eval, "general_eval": rope_gen_eval}

    final_report = {
        "general_instance": {
            "sft_log": gen_sft_log,
            "general_eval": gen_eval,
            "live_transcripts": gen_transcripts,
        },
        "quantum_agent_instance": {
            "sft_log": agent_sft_log,
            "tool_eval_210": agent_tool_eval,
            "general_eval": agent_gen_eval,
            "continual_qevo_2tool": qevo_eval,
            "live_transcripts": agent_transcripts,
        },
        "matched_rope_agent_control": rope_agent_report,
    }
    (out_dir / "q17_general_and_agent_eval.json").write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[sft] ALL DUAL STAGE-2 TRAINING & EVAL COMPLETE -> {out_dir / 'q17_general_and_agent_eval.json'}", flush=True)


if __name__ == "__main__":
    main()
