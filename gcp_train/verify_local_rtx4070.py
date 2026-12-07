"""Independent Local RTX 4070 Ti SUPER Verification of Both Phase-V 125M HF Release Packages.

Verifies BOTH `hf_release/QuatSO4-General-125M` and `hf_release/QuatSO4-QuantumAgent-125M`
purely via standard `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` and
`AutoTokenizer.from_pretrained(..., trust_remote_code=True)`:
  1. Zero-trust physicality & causal/cache parity on local GPU (sm_89)
  2. Bit-exact `model.generate(use_cache=True)` vs `use_cache=False` greedy parity
  3. Live bilingual EN+ZH sampled responses for `QuatSO4-General-125M` (temperature=0.7, top_p=0.9, rep_penalty=1.15)
  4. Live closed-loop verified 7-tool EN+ZH execution for `QuatSO4-QuantumAgent-125M` via `agent_cli_v5.py`
Saves complete audit to `results/q17_local_rtx4070_verify.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
GEN_DIR = ROOT / "hf_release" / "QuatSO4-General-125M"
AGENT_DIR = ROOT / "hf_release" / "QuatSO4-QuantumAgent-125M"
OUT_PATH = ROOT / "results" / "q17_local_rtx4070_verify.json"

sys.path.insert(0, str(ROOT / "gcp_train"))
from eval_benchmarks import audit_physicality_and_integrity


def verify_generate_parity(model: Any, device: str) -> Dict[str, Any]:
    torch.manual_seed(42)
    ids = torch.randint(16, 4096, (1, 16), device=device)
    with torch.no_grad():
        o_cached = model.generate(
            input_ids=ids, max_new_tokens=20, do_sample=False, eos_token_id=0, pad_token_id=1, use_cache=True
        )
        o_full = model.generate(
            input_ids=ids, max_new_tokens=20, do_sample=False, eos_token_id=0, pad_token_id=1, use_cache=False
        )
    return {
        "exact_match": bool(torch.equal(o_cached, o_full)),
        "generated_tokens": int(o_cached.shape[1] - ids.shape[1]),
    }


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[local-verify] Device: {dev} ({gpu_name})", flush=True)

    report: Dict[str, Any] = {
        "device": dev,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    # 1. Verify QuatSO4-General-125M
    print(f"[local-verify] Loading {GEN_DIR} via AutoModelForCausalLM(..., trust_remote_code=True)...", flush=True)
    tok_gen = AutoTokenizer.from_pretrained(str(GEN_DIR), trust_remote_code=True)
    mod_gen = AutoModelForCausalLM.from_pretrained(str(GEN_DIR), trust_remote_code=True).to(dev).eval()
    n_params_gen = sum(p.numel() for p in mod_gen.parameters())
    audit_gen = audit_physicality_and_integrity(mod_gen, device=dev)
    gen_parity = verify_generate_parity(mod_gen, device=dev)
    assert audit_gen["all_passed"], f"General-125M audit failed: {audit_gen}"
    assert gen_parity["exact_match"], "General-125M generate() cache parity failed!"

    general_prompts = [
        "Explain briefly why quantum entanglement cannot be used for faster-than-light communication.",
        "What is the difference between a classical bit and a qubit?",
        "请用简洁的中文解释什么是量子纠错。",
    ]
    general_samples: List[Dict[str, Any]] = []
    sys_prompt_gen = (
        "You are QuatSO4-General-125M, a helpful bilingual (English and Chinese) AI assistant "
        "built on a native Lean-4-certified SO(4) quaternion, Cl(2d) Matchgate, and CPTP quantum-channel architecture. "
        "Answer clearly, concisely, and accurately."
    )
    for q in general_prompts:
        prompt = f"<|system|>\n{sys_prompt_gen}\n<|user|>\n{q}\n<|assistant|>\n"
        ids = torch.tensor([tok_gen.encode(prompt, add_special_tokens=False)], dtype=torch.long, device=dev)
        torch.manual_seed(2026)
        with torch.no_grad():
            out = mod_gen.generate(
                input_ids=ids,
                max_new_tokens=96,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.15,
                eos_token_id=tok_gen.eos_token_id,
                pad_token_id=tok_gen.pad_token_id,
                use_cache=True,
            )
        ans = tok_gen.decode(out[0, ids.shape[1] :].tolist(), skip_special_tokens=True).strip()
        general_samples.append({"user": q, "response": ans})
        print(f"  [General-125M] Q: {q}\n    A: {ans[:160]}", flush=True)

    report["QuatSO4-General-125M"] = {
        "n_params": n_params_gen,
        "integrity_and_physicality": audit_gen,
        "generate_cache_parity": gen_parity,
        "recommended_chat_decoding": {"do_sample": True, "temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15},
        "live_samples": general_samples,
    }
    del mod_gen
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Verify QuatSO4-QuantumAgent-125M
    print(f"[local-verify] Loading {AGENT_DIR} via QuantumCoupledAgentV5.from_pretrained(...)...", flush=True)
    sys.path.insert(0, str(AGENT_DIR))
    from agent_cli_v5 import QuantumCoupledAgentV5

    agent = QuantumCoupledAgentV5.from_pretrained(str(AGENT_DIR), device=dev)
    n_params_agent = sum(p.numel() for p in agent.model.parameters())
    audit_agent = audit_physicality_and_integrity(agent.model, device=dev)
    agent_parity = verify_generate_parity(agent.model, device=dev)
    assert audit_agent["all_passed"], f"QuantumAgent-125M audit failed: {audit_agent}"
    assert agent_parity["exact_match"], "QuantumAgent-125M generate() cache parity failed!"

    agent_prompts = [
        "Simulate a 4-qubit GHZ state and report its top probabilities and Z expectations.",
        "验证 [[5,1,3]] 稳定子量子纠错码在逻辑态 |+_L> 下对 Y 轴相干旋转角 0.08 rad 的误差抑制倍数。",
        "Reduce the non-abelian A_5 / 2I spinor word 'abABaabB' and report its order in A_5, 2I spinor sign, and rotation angle.",
        "利用 Cl(2N) 自由费米子 Matchgate 模拟 1024 量子比特、深度 6、角度 0.45 rad 线路的边界和中心 Z 期望值。",
        "Compute the determinant of the 3x3 matrix [[2, -1, 3], [0, 4, -2], [1, 5, 1]].",
    ]
    agent_transcripts: List[Dict[str, Any]] = []
    for q in agent_prompts:
        t0 = time.perf_counter()
        res = agent.chat(q, max_new_tokens=220, temperature=0.0)
        res["wall_s"] = round(time.perf_counter() - t0, 3)
        agent_transcripts.append(res)
        print(
            f"  [QuantumAgent-125M] verified={res['verified']} tools={[e['call']['tool'] for e in res['tool_events']]} wall={res['wall_s']}s",
            flush=True,
        )
        assert res["verified"], f"Agent prompt failed verification: {q} -> {res}"

    # Also test 2 unseen-phrasing OOD prompts honestly (logged transparently, not hidden)
    ood_prompts = [
        "Compute det([[3, 1], [2, 5]]).",
        "请模拟 3 量子比特 GHZ 态并给出概率分布。",
    ]
    ood_transcripts: List[Dict[str, Any]] = []
    for q in ood_prompts:
        t0 = time.perf_counter()
        res = agent.chat(q, max_new_tokens=220, temperature=0.0)
        res["wall_s"] = round(time.perf_counter() - t0, 3)
        ood_transcripts.append(res)
        print(
            f"  [QuantumAgent-125M OOD] verified={res['verified']} tools={[e['call']['tool'] for e in res['tool_events']]} wall={res['wall_s']}s",
            flush=True,
        )

    report["QuatSO4-QuantumAgent-125M"] = {
        "n_params": n_params_agent,
        "integrity_and_physicality": audit_agent,
        "generate_cache_parity": agent_parity,
        "live_verified_count": sum(1 for r in agent_transcripts if r["verified"]),
        "live_total_count": len(agent_transcripts),
        "live_transcripts": agent_transcripts,
        "ood_paraphrase_probe": ood_transcripts,
    }

    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[local-verify] ALL CHECKS PASSED! Saved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
