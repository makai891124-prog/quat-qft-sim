"""Independent Local RTX 4070 Ti SUPER Verification of Both Phase-VI 350M HF Release Packages.

Verifies BOTH `hf_release/QuatSO4-General-350M` and `hf_release/QuatSO4-QuantumAgent-350M`
purely via standard `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` and
`AutoTokenizer.from_pretrained(..., trust_remote_code=True)`:
  1. Zero-trust physicality & causal/cache/Matchgate-folding parity on local GPU (sm_89)
  2. Bit-exact `model.generate(use_cache=True)` vs `use_cache=False` greedy parity
  3. Live CUDA-Graph (`QuatSO4GraphDecoder`) `B=1` decode throughput on trained 353M checkpoints
  4. Live bilingual EN+ZH, Python coding, and GSM8K CoT responses for `QuatSO4-General-350M`
  5. Live closed-loop verified 7-tool EN+ZH + unseen OOD paraphrase execution for `QuatSO4-QuantumAgent-350M`
Saves complete audit to `results/q21_local_rtx4070_verify.json`.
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
GEN_DIR = ROOT / "hf_release" / "QuatSO4-General-350M"
AGENT_DIR = ROOT / "hf_release" / "QuatSO4-QuantumAgent-350M"
OUT_PATH = ROOT / "results" / "q21_local_rtx4070_verify.json"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "gcp_train"))
from eval_benchmarks_v6 import audit_physicality_v6
from modeling_quat_so4_v2 import QuatSO4GraphDecoder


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


def benchmark_cuda_graph_decode(model: Any, device: str, ctx_len: int = 512, gen_steps: int = 128) -> Dict[str, Any]:
    if not device.startswith("cuda"):
        return {"skipped": True}
    orig_dtype = next(model.parameters()).dtype
    model.to(dtype=torch.bfloat16)
    try:
        dec = (
            model.create_graph_decoder(batch_size=1, max_cache_len=ctx_len + gen_steps + 16, dtype=torch.bfloat16)
            if hasattr(model, "create_graph_decoder")
            else QuatSO4GraphDecoder(model, batch_size=1, max_cache_len=ctx_len + gen_steps + 16, dtype=torch.bfloat16)
        )
        prompt = torch.randint(16, 4096, (1, ctx_len), device=device, dtype=torch.long)
        logits = dec.prefill(prompt)
        tok = logits.argmax(dim=-1, keepdim=True)
        for _ in range(8):
            logits = dec.step(tok)
            tok = logits.argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(gen_steps):
            logits = dec.step(tok)
            tok = logits.argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        del dec, prompt
    finally:
        model.unfold_matchgate()
        model.to(dtype=orig_dtype)
    return {
        "ctx_len": ctx_len,
        "gen_steps": gen_steps,
        "tok_per_s": round(gen_steps / max(dt, 1e-9), 2),
        "ms_per_tok": round(1000.0 * dt / gen_steps, 3),
        "peak_vram_gb": round(peak_gb, 3),
    }


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[local-verify-v6] Device: {dev} ({gpu_name})", flush=True)

    try:
        import qcuda

        qcuda.load(verbose=False)
        qcuda_ok = True
    except Exception as e:
        print(f"[local-verify-v6] qcuda note: {e}", flush=True)
        qcuda_ok = False

    report: Dict[str, Any] = {
        "device": dev,
        "gpu_name": gpu_name,
        "qcuda_loaded": qcuda_ok,
        "torch_version": torch.__version__,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    # 1. Verify QuatSO4-General-350M
    print(f"[local-verify-v6] Loading {GEN_DIR} via AutoModelForCausalLM(..., trust_remote_code=True)...", flush=True)
    tok_gen = AutoTokenizer.from_pretrained(str(GEN_DIR), trust_remote_code=True)
    mod_gen = AutoModelForCausalLM.from_pretrained(str(GEN_DIR), trust_remote_code=True).to(dev).eval()
    n_params_gen = sum(p.numel() for p in mod_gen.parameters())
    audit_gen = audit_physicality_v6(mod_gen, device=dev)
    gen_parity = verify_generate_parity(mod_gen, device=dev)
    assert audit_gen["all_passed"], f"General-350M audit failed: {audit_gen}"
    assert gen_parity["exact_match"], "General-350M generate() cache parity failed!"
    gen_graph_512 = benchmark_cuda_graph_decode(mod_gen, device=dev, ctx_len=512, gen_steps=128)
    gen_graph_4096 = benchmark_cuda_graph_decode(mod_gen, device=dev, ctx_len=4096, gen_steps=128)
    print(f"  [General-350M] CUDA-Graph decode: T=512 -> {gen_graph_512.get('tok_per_s')} tok/s | T=4096 -> {gen_graph_4096.get('tok_per_s')} tok/s", flush=True)

    general_prompts = [
        "Explain the difference between classical bits and quantum qubits in three clear sentences.",
        "请用简洁清晰的中文解释什么是四元数以及为什么它在三维旋转中可以避免万向节死锁。",
        "Write a Python function `is_prime(n)` returning True if integer n >= 2 is prime, else False.",
        "A store sells apples for $2 each and oranges for $3 each. If Maria buys 7 apples and 5 oranges and pays with a $50 bill, how much change does she receive?",
    ]
    sys_prompt_gen = (
        "You are QuatSO4-General-350M, a helpful bilingual (English and Chinese) AI assistant "
        "built on a native Lean-4-certified QuatSO4-v2 (SO(4) quaternion scan, Cl(2d) Matchgate, "
        "and CPTP quantum-channel) architecture. Solve math problems step-by-step and end numerical "
        "answers with '#### <number>'. Write clean, correct Python code when asked."
    )
    general_samples: List[Dict[str, Any]] = []
    for q in general_prompts:
        prompt = f"<|system|>\n{sys_prompt_gen}\n<|user|>\n{q}\n<|assistant|>\n"
        ids = torch.tensor([tok_gen.encode(prompt, add_special_tokens=False)], dtype=torch.long, device=dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            out = mod_gen.generate(
                input_ids=ids,
                max_new_tokens=160,
                do_sample=False,
                eos_token_id=tok_gen.eos_token_id,
                pad_token_id=tok_gen.pad_token_id,
                use_cache=True,
            )
        ans = tok_gen.decode(out[0, ids.shape[1] :].tolist(), skip_special_tokens=True).strip()
        general_samples.append({"user": q, "response": ans})
        print(f"  [General-350M] Q: {q[:60]}\n    A: {ans[:160]}", flush=True)

    report["QuatSO4-General-350M"] = {
        "n_params": n_params_gen,
        "integrity_and_physicality": audit_gen,
        "generate_cache_parity": gen_parity,
        "cuda_graph_decode_T512": gen_graph_512,
        "cuda_graph_decode_T4096": gen_graph_4096,
        "live_samples": general_samples,
    }
    del mod_gen
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Verify QuatSO4-QuantumAgent-350M
    print(f"[local-verify-v6] Loading {AGENT_DIR} via QuantumCoupledAgentV6.from_pretrained(...)...", flush=True)
    sys.path.insert(0, str(AGENT_DIR))
    from agent_cli_v6 import QuantumCoupledAgentV6

    agent = QuantumCoupledAgentV6.from_pretrained(str(AGENT_DIR), device=dev, fold_matchgate=False)
    n_params_agent = sum(p.numel() for p in agent.model.parameters())
    audit_agent = audit_physicality_v6(agent.model, device=dev)
    agent_parity = verify_generate_parity(agent.model, device=dev)
    assert audit_agent["all_passed"], f"QuantumAgent-350M audit failed: {audit_agent}"
    assert agent_parity["exact_match"], "QuantumAgent-350M generate() cache parity failed!"
    agent_graph_512 = benchmark_cuda_graph_decode(agent.model, device=dev, ctx_len=512, gen_steps=128)
    agent.model.fold_matchgate_for_inference()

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
        res = agent.chat(q, max_new_tokens=240, temperature=0.0)
        res["wall_s"] = round(time.perf_counter() - t0, 3)
        agent_transcripts.append(res)
        print(
            f"  [QuantumAgent-350M] verified={res['verified']} tools={[e['call']['tool'] for e in res['tool_events']]} wall={res['wall_s']}s",
            flush=True,
        )
        assert res["verified"], f"Agent-350M prompt failed verification: {q} -> {res}"

    ood_prompts = [
        "Prepare and exactly evaluate a 3-qubit GHZ entangled state; list its dominant bitstring probabilities and single-qubit Z expectations.",
        "对于 [[5,1,3]] 五比特量子纠错码，编码逻辑态 |0_L> 遭受全局 X 轴相干角度 0.12 rad 噪声后，逻辑失真度抑制了多少倍？",
        "Use deterministic verification to calculate (123 * 45) + (17 ** 2).",
    ]
    ood_transcripts: List[Dict[str, Any]] = []
    for q in ood_prompts:
        t0 = time.perf_counter()
        res = agent.chat(q, max_new_tokens=240, temperature=0.0)
        res["wall_s"] = round(time.perf_counter() - t0, 3)
        ood_transcripts.append(res)
        print(
            f"  [QuantumAgent-350M OOD] verified={res['verified']} tools={[e['call']['tool'] for e in res['tool_events']]} wall={res['wall_s']}s",
            flush=True,
        )

    report["QuatSO4-QuantumAgent-350M"] = {
        "n_params": n_params_agent,
        "integrity_and_physicality": audit_agent,
        "generate_cache_parity": agent_parity,
        "cuda_graph_decode_T512": agent_graph_512,
        "live_verified_count": sum(1 for r in agent_transcripts if r["verified"]),
        "live_total_count": len(agent_transcripts),
        "live_transcripts": agent_transcripts,
        "ood_verified_count": sum(1 for r in ood_transcripts if r["verified"]),
        "ood_total_count": len(ood_transcripts),
        "ood_paraphrase_probe": ood_transcripts,
    }

    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[local-verify-v6] ALL CHECKS PASSED! Saved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
