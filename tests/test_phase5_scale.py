"""Phase-V Verification Suite: ZOH Lie-Algebra Discretization, Fast Matchgate GEMM,
125M Strictly Parameter-Matched Presets, 9 Deterministic Tools + AST Sandbox,
Generate/Cache Parity, and Verified Google Cloud A100 Scaling Artifacts.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
GCP_DIR = ROOT / "gcp_train"
RES_DIR = ROOT / "results"

# Isolate gcp_train's Phase-V modules from Phase-IV's hf_release modules in sys.modules
# so `unittest discover` passes regardless of test discovery order.
_SAVED_MODULES = {
    name: sys.modules.pop(name)
    for name in ("configuration_quat_so4", "modeling_quat_so4", "eval_benchmarks", "train_ddp_pretrain")
    if name in sys.modules
}
_ORIG_SYS_PATH = list(sys.path)
sys.path.insert(0, str(GCP_DIR))
try:
    from configuration_quat_so4 import QuatSO4Config  # type: ignore
    from eval_benchmarks import audit_physicality_and_integrity  # type: ignore
    from modeling_quat_so4 import MatchgateOrthogonalMixer, QuatSO4ForCausalLM  # type: ignore
    from qagent_tools_v5 import TOOL_REGISTRY, execute_tool_call, parse_tool_call  # type: ignore
    from train_ddp_pretrain import ARCH_SPECS  # type: ignore
finally:
    sys.path[:] = _ORIG_SYS_PATH
    for _name, _mod in _SAVED_MODULES.items():
        sys.modules[_name] = _mod


class TestPhase5ArchitectureAndZOH(unittest.TestCase):
    def test_strict_parameter_matching_125m(self) -> None:
        counts = {}
        for arch, spec in ARCH_SPECS.items():
            cfg = QuatSO4Config(
                vocab_size=32768,
                hidden_size=768,
                intermediate_size=spec["intermediate_size"],
                num_hidden_layers=12,
                num_attention_heads=12,
                n_quat_channels=192,
                attn_layers=spec["attn_layers"],
                cptp_layers=spec["cptp_layers"],
                n_cptp_qubits=96,
                arch_mode=arch,
                use_cuda_scan=False,
                zoh_discretize=True,
            )
            m = QuatSO4ForCausalLM(cfg)
            counts[arch] = sum(p.numel() for p in m.parameters())
        lo, hi = min(counts.values()), max(counts.values())
        rel_gap = (hi - lo) / lo
        self.assertLess(rel_gap, 0.001, f"125M presets not strictly parameter-matched: {counts}")
        self.assertGreater(lo, 124_000_000)
        self.assertLess(hi, 125_000_000)

    def test_fast_matchgate_exact_equivalence_and_isometry(self) -> None:
        torch.manual_seed(7)
        mg = MatchgateOrthogonalMixer(d_model=128, n_layers=4).eval()
        # Small batch hits direct Givens path; large batch hits Tensor-Core GEMM path (B*T > d)
        x_small = torch.randn(1, 8, 128)
        x_large = torch.randn(4, 64, 128)
        y_direct = mg._apply_givens(x_large)
        y_fast = mg(x_large)
        err = float((y_fast - y_direct).abs().max().item())
        self.assertLess(err, 1e-5, f"Fast Matchgate GEMM mismatch: {err}")
        # Isometry ||M(x)|| == ||x||
        iso_err = float((y_fast.norm(dim=-1) - x_large.norm(dim=-1)).abs().max().item())
        self.assertLess(iso_err, 1e-5, f"Matchgate orthogonality error: {iso_err}")
        iso_small = float((mg(x_small).norm(dim=-1) - x_small.norm(dim=-1)).abs().max().item())
        self.assertLess(iso_small, 1e-5)

    def test_zoh_hybrid_and_pure_physicality_and_generate_parity(self) -> None:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for arch in ("hybrid", "pure_so4", "rope_baseline"):
            cfg = QuatSO4Config(
                vocab_size=256,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=4,
                num_attention_heads=4,
                n_quat_channels=32,
                n_cptp_qubits=16,
                arch_mode=arch,
                use_cuda_scan=False,
                zoh_discretize=True,
            )
            m = QuatSO4ForCausalLM(cfg).to(dev).eval()
            audit = audit_physicality_and_integrity(m, device=dev)
            self.assertTrue(audit["all_passed"], f"Physicality audit failed for {arch}: {audit}")
            self.assertEqual(audit["causal_leak_max_abs"], 0.0)
            self.assertLess(audit["cache_parity_max_abs_err"], 1e-4)

            ids = torch.randint(4, 200, (1, 14), device=dev)
            o_cached = m.generate(
                input_ids=ids, max_new_tokens=12, do_sample=False, eos_token_id=0, pad_token_id=1, use_cache=True
            )
            o_full = m.generate(
                input_ids=ids, max_new_tokens=12, do_sample=False, eos_token_id=0, pad_token_id=1, use_cache=False
            )
            self.assertTrue(torch.equal(o_cached, o_full), f"generate() cache mismatch for {arch}")

    def test_save_and_reload_roundtrip_zoh_config(self) -> None:
        cfg = QuatSO4Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            n_quat_channels=16,
            n_cptp_qubits=8,
            arch_mode="hybrid",
            use_cuda_scan=False,
            zoh_discretize=True,
        )
        m = QuatSO4ForCausalLM(cfg).eval()
        x = torch.randint(4, 200, (1, 16))
        with torch.no_grad():
            y1 = m(input_ids=x, use_cache=False).logits
        with tempfile.TemporaryDirectory() as td:
            m.save_pretrained(td, safe_serialization=True)
            m2 = QuatSO4ForCausalLM.from_pretrained(td).eval()
            self.assertTrue(m2.config.zoh_discretize)
            with torch.no_grad():
                y2 = m2(input_ids=x, use_cache=False).logits
        self.assertLess(float((y1 - y2).abs().max().item()), 1e-6)


class TestPhase5ToolsAndSandbox(unittest.TestCase):
    def test_all_nine_deterministic_tools(self) -> None:
        self.assertEqual(len(TOOL_REGISTRY), 9)
        cases = [
            {"tool": "qsv_simulate", "args": {"n_qubits": 4, "preset": "ghz"}},
            {"tool": "qec513_verify", "args": {"theta_rad": 0.1, "axis": "X", "logical_state": "0"}},
            {"tool": "a5_word_reduce", "args": {"word": "abABa"}},
            {"tool": "so4_group_eval", "args": {"wL": [0.2, -0.1, 0.3], "wR": [-0.2, 0.4, 0.1], "h": [1.0, 0.0, 0.0, 0.0]}},
            {"tool": "clifford_t_bloch", "args": {"gates": ["H", "T", "H"]}},
            {"tool": "matchgate_lightcone", "args": {"n_qubits": 64, "depth": 4, "theta_rad": 0.35}},
            {"tool": "python_math_verify", "args": {"expr": "det([[2, -1, 3], [0, 4, -2], [1, 5, 1]])"}},
            {"tool": "pauli_commutator_eval", "args": {"P": "XZZXI", "Q": "IXZZX"}},
            {"tool": "bell_chsh_verify", "args": {"a_deg": 0.0, "a_prime_deg": 90.0, "b_deg": 45.0, "b_prime_deg": 135.0}},
        ]
        for c in cases:
            res = execute_tool_call(c)
            self.assertTrue(res.get("verified"), f"Tool failed: {c} -> {res}")

        # Exact mathematical ground-truth checks
        r_det = execute_tool_call({"tool": "python_math_verify", "args": {"expr": "det([[2, -1, 3], [0, 4, -2], [1, 5, 1]])"}})
        self.assertAlmostEqual(float(r_det["result"]), 18.0, places=6)
        r_chsh = execute_tool_call(
            {"tool": "bell_chsh_verify", "args": {"a_deg": 0.0, "a_prime_deg": 90.0, "b_deg": 45.0, "b_prime_deg": 135.0}}
        )
        self.assertTrue(r_chsh["violates_classical_bound_2"])
        self.assertAlmostEqual(r_chsh["chsh_S"], 2.828427, places=5)
        r_comm = execute_tool_call({"tool": "pauli_commutator_eval", "args": {"P": "XZZXI", "Q": "IXZZX"}})
        self.assertTrue(r_comm["commutes"])

    def test_python_math_sandbox_blocks_unsafe_ast(self) -> None:
        unsafe_exprs = [
            "__import__('os').system('echo pwn')",
            "open('README.md').read()",
            "(lambda x: x)(1)",
            "2 ** 50000",
            "factorial(5000)",
        ]
        for expr in unsafe_exprs:
            res = execute_tool_call({"tool": "python_math_verify", "args": {"expr": expr}})
            self.assertFalse(res.get("verified"), f"Sandbox failed to block: {expr}")

    def test_tool_call_parser(self) -> None:
        s = '<|thought|>verify<|tool_call|>{"tool":"qec513_verify","args":{"theta_rad":0.1}}<|/tool_call|>'
        parsed = parse_tool_call(s)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["tool"], "qec513_verify")


class TestPhase5VerifiedGCPArtifacts(unittest.TestCase):
    def test_q16_master_pretrain_artifact_integrity(self) -> None:
        p = RES_DIR / "q16_gcp_scale_pretrain.json"
        self.assertTrue(p.exists(), "results/q16_gcp_scale_pretrain.json must exist")
        q16 = json.loads(p.read_text(encoding="utf-8"))

        # Hardware sm_80 kernel verification
        sm80 = q16["hardware_probe_a100_sm80"]["qcuda_sm80"]
        self.assertTrue(sm80["ok"])
        self.assertGreater(sm80["speedup"], 200.0)
        self.assertLess(sm80["fwd_max_abs_err"], 1e-5)

        # 3-way 300M matched ablation physicality & Hybrid < RoPE PPL
        abl = q16["ablation_300m_matched"]
        for name, entry in abl.items():
            self.assertTrue(entry["eval"]["integrity_and_physicality"]["all_passed"], name)
        self.assertLess(
            abl["QuatSO4-Hybrid-125M-300M"]["eval"]["lm_eval"]["wt103_test"]["ppl"],
            abl["RoPE-Transformer-125M-300M"]["eval"]["lm_eval"]["wt103_test"]["ppl"],
        )

        # 1.0B matched flagship verification
        sc = q16["flagship_1b_matched"]
        hyb = sc["QuatSO4-Hybrid-125M-1B"]["eval"]
        rope = sc["RoPE-Transformer-125M-1B"]["eval"]
        self.assertTrue(hyb["integrity_and_physicality"]["all_passed"])
        self.assertTrue(rope["integrity_and_physicality"]["all_passed"])
        # Hybrid beats RoPE on all 4 held-out LM splits & 8x length extrapolation & macro zero-shot
        for split in ("wt103_valid", "wt103_test", "fineweb_valid", "zh_valid"):
            self.assertLess(hyb["lm_eval"][split]["ppl"], rope["lm_eval"][split]["ppl"], split)
        self.assertLess(
            hyb["length_extrapolation_wt103_test"]["8192"]["ppl"] * 5.0,
            rope["length_extrapolation_wt103_test"]["8192"]["ppl"],
        )
        self.assertGreater(hyb["zero_shot_macro_acc_norm"], rope["zero_shot_macro_acc_norm"])

    def test_q17_sft_artifact_if_present(self) -> None:
        p = RES_DIR / "q17_general_and_agent_eval.json"
        if not p.exists():
            self.skipTest("Stage-2 SFT results/q17_general_and_agent_eval.json not yet downloaded")
        q17 = json.loads(p.read_text(encoding="utf-8"))
        self.assertTrue(q17["general_instance"]["general_eval"]["integrity_and_physicality"]["all_passed"])
        self.assertTrue(q17["quantum_agent_instance"]["general_eval"]["integrity_and_physicality"]["all_passed"])
        self.assertEqual(q17["quantum_agent_instance"]["continual_qevo_2tool"]["verifier_gated_qevo"]["total_violations"], 0)


if __name__ == "__main__":
    unittest.main()
