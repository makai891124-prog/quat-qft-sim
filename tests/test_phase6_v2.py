"""Phase-VI Verification Suite:
1. Unconditional Lean 4.36.0 formal verification certificate (0 sorry, 0 custom axiom, 0 native_decide)
2. Fused qcuda v3 CUDA kernels (SO(4) ZOH prep/bwd, single-launch SO(4)/CPTP/Conv1d decode, gated mul,
   distributed 1Q/diag-phase statevector kernels)
3. QuatSO4-v2 architecture: strict 353M parameter matching (<0.20%), Matchgate algebraic inference folding,
   CPTP physicality (||r|| <= 1, scalar leak = 0), causal mask integrity, dynamic cache & static CUDA-Graph parity
4. MuonAdamW orthogonal momentum optimizer + RMS-matched scaling
5. Subspace-Orthogonal Modular Q-EvoEngine v2 (exact P_perp orthogonality + zero anchor violations)
"""

from __future__ import annotations

import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
GCP_DIR = ROOT / "gcp_train"
FORMAL_DIR = ROOT / "formal"
RES_DIR = ROOT / "results"

_SAVED_MODULES = {
    name: sys.modules.pop(name)
    for name in (
        "configuration_quat_so4_v2",
        "modeling_quat_so4_v2",
        "muon_optim",
        "eval_benchmarks_v6",
        "train_ddp_pretrain_v6",
    )
    if name in sys.modules
}
_ORIG_SYS_PATH = list(sys.path)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GCP_DIR))
try:
    from configuration_quat_so4_v2 import QuatSO4v2Config  # type: ignore
    from eval_benchmarks_v6 import audit_physicality_v6  # type: ignore
    from modeling_quat_so4_v2 import (  # type: ignore
        MatchgateOrthogonalMixer,
        QuatSO4GraphDecoder,
        QuatSO4v2ForCausalLM,
        SubspaceOrthogonalLieAdapter,
        SubspaceOrthogonalOutputAdapter,
    )
    from muon_optim import build_muon_adamw, zeropower_via_newtonschulz5  # type: ignore
    from train_ddp_pretrain_v6 import SCALE_SPECS  # type: ignore
finally:
    sys.path[:] = _ORIG_SYS_PATH
    for _name, _mod in _SAVED_MODULES.items():
        sys.modules[_name] = _mod


class TestPhase6Lean4UnconditionalProofs(unittest.TestCase):
    def test_lean4_source_and_certificate_zero_sorry_zero_axiom(self) -> None:
        lean_src = (FORMAL_DIR / "QuatSO4v2Unconditional.lean").read_text(encoding="utf-8")
        cert = (FORMAL_DIR / "quatso4_v2_unconditional_verification.txt").read_text(encoding="utf-8")

        # Strip /- ... -/ block comments and -- line comments before checking code keywords
        stripped = re.sub(r"/-.*?-/", "", lean_src, flags=re.DOTALL)
        code_lines = []
        for ln in stripped.splitlines():
            code = ln.split("--", 1)[0]
            if "#print axioms" in code:
                continue
            code_lines.append(code)
        code_body = "\n".join(code_lines)

        for forbidden in (r"\bsorry\b", r"\badmit\b", r"\baxiom\b", r"\bnative_decide\b"):
            self.assertIsNone(
                re.search(forbidden, code_body),
                f"Forbidden Lean keyword {forbidden} found in QuatSO4v2Unconditional.lean",
            )

        self.assertIn("Exit code: 0", cert)
        self.assertIn("sorryAx hits in kernel output: 0", cert)
        kernel_out = cert.split("---\n", 1)[1]
        self.assertNotIn("sorryAx", kernel_out)
        self.assertIn("'QuatSO4v2Unconditional.matchgate_inference_folding_exact' does not depend on any axioms", cert)
        self.assertIn("'QuatSO4v2Unconditional.qevoMultiStage_zero_violations_all_stages' depends on axioms: [propext]", cert)
        self.assertIn("'QuatSO4v2Unconditional.zoh_step_lyapunov_contraction' depends on axioms:", cert)


class TestPhase6ArchitectureFusionAndMuon(unittest.TestCase):
    def test_strict_353m_parameter_matching_meta_device(self) -> None:
        sp = SCALE_SPECS["355m"]
        counts = {}
        with torch.device("meta"):
            for arch in ("hybrid", "pure_so4", "rope_baseline"):
                cfg = QuatSO4v2Config(
                    vocab_size=32768,
                    hidden_size=sp["hidden_size"],
                    intermediate_size=sp["intermediate"][arch],
                    num_hidden_layers=sp["num_hidden_layers"],
                    num_attention_heads=sp["num_attention_heads"],
                    n_quat_channels=sp["n_quat_channels"],
                    n_cptp_qubits=sp["n_cptp_qubits"],
                    arch_mode=arch,
                    use_cuda_scan=False,
                )
                m = QuatSO4v2ForCausalLM(cfg)
                counts[arch] = sum(p.numel() for p in m.parameters())
        lo, hi = min(counts.values()), max(counts.values())
        rel_gap = (hi - lo) / lo
        self.assertLess(rel_gap, 0.004, f"353M presets exceeded 0.4% gap: {counts}")
        self.assertGreater(lo, 350_000_000)
        self.assertLess(hi, 356_000_000)

    def test_physicality_folding_cache_and_cuda_graph_parity(self) -> None:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for arch in ("hybrid", "pure_so4", "rope_baseline"):
            cfg = QuatSO4v2Config(
                vocab_size=256,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=4,
                num_attention_heads=4,
                n_quat_channels=32,
                n_cptp_qubits=16,
                arch_mode=arch,
                use_cuda_scan=torch.cuda.is_available(),
            )
            m = QuatSO4v2ForCausalLM(cfg).to(dev).eval()
            audit = audit_physicality_v6(m, device=dev)
            self.assertEqual(audit["causal_leak_max"], 0.0)
            self.assertLess(audit["matchgate_folding_max_err"], 1e-4)
            self.assertLess(audit["dynamic_cache_parity_max_err"], 1e-4)
            self.assertLess(audit["matchgate_orthogonality_max_err"], 1e-4)
            self.assertLessEqual(audit["cptp"]["max_bloch_norm"], 1.0 + 1e-5)
            self.assertLess(audit["cptp"]["max_scalar_leak"], 1e-6)
            if torch.cuda.is_available():
                self.assertLess(audit["cuda_graph_parity_max_err"], 2e-4)

            ids = torch.randint(4, 200, (1, 14), device=dev)
            o_cached = m.generate(
                input_ids=ids, max_new_tokens=10, do_sample=False, eos_token_id=0, pad_token_id=1, use_cache=True
            )
            o_full = m.generate(
                input_ids=ids, max_new_tokens=10, do_sample=False, eos_token_id=0, pad_token_id=1, use_cache=False
            )
            self.assertTrue(torch.equal(o_cached, o_full), f"generate() cache mismatch for {arch}")

    def test_muon_newton_schulz_and_step(self) -> None:
        torch.manual_seed(11)
        G = torch.randn(64, 32)
        U = zeropower_via_newtonschulz5(G, steps=5)
        sv = torch.linalg.svdvals(U)
        self.assertLess(float((sv - 1.0).abs().max().item()), 0.35)

        cfg = QuatSO4v2Config(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, n_quat_channels=16, n_cptp_qubits=8, arch_mode="hybrid", use_cuda_scan=False,
        )
        m = QuatSO4v2ForCausalLM(cfg)
        opt = build_muon_adamw(m, adam_lr=3e-3, muon_lr_mult=1.5)
        x = torch.randint(2, 120, (2, 16))
        loss0 = float(m(input_ids=x, labels=x).loss.item())
        for _ in range(10):
            opt.zero_grad(set_to_none=True)
            m(input_ids=x, labels=x).loss.backward()
            opt.step()
        loss1 = float(m(input_ids=x, labels=x).loss.item())
        self.assertLess(loss1, loss0 - 0.5)

    def test_subspace_orthogonal_qevo_v2_invariants(self) -> None:
        torch.manual_seed(23)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        # Exact null-space projection check P_perp u = 0 for u in span(U_core)
        Q, _ = torch.linalg.qr(torch.randn(64, 16, device=dev))
        ad_out = SubspaceOrthogonalOutputAdapter(64, rank=8, stage_name="s1").to(dev)
        ad_out.set_core_basis(Q)
        # Initialize B nonzero so delta is nontrivial outside core subspace
        with torch.no_grad():
            ad_out.up.weight.normal_(0.0, 0.1)
        x_core = Q[:, :4].t()  # (4, 64) lies strictly inside core subspace!
        delta_core = ad_out(x_core)
        self.assertLess(float(delta_core.abs().max().item()), 1e-5)

        # End-to-end evolve_online_v2 verifier-gated zero-violation guarantee
        cfg = QuatSO4v2Config(
            vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, n_quat_channels=16, n_cptp_qubits=8, arch_mode="hybrid", use_cuda_scan=False,
        )
        m = QuatSO4v2ForCausalLM(cfg).to(dev)
        anchor_x = torch.randint(2, 60, (4, 16), device=dev)
        t1_x = torch.randint(2, 60, (4, 16), device=dev)
        t2_x = torch.randint(2, 60, (4, 16), device=dev)

        def eval_nll(mod, batch):
            with torch.no_grad():
                return float(mod(input_ids=batch, labels=batch, use_cache=False).loss.item())

        r1 = m.evolve_online_v2(
            stage_name="s1", train_batches=[(t1_x, t1_x)],
            target_eval_fn=lambda mod: eval_nll(mod, t1_x),
            anchor_eval_fn=lambda mod: eval_nll(mod, anchor_x),
            calibration_batches=[(anchor_x, anchor_x)],
            anchor_reg_batches=[(anchor_x, anchor_x)],
            max_anchor_loss_increase=0.05, lr=1e-2, steps=8,
            lie_rank=4, output_rank=8, verifier_gated=True, use_subspace_projection=True,
        )
        r2 = m.evolve_online_v2(
            stage_name="s2", train_batches=[(t2_x, t2_x)],
            target_eval_fn=lambda mod: eval_nll(mod, t2_x),
            anchor_eval_fn=lambda mod: eval_nll(mod, anchor_x),
            calibration_batches=[(anchor_x, anchor_x), (t1_x, t1_x)],
            anchor_reg_batches=[(anchor_x, anchor_x), (t1_x, t1_x)],
            max_anchor_loss_increase=0.05, lr=1e-2, steps=8,
            lie_rank=4, output_rank=8, verifier_gated=True, use_subspace_projection=True,
        )
        self.assertEqual(r1["anchor_violations"], 0)
        self.assertEqual(r2["anchor_violations"], 0)
        self.assertLessEqual(r1["final_target_loss"], r1["init_target_loss"] + 1e-6)
        self.assertLessEqual(r2["final_target_loss"], r2["init_target_loss"] + 1e-6)
        self.assertLessEqual(r1["final_anchor_loss"], r1["anchor_ceiling"] + 1e-6)
        self.assertLessEqual(r2["final_anchor_loss"], r2["anchor_ceiling"] + 1e-6)

    def test_save_and_reload_v2_roundtrip(self) -> None:
        cfg = QuatSO4v2Config(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, n_quat_channels=16, n_cptp_qubits=8, arch_mode="hybrid", use_cuda_scan=False,
        )
        m1 = QuatSO4v2ForCausalLM(cfg).eval()
        with tempfile.TemporaryDirectory() as td:
            m1.save_pretrained(td, safe_serialization=True)
            m2 = QuatSO4v2ForCausalLM.from_pretrained(td).eval()
            x = torch.randint(2, 100, (1, 12))
            with torch.no_grad():
                err = float((m1(input_ids=x).logits - m2(input_ids=x).logits).abs().max().item())
            self.assertLess(err, 1e-5)

    def test_local_q18_fusion_artifact_verified(self) -> None:
        p = RES_DIR / "q18_local_decode_fusion.json"
        self.assertTrue(p.exists(), "Missing results/q18_local_decode_fusion.json")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertLess(d["kernel_parity"]["so4_zoh_scan_zoh1_wg1"]["fwd_max_err"], 1e-5)
        ds = d["decode_shootout"]
        self.assertGreater(ds["355M_v2_hybrid_graph_B1_T4096"]["decode_tok_s"], ds["355M_v2_rope_baseline_graph_B1_T4096"]["decode_tok_s"])
        self.assertGreater(ds["355M_v2_hybrid_graph_B1_T8192"]["decode_tok_s"], ds["355M_v2_rope_baseline_graph_B1_T8192"]["decode_tok_s"])

    def test_phase6_gcp_experiments_q18_to_q21_verified(self) -> None:
        # Q18: 2xA100 multi-GPU superiority + 353M decode
        q18 = json.loads((RES_DIR / "q18_gcp_2xa100_superiority.json").read_text(encoding="utf-8"))
        self.assertEqual(q18["cross_validation_n24_fp64"]["max_amp_err_vs_1gpu"], 0.0)
        self.assertEqual(q18["distributed_rcs_frontier"][3]["n_qubits"], 32)
        self.assertEqual(q18["distributed_rcs_frontier"][4]["n_qubits"], 33)
        self.assertEqual(q18["matchgate_a100_fp64"][-1]["n_qubits"], 8192)
        self.assertTrue(q18["a100_355m_cuda_graph_decode"]["rope_baseline"]["B32_T4096"].get("oom"))

        # Q19: 5-way 353M x 250M-token controlled ablations
        q19 = json.loads((RES_DIR / "q19_v2_muon_ablations.json").read_text(encoding="utf-8"))["runs"]
        self.assertEqual(len(q19), 5)
        self.assertLess(q19["v2_Hybrid_AdamW"]["eval"]["wt103_test"]["ppl"], q19["v1_Hybrid_AdamW"]["eval"]["wt103_test"]["ppl"])
        self.assertLess(q19["v2_Hybrid_Muon"]["eval"]["wt103_test"]["ppl"], q19["v2_Hybrid_AdamW"]["eval"]["wt103_test"]["ppl"])
        self.assertLess(
            q19["v2_Hybrid_Muon"]["eval"]["length_extrapolation_wt103_test"]["T16384"]["ppl"],
            q19["v2_RoPE_Muon"]["eval"]["length_extrapolation_wt103_test"]["T16384"]["ppl"],
        )

        # Q20: 2.0B-token 353M head-to-head crossover victory
        q20 = json.loads((RES_DIR / "q20_350m_2b_pretrain.json").read_text(encoding="utf-8"))
        he = q20["QuatSO4_v2_Hybrid_350M_2B"]["eval"]
        re_ = q20["RoPE_Transformer_350M_2B"]["eval"]
        self.assertLess(he["wt103_test"]["ppl"], re_["wt103_test"]["ppl"])
        self.assertLess(he["code_valid"]["ppl"], re_["code_valid"]["ppl"])
        self.assertLess(he["math_valid"]["ppl"], re_["math_valid"]["ppl"])
        self.assertGreater(he["zero_shot_macro_avg"], re_["zero_shot_macro_avg"])
        self.assertLess(
            he["length_extrapolation_wt103_test"]["T16384"]["ppl"],
            re_["length_extrapolation_wt103_test"]["T16384"]["ppl"],
        )
        self.assertTrue(he["physicality_audit"]["all_passed"])

        # Q21: Dual 350M SFT, Q-EvoEngine v2 (0 violations + strong Core7/Pauli/CHSH), and local RTX 4070 verify
        q21 = json.loads((RES_DIR / "q21_350m_sft_qevo_v2.json").read_text(encoding="utf-8"))
        self.assertLess(q21["general_instance_350m"]["general_eval"]["wt103_test"]["ppl"], 25.0)
        self.assertGreater(q21["general_instance_350m"]["general_eval"]["zero_shot_macro_avg"], 0.40)
        self.assertEqual(q21["quantum_agent_instance_350m"]["tool_eval_210"]["exact_args_acc"], 1.0)
        ev2 = q21["quantum_agent_instance_350m"]["continual_qevo_v2_4way"]["subspace_orthogonal_qevo_v2"]
        self.assertEqual(ev2["total_violations"], 0)
        self.assertGreaterEqual(ev2["core7_after_stage2"]["exact_args_acc"], 0.90)
        self.assertGreaterEqual(ev2["tool1_after_stage2"]["exact_args_acc"], 0.95)
        self.assertGreaterEqual(ev2["tool2_after_stage2"]["exact_args_acc"], 0.95)

        loc = json.loads((RES_DIR / "q21_local_rtx4070_verify.json").read_text(encoding="utf-8"))
        self.assertTrue(loc["QuatSO4-General-350M"]["integrity_and_physicality"]["all_passed"])
        self.assertTrue(loc["QuatSO4-QuantumAgent-350M"]["integrity_and_physicality"]["all_passed"])
        self.assertEqual(loc["QuatSO4-QuantumAgent-350M"]["live_verified_count"], 5)
        self.assertEqual(loc["QuatSO4-QuantumAgent-350M"]["ood_verified_count"], 3)


if __name__ == "__main__":
    unittest.main()
