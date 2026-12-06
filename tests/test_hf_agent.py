"""Phase-IV Unit & Integration Tests for Hugging Face QuatSO4-QuantumAgent-25M.

Covers:
  1. QuatSO4Config & QuatSO4ForCausalLM forward/backward + zero dead parameters
  2. Strict causality (0.0 future leak) & full receptive field (t=0 -> t=T-1 > 0)
  3. O(1) QuatSO4Cache bit-close parity vs full-sequence forward & HuggingFace model.generate()
  4. Exact CPTP Bloch-ball physicality (||r|| <= 1.0, scalar_leak < 1e-5)
  5. Exact Matchgate SO(d) orthogonality (||M^T M - I|| < 1e-5)
  6. Lossless Byte-Level BPE tokenizer round-trip across EN/ZH/Math/Tool JSON
  7. All 6 deterministic Quantum Physics & Symbolic tools in qagent_tools.py
  8. Online Lie-Group Q-EvoEngine zero-init invariance & strict anchor-ceiling rollback
  9. HuggingFace AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True) save/reload
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
HF_DIR = ROOT / "hf_release" / "QuatSO4-QuantumAgent-25M"
if str(HF_DIR) not in sys.path:
    sys.path.insert(0, str(HF_DIR))

from configuration_quat_so4 import QuatSO4Config
from modeling_quat_so4 import MatchgateOrthogonalMixer, QuatSO4ForCausalLM
from qagent_tools import execute_tool_call, parse_tool_call


class TestHFQuatSO4Agent(unittest.TestCase):
    def _tiny_config(self, arch_mode: str = "hybrid") -> QuatSO4Config:
        if arch_mode == "hybrid":
            return QuatSO4Config(
                arch_mode="hybrid",
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=4,
                num_attention_heads=4,
                n_quat_channels=16,
                attn_layers=[3],
                cptp_layers=[1, 2],
                n_cptp_qubits=8,
                use_cuda_scan=torch.cuda.is_available(),
            )
        return QuatSO4Config(
            arch_mode="pure_so4",
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            n_quat_channels=16,
            attn_layers=[],
            cptp_layers=[1, 3],
            n_cptp_qubits=8,
            use_cuda_scan=torch.cuda.is_available(),
        )

    def test_01_forward_backward_zero_dead_params(self) -> None:
        torch.manual_seed(0)
        m = QuatSO4ForCausalLM(self._tiny_config("hybrid"))
        x = torch.randint(0, 256, (2, 24))
        out = m(input_ids=x, labels=x, use_cache=False)
        self.assertIsNotNone(out.loss)
        out.loss.backward()
        dead = [n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().max().item() == 0.0]
        self.assertEqual(len(dead), 0, f"Dead parameters detected: {dead}")

    def test_02_strict_causality_and_full_receptive_field(self) -> None:
        torch.manual_seed(1)
        for mode in ("hybrid", "pure_so4"):
            m = QuatSO4ForCausalLM(self._tiny_config(mode)).eval()
            x = torch.randint(0, 256, (1, 32))
            emb = m.model.embed_tokens(x).detach().requires_grad_(True)
            logits = m(inputs_embeds=emb, use_cache=False).logits
            g_last = torch.autograd.grad(logits[0, -1].sum(), emb, retain_graph=True)[0]
            self.assertGreater(g_last[0, 0].abs().max().item(), 1e-6, f"Zero RF on {mode}")
            g_mid = torch.autograd.grad(logits[0, 10].sum(), emb)[0]
            self.assertEqual(g_mid[0, 11:].abs().max().item(), 0.0, f"Causal leak on {mode}")

    def test_03_cache_parity_and_hf_generate(self) -> None:
        torch.manual_seed(2)
        m = QuatSO4ForCausalLM(self._tiny_config("hybrid")).eval()
        ids = torch.randint(0, 256, (2, 20))
        with torch.no_grad():
            full = m(ids, use_cache=False).logits
            pre = m(ids[:, :14], use_cache=True)
            cache = pre.past_key_values
            chunks = [pre.logits]
            for t in range(14, 20):
                step = m(ids[:, t : t + 1], past_key_values=cache, use_cache=True)
                cache = step.past_key_values
                chunks.append(step.logits)
            cat = torch.cat(chunks, dim=1)
        self.assertLess((full - cat).abs().max().item(), 1e-4)

        gen = m.generate(ids[:, :6], max_new_tokens=10, do_sample=False, use_cache=True, pad_token_id=1, eos_token_id=0)
        self.assertEqual(gen.shape, (2, 16))

    def test_04_cptp_bloch_physicality_and_matchgate_orthogonality(self) -> None:
        torch.manual_seed(3)
        m = QuatSO4ForCausalLM(self._tiny_config("pure_so4")).eval()
        with torch.no_grad():
            _ = m(torch.randint(0, 256, (2, 32)), use_cache=False)
        stats = m.get_cptp_stats()
        self.assertEqual(stats["n_cptp_layers"], 2)
        self.assertLessEqual(stats["max_bloch_norm"], 1.0 + 1e-5)
        self.assertLess(stats["max_scalar_leak"], 1e-5)

        mg = MatchgateOrthogonalMixer(32, n_layers=4)
        eye = torch.eye(32)
        M = mg(eye)
        orth_err = (M.T @ M - eye).abs().max().item()
        self.assertLess(orth_err, 1e-5)

    def test_05_lossless_bpe_tokenizer_roundtrip(self) -> None:
        if not (HF_DIR / "tokenizer.json").exists():
            self.skipTest("Tokenizer not yet built")
        tok = AutoTokenizer.from_pretrained(HF_DIR, trust_remote_code=True)
        samples = [
            "QuatSO4-QuantumAgent-25M: SO(4) = (S^3 x S^3)/Z_2 & Cl(2d) Matchgate!",
            "量子计算优越性：[[5,1,3]]纠错码在相干误差下的逻辑失真度抑制倍率验证。",
            '<|thought|>Plan<|/thought|>\n<|tool_call|>{"tool":"qsv_simulate","args":{"n_qubits":3}}<|/tool_call|>',
        ]
        for s in samples:
            ids = tok.encode(s, add_special_tokens=False)
            dec = tok.decode(ids, skip_special_tokens=False)
            self.assertEqual(dec, s)

    def test_06_all_six_quantum_tools_and_parser(self) -> None:
        payload = '<|thought|>ok<|/thought|><|tool_call|>{"tool":"a5_word_reduce","args":{"word":"abab"}}<|/tool_call|>'
        parsed = parse_tool_call(payload)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        r_a5 = execute_tool_call(parsed)
        self.assertTrue(r_a5["verified"])
        self.assertTrue(r_a5["is_identity_A5"])
        self.assertEqual(r_a5["spinor_sign_2I"], -1)

        r_qsv = execute_tool_call({"tool": "qsv_simulate", "args": {"n_qubits": 3, "preset": "ghz"}})
        self.assertTrue(r_qsv["verified"])
        self.assertAlmostEqual(r_qsv["entanglement_entropy_bits"], 1.0, places=5)

        r_qec = execute_tool_call({"tool": "qec513_verify", "args": {"theta_rad": 0.1, "axis": "X", "logical_state": "0"}})
        self.assertTrue(r_qec["verified"])
        self.assertGreater(r_qec["suppression_factor"], 50.0)
        self.assertLess(r_qec["cptp_trace_err"], 1e-10)

        r_so4 = execute_tool_call({"tool": "so4_group_eval", "args": {"wL": [0.3, -0.2, 0.5], "wR": [-0.1, 0.4, 0.2], "h": [1, 0, 0, 0]}})
        self.assertTrue(r_so4["verified"])
        self.assertLess(r_so4["norm_preservation_err"], 1e-10)

        r_ct = execute_tool_call({"tool": "clifford_t_bloch", "args": {"gates": ["H", "T", "H"]}})
        self.assertTrue(r_ct["verified"])
        self.assertAlmostEqual(r_ct["bloch_norm"], 1.0, places=6)

        r_mg = execute_tool_call({"tool": "matchgate_lightcone", "args": {"n_qubits": 128, "depth": 4, "theta_rad": 0.3}})
        self.assertTrue(r_mg["verified"])
        self.assertLess(r_mg["majorana_orthogonality_err"], 1e-10)

    def test_07_lie_adapter_zero_init_and_online_qevo_gate(self) -> None:
        torch.manual_seed(7)
        m = QuatSO4ForCausalLM(self._tiny_config("hybrid")).eval()
        x = torch.randint(0, 256, (2, 16))
        with torch.no_grad():
            before = m(x).logits
        added = m.attach_lie_adapters(rank=4)
        self.assertGreater(added, 0)
        with torch.no_grad():
            after = m(x).logits
        self.assertLess((before - after).abs().max().item(), 1e-6, "Zero-init Lie adapter altered output!")

        anchor_x = torch.randint(0, 256, (2, 16))
        # Strict verifier-gated evolution must produce 0 anchor violations
        res = m.evolve_online(
            train_batches=[(x, x)],
            target_eval_fn=lambda mm: float(mm(x, labels=x).loss.item()),
            anchor_eval_fn=lambda mm: float(mm(anchor_x, labels=anchor_x).loss.item()),
            max_anchor_loss_increase=0.02,
            lr=1e-2,
            steps=5,
            rank=4,
            verifier_gated=True,
        )
        self.assertEqual(res["anchor_violations"], 0)
        self.assertLessEqual(res["final_anchor_loss"], res["anchor_ceiling"] + 1e-6)
        self.assertLessEqual(res["final_target_loss"], res["init_target_loss"] + 1e-5)

    def test_08_hf_save_and_auto_reload_trust_remote_code(self) -> None:
        torch.manual_seed(8)
        m = QuatSO4ForCausalLM(self._tiny_config("hybrid")).eval()
        x = torch.randint(0, 256, (1, 12))
        with torch.no_grad():
            ref = m(x).logits
        with tempfile.TemporaryDirectory() as td:
            m.save_pretrained(td, safe_serialization=True)
            shutil.copy(HF_DIR / "configuration_quat_so4.py", td)
            shutil.copy(HF_DIR / "modeling_quat_so4.py", td)
            m2 = AutoModelForCausalLM.from_pretrained(td, trust_remote_code=True).eval()
            with torch.no_grad():
                got = m2(x).logits
        self.assertLess((ref - got).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
