"""Phase-III Unit & Integration Verification Suite for qagent + qcuda v2 + formal Lean 4."""

from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import qcuda
from qagent.evo_engine import (
    CircuitGenome,
    LieGroupFastAdapter,
    VerifiedArchiveEvolver,
    run_verifier_gated_lie_ttt,
)
from qagent.models import UnifiedSequenceModel, audit_model_integrity
from qagent.operators import (
    CPTPQuantumChannelLayer,
    DiffPauliPropLayer,
    MatchgateOrthogonalMixer,
    UTF8ByteCodec,
    qconj,
    qexp,
    qmul,
    so4_scan,
    so4_scan_torch_parallel,
)
from qagent.quantum_advantage import (
    AdaptiveMPS,
    DopedCliffordVerifier,
    MatchgateLightconeSim,
    QEC513ChannelVerifier,
)
from qsv import QuatSV

HAS_CUDA = torch.cuda.is_available()


class TestPhase3QAgent(unittest.TestCase):
    @unittest.skipUnless(HAS_CUDA, "CUDA required")
    def test_01_cuda_quat_2q_rzz_fused_parity(self):
        ext = qcuda.load()
        n = 10
        rng = np.random.default_rng(42)
        sv_ref = QuatSV(n, dtype="fp64", device="cuda")
        sv_fused = QuatSV(n, dtype="fp64", device="cuda")
        for q in range(n):
            u = rng.standard_normal(4); u /= np.linalg.norm(u)
            sv_ref.apply(q, u)
            sv_fused.apply(q, u)

        u1 = rng.standard_normal(4); u1 /= np.linalg.norm(u1)
        u2 = rng.standard_normal(4); u2 /= np.linalg.norm(u2)
        phi = 0.731
        sv_ref.apply(2, u1)
        sv_ref.apply(7, u2)
        sv_ref.cx(2, 7)
        sv_ref.rz(7, phi)
        sv_ref.cx(2, 7)

        st = sv_fused.state.reshape(-1, 2)
        ext.quat_2q_rzz_fused(
            st, n, 2, 7,
            float(u1[0]), float(u1[1]), float(u1[2]), float(u1[3]),
            float(u2[0]), float(u2[1]), float(u2[2]), float(u2[3]),
            True, True, phi,
        )
        err = float((sv_ref.state - sv_fused.state).abs().max().item())
        self.assertLess(err, 1e-14)

    @unittest.skipUnless(HAS_CUDA, "CUDA required")
    def test_02_cuda_batched_quat_parity(self):
        ext = qcuda.load()
        B, n = 4, 8
        rng = np.random.default_rng(123)
        states = torch.zeros((B, 1 << n, 2), device="cuda", dtype=torch.float64)
        states[:, 0, 0] = 1.0
        svs = [QuatSV(n, dtype="fp64", device="cuda") for _ in range(B)]

        u_batch = rng.standard_normal((B, 4))
        u_batch /= np.linalg.norm(u_batch, axis=-1, keepdims=True)
        u_t = torch.from_numpy(u_batch).cuda()
        ext.batched_quat_1q(states, u_t, n, 3)
        for b in range(B):
            svs[b].apply(3, u_batch[b])

        phis = rng.uniform(-math.pi, math.pi, size=(B,))
        ext.batched_quat_rzz(states, torch.from_numpy(phis).cuda(), n, 1, 3)
        for b in range(B):
            svs[b].cx(1, 3)
            svs[b].rz(3, float(phis[b]))
            svs[b].cx(1, 3)
            err = float((states[b] - svs[b].state.reshape(-1, 2)).abs().max().item())
            self.assertLess(err, 1e-14)

    @unittest.skipUnless(HAS_CUDA, "CUDA required")
    def test_03_cuda_so4_scan_fwd_bwd_and_gradcheck(self):
        # Multi-segment T=512 fp64 & fp32 parity
        for dtype, fwd_tol, bwd_tol in ((torch.float64, 1e-13, 1e-12), (torch.float32, 2e-5, 2e-4)):
            torch.manual_seed(7)
            B, T, K = 3, 512, 4
            qL = F.normalize(torch.randn(B, T, K, 4, device="cuda", dtype=dtype), dim=-1)
            qR = F.normalize(torch.randn(B, T, K, 4, device="cuda", dtype=dtype), dim=-1)
            lam = torch.sigmoid(torch.randn(B, T, K, device="cuda", dtype=dtype))
            b = torch.randn(B, T, K, 4, device="cuda", dtype=dtype) * 0.2
            h0 = torch.randn(B, K, 4, device="cuda", dtype=dtype) * 0.5
            g_out = torch.randn(B, T, K, 4, device="cuda", dtype=dtype)

            ins_c = [t.detach().clone().requires_grad_(True) for t in (qL, qR, lam, b, h0)]
            ins_p = [t.detach().clone().requires_grad_(True) for t in (qL, qR, lam, b, h0)]
            yc = so4_scan(*ins_c, use_cuda=True)
            yp = so4_scan_torch_parallel(*ins_p)
            self.assertLess(float((yc - yp).abs().max().item()), fwd_tol)
            (yc * g_out).sum().backward()
            (yp * g_out).sum().backward()
            for tc, tp in zip(ins_c, ins_p):
                self.assertLess(float((tc.grad - tp.grad).abs().max().item()), bwd_tol)

        # Multi-segment finite-difference gradcheck (T=40 > BLOCK_T=32)
        torch.manual_seed(9)
        qL = F.normalize(torch.randn(1, 40, 2, 4, device="cuda", dtype=torch.float64), dim=-1).detach().requires_grad_(True)
        qR = F.normalize(torch.randn(1, 40, 2, 4, device="cuda", dtype=torch.float64), dim=-1).detach().requires_grad_(True)
        lam = torch.full((1, 40, 2), 0.85, device="cuda", dtype=torch.float64, requires_grad=True)
        b = (0.1 * torch.randn(1, 40, 2, 4, device="cuda", dtype=torch.float64)).requires_grad_(True)
        h0 = (0.3 * torch.randn(1, 2, 4, device="cuda", dtype=torch.float64)).requires_grad_(True)
        ok = torch.autograd.gradcheck(lambda *a: so4_scan(*a, use_cuda=True), (qL, qR, lam, b, h0), eps=1e-6, atol=1e-4)
        self.assertTrue(ok)

    @unittest.skipUnless(HAS_CUDA, "CUDA required")
    def test_04_cuda_qexp_singularity_and_gradcheck(self):
        w = torch.tensor(
            [[0.0, 0.0, 0.0], [1e-7, -2e-7, 1e-7], [0.5, -0.3, 0.8], [2.1, -1.7, 0.4]],
            device="cuda",
            dtype=torch.float64,
            requires_grad=True,
        )
        q = qexp(w, use_cuda=True)
        self.assertLess(float((q.norm(dim=-1) - 1.0).abs().max().item()), 1e-14)
        ok = torch.autograd.gradcheck(lambda t: qexp(t, use_cuda=True), (w,), eps=1e-6, atol=1e-4)
        self.assertTrue(ok)

    @unittest.skipUnless(HAS_CUDA, "CUDA required")
    def test_05_cptp_quantum_channel_physicality(self):
        torch.manual_seed(11)
        layer = CPTPQuantumChannelLayer(d_model=32, n_qubits=4, use_cuda=True).cuda()
        x = torch.randn(2, 32, 32, device="cuda", requires_grad=True)
        out, stats = layer(x)
        out.sum().backward()
        self.assertLessEqual(stats["max_bloch_norm"], 1.0 + 1e-5)
        self.assertLess(stats["max_scalar_leak"], 1e-5)
        self.assertGreater(float(x.grad.norm().item()), 0.0)
        for p in layer.parameters():
            self.assertIsNotNone(p.grad)
            self.assertGreater(float(p.grad.abs().max().item()), 0.0)

    def test_06_matchgate_orthogonal_mixer_conservation(self):
        torch.manual_seed(13)
        mixer = MatchgateOrthogonalMixer(d_model=16, n_layers=4).double()
        x = torch.randn(4, 10, 16, dtype=torch.float64, requires_grad=True)
        y = mixer(x)
        norm_err = float((x.norm(dim=-1) - y.norm(dim=-1)).abs().max().item())
        self.assertLess(norm_err, 1e-14)
        y.pow(2).mean().backward()
        max_g = max(float(p.grad.abs().max().item()) for p in mixer.thetas)
        self.assertGreater(max_g, 0.0)

    @unittest.skipUnless(HAS_CUDA, "CUDA required")
    def test_07_diff_pauli_prop_exact_parity_and_gradcheck(self):
        n_q = 4
        edges = [(0, 1), (1, 2), (2, 3)]
        layer = DiffPauliPropLayer(n_q, edges, depth=2, max_weight=n_q).cuda().double()
        torch.manual_seed(17)
        th = torch.randn(2, layer.n_params, device="cuda", dtype=torch.float64, requires_grad=True)
        out, kept = layer(th)
        self.assertAlmostEqual(float(kept.min().item()), 1.0, places=10)

        # Cross-check batch element 0 against exact qcuda QuatSV!
        sv = QuatSV(n_q, dtype="fp64", device="cuda")
        p_np = th[0].detach().cpu().numpy()
        for kind, qs, pidx in layer.gates:
            ang = float(p_np[pidx])
            if kind == "RX":
                sv.rx(qs[0], ang)
            elif kind == "RY":
                sv.ry(qs[0], ang)
            elif kind == "RZZ":
                sv.cx(qs[0], qs[1])
                sv.rz(qs[1], ang)
                sv.cx(qs[0], qs[1])
        probs = sv.probabilities().cpu().numpy()
        bits = np.arange(1 << n_q)
        z_ref = [float(((1.0 - 2.0 * ((bits >> (n_q - 1 - q)) & 1)) * probs).sum()) for q in range(n_q)]
        err = float(np.max(np.abs(out[0].detach().cpu().numpy() - np.array(z_ref))))
        self.assertLess(err, 1e-13)

        ok = torch.autograd.gradcheck(lambda t: layer(t)[0], (th[:1],), eps=1e-6, atol=1e-4)
        self.assertTrue(ok)

    def test_08_utf8_byte_codec_lossless_cjk(self):
        samples = [
            "Hello World!",
            "四元数矩阵量子场论与强人工智能耦合引擎 (Quat-SO4 2026) αβγ!",
            "SO(4) ≅ (S³ × S³)/ℤ₂ | [[5,1,3]] QEC ✅",
        ]
        for s in samples:
            ids = UTF8ByteCodec.encode(s)
            self.assertTrue(all(0 <= b < 256 for b in ids))
            self.assertEqual(UTF8ByteCodec.decode(ids), s)

    @unittest.skipUnless(HAS_CUDA, "CUDA required")
    def test_09_all_seven_models_zero_trust_integrity(self):
        archs = [
            "rope_transformer",
            "diag_ssm",
            "complex_u1_ssm",
            "deltaproduct_ssm",
            "quat_su2_ssm",
            "quat_so4_agent",
            "hybrid_so4_attn",
        ]
        for arch in archs:
            m = UnifiedSequenceModel(arch=arch, out_dim=16, vocab_size=32, d_model=32, n_layers=2, n_heads=4, use_cuda=True).cuda()
            rep = audit_model_integrity(m, T=32, vocab_size=32, device="cuda")
            self.assertTrue(rep["full_receptive_field_pass"], f"RF failed for {arch}: {rep}")
            self.assertTrue(rep["strict_causality_pass"], f"Causality failed for {arch}: {rep}")
            self.assertTrue(rep["zero_dead_branches_pass"], f"Dead params in {arch}: {rep}")

    def test_10_qec513_exact_cptp_and_suppression(self):
        qec = QEC513ChannelVerifier()
        rng = np.random.default_rng(19)
        eps = 0.05
        axes = rng.standard_normal((8, 5, 3))
        axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
        err_q = np.concatenate([np.full((8, 5, 1), math.cos(eps / 2.0)), math.sin(eps / 2.0) * axes], axis=-1)
        res = qec.evaluate_coherent_error(err_q)
        self.assertTrue(res["cptp_valid"])
        self.assertLess(res["tp_error"], 1e-13)
        self.assertGreaterEqual(res["choi_min_eig"], -1e-12)
        self.assertGreater(res["suppression_factor"], 100.0)

    @unittest.skipUnless(HAS_CUDA, "CUDA required")
    def test_11_matchgate_lightcone_exact_and_vacuum(self):
        err = MatchgateLightconeSim.verify_against_qcuda(n_qubits=10, steps=6)
        self.assertLess(err, 1e-13)
        lc = MatchgateLightconeSim.run_quench(
            n_qubits=64, steps=10, theta_z=0.35, phi_xx=0.45, psi_yy=0.45,
            snapshot_steps=(0, 5, 10), device="cuda", dtype=torch.float64,
        )
        self.assertLess(lc["orthogonality_err"], 1e-13)
        # Strict causal cone growth and exact vacuum outside cone
        self.assertEqual(lc["front_radii"][0], 0)
        self.assertGreater(lc["front_radii"][10], lc["front_radii"][5])
        z_final = lc["snapshots"][10]
        self.assertAlmostEqual(z_final[0], 1.0, places=12)
        self.assertAlmostEqual(z_final[-1], 1.0, places=12)

    @unittest.skipUnless(HAS_CUDA, "CUDA required")
    def test_12_adaptive_mps_exact_parity_vs_qcuda(self):
        n = 8
        rng = np.random.default_rng(23)
        sv = QuatSV(n, dtype="fp64", device="cuda")
        mps = AdaptiveMPS(n, chi_max=16)
        cz = np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)
        for d in range(4):
            for q in range(n):
                th = float(rng.uniform(-math.pi, math.pi))
                sv.ry(q, th)
                c, s = math.cos(th / 2.0), math.sin(th / 2.0)
                mps.apply_1q(q, np.array([[c, -s], [s, c]], dtype=np.complex128))
            for q in range(d % 2, n - 1, 2):
                sv.cz(q, q + 1)
                mps.apply_2q_nn(q, cz)
        probs = sv.probabilities().cpu().numpy()
        bits = np.arange(1 << n)
        for q in range(n):
            z_sv = float(((1.0 - 2.0 * ((bits >> (n - 1 - q)) & 1)) * probs).sum())
            self.assertAlmostEqual(mps.expect_z(q), z_sv, places=12)

    @unittest.skipUnless(HAS_CUDA, "CUDA required")
    def test_13_doped_clifford_exact_tableau_and_magic_growth(self):
        rows = DopedCliffordVerifier.run_doping_sweep(
            n_qubits=12, depth=5, t_counts=[0, 8], max_weight=None, eps_trunc=0.0, seed=2026, verify_exact_sv=True
        )
        r0, r8 = rows[0], rows[1]
        self.assertEqual(r0["pauli_terms"], 1)
        self.assertAlmostEqual(r0["operator_magic_m2_bits"], 0.0, places=10)
        self.assertLess(r0["tableau_err_at_0"], 1e-13)
        self.assertLess(r0["pp_vs_sv_err"], 1e-13)
        self.assertGreater(r8["pauli_terms"], 1)
        self.assertGreater(r8["operator_magic_m2_bits"], 0.0)
        self.assertLess(r8["pp_vs_sv_err"], 1e-13)

    @unittest.skipUnless(HAS_CUDA, "CUDA required")
    def test_14_lie_group_ttt_verifier_gate_anti_collapse(self):
        ad = LieGroupFastAdapter(5, device="cuda")
        probes = torch.tensor(
            [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            device="cuda",
            dtype=torch.float32,
        )
        rng = np.random.default_rng(31)
        axes = rng.standard_normal((5, 3)); axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
        ang = np.full((5, 1), 0.45)
        drift_t = torch.from_numpy(np.concatenate([np.cos(ang / 2), np.sin(ang / 2) * axes], axis=-1).astype(np.float32)).cuda()
        tgt = probes.unsqueeze(1)[..., 1:].expand(3, 5, 3)

        def loss_fn():
            eff = qmul(ad.qL, drift_t)
            rot_p = qmul(qmul(eff.unsqueeze(0), probes.unsqueeze(1)), qconj(eff.unsqueeze(0)))[..., 1:]
            rot_c = qmul(qmul(ad.qR.unsqueeze(0), probes.unsqueeze(1)), qconj(ad.qL.unsqueeze(0)))[..., 1:]
            return F.mse_loss(rot_p, tgt) + 0.35 * F.mse_loss(rot_c, torch.roll(tgt, shifts=1, dims=-1))

        def anchor_verifier():
            with torch.no_grad():
                qa_u = ad.qR / ad.qR.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                rot_a = qmul(qmul(qa_u.unsqueeze(0), probes.unsqueeze(1)), qconj(qa_u.unsqueeze(0)))[..., 1:]
                return float((rot_a * tgt).sum(dim=-1).mean().item())

        rep = run_verifier_gated_lie_ttt(ad, loss_fn, anchor_verifier, min_anchor_retention=0.98, n_steps=15, lr=0.45)
        self.assertLess(rep["max_s3_norm_err"], 1e-5)
        self.assertGreaterEqual(rep["anchor_after"], 0.98)
        self.assertGreater(rep["rejected_steps"], 0)
        self.assertLess(rep["final_loss"], rep["initial_loss"])

    def test_15_verified_archive_evolver_zero_violations_monotonic(self):
        edges = [(0, 1), (1, 2)]

        def toy_eval(g: CircuitGenome):
            valid = 3 <= len(g.gates) <= 10
            score = float(sum(abs(math.cos(a)) for _, _, a in g.gates) / max(len(g.gates), 1))
            return score, valid, {"len": len(g.gates)}

        ev = VerifiedArchiveEvolver(3, edges, toy_eval, seed=5, max_archive=8, use_verifier_gate=True)
        ev.seed_population(n_init=10, init_len=6)
        res = ev.evolve(generations=10, offspring_per_gen=6)
        self.assertEqual(res["accepted_violation_rate"], 0.0)
        self.assertTrue(res["monotonic_best_fitness"])
        self.assertTrue(res["best_verified"])
        self.assertTrue(all(g.verified for g in ev.archive))

    def test_16_lean4_verification_log_clean(self):
        import re
        lean_src = (ROOT / "formal" / "QAgentVerify.lean").read_text(encoding="utf-8")
        # Strip Lean block comments /- ... -/ and line comments -- ... before auditing code!
        no_block = re.sub(r"/-.*?-/", "", lean_src, flags=re.DOTALL)
        code_only = "\n".join(line.split("--", 1)[0] for line in no_block.splitlines())
        self.assertNotIn("sorry", code_only)
        self.assertNotIn("native_decide", code_only)
        self.assertNotRegex(code_only, r"(?m)^\s*axiom\b")
        log_path = ROOT / "formal" / "qagent_verification.txt"
        self.assertTrue(log_path.exists(), "Run Lean 4 verification first")
        log_txt = log_path.read_text(encoding="utf-8")
        self.assertNotIn("sorryAx", log_txt)
        self.assertNotIn("error:", log_txt)
        for thm in (
            "QAgentVerify.so4_act_norm_sq",
            "QAgentVerify.so4_scan_unit_norm_inductive",
            "QAgentVerify.so4_action_homomorphism",
            "QAgentVerify.so4_affine_compose_assoc",
            "QAgentVerify.so4_adjoint_inner_eq",
            "QAgentVerify.so4_grad_qL_identity",
            "QAgentVerify.so4_grad_qR_identity",
            "QAgentVerify.so4_dirac_double_cover",
            "QAgentVerify.matchgate_givens_norm_sq",
            "QAgentVerify.verified_archive_all_valid",
            "QAgentVerify.verified_archive_monotonic",
        ):
            self.assertIn(thm, log_txt)


if __name__ == "__main__":
    unittest.main()
