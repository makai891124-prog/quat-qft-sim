"""Phase-II verification & regression suite covering:
  - Signed sourced Maxwell & M2(H) chiral Weyl SU(2)_L obstruction (Q1-D, Q1-L)
  - Zero-staple frustration safety & gauge-covariant Quaternion APE smearing (Q2)
  - Fused CUDA C++ extension (qcuda) & SIMD uint64 FastTableau (Q4)
  - 3D Hopf Gauss linking, Berry Chern number & Q8 non-abelian vortex braiding (Q7)
  - 127-qubit Heavy-Hex topology & Quaternion-Rotor Pauli Propagation (Q8)
  - 4th-order Yoshida Lie-Poisson, O(n^3) Schur-Weyl open Lindblad & 2O vs 2I derived series (Q9)
  - Static integrity audit of Lean 4 formal proof files (zero sorry / native_decide)
"""

from __future__ import annotations

import math
import os
import re
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import expm_multiply

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from exp_q1_dict import sec_d_maxwell, sec_l_chiral_weyl  # noqa: E402
from exp_q2_lgt import SU2Lattice  # noqa: E402
from exp_q2_supplement import AsymSU2Lattice  # noqa: E402
from exp_q7_topo3d import gauss_linking_number, hopf_fiber_r3, sec_c_nonabelian_q8_vortices  # noqa: E402
from exp_q8_utility import apply_kicked_ising_backprop, build_heavy_hex_127  # noqa: E402
from exp_q9_extensions import (  # noqa: E402
    SymmetricLiouvilleSolver,
    derived_series_sizes,
    generate_finite_quat_groups,
    mf_fc_strang_step,
    mf_fc_yoshida4_step,
)
from fast_tableau import FastTableau  # noqa: E402
from qsv import QuatSV, RefSV  # noqa: E402
from quat_pauli_prop import QuatPauliProp  # noqa: E402
from quat_prims import quat_mul  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class TestQ1MaxwellAndChiral(unittest.TestCase):
    def test_signed_sourced_maxwell_and_controls(self):
        d = sec_d_maxwell()
        self.assertLess(d["signed_grade_sourced_max_diff"], 1e-13)
        self.assertGreater(d["control_sign_flip_max_diff"], 1.0)
        self.assertGreater(d["control_xy_perm_max_diff"], 1.0)

    def test_chiral_weyl_obstruction(self):
        c = sec_l_chiral_weyl()
        self.assertLess(c["chirality_op_sq_minus_I"], 1e-14)
        self.assertLess(c["P_plus_idempotent_residual"], 1e-14)
        self.assertEqual(c["P_plus_real_rank"], 4)
        self.assertEqual(c["P_minus_real_rank"], 4)
        self.assertLess(c["lorentz_rotor_commutator_max"], 1e-14)
        self.assertLess(c["right_U1_commutator_max"], 1e-14)
        self.assertLess(c["right_j_swaps_chirality_residual"], 1e-14)
        self.assertAlmostEqual(c["right_SU2_j_chirality_leak_norm"], 1.0, places=13)


class TestQ2HardenedAndAPE(unittest.TestCase):
    def test_zero_staple_frustration_no_nan(self):
        lat = SU2Lattice(4, beta=2.0, device=DEV, seed=7)
        lat.U.zero_()
        lat.U[..., 0] = 1.0
        lat.U[0][:, 3, 0, 0, 0] = -1.0
        lat.U[0][:, 0, 3, 0, 0] = -1.0
        lat.U[0][:, 0, 0, 3, 0] = -1.0
        self.assertGreater(int((lat.staple(0).norm(dim=-1) < 1e-14).sum()), 0)
        lat.sweep(n_or=2, use_hybrid=True)
        self.assertFalse(bool(torch.isnan(lat.U).any()))
        self.assertLess(float((lat.U.norm(dim=-1) - 1.0).abs().max()), 1e-13)

    def test_ape_smearing_preserves_pure_gauge_vacuum(self):
        lat = AsymSU2Lattice((4, 4, 4, 4), beta=2.4, device=DEV, seed=11)
        g = torch.Generator(device=DEV).manual_seed(123)
        Om = torch.randn((4, 4, 4, 4, 4), generator=g, dtype=torch.float64, device=DEV)
        Om = Om / Om.norm(dim=-1, keepdim=True)
        Om_c = Om * torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=torch.float64, device=DEV)
        for mu in range(4):
            lat.U[mu] = quat_mul(Om, torch.roll(Om_c, shifts=-1, dims=mu))
        U_sm = lat.ape_smeared_field(steps=4, alpha=0.45)
        W = lat.wilson_loops(Rmax=2, Tmax=2, U_field=U_sm)
        np.testing.assert_allclose(W, np.ones((2, 2)), atol=1e-13)


class TestQ4CudaAndFastTableau(unittest.TestCase):
    def test_qcuda_matches_refsv_and_pytorch(self):
        rng = np.random.default_rng(42)
        n = 9
        ref = RefSV(n)
        sv_pt = QuatSV(n, "fp64", DEV, use_cuda_ext=False)
        sv_cu = QuatSV(n, "fp64", DEV, use_cuda_ext=True)
        for _ in range(25):
            a, b = rng.choice(n, size=2, replace=False).tolist()
            ua = rng.normal(size=4); ua /= np.linalg.norm(ua)
            ub = rng.normal(size=4); ub /= np.linalg.norm(ub)
            ref.apply1(a, ref.su2(ua))
            ref.apply1(b, ref.su2(ub))
            ref.cphase(a, b, math.pi)
            sv_pt.apply(a, ua); sv_pt.apply(b, ub); sv_pt.cz(a, b)
            sv_cu.apply_2q_cz_fused(a, b, ua, ub, True)
        np.testing.assert_allclose(sv_cu.amplitudes(), ref.flat(), atol=1e-13)
        np.testing.assert_allclose(sv_cu.amplitudes(), sv_pt.amplitudes(), atol=1e-14)
        self.assertAlmostEqual(sv_cu.collision_prob(), float(np.sum(np.abs(ref.flat()) ** 4)), places=13)

    def test_fast_tableau_matches_quatsv(self):
        rng = np.random.default_rng(77)
        n = 8
        ft = FastTableau(n)
        sv = QuatSV(n, "fp64", DEV)
        for _ in range(40):
            q = int(rng.integers(0, n))
            ft.h(q); sv.h(q)
            ft.s(q); sv.s(q)
            a, b = rng.choice(n, size=2, replace=False).tolist()
            ft.cz(a, b); sv.cz(a, b)
        for sgn, pstr in ft.stabilizer_strings():
            spec = {k: ch for k, ch in enumerate(pstr) if ch != "I"}
            self.assertEqual(ft.expect_pauli_dict(spec), sgn)
            self.assertAlmostEqual(sv.expect_pauli(pstr), float(sgn), places=12)


class TestQ7Topological3D(unittest.TestCase):
    def test_hopf_gauss_linking_quantized(self):
        l1 = hopf_fiber_r3([1.0, 0.0, 0.0], n_pts=240)
        l2 = hopf_fiber_r3([0.0, 1.0, 0.0], n_pts=240)
        lk = gauss_linking_number(l1, l2)
        self.assertAlmostEqual(abs(lk), 1.0, delta=2e-4)

    def test_q8_nonabelian_vortex_braiding(self):
        res, _ = sec_c_nonabelian_q8_vortices()
        self.assertAlmostEqual(res["nonabelian_orthogonal_i_j"]["spinor_holonomy_w"], -1.0, places=5)
        self.assertAlmostEqual(res["abelian_coaxial_i_i_control"]["spinor_holonomy_w"], 1.0, places=5)


class TestQ8QuatPauliProp127(unittest.TestCase):
    def test_heavy_hex_127_and_pauli_backprop(self):
        hh = build_heavy_hex_127()
        self.assertEqual(hh["n"], 127)
        self.assertEqual(len(hh["edges"]), 144)
        self.assertEqual(hh["max_degree"], 3)
        self.assertEqual(hh["girth"], 12)

        # Exact check on n = 8 ring
        n = 8
        layers = [[(0, 1), (2, 3), (4, 5), (6, 7)], [(1, 2), (3, 4), (5, 6), (7, 0)], []]
        sv = QuatSV(n, "fp64", DEV)
        th = 0.42
        for _ in range(3):
            for q in range(n):
                sv.rx(q, th)
            for c in range(2):
                for a, b in layers[c]:
                    sv.cx(a, b); sv.rz(b, -0.5 * math.pi); sv.cx(a, b)
        pp = QuatPauliProp.single_pauli(n, 0, "Z")
        apply_kicked_ising_backprop(pp, n, layers, 3, th)
        self.assertAlmostEqual(pp.expect_zero_state(), sv.expect_pauli("Z" + "I" * 7), places=13)


class TestQ9ExtensionsAndLean(unittest.TestCase):
    def test_yoshida4_beats_strang2(self):
        s0 = np.array([math.sin(0.8), 0.0, math.cos(0.8)])
        s_ref, s_s2, s_y4 = s0.copy(), s0.copy(), s0.copy()
        for _ in range(200 * 20):
            s_ref = mf_fc_yoshida4_step(s_ref, 1000, 1.0, 0.5, 0.01 / 20)
        for _ in range(200):
            s_s2 = mf_fc_strang_step(s_s2, 1000, 1.0, 0.5, 0.01)
            s_y4 = mf_fc_yoshida4_step(s_y4, 1000, 1.0, 0.5, 0.01)
        self.assertLess(np.linalg.norm(s_y4 - s_ref) * 1000.0, np.linalg.norm(s_s2 - s_ref))

    def test_schur_weyl_open_lindblad_exact(self):
        n = 4
        sw = SymmetricLiouvilleSolver(n)
        L = sw.build_liouvillian(1.1, 0.7, 0.3, 0.2)
        v0 = np.zeros(sw.dim, dtype=np.complex128)
        v0[sw.idx_map[(n, 0, 0, 0)]] = 1.0
        vt = expm_multiply(L * 1.2, v0)
        obs = sw.observables(vt)
        self.assertAlmostEqual(obs["trace"], 1.0, places=13)
        self.assertLess(obs["J2_over_Jmax"], 0.90)  # confirms genuine leakage outside Dicke sector!

    def test_finite_quaternion_derived_series(self):
        gs = generate_finite_quat_groups()
        self.assertEqual(derived_series_sizes(gs["2O_clifford_octahedral"], 4), [48, 24, 8, 2, 1])
        self.assertEqual(derived_series_sizes(gs["2I_binary_icosahedral"], 3), [120, 120, 120, 120])

    def test_lean_formal_files_have_no_sorry_or_native_decide(self):
        for fname in ("Fold.lean", "QuatPhysics.lean"):
            txt = (ROOT / "formal" / fname).read_text(encoding="utf-8")
            # Strip comments before scanning for forbidden proof shortcuts
            no_block = re.sub(r"/-.*?-/", "", txt, flags=re.DOTALL)
            no_comments = re.sub(r"--.*$", "", no_block, flags=re.MULTILINE)
            for bad in ("sorry", "admit", "native_decide"):
                self.assertIsNone(re.search(rf"\b{bad}\b", no_comments), f"Found {bad} in {fname}")


if __name__ == "__main__":
    unittest.main()
