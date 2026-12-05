"""Fast regression checks for the quaternion-matrix QFT experiments (run: python -m pytest tests -q, ~1 min)."""

import math
import os
import sys
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import qmat  # noqa: E402
from qsv import QuatSV  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class TestQuaternionMatrices(unittest.TestCase):
    def test_left_right_regular_representations(self):
        rng = np.random.default_rng(0)
        p, q = rng.normal(size=(2, 4))
        self.assertLess(np.abs(qmat.left_matrix(p) @ qmat.left_matrix(q) - qmat.left_matrix(qmat.qmul(p, q))).max(), 1e-13)
        self.assertLess(np.abs(qmat.right_matrix(q) @ qmat.right_matrix(p) - qmat.right_matrix(qmat.qmul(p, q))).max(), 1e-13)
        self.assertLess(np.abs(qmat.left_matrix(p) @ qmat.right_matrix(q) - qmat.right_matrix(q) @ qmat.left_matrix(p)).max(), 1e-13)

    def test_complex_adjoint_is_multiplicative(self):
        rng = np.random.default_rng(1)
        A, B = rng.normal(size=(2, 3, 3, 4))
        self.assertLess(np.abs(qmat.chi(qmat.qmatmul(A, B)) - qmat.chi(A) @ qmat.chi(B)).max(), 1e-12)
        self.assertLess(np.abs(qmat.chi(qmat.qdagger(A)) - qmat.chi(A).conj().T).max(), 1e-13)

    def test_dirac_algebra_in_m2h(self):
        from exp_q6_emerge import dirac_gammas, qm_left, right_i
        g0, gk = dirac_gammas()
        gs = [g0] + gk
        v = np.random.default_rng(2).normal(size=(5, 2, 4))
        for mu in range(4):
            for nu in range(4):
                eta = (1 if mu == 0 else -1) if mu == nu else 0
                ac = qm_left(gs[mu], qm_left(gs[nu], v)) + qm_left(gs[nu], qm_left(gs[mu], v))
                self.assertLess(np.abs(ac - 2 * eta * v).max(), 1e-13)
            self.assertLess(np.abs(qm_left(gs[mu], right_i(v, 0.0, 1.0)) - right_i(qm_left(gs[mu], v), 0.0, 1.0)).max(), 1e-13)


class TestFolding(unittest.TestCase):
    @staticmethod
    def dicke_basis(n):
        basis = np.zeros((2 ** n, n + 1))
        for bits in range(2 ** n):
            weight = bits.bit_count()
            basis[bits, weight] = 1 / math.sqrt(math.comb(n, weight))
        return basis

    def test_dicke_split_matches_computational_basis(self):
        from exp_q5_trunc import dicke_split_isometry
        for n, m in ((0, 2), (1, 1), (2, 3), (3, 3)):
            with self.subTest(n=n, m=m):
                V = dicke_split_isometry(n, m)
                blocks = np.kron(self.dicke_basis(n), self.dicke_basis(m))
                np.testing.assert_allclose(blocks @ V, self.dicke_basis(n + m), atol=1e-14)
                np.testing.assert_allclose(V.T @ V, np.eye(n + m + 1), atol=1e-14)
                self.assertEqual(np.linalg.matrix_rank(V @ V.T), n + m + 1)
                self.assertNotEqual(V.shape[1], (n + 1) + (m + 1))

    def test_dicke_projection_loses_sectors_and_local_gate_leaks(self):
        from exp_q5_trunc import dicke_split_isometry
        V = dicke_split_isometry(1, 1)
        P = V @ V.T
        singlet = np.array([0, 1, -1, 0]) / math.sqrt(2)
        np.testing.assert_allclose(V.T @ singlet, 0, atol=1e-14)
        self.assertAlmostEqual(np.linalg.norm(V.T @ np.array([0, 1, 0, 0])) ** 2, 0.5)
        local_z = np.diag([1, 1, -1, -1])
        self.assertAlmostEqual(np.linalg.norm((np.eye(4) - P) @ local_z @ V[:, 1]) ** 2, 1.0)

    def test_dicke_collective_evolution_preserves_symmetric_sector(self):
        from scipy.linalg import expm
        from exp_q5_trunc import fc_H_dicke
        n = 5
        sums = []
        for pauli in (np.diag([1, -1]), np.array([[0, 1], [1, 0]])):
            sums.append(sum(np.kron(np.kron(np.eye(2 ** k), pauli), np.eye(2 ** (n - k - 1)))
                            for k in range(n)))
        H = -sums[0] @ sums[0] / n - 0.5 * sums[1]
        H_sym, _, _ = fc_H_dicke(n, 1.0, 0.5)
        V = self.dicke_basis(n)
        np.testing.assert_allclose(H @ V, V @ H_sym, atol=1e-13)
        np.testing.assert_allclose(expm(-0.7j * H) @ V, V @ expm(-0.7j * H_sym), atol=1e-13)

    def test_matchgate_circuit_equals_gaussian_covariance(self):
        from exp_q4_fold import engine_matchgate, gaussian_init, gaussian_layer, haar_quats, matchgate_R_batch
        rng = np.random.default_rng(3)
        n = 8
        sv = QuatSV(n, "fp64")
        Gm = gaussian_init(n, device=DEV)
        for d in range(12):
            pairs = [(j, j + 1) for j in range(d % 2, n - 1, 2)]
            q = haar_quats(rng, 2 * len(pairs)).reshape(len(pairs), 2, 4)
            for (a, b), (uA, uB) in zip(pairs, q):
                engine_matchgate(sv, a, b, uA, uB)
            Gm = gaussian_layer(Gm, d % 2, torch.tensor(matchgate_R_batch(q[:, 0], q[:, 1]), device=DEV))
        G = Gm.cpu().numpy()
        for j in range(n):
            self.assertAlmostEqual(sv.expect_pauli("I" * j + "Z" + "I" * (n - j - 1)), -G[2 * j, 2 * j + 1], places=12)
        for j in range(n - 1):
            self.assertAlmostEqual(sv.expect_pauli("I" * j + "XX" + "I" * (n - j - 2)), -G[2 * j + 1, 2 * j + 2], places=12)

    def test_tableau_matches_engine(self):
        from exp_q4_fold import Tableau, random_clifford_ops
        rng = np.random.default_rng(4)
        n = 7
        tab, sv = Tableau(n), QuatSV(n, "fp64")
        for op in random_clifford_ops(rng, n, 120):
            getattr(tab, op[0])(*op[1:])
            getattr(sv, op[0])(*op[1:])
        for sign, s in tab.stabilizer_strings():
            self.assertAlmostEqual(sv.expect_pauli(s), sign, places=12)

    def test_binary_octahedral_group(self):
        from exp_q4_fold import binary_octahedral
        r = binary_octahedral()
        self.assertEqual(r["order"], 48)
        self.assertEqual(r["projective_order(mod +-1)"], 24)


class TestIsingAndGauge(unittest.TestCase):
    def test_tfim_majorana_matches_spin_and_exact_energy(self):
        from exp_q3_ising import gaussian_energy, ground_covariance, majorana_A, majorana_check_small
        r = majorana_check_small(4)
        self.assertLess(max(r.values()), 1e-12)
        for N in (6, 10, 40):
            E = gaussian_energy(majorana_A(N, 1.0, 1.0, +1), ground_covariance(majorana_A(N, 1.0, 1.0, +1)))
            self.assertAlmostEqual(E, -2 / math.sin(math.pi / (2 * N)), places=9)

    def test_su2_heatbath_strong_coupling(self):
        from exp_q2_lgt import SU2Lattice
        lat = SU2Lattice(4, 0.5, device=DEV, seed=1, hot=True)
        for _ in range(30):
            lat.sweep()
        vals = []
        for _ in range(60):
            lat.sweep()
            vals.append(lat.plaquette())
        # strong-coupling series <P> = beta/4 - beta^3/96 + ... = 0.1237 at beta = 0.5
        self.assertAlmostEqual(float(np.mean(vals)), 0.1238, delta=0.006)
        self.assertLess(float((lat.U.norm(dim=-1) - 1).abs().max()), 1e-12)


class TestTruncationAndEmergence(unittest.TestCase):
    def test_commutator_is_twice_cross_product(self):
        from exp_q5_trunc import check_cross_identity
        vec_err, scalar_err = check_cross_identity(np.random.default_rng(5))
        self.assertLess(max(vec_err, scalar_err), 1e-13)

    def test_kicked_top_dicke_equals_qubit_engine(self):
        from exp_q6_emerge import engine_kicked_top_check
        self.assertLess(engine_kicked_top_check(twoj=6, kicks=4), 1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
