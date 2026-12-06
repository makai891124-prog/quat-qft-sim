"""Regression checks for exact counting and conditional time-segment reuse."""

import unittest

import numpy as np
from scipy.linalg import expm

from exp_froberg import (certify_step, dicke_basis, engine_period, froberg_coefficients,
                        gaussian_experiment, kicked_period, macaulay_hilbert, monomials,
                        moving_frame_experiment, power_counted, quotient_controls, rational_rank,
                        real_unitary)
from qsv import QuatSV


class TestFrobergBridge(unittest.TestCase):
    def test_exact_rank_and_monomial_quotient(self):
        self.assertEqual(rational_rank([[2, 4, 6], [3, 6, 9], [0, 1, 1]]), 2)
        basis = monomials(4, 2)
        squares = [[int(m[j] == 2) for m in basis] for j in range(4)]
        self.assertEqual(macaulay_hilbert([2] * 4, squares, 5), [1, 4, 6, 4, 1, 0])
        repeated = [squares[0]] * 5
        self.assertEqual(macaulay_hilbert([2] * 5, repeated, 3), [1, 4, 9, 16])

    def test_positive_prefix_never_restarts(self):
        signed, truncated = froberg_coefficients(4, [2] * 6, 8)
        self.assertGreater(signed[6], 0)
        self.assertEqual(truncated, [1, 4, 4, 0, 0, 0, 0, 0, 0])

    def test_real_evolution_and_binary_power(self):
        H = np.array([[0.2, 0.7], [0.7, -0.4]])
        R = real_unitary(H, 0.31)
        for repetitions in (0, 1, 2, 17, 1024):
            powered, products = power_counted(R, repetitions)
            U = powered[:2, :2] + 1j * powered[2:, :2]
            np.testing.assert_allclose(U, expm(-0.31j * repetitions * H), atol=1e-12)
            self.assertLessEqual(products, 2 * repetitions.bit_length())
        with self.assertRaises(ValueError):
            power_counted(R, -1)

    def test_kicked_reuse_matches_quaternion_engine(self):
        n = 4
        F, _ = kicked_period(n)
        sv = QuatSV(n, "fp64", device="cpu")
        for _ in range(7):
            engine_period(sv)
        R, _ = power_counted(F, 7)
        reduced = R[:n + 1, 0] + 1j * R[n + 1:, 0]
        np.testing.assert_allclose(dicke_basis(n) @ reduced, sv.amplitudes(), atol=2e-13)

    def test_equal_dimension_does_not_certify_segment_transfer(self):
        V = dicke_basis(4)
        W = np.kron(np.diag([1, -1]), np.eye(8)) @ V
        self.assertGreater(np.linalg.matrix_rank(np.column_stack((V, W))), V.shape[1])
        self.assertLess(np.linalg.norm(W.T @ V[:, 2]) ** 2, 1e-28)
        certify_step(V, np.eye(16), np.eye(5))
        with self.assertRaisesRegex(ValueError, "Uncertified step"):
            certify_step(V, np.kron(np.diag([1, -1]), np.eye(8)), V.T @ W)
        frame = moving_frame_experiment()
        self.assertLess(frame["correct_physical_state_error"], 1e-14)
        self.assertGreater(frame["omitted_transfer_infidelity"], 0.49)

    def test_gaussian_reuse_and_quartic_leakage(self):
        data = gaussian_experiment()
        self.assertLess(max(r["covariance_error"] for r in data["small_full_spin_checks"]), 1e-10)
        for row in data["generator_closure_controls"]:
            if row["generator"] == "open_quadratic":
                self.assertLess(row["relative_outside_majorana_span"], 1e-14)
            else:
                self.assertGreater(row["relative_outside_majorana_span"], 0.99)

    def test_quotient_requires_stability_and_a_physical_inner_product(self):
        controls = quotient_controls()
        self.assertNotEqual(*controls["derivative_of_0_and_x2_mod_x2"])
        self.assertEqual(*controls["x_times_derivative_of_0_and_x2_mod_x2"])
        self.assertGreater(controls["naive_unitarity_residual"], 1.0)


if __name__ == "__main__":
    unittest.main()
