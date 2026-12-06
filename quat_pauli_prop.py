"""Quaternion-Rotor Sparse Pauli Propagation Engine (up to 128 qubits, exact 256-bit symplectic keys).

Implements Heisenberg-picture observable backpropagation O <- G^dag O G:
  * Single-qubit gates U(u) (unit quaternion u in S^3) act on (X_q, Y_q, Z_q) by the exact
    SO(3) adjoint rotor matrix R(u) (v -> conj(u) v u), preserving Pauli weight identically
    and automatically staying 1-to-1 at Clifford angles.
  * Two-qubit CZ(a, b) acts 1-to-1 in O(M) vectorized bitwise operations.
  * Two-qubit R_ZZ(a, b, phi) = exp(-i (phi/2) Z_a Z_b) leaves the 8 commuting 2Q Paulis
    invariant and splits the 8 anticommuting Paulis into cos(phi) P + sin(phi) (i Z_a Z_b P).
  * Every truncation step (Pauli weight > max_weight or |c| < eps) explicitly records both
    retained Parseval norm (kept_L2) and discarded weight (discarded_L2, cumulative_L1_bound)
    for zero-trust truncation accounting.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np

# 2-bit local Pauli encoding: code = (x << 1) | z  ->  0: I (0,0), 1: Z (0,1), 2: X (1,0), 3: Y (1,1)
_I2 = np.eye(2, dtype=np.complex128)
_PX = np.array([[0, 1], [1, 0]], dtype=np.complex128)
_PY = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
_PZ = np.array([[1, 0], [0, -1]], dtype=np.complex128)
_CODE_TO_MAT = {0: _I2, 1: _PZ, 2: _PX, 3: _PY}
_CHAR_TO_CODE = {"I": 0, "Z": 1, "X": 2, "Y": 3}
_CODE_TO_CHAR = {0: "I", 1: "Z", 2: "X", 3: "Y"}


def _build_verified_2q_tables():
    cz = np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)
    zz = np.kron(_PZ, _PZ)
    p2 = { (ca << 2) | cb: np.kron(_CODE_TO_MAT[ca], _CODE_TO_MAT[cb]) for ca in range(4) for cb in range(4) }

    cz_next = np.zeros(16, dtype=np.uint8)
    cz_sign = np.zeros(16, dtype=np.float64)
    rzz_anti = np.zeros(16, dtype=bool)
    rzz_partner = np.zeros(16, dtype=np.uint8)
    rzz_sign = np.zeros(16, dtype=np.float64)

    for code16, M in p2.items():
        # 1. CZ^dag M CZ
        M_cz = cz @ M @ cz
        found_cz = False
        for tgt16, T in p2.items():
            tr = np.trace(T @ M_cz) / 4.0
            if abs(abs(tr) - 1.0) < 1e-12:
                cz_next[code16] = tgt16
                cz_sign[code16] = float(np.real(tr))
                found_cz = True
                break
        assert found_cz, f"CZ table failed for {code16}"

        # 2. R_ZZ(phi)^dag M R_ZZ(phi)
        comm = zz @ M - M @ zz
        if np.max(np.abs(comm)) < 1e-12:
            rzz_anti[code16] = False
            rzz_partner[code16] = code16
            rzz_sign[code16] = 0.0
        else:
            rzz_anti[code16] = True
            Q = 1j * (zz @ M)
            found_q = False
            for tgt16, T in p2.items():
                tr = np.trace(T @ Q) / 4.0
                if abs(abs(tr) - 1.0) < 1e-12:
                    rzz_partner[code16] = tgt16
                    rzz_sign[code16] = float(np.real(tr))
                    found_q = True
                    break
            assert found_q, f"RZZ table failed for {code16}"
    return cz_next, cz_sign, rzz_anti, rzz_partner, rzz_sign


_CZ_NEXT, _CZ_SIGN, _RZZ_ANTI, _RZZ_PARTNER, _RZZ_SIGN = _build_verified_2q_tables()


def quat_to_so3(u: Sequence[float]) -> np.ndarray:
    """Heisenberg SO(3) matrix R(u) on (X, Y, Z): U(u)^dag sigma_a U(u) = sum_b R[a, b] sigma_b."""
    q = np.asarray(u, dtype=np.float64)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _self_test_1q_rotor() -> None:
    u = np.array([0.5, -0.3, 0.7, -0.4])
    u /= np.linalg.norm(u)
    U = u[0] * _I2 - 1j * (u[1] * _PX + u[2] * _PY + u[3] * _PZ)
    R = quat_to_so3(u)
    sigs = [_PX, _PY, _PZ]
    for a in range(3):
        lhs = U.conj().T @ sigs[a] @ U
        rhs = sum(R[a, b] * sigs[b] for b in range(3))
        assert np.max(np.abs(lhs - rhs)) < 1e-14, "Quaternion 1Q Heisenberg rotor mismatch"


_self_test_1q_rotor()


def popcount64(arr: np.ndarray) -> np.ndarray:
    """Vectorized 64-bit Hamming weight in NumPy."""
    x = arr.astype(np.uint64, copy=True)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int32)


class QuatPauliProp:
    """Sparse Pauli observable sum_k c_k P_k on n <= 128 qubits with exact truncation accounting.

    keys has shape (M, 4) uint64: [x_lo, x_hi, z_lo, z_hi].
    """

    def __init__(
        self,
        n: int,
        keys: np.ndarray,
        coeffs: np.ndarray,
        max_weight: int | None = None,
        eps_trunc: float = 0.0,
    ):
        assert 1 <= n <= 128, "QuatPauliProp supports 1 <= n <= 128 qubits"
        self.n = n
        self.keys = np.ascontiguousarray(keys, dtype=np.uint64).reshape(-1, 4)
        self.coeffs = np.ascontiguousarray(coeffs, dtype=np.float64).reshape(-1)
        self.max_weight = max_weight
        self.eps_trunc = eps_trunc
        self.discarded_l2_sq = 0.0
        self.discarded_l1 = 0.0
        self.peak_terms = int(self.coeffs.size)
        self._compress_and_truncate()

    @classmethod
    def from_pauli_terms(
        cls,
        n: int,
        terms: Iterable[Tuple[float, Dict[int, str]]],
        max_weight: int | None = None,
        eps_trunc: float = 0.0,
    ) -> "QuatPauliProp":
        ks = []
        cs = []
        for coef, spec in terms:
            row = np.zeros(4, dtype=np.uint64)
            for q, ch in spec.items():
                if ch == "I":
                    continue
                code = _CHAR_TO_CODE[ch]
                w = 0 if q < 64 else 1
                bit = np.uint64(1) << np.uint64(q & 63)
                if code & 2:
                    row[w] |= bit
                if code & 1:
                    row[2 + w] |= bit
            ks.append(row)
            cs.append(float(coef))
        return cls(n, np.array(ks, dtype=np.uint64), np.array(cs, dtype=np.float64), max_weight, eps_trunc)

    @classmethod
    def single_pauli(
        cls, n: int, q: int, ch: str = "Z", max_weight: int | None = None, eps_trunc: float = 0.0
    ) -> "QuatPauliProp":
        return cls.from_pauli_terms(n, [(1.0, {q: ch})], max_weight=max_weight, eps_trunc=eps_trunc)

    def weights(self) -> np.ndarray:
        sup_lo = self.keys[:, 0] | self.keys[:, 2]
        sup_hi = self.keys[:, 1] | self.keys[:, 3]
        return popcount64(sup_lo) + popcount64(sup_hi)

    def kept_l2(self) -> float:
        return float(math.sqrt(float(np.dot(self.coeffs, self.coeffs)))) if self.coeffs.size else 0.0

    def discarded_l2(self) -> float:
        return float(math.sqrt(self.discarded_l2_sq))

    @staticmethod
    def _dedup_subset(keys: np.ndarray, coeffs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if coeffs.size <= 1:
            nz = np.abs(coeffs) > 1e-16
            return keys[nz], coeffs[nz]
        k_contig = np.ascontiguousarray(keys)
        v = k_contig.view(np.dtype((np.void, 32))).ravel()
        order = np.argsort(v, kind="mergesort")
        k_sorted = k_contig[order]
        c_sorted = coeffs[order]
        v_sorted = k_sorted.view(np.dtype((np.void, 32))).ravel()
        diff = np.empty(c_sorted.size, dtype=bool)
        diff[0] = True
        diff[1:] = v_sorted[1:] != v_sorted[:-1]
        starts = np.flatnonzero(diff)
        k_u = k_sorted[starts]
        c_u = np.add.reduceat(c_sorted, starts)
        nz = np.abs(c_u) > 1e-16
        return k_u[nz], c_u[nz]

    def _apply_truncation(self) -> None:
        if self.coeffs.size == 0:
            return
        keep = np.ones(self.coeffs.size, dtype=bool)
        if self.max_weight is not None:
            keep &= self.weights() <= self.max_weight
        if self.eps_trunc > 0.0:
            keep &= np.abs(self.coeffs) >= self.eps_trunc
        if not np.all(keep):
            dropped = self.coeffs[~keep]
            self.discarded_l2_sq += float(np.dot(dropped, dropped))
            self.discarded_l1 += float(np.sum(np.abs(dropped)))
            self.keys = self.keys[keep]
            self.coeffs = self.coeffs[keep]
        self.peak_terms = max(self.peak_terms, int(self.coeffs.size))

    def _compress_and_truncate(self) -> None:
        if self.coeffs.size == 0:
            return
        self.keys, self.coeffs = self._dedup_subset(self.keys, self.coeffs)
        self._apply_truncation()

    def _get_code(self, keys: np.ndarray, q: int) -> np.ndarray:
        w = 0 if q < 64 else 1
        sh = np.uint64(q & 63)
        xb = (keys[:, w] >> sh) & np.uint64(1)
        zb = (keys[:, 2 + w] >> sh) & np.uint64(1)
        return ((xb << np.uint64(1)) | zb).astype(np.uint8)

    @staticmethod
    def _set_code_inplace(keys: np.ndarray, q: int, codes: np.ndarray) -> None:
        w = 0 if q < 64 else 1
        sh = np.uint64(q & 63)
        mask_clear = ~(np.uint64(1) << sh)
        xb = ((codes.astype(np.uint64) >> np.uint64(1)) & np.uint64(1)) << sh
        zb = (codes.astype(np.uint64) & np.uint64(1)) << sh
        keys[:, w] = (keys[:, w] & mask_clear) | xb
        keys[:, 2 + w] = (keys[:, 2 + w] & mask_clear) | zb

    def apply_1q_quat(self, q: int, u: Sequence[float]) -> None:
        """Heisenberg step O <- U(u)^dag O U(u) on qubit q (exact weight-preserving SO(3) rotation)."""
        if self.coeffs.size == 0:
            return
        codes = self._get_code(self.keys, q)
        act = codes != 0
        if not np.any(act):
            return
        R = quat_to_so3(u)  # rows/cols indexed by 0:X (code 2), 1:Y (code 3), 2:Z (code 1)
        code_to_xyz = np.array([-1, 2, 0, 1], dtype=np.int8)
        xyz_to_code = np.array([2, 3, 1], dtype=np.uint8)

        k_idle, c_idle = self.keys[~act], self.coeffs[~act]
        k_act, c_act = self.keys[act], self.coeffs[act]
        src_xyz = code_to_xyz[codes[act]]

        out_k, out_c = [], []
        for dst_xyz in range(3):
            factors = R[src_xyz, dst_xyz]
            nz = np.abs(factors) > 1e-15
            if np.any(nz):
                kn = k_act[nz].copy()
                self._set_code_inplace(kn, q, np.full(kn.shape[0], xyz_to_code[dst_xyz], dtype=np.uint8))
                out_k.append(kn)
                out_c.append(c_act[nz] * factors[nz])

        if out_k:
            ka_u, ca_u = self._dedup_subset(np.vstack(out_k), np.concatenate(out_c))
            self.keys = np.vstack([k_idle, ka_u]) if (c_idle.size and ca_u.size) else (k_idle if c_idle.size else ka_u)
            self.coeffs = np.concatenate([c_idle, ca_u]) if (c_idle.size and ca_u.size) else (c_idle if c_idle.size else ca_u)
        else:
            self.keys, self.coeffs = k_idle, c_idle
        self._apply_truncation()

    def apply_rx(self, q: int, theta: float) -> None:
        self.apply_1q_quat(q, (math.cos(0.5 * theta), math.sin(0.5 * theta), 0.0, 0.0))

    def apply_ry(self, q: int, theta: float) -> None:
        self.apply_1q_quat(q, (math.cos(0.5 * theta), 0.0, math.sin(0.5 * theta), 0.0))

    def apply_rz(self, q: int, theta: float) -> None:
        self.apply_1q_quat(q, (math.cos(0.5 * theta), 0.0, 0.0, math.sin(0.5 * theta)))

    def apply_cz(self, qa: int, qb: int) -> None:
        """Exact 1-to-1 Heisenberg conjugation O <- CZ_{ab} O CZ_{ab}."""
        if self.coeffs.size == 0:
            return
        ca = self._get_code(self.keys, qa)
        cb = self._get_code(self.keys, qb)
        c16 = (ca << np.uint8(2)) | cb
        act = (ca >= 2) | (cb >= 2)  # at least one X or Y
        if not np.any(act):
            return
        nxt = _CZ_NEXT[c16[act]]
        sgn = _CZ_SIGN[c16[act]]
        k_sub = self.keys[act].copy()
        self._set_code_inplace(k_sub, qa, nxt >> np.uint8(2))
        self._set_code_inplace(k_sub, qb, nxt & np.uint8(3))
        self.keys[act] = k_sub
        self.coeffs[act] *= sgn
        # Only weight cutoff can trigger here (no duplicate keys created since CZ is a bijection!)
        if self.max_weight is not None:
            keep = self.weights() <= self.max_weight
            if not np.all(keep):
                dropped = self.coeffs[~keep]
                self.discarded_l2_sq += float(np.dot(dropped, dropped))
                self.discarded_l1 += float(np.sum(np.abs(dropped)))
                self.keys = self.keys[keep]
                self.coeffs = self.coeffs[keep]

    def apply_rzz(self, qa: int, qb: int, phi: float) -> None:
        """Heisenberg conjugation O <- exp(+i phi/2 Z_a Z_b) O exp(-i phi/2 Z_a Z_b)."""
        if self.coeffs.size == 0:
            return
        ca = self._get_code(self.keys, qa)
        cb = self._get_code(self.keys, qb)
        c16 = (ca << np.uint8(2)) | cb
        anti = _RZZ_ANTI[c16]
        if not np.any(anti):
            return
        c_phi = math.cos(phi)
        s_phi = math.sin(phi)

        k_comm, v_comm = self.keys[~anti], self.coeffs[~anti]
        k_anti, v_anti = self.keys[anti], self.coeffs[anti]
        c16_anti = c16[anti]

        out_k, out_c = [], []
        if abs(c_phi) > 1e-15:
            out_k.append(k_anti)
            out_c.append(v_anti * c_phi)
        if abs(s_phi) > 1e-15:
            part = _RZZ_PARTNER[c16_anti]
            sgn = _RZZ_SIGN[c16_anti]
            kp = k_anti.copy()
            self._set_code_inplace(kp, qa, part >> np.uint8(2))
            self._set_code_inplace(kp, qb, part & np.uint8(3))
            out_k.append(kp)
            out_c.append(v_anti * (s_phi * sgn))

        if out_k:
            ka_u, ca_u = self._dedup_subset(np.vstack(out_k), np.concatenate(out_c))
            self.keys = np.vstack([k_comm, ka_u]) if (v_comm.size and ca_u.size) else (k_comm if v_comm.size else ka_u)
            self.coeffs = np.concatenate([v_comm, ca_u]) if (v_comm.size and ca_u.size) else (v_comm if v_comm.size else ca_u)
        else:
            self.keys, self.coeffs = k_comm, v_comm
        self._apply_truncation()

    def expect_zero_state(self) -> float:
        """Exact <0^n| O |0^n> = sum of coefficients of all pure-Z/I strings (x_lo == 0 and x_hi == 0)."""
        if self.coeffs.size == 0:
            return 0.0
        pure_z = (self.keys[:, 0] == 0) & (self.keys[:, 1] == 0)
        return float(np.sum(self.coeffs[pure_z]))

    def support_qubits_mask(self) -> tuple[int, int]:
        """Bitwise OR of active support across all retained Pauli terms (lo64, hi64)."""
        if self.coeffs.size == 0:
            return 0, 0
        lo = int(np.bitwise_or.reduce(self.keys[:, 0] | self.keys[:, 2]))
        hi = int(np.bitwise_or.reduce(self.keys[:, 1] | self.keys[:, 3]))
        return lo, hi
