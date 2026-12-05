"""Quaternion matrices M_n(H) in plain float64 NumPy (no complex dtype is used for the algebra itself).

A quaternion is a float array (..., 4) = (w, x, y, z) = w + x i + y j + z k.
A quaternion matrix is a float array (rows, cols, 4); products use the (non-commutative) Hamilton product.

Dictionaries used in the experiments (each one is checked numerically in ``exp_q1_dict.py``/``tests``):

* real left-regular representation  L : H -> M_4(R),  L(p) q = p * q            (faithful, R-algebra map)
* right representation             Rr: H -> M_4(R),  Rr(p) q = q * p            (anti-homomorphism)
* complex structure on H^n         J = right multiplication by the quaternion i (commutes with all left actions)
* complex adjoint                  chi: M_n(H) -> M_2n(C), q = (w + x i) + j (y' ...)  -- obtained numerically
                                   from L and J, so no hand-written sign conventions are needed.
"""

from __future__ import annotations

import itertools
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

ONE = np.array([1.0, 0.0, 0.0, 0.0])
QI = np.array([0.0, 1.0, 0.0, 0.0])
QJ = np.array([0.0, 0.0, 1.0, 0.0])
QK = np.array([0.0, 0.0, 0.0, 1.0])
UNITS = (ONE, QI, QJ, QK)


# ------------------------------------------------------------------------------------------ scalars
def qmul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    pw, px, py, pz = np.moveaxis(np.asarray(p, float), -1, 0)
    qw, qx, qy, qz = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack(
        [
            pw * qw - px * qx - py * qy - pz * qz,
            pw * qx + px * qw + py * qz - pz * qy,
            pw * qy - px * qz + py * qw + pz * qx,
            pw * qz + px * qy - py * qx + pz * qw,
        ],
        axis=-1,
    )


def qconj(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, float)
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def qnorm2(q: np.ndarray) -> np.ndarray:
    return np.sum(np.asarray(q, float) ** 2, axis=-1)


def qinv(q: np.ndarray) -> np.ndarray:
    return qconj(q) / qnorm2(q)[..., None]


def qexp(v: np.ndarray) -> np.ndarray:
    """exp of a pure quaternion v (..., 3)."""
    v = np.asarray(v, float)
    r = np.linalg.norm(v, axis=-1, keepdims=True)
    s = np.where(r > 1e-300, np.sin(r) / np.where(r > 0, r, 1.0), 1.0)
    return np.concatenate([np.cos(r), s * v], axis=-1)


def random_unit_quats(rng: np.random.Generator, size) -> np.ndarray:
    q = rng.standard_normal(tuple(np.atleast_1d(size)) + (4,))
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def left_matrix(p: np.ndarray) -> np.ndarray:
    """4x4 real matrix of q -> p*q."""
    w, x, y, z = np.asarray(p, float)
    return np.array([[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]])


def right_matrix(p: np.ndarray) -> np.ndarray:
    """4x4 real matrix of q -> q*p."""
    w, x, y, z = np.asarray(p, float)
    return np.array([[w, -x, -y, -z], [x, w, z, -y], [y, -z, w, x], [z, y, -x, w]])


# ------------------------------------------------------------------------------------------ matrices
def qmat(entries: Sequence[Sequence[np.ndarray]]) -> np.ndarray:
    return np.array([[np.asarray(e, float) for e in row] for row in entries], dtype=float)


def qeye(n: int) -> np.ndarray:
    m = np.zeros((n, n, 4))
    m[np.arange(n), np.arange(n), 0] = 1.0
    return m


def qmatmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """(A B)_{ij} = sum_k A_ik * B_kj  (Hamilton products, order kept)."""
    return qmul(A[:, :, None, :], B[None, :, :, :]).sum(axis=1)


def qmatvec(A: np.ndarray, v: np.ndarray) -> np.ndarray:
    return qmul(A, v[None, :, :]).sum(axis=1)


def qdagger(A: np.ndarray) -> np.ndarray:
    return qconj(np.swapaxes(A, 0, 1))


def qscale_right(A: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Entry-wise right multiplication A_ij * p."""
    return qmul(A, np.broadcast_to(p, A.shape))


def real_rep(A: np.ndarray) -> np.ndarray:
    """Real (4m x 4n) matrix of the left action v -> A v on H^n (vectors flattened as (n,4))."""
    m, n, _ = A.shape
    out = np.zeros((4 * m, 4 * n))
    for a in range(m):
        for b in range(n):
            out[4 * a : 4 * a + 4, 4 * b : 4 * b + 4] = left_matrix(A[a, b])
    return out


def complex_structure(n: int) -> np.ndarray:
    """J on H^n (as R^{4n}) = right multiplication by the quaternion i; J^2 = -1."""
    return np.kron(np.eye(n), right_matrix(QI))


def complex_basis(n: int) -> np.ndarray:
    """Real 4n x 2n matrix whose columns c_1..c_2n are a C-basis of (H^n, J): slots 1 and j of each entry."""
    cols = []
    for a in range(n):
        for u in (ONE, QJ):
            v = np.zeros((n, 4))
            v[a] = u
            cols.append(v.reshape(-1))
    return np.array(cols).T


def to_complex_matrix(M: np.ndarray, n: int) -> np.ndarray:
    """Complex 2n x 2n matrix of a real 4n x 4n matrix that commutes with J (a C-linear map of (H^n, J))."""
    J = complex_structure(n)
    Cb = complex_basis(n)
    full = np.concatenate([Cb, J @ Cb], axis=1)  # real basis {c_a, J c_a}
    coords = np.linalg.solve(full, M @ Cb)  # (4n, 2n): first 2n rows real parts, next 2n imaginary parts
    return coords[: 2 * n] + 1j * coords[2 * n :]


def chi(A: np.ndarray) -> np.ndarray:
    """Complex adjoint M_n(H) -> M_2n(C) (exact R-algebra embedding, A v -> chi(A) chi(v))."""
    n = A.shape[0]
    assert A.shape[1] == n
    return to_complex_matrix(real_rep(A), n)


def to_complex_vector(v: np.ndarray) -> np.ndarray:
    """Coordinates of v in H^n w.r.t. complex_basis (with J = right-i as the complex unit)."""
    n = v.shape[0]
    J = complex_structure(n)
    Cb = complex_basis(n)
    full = np.concatenate([Cb, J @ Cb], axis=1)
    c = np.linalg.solve(full, v.reshape(-1))
    return c[: 2 * n] + 1j * c[2 * n :]


# ------------------------------------------------------------------------------------------ Clifford helpers
def anticomm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b + b @ a


def clifford_monomials(gens: Sequence[np.ndarray]) -> List[np.ndarray]:
    """All 2^k ordered products e_A = e_{a1} e_{a2} ... (a1 < a2 < ...), including the identity."""
    d = gens[0].shape[0]
    out = []
    for r in range(len(gens) + 1):
        for subset in itertools.combinations(range(len(gens)), r):
            m = np.eye(d)
            for a in subset:
                m = m @ gens[a]
            out.append(m)
    return out


def span_dim(mats: Iterable[np.ndarray], tol: float = 1e-9) -> int:
    A = np.array([m.reshape(-1) for m in mats])
    s = np.linalg.svd(A, compute_uv=False)
    return int(np.sum(s > tol * max(1.0, s[0])))


def clifford_relation_residual(gens: Sequence[np.ndarray], signature: Sequence[int]) -> float:
    d = gens[0].shape[0]
    err = 0.0
    for a, ga in enumerate(gens):
        for b, gb in enumerate(gens):
            target = 2.0 * signature[a] * np.eye(d) if a == b else np.zeros((d, d))
            err = max(err, float(np.max(np.abs(anticomm(ga, gb) - target))))
    return err


def find_clifford_generators(
    pool: Sequence[np.ndarray], p: int, q: int, target_dim: int
) -> Tuple[List[int], float, int] | None:
    """Backtracking search for p elements squaring to +1 and q to -1, pairwise anticommuting, spanning target_dim."""
    d = pool[0].shape[0]
    I = np.eye(d)
    sq = []
    for m in pool:
        mm = m @ m
        if np.allclose(mm, I, atol=1e-12):
            sq.append(1)
        elif np.allclose(mm, -I, atol=1e-12):
            sq.append(-1)
        else:
            sq.append(0)
    want = [1] * p + [-1] * q
    k = p + q

    def rec(chosen: List[int], start_pos: Dict[int, int]):
        pos = len(chosen)
        if pos == k:
            gens = [pool[c] for c in chosen]
            dim = span_dim(clifford_monomials(gens)) if k else 1
            return chosen if dim == target_dim else None
        lo = 0
        if pos > 0 and want[pos] == want[pos - 1]:
            lo = chosen[-1] + 1
        for c in range(lo, len(pool)):
            if sq[c] != want[pos] or c in chosen:
                continue
            if all(np.allclose(anticomm(pool[c], pool[o]), 0.0, atol=1e-12) for o in chosen):
                r = rec(chosen + [c], start_pos)
                if r is not None:
                    return r
        return None

    res = rec([], {})
    if res is None:
        return None
    gens = [pool[c] for c in res]
    return res, clifford_relation_residual(gens, want), span_dim(clifford_monomials(gens)) if k else 1
