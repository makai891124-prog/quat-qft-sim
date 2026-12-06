"""Exact Hilbert checks and conditional symmetry/period reuse (no injected noise).

Run from the repository root: python exp_froberg.py
Integer elimination is over Q, not a floating-point or finite-field rank test.
The dynamics use float64 real matrices; complex arrays occur only in references.
"""

from __future__ import annotations

import json
import math
import platform
import time
from functools import lru_cache, reduce
from pathlib import Path

import numpy as np
from scipy.linalg import expm, schur

import qmat
from exp_q3_ising import majorana_A
from exp_q5_trunc import dicke_ops
from qsv import QuatSV


@lru_cache(maxsize=None)
def monomials(n: int, degree: int) -> tuple[tuple[int, ...], ...]:
    if n < 1 or degree < 0:
        raise ValueError("Require n >= 1 and degree >= 0")
    if n == 1:
        return ((degree,),)
    return tuple((a,) + tail for a in range(degree + 1)
                 for tail in monomials(n - 1, degree - a))


def froberg_coefficients(n: int, degrees: list[int], cutoff: int) -> tuple[list[int], list[int]]:
    if n < 1 or cutoff < 0 or any(d < 1 for d in degrees):
        raise ValueError("Require positive variable count/degrees and nonnegative cutoff")
    signed = [math.comb(n + t - 1, n - 1) for t in range(cutoff + 1)]
    for d in degrees:
        signed = [v - (signed[t - d] if t >= d else 0) for t, v in enumerate(signed)]
    alive = True
    truncated = []
    for v in signed:
        alive = alive and v > 0
        truncated.append(v if alive else 0)
    return signed, truncated


def rational_rank(rows: list[list[int]]) -> int:
    """Integer row operations with gcd normalization preserve rank over Q."""
    if not rows:
        return 0
    a = [row[:] for row in rows]
    if any(len(row) != len(a[0]) for row in a):
        raise ValueError("Ragged matrix")
    rank = 0
    for col in range(len(a[0])):
        pivot = next((i for i in range(rank, len(a)) if a[i][col]), None)
        if pivot is None:
            continue
        a[rank], a[pivot] = a[pivot], a[rank]
        p = a[rank][col]
        for i in range(rank + 1, len(a)):
            c = a[i][col]
            if c:
                g = math.gcd(p, c)
                tail = [(p // g) * x - (c // g) * y
                        for x, y in zip(a[i][col:], a[rank][col:])]
                divisor = reduce(math.gcd, tail, 0)
                a[i][col:] = [x // divisor for x in tail] if divisor else tail
        rank += 1
        if rank == len(a):
            break
    return rank


def macaulay_hilbert(degrees: list[int], forms: list[list[int]], cutoff: int) -> list[int]:
    if len(degrees) != len(forms) or cutoff < 0:
        raise ValueError("One coefficient list per degree and nonnegative cutoff required")
    bases = [monomials(4, d) for d in degrees]
    if any(len(f) != len(b) for f, b in zip(forms, bases)):
        raise ValueError("Coefficient count does not match the monomial basis")
    answer = []
    for t in range(cutoff + 1):
        basis = monomials(4, t)
        indices = {m: i for i, m in enumerate(basis)}
        rows = []
        for d, f, b in zip(degrees, forms, bases):
            if t < d:
                continue
            for multiplier in monomials(4, t - d):
                row = [0] * len(basis)
                for coefficient, powers in zip(f, b):
                    m = tuple(x + y for x, y in zip(multiplier, powers))
                    row[indices[m]] += coefficient
                rows.append(row)
        answer.append(len(basis) - rational_rank(rows))
    return answer


def hilbert_experiment() -> dict:
    rng = np.random.default_rng(20261206)
    cases = []
    for degrees in ([2] * 4, [2] * 5, [2] * 6, [2, 2, 3, 3, 3]):
        signed, predicted = froberg_coefficients(4, degrees, 8)
        stop = predicted.index(0)
        forms = [rng.integers(-3, 4, len(monomials(4, d))).tolist() for d in degrees]
        observed = macaulay_hilbert(degrees, forms, stop)
        assert observed == predicted[:stop + 1], (degrees, observed, predicted)
        cases.append({"degrees": degrees, "forms": forms, "signed_to_8": signed,
                      "predicted_to_8": predicted, "exact_Q_hilbert": observed,
                      "zero_from_degree": stop})
    repeated = [[1] + [0] * 9] * 5
    degenerate = macaulay_hilbert([2] * 5, repeated, 5)
    assert degenerate[3] != cases[1]["predicted_to_8"][3]
    return {"seed": 20261206, "cases": cases, "repeated_quadric_hilbert": degenerate,
            "fixed_4_variable_cumulative_dimensions":
                {str(d): math.comb(d + 4, 4) for d in (4, 16, 64, 256)},
            "4N_variables_degree_N":
                {str(n): math.comb(5 * n - 1, n) for n in (4, 8, 16, 32)}}


def real_unitary(H: np.ndarray, t: float) -> np.ndarray:
    """Realification of exp(-i t H) for a real symmetric H, via real eigensolve."""
    if H.ndim != 2 or H.shape[0] != H.shape[1] or not np.allclose(H, H.T, atol=1e-14):
        raise ValueError("A real symmetric square Hamiltonian is required")
    w, v = np.linalg.eigh(H)
    c = (v * np.cos(t * w)) @ v.T
    s = (v * np.sin(t * w)) @ v.T
    return np.block([[c, s], [-s, c]])


def realify(U: np.ndarray) -> np.ndarray:
    return np.block([[U.real, -U.imag], [U.imag, U.real]])


def complexify(R: np.ndarray) -> np.ndarray:
    d = R.shape[0] // 2
    return R[:d, :d] + 1j * R[d:, :d]


def power_counted(M: np.ndarray, repetitions: int) -> tuple[np.ndarray, int]:
    if repetitions < 0 or M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError("Require a square matrix and nonnegative repetition count")
    result = np.eye(M.shape[0], dtype=M.dtype)
    base = M.copy()
    count = 0
    while repetitions:
        if repetitions & 1:
            result = base @ result
            count += 1
        repetitions >>= 1
        if repetitions:
            base = base @ base
            count += 1
    return result, count


def certify_step(V: np.ndarray, A: np.ndarray, B: np.ndarray, tolerance: float = 1e-11) -> dict:
    """Small-system numerical gate, not a formal or scalable closure proof."""
    if tolerance <= 0 or not np.isfinite(tolerance):
        raise ValueError("Require a positive finite tolerance")
    if V.ndim != 2 or A.shape != (V.shape[0], V.shape[0]) or B.shape != (V.shape[1], V.shape[1]):
        raise ValueError("Incompatible embedding and step shapes")
    isometry = float(np.linalg.norm(V.conj().T @ V - np.eye(V.shape[1]), 2))
    residual = float(np.linalg.norm(A @ V - V @ B, 2))
    if not np.isfinite(isometry + residual) or max(isometry, residual) > tolerance:
        raise ValueError(f"Uncertified step: isometry={isometry:.3e}, intertwining={residual:.3e}")
    return {"isometry_residual": isometry, "intertwining_residual": residual,
            "tolerance": tolerance}


def dicke_basis(n: int) -> np.ndarray:
    V = np.zeros((2 ** n, n + 1))
    for bits in range(2 ** n):
        weight = bits.bit_count()
        V[bits, weight] = 1 / math.sqrt(math.comb(n, weight))
    return V


def kicked_period(n: int) -> tuple[np.ndarray, dict]:
    Jz, Jx = dicke_ops(n)
    twist = real_unitary(Jz @ Jz / n, 0.7)
    kick = real_unitary(Jx, 0.4)
    symmetry = real_unitary(Jz, 0.61)
    conjugated = symmetry @ kick @ symmetry.T
    period = twist @ conjugated @ twist @ kick
    return period, {"twist": twist, "kick": kick, "symmetry": symmetry}


def engine_period(sv: QuatSV) -> None:
    for phi in (0.0, 0.61):
        for q in range(sv.n):
            sv.rz(q, -phi)
            sv.rx(q, 0.4)
            sv.rz(q, phi)
        for a in range(sv.n):
            for b in range(a + 1, sv.n):
                sv.cx(a, b)
                sv.rz(b, 0.7 / sv.n)
                sv.cx(a, b)
        sv.apply(0, (1.0, 0.0, 0.0, 0.0), phase=-0.7 / 4)


def collective_experiment() -> dict:
    n = 6
    period, pieces = kicked_period(n)
    V = dicke_basis(n)
    state = np.zeros(2 * (n + 1))
    state[0] = 1
    sv = QuatSV(n, "fp64", device="cpu")
    checkpoints = []
    for k in range(1, 33):
        state = period @ state
        engine_period(sv)
        if k in (1, 8, 32):
            reduced = state[:n + 1] + 1j * state[n + 1:]
            checkpoints.append({"periods": k,
                                "state_error": float(np.linalg.norm(V @ reduced - sv.amplitudes())),
                                "norm_error": abs(sv.norm2() - 1)})
    # Independent full-spin exponentials, not a reuse of the Dicke Hamiltonian.
    Z = np.diag([1.0, -1.0])
    X = np.array([[0.0, 1.0], [1.0, 0.0]])
    full_z, full_x = [sum(np.kron(np.kron(np.eye(2 ** a), p), np.eye(2 ** (n - a - 1)))
                          for a in range(n)) / 2 for p in (Z, X)]
    full_twist = expm(-0.7j * full_z @ full_z / n)
    full_kick = expm(-0.4j * full_x)
    full_symmetry = expm(-0.61j * full_z)
    full_period = full_twist @ full_symmetry @ full_kick @ full_symmetry.conj().T @ full_twist @ full_kick
    U = complexify(period)
    intertwining = float(np.linalg.norm(full_period @ V - V @ U))
    certificate = certify_step(V, full_period, U)
    quat = np.zeros((n + 1, n + 1, 4))
    quat[..., 0], quat[..., 1] = U.real, U.imag
    quaternion_product_error = float(np.max(np.abs(
        qmat.qmatmul(quat, quat)[..., 0] + 1j * qmat.qmatmul(quat, quat)[..., 1] - U @ U)))

    # A local perturbation is a negative control; no renormalization conceals leakage.
    local_z = np.kron(Z, np.eye(2 ** (n - 1)))
    P = V @ V.T
    leakage = []
    for theta in (0.0, 0.05, 0.2, 0.8):
        psi = expm(-1j * theta * local_z) @ V[:, n // 2]
        leakage.append({"theta": theta, "discarded_probability":
                        float(np.linalg.norm((np.eye(2 ** n) - P) @ psi) ** 2)})
    # Equal-dimensional segment spaces need not compose into one common sector.
    V2 = local_z @ V
    union_rank = int(np.linalg.matrix_rank(np.column_stack((V, V2))))
    transfer_loss = float(np.linalg.norm(V2.T @ V[:, n // 2]) ** 2)

    scaling = []
    for nlarge in (16, 64, 128):
        start = time.perf_counter()
        F, _ = kicked_period(nlarge)
        setup_seconds = time.perf_counter() - start
        for repetitions in (10 ** 3, 10 ** 6, 10 ** 12):
            start = time.perf_counter()
            powered, products = power_counted(F, repetitions)
            seconds = time.perf_counter() - start
            psi = powered[:, 0]
            scaling.append({"n": nlarge, "dimension": nlarge + 1, "periods": repetitions,
                            "real_matrix_bytes": F.nbytes, "setup_seconds": setup_seconds,
                            "power_seconds": seconds, "matrix_products": products,
                            "norm_error": abs(float(psi @ psi) - 1),
                            "orthogonality_error": float(np.linalg.norm(powered.T @ powered - np.eye(len(F)), 2))})
    # Independent Schur-phase reference at moderate T; not a rigorous high-precision oracle.
    schur_form, Q = schur(U, output="complex")
    R, _ = power_counted(period, 10 ** 6)
    ref = (Q * np.exp(1j * 10 ** 6 * np.angle(np.diag(schur_form)))) @ Q.conj().T
    conjugacy_reference = realify(expm(-0.61j * dicke_ops(n)[0]) @
                                 expm(-0.4j * dicke_ops(n)[1]) @
                                 expm(0.61j * dicke_ops(n)[0]))
    return {"engine_n": n, "engine_checkpoints": checkpoints,
            "numerical_certificate": certificate,
            "full_intertwining_error": intertwining,
            "quaternion_product_error": quaternion_product_error,
            "symmetry_conjugacy_error": float(np.linalg.norm(
                pieces["symmetry"] @ pieces["kick"] @ pieces["symmetry"].T -
                conjugacy_reference)),
            "power_vs_schur_T1e6": float(np.linalg.norm(complexify(R) - ref)),
            "local_perturbation": leakage, "segment_space_union_dimension": union_rank,
            "single_segment_dimension": n + 1, "middle_state_transfer_retained_probability": transfer_loss,
            "scaling": scaling}


def gaussian_experiment() -> dict:
    small = []
    closure = []
    Z = np.diag([1.0, -1.0])
    X = np.array([[0.0, 1.0], [1.0, 0.0]])
    Y = np.array([[0, -1j], [1j, 0]])
    for n in (4, 6):
        def op(p: np.ndarray, j: int) -> np.ndarray:
            return np.kron(np.kron(np.eye(2 ** j), p), np.eye(2 ** (n - j - 1)))
        xs = [op(X, j) for j in range(n)]
        zs = [op(Z, j) for j in range(n)]
        full, reduced = np.eye(2 ** n, dtype=complex), np.eye(2 * n)
        for J, h, t in ((0.7, 0.3, 0.17), (0.4, 1.1, 0.23)):
            H = -J * sum(xs[j] @ xs[(j + 1) % n] for j in range(n)) - h * sum(zs)
            full = expm(-1j * t * H) @ full
            reduced = expm(t * majorana_A(n, J, h, +1)) @ reduced
        gamma = []
        for j in range(n):
            prefix = np.eye(2 ** n)
            for k in range(j):
                prefix = prefix @ zs[k]
            gamma.extend((prefix @ xs[j], prefix @ op(Y, j)))
        for name, H in (("open_quadratic", -sum(xs[j] @ xs[j + 1] for j in range(n - 1)) - sum(zs)),
                        ("quartic_ZZ", zs[0] @ zs[1])):
            derivative = 1j * (H @ gamma[0] - gamma[0] @ H)
            projection = sum(np.trace(c.conj().T @ derivative) / (2 ** n) * c for c in gamma)
            closure.append({"n": n, "generator": name, "relative_outside_majorana_span":
                            float(np.linalg.norm(derivative - projection) / np.linalg.norm(derivative))})
        G = np.kron(np.eye(n), np.array([[0.0, -1.0], [1.0, 0.0]]))
        for repetitions in (1, 17, 1000):
            R, products = power_counted(reduced, repetitions)
            psi = np.linalg.matrix_power(full, repetitions)[:, 0]
            reference = np.zeros((2 * n, 2 * n))
            for a in range(2 * n):
                for b in range(a + 1, 2 * n):
                    reference[a, b] = float(np.real(1j * np.vdot(psi, gamma[a] @ gamma[b] @ psi)))
                    reference[b, a] = -reference[a, b]
            small.append({"n": n, "periods": repetitions, "matrix_products": products,
                          "covariance_error": float(np.max(np.abs(R @ G @ R.T - reference)))})
    large = []
    for n in (32, 128):
        start = time.perf_counter()
        F = expm(0.23 * majorana_A(n, 0.4, 1.1)) @ expm(0.17 * majorana_A(n, 0.7, 0.3))
        R, products = power_counted(F, 10 ** 6)
        G = np.kron(np.eye(n), np.array([[0.0, -1.0], [1.0, 0.0]]))
        evolved = R @ G @ R.T
        large.append({"n": n, "periods": 10 ** 6, "matrix_products": products,
                      "seconds": time.perf_counter() - start, "matrix_bytes": R.nbytes,
                      "purity_residual": float(np.linalg.norm(evolved @ evolved + np.eye(2 * n), 2))})
    return {"small_full_spin_checks": small, "large_reduced_only": large,
            "generator_closure_controls": closure}


def quotient_controls() -> dict:
    # On Q[x]/(x^2), representatives 0 and x^2 differ by an ideal relation.
    representatives = ([0, 0, 0], [0, 0, 1])
    derivative_remainders = [[p[1], 2 * p[2]] for p in representatives]
    euler_remainders = [[0, p[1]] for p in representatives]
    nilpotent = np.array([[0.0, 0.0], [1.0, 0.0]])
    evolution = expm(-1j * nilpotent)
    return {"derivative_of_0_and_x2_mod_x2": derivative_remainders,
            "x_times_derivative_of_0_and_x2_mod_x2": euler_remainders,
            "multiplication_by_x_nilpotence_residual": float(np.linalg.norm(nilpotent @ nilpotent)),
            "naive_unitarity_residual": float(np.linalg.norm(evolution.conj().T @ evolution - np.eye(2)))}


def moving_frame_experiment() -> dict:
    """H=0 in physical coordinates; a rotating basis still needs transfer matrices."""
    Zhalf = np.diag([0.5, -0.5])
    frames = [real_unitary(Zhalf, theta) for theta in (0.0, 0.3, 0.7, math.pi / 2)]
    physical = np.array([1.0, 1.0, 0.0, 0.0]) / math.sqrt(2)
    coordinates = physical.copy()
    worst_bridge = 0.0
    for previous, following in zip(frames, frames[1:]):
        transfer = following.T @ previous
        worst_bridge = max(worst_bridge, float(np.linalg.norm(following @ transfer - previous)))
        coordinates = transfer @ coordinates
    reconstructed = frames[-1] @ coordinates
    wrong = frames[-1] @ physical
    wrong_complex = wrong[:2] + 1j * wrong[2:]
    return {"bridge_residual": worst_bridge,
            "correct_physical_state_error": float(np.linalg.norm(reconstructed - physical)),
            "omitted_transfer_infidelity": float(1 - abs(np.vdot(physical[:2], wrong_complex)) ** 2)}


def main() -> None:
    start = time.perf_counter()
    data = {"schema": 1, "python": platform.python_version(), "numpy": np.__version__,
            "upstream_commit": "255230722f3e8cb60f96525d80324a3a09ad1d80",
            "hilbert": hilbert_experiment(), "quotient_controls": quotient_controls(),
            "moving_frames": moving_frame_experiment(),
            "collective": collective_experiment(), "gaussian": gaussian_experiment()}
    data["seconds"] = time.perf_counter() - start
    out = Path(__file__).resolve().parent / "results" / "froberg.json"
    out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"hilbert_cases": len(data["hilbert"]["cases"]),
                      "engine_max_error": max(r["state_error"] for r in data["collective"]["engine_checkpoints"]),
                      "gaussian_max_error": max(r["covariance_error"] for r in data["gaussian"]["small_full_spin_checks"]),
                      "seconds": data["seconds"]}, indent=2))


if __name__ == "__main__":
    main()
