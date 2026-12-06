"""Q1 - dictionary between field-theory structures and quaternion matrices (all deterministic float64).

Sections (each returns plain numbers that are written to results/q1_dict.json):
  A  Clifford classification Cl(p,q), p+q<=4, realised inside R/C/H matrix algebras (search + span dimension)
  B  Dirac equation in M_2(H): gamma matrices, plane-wave kernel, finite-difference PDE residual,
     equivalence (Pauli theorem) to the textbook complex Dirac representation
  C  Lorentz group: boost / rotation rotors in M_2(H), Spin+(1,3) -> SO+(1,3), even subalgebra = M_2(C)
  D  Maxwell: nabla F = 0 in M_2(H) reproduces the 8 component equations (random polynomial fields)
  E  Wilson-Dirac lattice dispersion with quaternion gamma matrices (doublers with r=0 / lifted with r=1)
  F  Spin(4) = Sp(1) x Sp(1), H (x) H^op = M_4(R), magic basis SU(2)xSU(2) -> SO(4)
  G  Frobenius-Schur indicators (threefold way) for SU(2) and SU(3) irreps by Weyl integration
  H  Quaternion-Hermitian random matrices: Kramers pairs and level-spacing ratio (GOE/GUE/GSE)
  I  Category level: realification functor laws, failure of strong monoidality, the shared-complex-structure fix
  J  ZX-calculus rules as quaternion identities
  K  Dicke composition: highest-spin embedding, discarded sectors, collective dynamics and leakage
"""

from __future__ import annotations

import io
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qmat import (  # noqa: E402
    ONE, QI, QJ, QK, UNITS, chi, clifford_monomials, clifford_relation_residual, complex_structure,
    find_clifford_generators, left_matrix, qconj, qdagger, qeye, qmat, qmatmul, qmatvec, qmul, qinv,
    real_rep, right_matrix, span_dim, to_complex_matrix, to_complex_vector, random_unit_quats,
)

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(20261206)

I2 = np.eye(2)
XR = np.array([[0.0, 1.0], [1.0, 0.0]])
ZR = np.array([[1.0, 0.0], [0.0, -1.0]])
JR = np.array([[0.0, 1.0], [-1.0, 0.0]])  # real 2x2 with square -1 (= i*sigma_y)
JC = np.array([[0.0, -1.0], [1.0, 0.0]])  # complex unit i as a real 2x2 matrix
E4 = (I2, XR, ZR, JR)


def blockdiag(a, b):
    n, m = a.shape[0], b.shape[0]
    out = np.zeros((n + m, n + m))
    out[:n, :n] = a
    out[n:, n:] = b
    return out


def qm_from_real2(E: np.ndarray, u: np.ndarray) -> np.ndarray:
    """2x2 quaternion matrix with entries E_ab * u."""
    return np.array([[E[a, b] * u for b in range(2)] for a in range(2)])


# =============================================================================================== A
def sec_a_clifford_table():
    pools = {
        "R": [np.eye(1)],
        "R+R": [np.diag([s1, s2]) for s1 in (1.0, -1.0) for s2 in (1.0, -1.0)],
        "C": [np.eye(2), JC],
        "M2(R)": list(E4),
        "H": [left_matrix(u) for u in UNITS],
        "M2(C)": [np.kron(E, u) for E in E4 for u in (I2, JC)],
        "M2(R)+M2(R)": [blockdiag(E, s * E) for E in E4 for s in (1.0, -1.0)],
        "H+H": [blockdiag(left_matrix(u), s * left_matrix(u)) for u in UNITS for s in (1.0, -1.0)],
        "M2(H)": [real_rep(qm_from_real2(E, u)) for E in E4 for u in UNITS],
        "M4(R)": [np.kron(E, F) for E in E4 for F in E4],
    }
    real_dim = {"R": 1, "R+R": 2, "C": 2, "M2(R)": 4, "H": 4, "M2(C)": 8, "M2(R)+M2(R)": 8, "H+H": 8,
                "M2(H)": 16, "M4(R)": 16}
    # textbook table (p generators square to +1, q to -1)
    expected = {
        (0, 0): "R", (1, 0): "R+R", (0, 1): "C", (2, 0): "M2(R)", (1, 1): "M2(R)", (0, 2): "H",
        (3, 0): "M2(C)", (2, 1): "M2(R)+M2(R)", (1, 2): "M2(C)", (0, 3): "H+H",
        (4, 0): "M2(H)", (3, 1): "M4(R)", (2, 2): "M4(R)", (1, 3): "M2(H)", (0, 4): "M2(H)",
    }
    rows = []
    for (p, q), alg in expected.items():
        k = p + q
        target = 2 ** k
        assert real_dim[alg] == target
        if k == 0:
            rows.append({"p": p, "q": q, "algebra": alg, "real_dim": 1, "found": True, "relation_residual": 0.0,
                         "span_dim": 1})
            continue
        res = find_clifford_generators(pools[alg], p, q, target)
        rows.append({
            "p": p, "q": q, "algebra": alg, "real_dim": target, "found": res is not None,
            "relation_residual": None if res is None else res[1], "span_dim": None if res is None else res[2],
        })
    # negative control: Cl(1,3) cannot sit inside M4(R) with full span (it is M2(H), not M4(R))
    neg = find_clifford_generators(pools["M4(R)"], 1, 3, 16)
    neg2 = find_clifford_generators(pools["M2(H)"], 3, 1, 16)
    return {"rows": rows, "all_found": all(r["found"] for r in rows),
            "negative_control_Cl13_in_M4R_found": neg is not None,
            "negative_control_Cl31_in_M2H_found": neg2 is not None}


# =============================================================================================== B
def dirac_gammas():
    g0 = qmat([[ONE, 0 * ONE], [0 * ONE, -ONE]])
    gk = [qmat([[0 * ONE, e], [e, 0 * ONE]]) for e in (QI, QJ, QK)]
    return [g0] + gk


ETA = np.diag([1.0, -1.0, -1.0, -1.0])


def sec_b_dirac():
    G = dirac_gammas()
    Greal = [real_rep(g) for g in G]
    rel = clifford_relation_residual(Greal, [1, -1, -1, -1])
    span = span_dim(clifford_monomials(Greal))
    J = complex_structure(2)
    # plane-wave kernel of (k-slash - m): dim_R = 4 (2 complex spin states) on shell, 0 off shell
    kern = []
    for trial in range(20):
        p = RNG.standard_normal(3)
        m = abs(RNG.standard_normal()) + 0.1
        E = math.sqrt(p @ p + m * m)
        for label, En in (("E=+sqrt", E), ("E=-sqrt", -E), ("off-shell", 1.3 * E)):
            ks = G[0] * En - sum(G[k + 1] * p[k] for k in range(3))
            M = real_rep(ks) - m * np.eye(8)
            s = np.linalg.svd(M, compute_uv=False)
            nul = int(np.sum(s < 1e-10 * s[0]))
            kern.append((label, nul))
    kern_summary = {lab: sorted(set(n for l, n in kern if l == lab)) for lab in ("E=+sqrt", "E=-sqrt", "off-shell")}

    # finite-difference PDE residual for psi = u * exp(-i phi), phi = E t - p.x, D psi = gamma^mu d_mu psi * i
    p = np.array([0.3, -0.7, 0.45])
    m = 0.8
    E = math.sqrt(p @ p + m * m)
    ks = G[0] * E - sum(G[k + 1] * p[k] for k in range(3))
    M = real_rep(ks) - m * np.eye(8)
    _, s, vt = np.linalg.svd(M)
    u = vt[-1].reshape(2, 4)

    def psi(x4):
        phi = E * x4[0] - p @ x4[1:]
        ph = np.array([math.cos(phi), -math.sin(phi), 0.0, 0.0])
        return qmul(u, ph[None, :])

    def Dpsi(x4, h=1e-3):
        out = np.zeros((2, 4))
        for mu in range(4):
            e = np.zeros(4)
            e[mu] = h
            d = (-psi(x4 + 2 * e) + 8 * psi(x4 + e) - 8 * psi(x4 - e) + psi(x4 - 2 * e)) / (12 * h)
            out += qmatvec(G[mu], d)
        return qmul(out, np.broadcast_to(QI, out.shape))

    res_pde = 0.0
    for _ in range(20):
        x4 = RNG.uniform(-3, 3, 4)
        res_pde = max(res_pde, float(np.max(np.abs(Dpsi(x4) - m * psi(x4)))))
    # Klein-Gordon: D^2 = -box follows from the Clifford relation; check (k-slash)^2 = k.k
    ks2 = qmatmul(ks, ks)
    kg = float(np.max(np.abs(ks2 - (E * E - p @ p) * qeye(2))))

    # Pauli fundamental theorem: chi(gamma) ~ textbook Dirac representation
    sx = np.array([[0, 1], [1, 0]], complex)
    sy = np.array([[0, -1j], [1j, 0]], complex)
    sz = np.array([[1, 0], [0, -1]], complex)
    Z2 = np.zeros((2, 2), complex)
    gD = [np.block([[np.eye(2), Z2], [Z2, -np.eye(2)]])] + [np.block([[Z2, s], [-s, Z2]]) for s in (sx, sy, sz)]
    gQ = [chi(g) for g in G]
    rel_chi = max(float(np.max(np.abs(gQ[a] @ gQ[b] + gQ[b] @ gQ[a] - 2 * ETA[a, b] * np.eye(4))))
                  for a in range(4) for b in range(4))
    monD = clifford_monomials(gD)
    monQ = clifford_monomials(gQ)
    F = RNG.standard_normal((4, 4)) + 1j * RNG.standard_normal((4, 4))
    S = sum(a @ F @ np.linalg.inv(b) for a, b in zip(monD, monQ))
    inter = max(float(np.max(np.abs(S @ gQ[mu] - gD[mu] @ S))) for mu in range(4))
    return {
        "gamma_relation_residual": rel, "clifford_span_dim": span, "complex_structure_commutes":
            float(max(np.max(np.abs(g @ J - J @ g)) for g in Greal)),
        "plane_wave_kernel_real_dims": kern_summary,
        "pde_residual_fd4_h1e-3": res_pde, "kslash_squared_minus_k2": kg,
        "chi_gamma_relation_residual": rel_chi, "intertwiner_residual": inter,
        "intertwiner_condition_number": float(np.linalg.cond(S)),
    }


# =============================================================================================== C
def sec_c_lorentz():
    G = dirac_gammas()
    one = qeye(2)

    def lin(c, mats):
        out = np.zeros_like(mats[0])
        for a, m in zip(c, mats):
            out = out + a * m
        return out

    def decompose(X):
        A = np.array([real_rep(g).reshape(-1) for g in G]).T
        c, *_ = np.linalg.lstsq(A, real_rep(X).reshape(-1), rcond=None)
        return c

    def rotor_conj_matrix(R):
        Rinv = qinv_mat(R)
        L = np.zeros((4, 4))
        for mu in range(4):
            L[:, mu] = decompose(qmatmul(qmatmul(R, G[mu]), Rinv))
        return L

    def qinv_mat(R):
        Rr = real_rep(R)
        Ri = np.linalg.inv(Rr)
        # back to quaternion matrix (Ri commutes with right actions, so it is a left action)
        out = np.zeros_like(R)
        for a in range(2):
            for b in range(2):
                blk = Ri[4 * a:4 * a + 4, 4 * b:4 * b + 4]
                out[a, b] = blk[:, 0]
        return out

    res = {}
    eta_rap = 0.9
    B01 = qmatmul(G[0], G[1])
    sq = qmatmul(B01, B01)
    R_boost = math.cosh(eta_rap / 2) * one + math.sinh(eta_rap / 2) * B01
    Lb = rotor_conj_matrix(R_boost)
    res["(g0 g1)^2_minus_1"] = float(np.max(np.abs(sq - one)))
    res["boost_Lambda"] = Lb.round(12).tolist()
    res["boost_LT_eta_L_minus_eta"] = float(np.max(np.abs(Lb.T @ ETA @ Lb - ETA)))
    res["boost_L00_minus_cosh"] = float(abs(abs(Lb[0, 0]) - math.cosh(eta_rap)))
    th = 0.7
    B12 = qmatmul(G[1], G[2])
    R_rot = math.cos(th / 2) * one + math.sin(th / 2) * B12
    Lr = rotor_conj_matrix(R_rot)
    res["rotation_Lambda"] = Lr.round(12).tolist()
    res["rotation_LT_eta_L_minus_eta"] = float(np.max(np.abs(Lr.T @ ETA @ Lr - ETA)))
    # random rotors exp(sum omega_{mu nu} g_mu g_nu / 2): check they give proper orthochronous Lorentz maps
    worst = 0.0
    dets = []
    for _ in range(50):
        B = np.zeros((8, 8))
        for a, b in itertools.combinations(range(4), 2):
            B += RNG.standard_normal() * 0.5 * real_rep(qmatmul(G[a], G[b]))
        from scipy.linalg import expm
        Rr = expm(B)
        R = np.zeros((2, 2, 4))
        for a in range(2):
            for b in range(2):
                R[a, b] = Rr[4 * a:4 * a + 4, 4 * b:4 * b + 4][:, 0]
        L = rotor_conj_matrix(R)
        worst = max(worst, float(np.max(np.abs(L.T @ ETA @ L - ETA))))
        dets.append((float(np.linalg.det(L)), float(L[0, 0])))
    res["random_rotors_max_LT_eta_L_residual"] = worst
    res["random_rotors_det_range"] = [min(d for d, _ in dets), max(d for d, _ in dets)]
    res["random_rotors_L00_min"] = min(l for _, l in dets)
    # even subalgebra: pseudoscalar I5, I5^2 = -1, central in the even part, even part spans 8 = dim_R M2(C)
    I5 = qmatmul(qmatmul(G[0], G[1]), qmatmul(G[2], G[3]))
    even = [m for m in clifford_monomials([real_rep(g) for g in G])]
    idx = [len(s) for r in range(5) for s in itertools.combinations(range(4), r)]
    even_m = [m for m, k in zip(even, idx) if k % 2 == 0]
    I5r = real_rep(I5)
    res["I5_squared_plus_1"] = float(np.max(np.abs(I5r @ I5r + np.eye(8))))
    res["I5_commutes_with_even"] = float(max(np.max(np.abs(I5r @ m - m @ I5r)) for m in even_m))
    res["I5_anticommutes_with_gammas"] = float(max(np.max(np.abs(I5r @ real_rep(g) + real_rep(g) @ I5r)) for g in G))
    res["even_subalgebra_dim"] = span_dim(even_m)
    return res


# =============================================================================================== D
def sec_d_maxwell():
    G = dirac_gammas()
    Gr = [real_rep(g) for g in G]
    sig = [Gr[0] @ Gr[k] for k in (1, 2, 3)]  # sigma_k = gamma_k gamma_0 = gamma^0 gamma^k  (Doran-Lasenby)
    # I = gamma_0 gamma_1 gamma_2 gamma_3 (lower indices) = - gamma^0 gamma^1 gamma^2 gamma^3.
    # Using +gamma^0..gamma^3 instead flips B and reproduces the time-reversed set (kept as a control below).
    I5 = -(Gr[0] @ Gr[1] @ Gr[2] @ Gr[3])
    mons = clifford_monomials(Gr)
    Amon = np.array([m.reshape(-1) for m in mons]).T

    def field(coefs, x4):
        a, b, C = coefs
        return a + b @ x4 + np.einsum("kij,i,j->k", C, x4, x4)

    def grad(coefs, x4):  # d field_k / d x^mu  -> (3, 4)
        a, b, C = coefs
        return b + np.einsum("kij,j->ki", C, x4) + np.einsum("kji,j->ki", C, x4)

    def rand_coefs():
        return (RNG.standard_normal(3), RNG.standard_normal((3, 4)), RNG.standard_normal((3, 4, 4)))

    worst_match = 0.0
    worst_zero = 0.0
    worst_alt = 0.0
    for trial in range(30):
        ce, cb = rand_coefs(), rand_coefs()
        x4 = RNG.uniform(-2, 2, 4)
        dE, dB = grad(ce, x4), grad(cb, x4)
        # nabla F = gamma^mu d_mu (E^k sigma_k + I5 B^k sigma_k)
        nF = np.zeros((8, 8))
        for mu in range(4):
            dF = sum(dE[k, mu] * sig[k] + dB[k, mu] * I5 @ sig[k] for k in range(3))
            nF += Gr[mu] @ dF
        c, *_ = np.linalg.lstsq(Amon, nF.reshape(-1), rcond=None)
        divE = np.trace(dE[:, 1:])
        divB = np.trace(dB[:, 1:])
        curl = lambda d: np.array([d[2, 2] - d[1, 3], d[0, 3] - d[2, 1], d[1, 1] - d[0, 2]])
        maxwell = np.concatenate([[divE, divB], curl(dB) - dE[:, 0], curl(dE) + dB[:, 0]])
        alt = np.concatenate([[divE, divB], curl(dB) + dE[:, 0], curl(dE) - dB[:, 0]])  # time-reversed (wrong) set
        top = np.sort(np.abs(c))[::-1]
        worst_match = max(worst_match, float(np.max(np.abs(top[:8] - np.sort(np.abs(maxwell))[::-1]))))
        worst_zero = max(worst_zero, float(np.max(top[8:])))
        worst_alt = max(worst_alt, float(np.max(np.abs(top[:8] - np.sort(np.abs(alt))[::-1]))))
    # vacuum plane wave: E = e cos(w t - k.x), B = khat x E  -> nabla F = 0
    kvec = np.array([0.3, 0.4, 1.2])
    w = np.linalg.norm(kvec)
    khat = kvec / w
    e = np.cross(khat, [1.0, 0.0, 0.0])
    e /= np.linalg.norm(e)
    bvec = np.cross(khat, e)
    pw = 0.0
    for _ in range(10):
        x4 = RNG.uniform(-3, 3, 4)
        ph = w * x4[0] - kvec @ x4[1:]
        dcos = -math.sin(ph) * np.array([w, *(-kvec)])
        nF = np.zeros((8, 8))
        for mu in range(4):
            dF = sum(e[k] * dcos[mu] * sig[k] + bvec[k] * dcos[mu] * I5 @ sig[k] for k in range(3))
            nF += Gr[mu] @ dF
        pw = max(pw, float(np.max(np.abs(nF))))
    # Strict signed, component-wise & grade-wise verification of sourced Maxwell equation nabla F = J
    # Using a dedicated RNG so downstream sections E..K keep bit-identical random streams.
    rng_m = np.random.default_rng(20261207)
    worst_signed_sourced = 0.0
    worst_sign_flip_ctrl = 0.0
    worst_perm_ctrl = 0.0
    for _ in range(30):
        ce = (rng_m.standard_normal(3), rng_m.standard_normal((3, 4)), rng_m.standard_normal((3, 4, 4)))
        cb = (rng_m.standard_normal(3), rng_m.standard_normal((3, 4)), rng_m.standard_normal((3, 4, 4)))
        x4 = rng_m.uniform(-2, 2, 4)
        dE, dB = grad(ce, x4), grad(cb, x4)
        nF = np.zeros((8, 8))
        for mu in range(4):
            dF = sum(dE[k, mu] * sig[k] + dB[k, mu] * I5 @ sig[k] for k in range(3))
            nF += Gr[mu] @ dF
        divE = float(np.trace(dE[:, 1:]))
        divB = float(np.trace(dB[:, 1:]))
        ampere = curl(dB) - dE[:, 0]
        faraday = curl(dE) + dB[:, 0]
        expected_c = np.zeros(16)
        expected_c[1] = divE
        expected_c[2:5] = -ampere
        expected_c[11] = -faraday[2]
        expected_c[12] = faraday[1]
        expected_c[13] = -faraday[0]
        expected_c[14] = -divB
        c_vec, *_ = np.linalg.lstsq(Amon, nF.reshape(-1), rcond=None)
        J_mat = divE * Gr[0] - sum(ampere[k] * Gr[k + 1] for k in range(3))
        bianchi_mat = -I5 @ (divB * Gr[0] + sum(faraday[k] * Gr[k + 1] for k in range(3)))
        worst_signed_sourced = max(
            worst_signed_sourced,
            float(np.max(np.abs(c_vec - expected_c))),
            float(np.max(np.abs(nF - J_mat - bianchi_mat))),
        )
        flipped = expected_c.copy()
        flipped[1] = -flipped[1]
        permuted = expected_c.copy()
        permuted[2], permuted[3] = permuted[3], permuted[2]
        worst_sign_flip_ctrl = max(worst_sign_flip_ctrl, float(np.max(np.abs(c_vec - flipped))))
        worst_perm_ctrl = max(worst_perm_ctrl, float(np.max(np.abs(c_vec - permuted))))
    return {"nablaF_coeffs_vs_maxwell_max_abs_diff": worst_match, "nablaF_extra_coeffs_max": worst_zero,
            "signed_grade_sourced_max_diff": worst_signed_sourced,
            "control_sign_flip_max_diff": worst_sign_flip_ctrl,
            "control_xy_perm_max_diff": worst_perm_ctrl,
            "control_time_reversed_set_max_abs_diff": worst_alt, "vacuum_plane_wave_nablaF_max": pw}


# =============================================================================================== E
def sec_e_wilson():
    G = dirac_gammas()
    alpha = [qmatmul(G[0], G[k]) for k in (1, 2, 3)]
    beta = G[0]
    herm = max(float(np.max(np.abs(qdagger(a) - a))) for a in alpha + [beta])
    out = {"alpha_beta_hermiticity_residual": herm}
    for r in (0.0, 1.0):
        worst = 0.0
        deg = 0.0
        for _ in range(200):
            p = RNG.uniform(-math.pi, math.pi, 3)
            m = 0.3
            M = m + r * np.sum(1 - np.cos(p))
            H = sum(alpha[k] * math.sin(p[k]) for k in range(3)) + beta * M
            ev = np.linalg.eigvalsh(chi(H))
            Eexp = math.sqrt(np.sum(np.sin(p) ** 2) + M * M)
            worst = max(worst, float(np.max(np.abs(np.abs(ev) - Eexp))))
            deg = max(deg, float(abs(ev[0] - ev[1])), float(abs(ev[2] - ev[3])))
        corners = []
        for c in itertools.product((0.0, math.pi), repeat=3):
            p = np.array(c)
            M = 0.3 + r * np.sum(1 - np.cos(p))
            H = sum(alpha[k] * math.sin(p[k]) for k in range(3)) + beta * M
            corners.append(float(np.max(np.linalg.eigvalsh(chi(H)))))
        out[f"r={r:g}"] = {"dispersion_max_abs_err": worst, "kramers_pair_splitting_max": deg,
                           "energy_at_8_BZ_corners": corners,
                           "light_modes_at_corners(E<=m+1e-12)": int(sum(e <= 0.3 + 1e-12 for e in corners))}
    return out


# =============================================================================================== F
def sec_f_spin4():
    res = {}
    # H (x) H^op = M4(R): the 16 maps x -> e_a x e_b are linearly independent
    basis = [left_matrix(a) @ right_matrix(b) for a in UNITS for b in UNITS]
    res["dim_span_LaRb"] = span_dim(basis)
    worst_orth, worst_hom, worst_rec, worst_rank = 0.0, 0.0, 0.0, 0.0
    Bmat = np.array([m.reshape(-1) for m in basis]).T
    for _ in range(200):
        p, q, p2, q2 = random_unit_quats(RNG, 4)
        M = left_matrix(p) @ right_matrix(qconj(q))
        worst_orth = max(worst_orth, float(np.max(np.abs(M.T @ M - np.eye(4)))), abs(np.linalg.det(M) - 1))
        M2 = left_matrix(p2) @ right_matrix(qconj(q2))
        M12 = left_matrix(qmul(p, p2)) @ right_matrix(qconj(qmul(q, q2)))
        worst_hom = max(worst_hom, float(np.max(np.abs(M @ M2 - M12))))
        # random SO(4) -> (p, q) via the rank-1 coefficient matrix
        A = np.linalg.qr(RNG.standard_normal((4, 4)))[0]
        if np.linalg.det(A) < 0:
            A[:, 0] *= -1
        c = np.linalg.solve(Bmat, A.reshape(-1)).reshape(4, 4)
        U, s, Vt = np.linalg.svd(c)
        worst_rank = max(worst_rank, float(s[1] / s[0]))
        pp = U[:, 0] * math.sqrt(s[0])
        qb = Vt[0] * math.sqrt(s[0])
        R = left_matrix(pp) @ right_matrix(qb)
        worst_rec = max(worst_rec, float(np.max(np.abs(R - A))))
    res["x->p x qbar_in_SO4_max_residual"] = worst_orth
    res["homomorphism_residual"] = worst_hom
    res["random_SO4_coeff_rank1_ratio_max"] = worst_rank
    res["random_SO4_reconstruction_max_err"] = worst_rec
    # magic basis: SU(2) x SU(2) -> SO(4); equivalence with (p,q) -> L(p) R(qbar)
    Q = np.array([[1, 0, 0, 1j], [0, 1j, 1, 0], [0, 1j, -1, 0], [1, 0, 0, -1j]]) / math.sqrt(2)
    P = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]),
         "Z": np.array([[1, 0], [0, -1]])}

    def su2(u):
        return u[0] * P["I"] - 1j * (u[1] * P["X"] + u[2] * P["Y"] + u[3] * P["Z"])

    samples = []
    worst_real = 0.0
    for _ in range(12):
        p, q = random_unit_quats(RNG, 2)
        M = Q.conj().T @ np.kron(su2(p), su2(q)) @ Q
        worst_real = max(worst_real, float(np.max(np.abs(M.imag))), float(np.max(np.abs(M.real.T @ M.real - np.eye(4)))))
        samples.append((p, q, M.real))
    res["magic_basis_imag_or_orth_residual"] = worst_real

    def intertwiner_nullity(make):
        rows = []
        for p, q, M in samples:
            N = make(p, q)
            rows.append(np.kron(np.eye(4), M) - np.kron(N.T, np.eye(4)))
        A = np.vstack(rows)
        s = np.linalg.svd(A, compute_uv=False)
        return int(np.sum(s < 1e-10)), float(s[-1])

    cands = {
        "L(p)R(conj q)": lambda p, q: left_matrix(p) @ right_matrix(qconj(q)),
        "L(q)R(conj p)": lambda p, q: left_matrix(q) @ right_matrix(qconj(p)),
        "L(p)R(q)": lambda p, q: left_matrix(p) @ right_matrix(q),
        "L(p)L(q)": lambda p, q: left_matrix(p) @ left_matrix(q),
    }
    res["magic_basis_intertwiner_nullity"] = {k: intertwiner_nullity(f) for k, f in cands.items()}
    return res


# =============================================================================================== G
def schur_on_grid(lam, y):
    """Schur polynomial s_lam(y_1..y_N) via Jacobi-Trudi with complete homogeneous polynomials (no division)."""
    N = y.shape[0]
    kmax = (lam[0] if lam else 0) + len(lam) + 1
    h = [np.ones_like(y[0])] + [np.zeros_like(y[0]) for _ in range(kmax)]
    for m in range(N):
        for k in range(1, kmax + 1):
            h[k] = h[k] + y[m] * h[k - 1]
    ell = len(lam)
    if ell == 0:
        return np.ones_like(y[0])
    M = np.zeros(y[0].shape + (ell, ell), dtype=complex)
    for i in range(ell):
        for j in range(ell):
            idx = lam[i] - i + j
            M[..., i, j] = h[idx] if 0 <= idx <= kmax else 0.0
    return np.linalg.det(M)


def weyl_integrals(lam, N, grid=64):
    th = 2 * np.pi * np.arange(grid) / grid
    mesh = np.meshgrid(*([th] * (N - 1)), indexing="ij")
    x = [np.exp(1j * t) for t in mesh]
    prod = np.ones_like(x[0])
    for xi in x:
        prod = prod * xi
    x.append(1.0 / prod)  # SU(N): det = 1
    x = np.array(x)
    vd = np.ones_like(x[0])
    for a in range(N):
        for b in range(a + 1, N):
            vd = vd * (x[a] - x[b])
    w = np.abs(vd) ** 2 / math.factorial(N)
    s1 = schur_on_grid(lam, x)
    s2 = schur_on_grid(lam, x ** 2)
    norm = float(np.mean(np.abs(s1) ** 2 * w).real)
    fs = complex(np.mean(s2 * w))
    dim = complex(schur_on_grid(lam, np.ones((N, 1), complex))[0])
    return norm, fs, dim


def sec_g_frobenius_schur():
    out = {"SU(2)": [], "SU(3)": []}
    for twoj in range(1, 7):
        norm, fs, dim = weyl_integrals([twoj], 2, grid=256)
        out["SU(2)"].append({"j": twoj / 2, "dim": round(dim.real), "norm": norm, "FS": fs.real, "FS_imag": fs.imag})
    names = {(1, 0): "3", (0, 1): "3bar", (2, 0): "6", (1, 1): "8", (3, 0): "10", (0, 3): "10bar", (2, 2): "27"}
    for (a, b), nm in names.items():
        lam = [x for x in (a + b, b) if x > 0]
        norm, fs, dim = weyl_integrals(lam, 3, grid=96)
        out["SU(3)"].append({"irrep": nm, "dynkin": [a, b], "dim": round(dim.real), "norm": norm, "FS": fs.real,
                             "FS_imag": fs.imag})
    return out


# =============================================================================================== H
def gaussian_quat_hermitian(n, rng):
    A = rng.standard_normal((n, n, 4))
    return 0.5 * (A + qdagger(A))


def spacing_ratio(ev):
    s = np.diff(ev)
    r = np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1])
    return r


def sec_h_rmt():
    n = 200
    reps = 60
    rr = {"GOE(real)": [], "GUE(complex)": [], "GSE(quaternion)": []}
    kramers = 0.0
    T_check = 0.0
    for _ in range(reps):
        A = RNG.standard_normal((2 * n, 2 * n))
        rr["GOE(real)"].append(spacing_ratio(np.linalg.eigvalsh(A + A.T)[n // 2: -n // 2]))
        C = RNG.standard_normal((2 * n, 2 * n)) + 1j * RNG.standard_normal((2 * n, 2 * n))
        rr["GUE(complex)"].append(spacing_ratio(np.linalg.eigvalsh(C + C.conj().T)[n // 2: -n // 2]))
        Q = gaussian_quat_hermitian(n, RNG)
        ev = np.linalg.eigvalsh(chi(Q))
        kramers = max(kramers, float(np.max(np.abs(ev[0::2] - ev[1::2]))))
        rr["GSE(quaternion)"].append(spacing_ratio(ev[0::2][n // 4: -n // 4]))
    # antiunitary T = right multiplication by j: commutes with every left action, anticommutes with J, T^2 = -1
    Q = gaussian_quat_hermitian(4, RNG)
    Lr = real_rep(Q)
    Tj = np.kron(np.eye(4), right_matrix(QJ))
    J = complex_structure(4)
    T_check = {"[T,A]": float(np.max(np.abs(Tj @ Lr - Lr @ Tj))), "{T,J}": float(np.max(np.abs(Tj @ J + J @ Tj))),
               "T^2+1": float(np.max(np.abs(Tj @ Tj + np.eye(16))))}
    return {"matrix_size_complex": 2 * n, "samples": reps,
            "mean_r": {k: float(np.mean(np.concatenate(v))) for k, v in rr.items()},
            "sem_r": {k: float(np.std(np.concatenate(v)) / math.sqrt(len(np.concatenate(v)))) for k, v in rr.items()},
            "kramers_max_pair_splitting": kramers, "time_reversal_checks": T_check}


# =============================================================================================== I
def realify(A):
    return np.block([[A.real, -A.imag], [A.imag, A.real]])


def sec_i_category():
    res = {}
    a, b = 3, 2
    worst_comp, worst_dag, worst_id = 0.0, 0.0, 0.0
    for _ in range(100):
        A = RNG.standard_normal((a, a)) + 1j * RNG.standard_normal((a, a))
        B = RNG.standard_normal((a, a)) + 1j * RNG.standard_normal((a, a))
        worst_comp = max(worst_comp, float(np.max(np.abs(realify(A @ B) - realify(A) @ realify(B)))))
        worst_dag = max(worst_dag, float(np.max(np.abs(realify(A.conj().T) - realify(A).T))))
    worst_id = float(np.max(np.abs(realify(np.eye(a, dtype=complex)) - np.eye(2 * a))))
    res["functor_composition_residual"] = worst_comp
    res["functor_dagger_residual"] = worst_dag
    res["functor_identity_residual"] = worst_id
    # monoidal structure: R(V (x)_C W) vs R(V) (x)_R R(W)
    Ja, Jb = realify(1j * np.eye(a)), realify(1j * np.eye(b))
    res["dim_R(V(x)W)"] = 2 * a * b
    res["dim_R(V)(x)R(W)"] = (2 * a) * (2 * b)
    # phi: R^{2a} (x) R^{2b} -> R^{2ab},  phi(u (x) v) = realify-vector of (cu (x) cv)
    def cvec(u, n):
        return u[:n] + 1j * u[n:]

    def rvec(z):
        return np.concatenate([z.real, z.imag])

    Phi = np.zeros((2 * a * b, 4 * a * b))
    col = 0
    for i in range(2 * a):
        for j in range(2 * b):
            ei = np.zeros(2 * a)
            ei[i] = 1
            ej = np.zeros(2 * b)
            ej[j] = 1
            Phi[:, col] = rvec(np.kron(cvec(ei, a), cvec(ej, b)))
            col += 1
    s = np.linalg.svd(Phi, compute_uv=False)
    res["phi_rank"] = int(np.sum(s > 1e-10))
    K = np.kron(Ja, np.eye(2 * b)) - np.kron(np.eye(2 * a), Jb)
    res["phi_kills_(J(x)1 - 1(x)J)"] = float(np.max(np.abs(Phi @ K)))
    JJ = np.kron(Ja, Jb)
    w, V = np.linalg.eigh(0.5 * (JJ + JJ.T))
    res["J(x)J_eigenvalue_-1_multiplicity"] = int(np.sum(np.abs(w + 1) < 1e-9))
    worst_int = 0.0
    for _ in range(50):
        A = RNG.standard_normal((a, a)) + 1j * RNG.standard_normal((a, a))
        B = RNG.standard_normal((b, b)) + 1j * RNG.standard_normal((b, b))
        worst_int = max(worst_int, float(np.max(np.abs(Phi @ np.kron(realify(A), realify(B)) - realify(np.kron(A, B)) @ Phi))))
    res["phi_intertwines_R(A)(x)R(B)_with_R(A(x)B)"] = worst_int
    res["naive_vs_shared_real_dims_n_qubits"] = {n: {"quaternion_tensor_4^n": 4 ** n, "shared_J_2^(n+1)": 2 ** (n + 1)}
                                                  for n in (1, 2, 4, 8, 16, 26)}
    return res


# =============================================================================================== J
def sec_j_zx():
    def qz(a):
        return np.array([math.cos(a / 2), 0, 0, math.sin(a / 2)])

    def qx(a):
        return np.array([math.cos(a / 2), math.sin(a / 2), 0, 0])

    qh = np.array([0.0, 1 / math.sqrt(2), 0.0, 1 / math.sqrt(2)])
    up_to_sign = lambda u, v: min(np.max(np.abs(u - v)), np.max(np.abs(u + v)))
    worst = {"colour_change H Z(a) H = X(a)": 0.0, "spider_fusion Z(a)Z(b)=Z(a+b)": 0.0,
             "pi_commutation X(pi)Z(a)=Z(-a)X(pi)": 0.0}
    for _ in range(200):
        a, b = RNG.uniform(-2 * math.pi, 2 * math.pi, 2)
        worst["colour_change H Z(a) H = X(a)"] = max(worst["colour_change H Z(a) H = X(a)"],
                                                     float(up_to_sign(qmul(qmul(qh, qz(a)), qinv(qh)), qx(a))))
        worst["spider_fusion Z(a)Z(b)=Z(a+b)"] = max(worst["spider_fusion Z(a)Z(b)=Z(a+b)"],
                                                     float(up_to_sign(qmul(qz(a), qz(b)), qz(a + b))))
        worst["pi_commutation X(pi)Z(a)=Z(-a)X(pi)"] = max(worst["pi_commutation X(pi)Z(a)=Z(-a)X(pi)"],
                                                           float(up_to_sign(qmul(qx(math.pi), qz(a)),
                                                                            qmul(qz(-a), qx(math.pi)))))
    worst["euler H = Z(pi/2)X(pi/2)Z(pi/2)"] = float(up_to_sign(qmul(qmul(qz(math.pi / 2), qx(math.pi / 2)), qz(math.pi / 2)), qh))
    return worst


# =============================================================================================== K
def sec_k_dicke_composition():
    from exp_q5_trunc import dicke_ops, dicke_split_isometry, fc_H_dicke

    rows = []
    for n, m in ((1, 1), (2, 3), (3, 3)):
        V = dicke_split_isometry(n, m)
        P = V @ V.T
        Zn, Xn = dicke_ops(n)
        Zm, Xm = dicke_ops(m)
        Z = np.kron(Zn, np.eye(m + 1)) + np.kron(np.eye(n + 1), Zm)
        X = np.kron(Xn, np.eye(m + 1)) + np.kron(np.eye(n + 1), Xm)
        H = -4 * Z @ Z / (n + m) - X
        H_sym, _, _ = fc_H_dicke(n + m, 1.0, 0.5)
        rank = int(np.linalg.matrix_rank(P))
        rows.append({
            "n": n, "m": m,
            "merged_symmetric_dim": V.shape[1],
            "direct_sum_dim": (n + 1) + (m + 1),
            "block_tensor_dim": V.shape[0],
            "clebsch_gordan_sector_dims": [n + m - 2 * r + 1 for r in range(min(n, m) + 1)],
            "projector_rank": rank, "discarded_dim": V.shape[0] - rank,
            "isometry_residual": float(np.max(np.abs(V.T @ V - np.eye(n + m + 1)))),
            "projector_idempotence_residual": float(np.max(np.abs(P @ P - P))),
            "collective_hamiltonian_intertwining_residual": float(np.max(np.abs(H @ V - V @ H_sym))),
        })
    V = dicke_split_isometry(1, 1)
    P = V @ V.T
    singlet = np.array([0.0, 1.0, -1.0, 0.0]) / math.sqrt(2)
    product_01 = np.array([0.0, 1.0, 0.0, 0.0])
    local_z = np.kron(ZR, np.eye(2))
    return {
        "splits": rows,
        "singlet_projected_norm": float(np.linalg.norm(V.T @ singlet)),
        "product_01_projection_probability": float(np.linalg.norm(V.T @ product_01) ** 2),
        "local_Z_on_D21_leakage_probability": float(np.linalg.norm((np.eye(4) - P) @ local_z @ V[:, 1]) ** 2),
    }


# =============================================================================================== L
def sec_l_chiral_weyl():
    """Verify chiral projectors P_+- = (I -+ L(I5) R(i))/2 in M_2(H) and the SU(2)_L right-action obstruction."""
    from scipy.linalg import expm
    rng_l = np.random.default_rng(20261208)
    G = dirac_gammas()
    I5 = qmatmul(qmatmul(G[0], G[1]), qmatmul(G[2], G[3]))
    L_I5 = real_rep(I5)
    J_i = complex_structure(2)
    R_j = np.kron(np.eye(2), right_matrix(QJ))
    R_k = np.kron(np.eye(2), right_matrix(QK))
    chirality_op = L_I5 @ J_i
    Pp = 0.5 * (np.eye(8) - chirality_op)
    Pm = 0.5 * (np.eye(8) + chirality_op)
    lorentz_comm = 0.0
    u1_comm = 0.0
    for _ in range(25):
        B = sum(rng_l.standard_normal() * 0.5 * real_rep(qmatmul(G[a], G[b]))
                for a, b in itertools.combinations(range(4), 2))
        R_lor = expm(B)
        lorentz_comm = max(lorentz_comm, float(np.max(np.abs(R_lor @ Pp - Pp @ R_lor))))
        th = float(rng_l.uniform(-math.pi, math.pi))
        U1 = math.cos(th) * np.eye(8) + math.sin(th) * J_i
        u1_comm = max(u1_comm, float(np.max(np.abs(U1 @ Pp - Pp @ U1))))
    swap_j = float(np.max(np.abs(R_j @ Pp - Pm @ R_j)))
    swap_k = float(np.max(np.abs(R_k @ Pp - Pm @ R_k)))
    leak_j = float(np.linalg.norm(Pm @ R_j @ Pp, 2))
    return {
        "chirality_op_sq_minus_I": float(np.max(np.abs(chirality_op @ chirality_op - np.eye(8)))),
        "P_plus_idempotent_residual": float(np.max(np.abs(Pp @ Pp - Pp))),
        "P_orthogonality_residual": float(np.max(np.abs(Pp @ Pm))),
        "P_plus_real_rank": int(np.linalg.matrix_rank(Pp)),
        "P_minus_real_rank": int(np.linalg.matrix_rank(Pm)),
        "lorentz_rotor_commutator_max": lorentz_comm,
        "right_U1_commutator_max": u1_comm,
        "right_j_swaps_chirality_residual": swap_j,
        "right_k_swaps_chirality_residual": swap_k,
        "right_SU2_j_chirality_leak_norm": leak_j,
    }


def main():
    t0 = time.time()
    out = {}
    for key, fn in (("A_clifford_table", sec_a_clifford_table), ("B_dirac", sec_b_dirac), ("C_lorentz", sec_c_lorentz),
                    ("D_maxwell", sec_d_maxwell), ("E_wilson_dirac", sec_e_wilson), ("F_spin4", sec_f_spin4),
                    ("G_frobenius_schur", sec_g_frobenius_schur), ("H_random_matrix", sec_h_rmt),
                    ("I_category", sec_i_category), ("J_zx", sec_j_zx),
                    ("K_dicke_composition", sec_k_dicke_composition),
                    ("L_chiral_weyl", sec_l_chiral_weyl)):
        t = time.time()
        out[key] = fn()
        print(f"[{key}] {time.time() - t:.2f}s")
        print(json.dumps(out[key], indent=1, default=float)[:2500])
    out["runtime_s"] = time.time() - t0
    with open(OUT / "q1_dict.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
