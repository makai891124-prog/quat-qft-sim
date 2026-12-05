"""Q4 - Can 'symmetry folding' control the exponential?  Where it works, where it cannot.

A  2-qubit matchgate G(A,B) <-> quaternion pair (p,q) <-> SO(4) rotation of the 4 local Majoranas (x -> p x q^-1 form)
B  random matchgate circuits: quaternion state vector (2^n) vs Gaussian covariance (2n x 2n), n = 20 exact check,
   then n up to 4096 on the folded side only
C  Lie-closure dimensions: Gaussian so(2n) | Gaussian + ZZ | time-reversal T^2=-1 (quaternionic) sp(2^(n-1)) | generic
D  stabilizer folding: own Aaronson-Gottesman tableau (n up to 4096), validated on the quaternion engine;
   single-qubit Cliffords = binary octahedral group 2O (48 unit quaternions)
E  Clifford+T: Heisenberg Pauli-path count grows exponentially in the number of T gates
F  random circuit sampling (Haar unit quaternions + CZ brickwork): entropy -> Page, Porter-Thomas, wall time ~ 2^n
All randomness = seeded PRNG used to *choose* gates; the simulation itself is deterministic floating point.
"""

from __future__ import annotations

import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qmat  # noqa: E402
from qsv import QuatSV, cuda_sync  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

I2 = np.eye(2, dtype=complex)
PX = np.array([[0, 1], [1, 0]], dtype=complex)
PY = np.array([[0, -1j], [1j, 0]], dtype=complex)
PZ = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = {"I": I2, "X": PX, "Y": PY, "Z": PZ}


def su2(u) -> np.ndarray:
    w, x, y, z = u
    return w * I2 - 1j * (x * PX + y * PY + z * PZ)


def kron(*ms):
    out = np.array([[1.0 + 0j]])
    for m in ms:
        out = np.kron(out, m)
    return out


def haar_quats(rng, k):
    q = rng.normal(size=(k, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


# =============================================================================================== A
LOCAL_MAJ = [kron(PX, I2), kron(PY, I2), kron(PZ, PX), kron(PZ, PY)]


def matchgate(uA, uB) -> np.ndarray:
    A, B = su2(uA), su2(uB)
    G = np.zeros((4, 4), dtype=complex)
    G[np.ix_([0, 3], [0, 3])] = A
    G[np.ix_([1, 2], [1, 2])] = B
    return G


def matchgate_R(G: np.ndarray):
    R = np.zeros((4, 4))
    res = 0.0
    for a in range(4):
        M = G.conj().T @ LOCAL_MAJ[a] @ G
        for b in range(4):
            R[a, b] = np.real(np.trace(LOCAL_MAJ[b] @ M)) / 4
        res = max(res, np.abs(M - sum(R[a, b] * LOCAL_MAJ[b] for b in range(4))).max())
    return R, res


def matchgate_R_batch(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Vectorised R for m gates G(A=U(P_k), B=U(Q_k)); R[k,a,b] = Re Tr(c_b G^dag c_a G)/4."""
    def su2b(U):
        return (U[:, 0, None, None] * I2 - 1j * (U[:, 1, None, None] * PX + U[:, 2, None, None] * PY
                                                  + U[:, 3, None, None] * PZ))
    A, B = su2b(P), su2b(Q)
    m = P.shape[0]
    G = np.zeros((m, 4, 4), dtype=complex)
    G[:, 0, 0], G[:, 0, 3], G[:, 3, 0], G[:, 3, 3] = A[:, 0, 0], A[:, 0, 1], A[:, 1, 0], A[:, 1, 1]
    G[:, 1, 1], G[:, 1, 2], G[:, 2, 1], G[:, 2, 2] = B[:, 0, 0], B[:, 0, 1], B[:, 1, 0], B[:, 1, 1]
    C = np.array(LOCAL_MAJ)
    M = np.einsum("mji,ajk,mkl->mail", G.conj(), C, G)
    return np.einsum("bij,maji->mab", C, M).real / 4


def engine_matchgate(sv: QuatSV, a: int, b: int, uA, uB) -> None:
    """G(A,B) on qubits (a, b=a+1) with the quaternion kernel only: CX . [A on a | b=0] [B on a | b=1] . CX."""
    sv.cx(a, b)
    sv.x(b)
    sv.apply(a, uA, 0.0, (b,))
    sv.x(b)
    sv.apply(a, uB, 0.0, (b,))
    sv.cx(a, b)


def intertwiner_nullity(pairs_M, pairs_R) -> int:
    rows = []
    for M, R in zip(pairs_M, pairs_R):
        rows.append(np.kron(np.eye(4), R) - np.kron(M.T, np.eye(4)))  # vec(R O - O M) = 0
    S = np.linalg.svd(np.vstack(rows), compute_uv=False)
    return int(np.sum(S < 1e-10))


def sec_a(rng) -> dict:
    out = {}
    uA, uB = haar_quats(rng, 2)
    G = matchgate(uA, uB)
    sv = QuatSV(2, "fp64")
    cols = []
    for k in range(4):
        sv.set_basis(k)
        engine_matchgate(sv, 0, 1, uA, uB)
        cols.append(sv.amplitudes())
    out["engine_vs_explicit_matchgate"] = float(np.abs(np.array(cols).T - G).max())
    Ms, Rs, worst_res, worst_orth = {}, [], 0.0, 0.0
    samples = haar_quats(rng, 16).reshape(8, 2, 4)
    for p, q in samples:
        R, res = matchgate_R(matchgate(p, q))
        Rs.append(R)
        worst_res = max(worst_res, res)
        worst_orth = max(worst_orth, np.abs(R @ R.T - np.eye(4)).max(), abs(np.linalg.det(R) - 1))
        for name, M in {
            "L(p)R(conj q)": qmat.left_matrix(p) @ qmat.right_matrix(qmat.qconj(q)),
            "L(q)R(conj p)": qmat.left_matrix(q) @ qmat.right_matrix(qmat.qconj(p)),
            "L(p)R(q)": qmat.left_matrix(p) @ qmat.right_matrix(q),
            "L(p)L(q)": qmat.left_matrix(p) @ qmat.left_matrix(q),
        }.items():
            Ms.setdefault(name, []).append(M)
    out["G^dag c G in span(c) residual"] = float(worst_res)
    out["R orthogonal & det=1 residual"] = float(worst_orth)
    out["intertwiner_nullity"] = {k: intertwiner_nullity(v, Rs) for k, v in Ms.items()}
    # count: the 2-qubit matchgate group is SU(2)xSU(2) = Spin(4); so(4) dim 6 = n(2n-1) for n=2
    return out


# =============================================================================================== B
def brickwork_layers(n: int, depth: int):
    layers = []
    for d in range(depth):
        start = d % 2
        layers.append([(j, j + 1) for j in range(start, n - 1, 2)])
    return layers


def gaussian_init(n: int, device=DEV) -> torch.Tensor:
    G = torch.zeros((2 * n, 2 * n), dtype=torch.float64, device=device)
    idx = torch.arange(n, device=device)
    G[2 * idx, 2 * idx + 1] = -1.0
    G[2 * idx + 1, 2 * idx] = 1.0
    return G


def gaussian_layer(Gm: torch.Tensor, start_qubit: int, Rs: torch.Tensor) -> torch.Tensor:
    """Apply block-diagonal 4x4 rotations R_g (one per gate) to Gamma -> B Gamma B^T; gates on qubits
    (start+2g, start+2g+1) act on Majoranas 2(start+2g) ... 2(start+2g)+3 (contiguous)."""
    m = Rs.shape[0]
    s = 2 * start_qubit
    e = s + 4 * m
    blk = Gm[s:e, :].reshape(m, 4, -1)
    Gm[s:e, :] = torch.einsum("gab,gbk->gak", Rs, blk).reshape(4 * m, -1)
    blk = Gm[:, s:e].reshape(-1, m, 4)
    Gm[:, s:e] = torch.einsum("kgb,gab->kga", blk, Rs).reshape(-1, 4 * m)
    return Gm


def gaussian_entropy(Gm: torch.Tensor, l: int) -> float:
    GB = Gm[: 2 * l, : 2 * l]
    ev = torch.linalg.eigvalsh(1j * GB.to(torch.complex128))  # i*Gamma_B Hermitian, eigenvalues +-nu
    nu = ev.real.abs().clamp(max=1.0)
    p = ((1 + nu) / 2).clamp(min=1e-300)
    q = ((1 - nu) / 2).clamp(min=1e-300)
    return float((-(p * torch.log(p) + q * torch.log(q))).sum() / 2)  # each nu counted twice


def sec_b(rng) -> dict:
    out = {}
    n, depth = 20, 40
    layers = brickwork_layers(n, depth)
    gates = [[(a, b, *haar_quats(rng, 2)) for (a, b) in L] for L in layers]
    # quaternion engine
    sv = QuatSV(n, "fp64")
    cuda_sync()
    t0 = time.time()
    for L in gates:
        for a, b, uA, uB in L:
            engine_matchgate(sv, a, b, uA, uB)
    cuda_sync()
    t_engine = time.time() - t0
    # folded Gaussian side
    t0 = time.time()
    Gm = gaussian_init(n)
    for d, L in enumerate(gates):
        Rs = torch.tensor(matchgate_R_batch(np.array([g[2] for g in L]), np.array([g[3] for g in L])), device=DEV)
        Gm = gaussian_layer(Gm, d % 2, Rs)
    cuda_sync()
    t_gauss = time.time() - t0
    Gn = Gm.cpu().numpy()
    dz = max(abs(sv.expect_pauli("I" * j + "Z" + "I" * (n - j - 1)) - (-Gn[2 * j, 2 * j + 1])) for j in range(n))
    dxx = max(abs(sv.expect_pauli("I" * j + "XX" + "I" * (n - j - 2)) - (-Gn[2 * j + 1, 2 * j + 2])) for j in range(n - 1))
    dstr = []
    for k in (3, 7, 12, n - 1):
        s = "X" + "Z" * (k - 1) + "X" + "I" * (n - k - 1)
        dstr.append(abs(sv.expect_pauli(s) - (-Gn[1, 2 * k])))
    st = sv.state.to(torch.float64)
    psi = torch.complex(st[..., 0], st[..., 1]).reshape(2 ** (n // 2), -1)
    s = torch.linalg.svdvals(psi) ** 2
    s = s[s > 1e-300]
    S_engine = float(-(s * torch.log(s)).sum())
    S_gauss = gaussian_entropy(Gm, n // 2)
    out["n20_check"] = {"n": n, "depth": depth, "matchgates": sum(len(L) for L in gates),
                        "max|dZ|": dz, "max|dXX|": dxx, "max|d string X Z..Z X|": max(dstr),
                        "S_half_engine": S_engine, "S_half_gaussian": S_gauss, "|dS|": abs(S_engine - S_gauss),
                        "S_half_max_possible": (n // 2) * math.log(2), "seconds_engine": t_engine,
                        "seconds_gaussian": t_gauss, "norm_engine": sv.norm2()}
    print("B n=20:", out["n20_check"], flush=True)
    scale = []
    for n in (64, 256, 1024, 2048, 4096):
        depth = n if n <= 1024 else 1024
        Gm = gaussian_init(n)
        cuda_sync()
        t0 = time.time()
        for d in range(depth):
            start = d % 2
            m = len(range(start, n - 1, 2))
            q = haar_quats(rng, 2 * m).reshape(m, 2, 4)
            Rs = torch.tensor(matchgate_R_batch(q[:, 0], q[:, 1]), device=DEV)
            Gm = gaussian_layer(Gm, start, Rs)
        cuda_sync()
        dt = time.time() - t0
        orth = float((Gm @ Gm + torch.eye(2 * n, device=DEV, dtype=torch.float64)).abs().max())  # pure: G^2 = -1
        S = gaussian_entropy(Gm, n // 2)
        row = {"n": n, "depth": depth, "gates": depth * (n // 2), "seconds": dt, "purity_residual": orth,
               "S_half": S, "S_half/(n/2 ln2)": S / ((n // 2) * math.log(2)), "folded_dim": 2 * n,
               "log2_hilbert_dim": n}
        scale.append(row)
        print("B scale:", row, flush=True)
    out["gaussian_scaling"] = scale
    haar = []
    for n in (20, 256, 1024, 4096):
        Z = torch.randn((2 * n, 2 * n), dtype=torch.float64, device=DEV,
                        generator=torch.Generator(device=DEV).manual_seed(n))
        Qm, Rm = torch.linalg.qr(Z)
        Qm = Qm * torch.sign(torch.diagonal(Rm)).unsqueeze(0)
        Gm = Qm @ gaussian_init(n) @ Qm.T
        S = gaussian_entropy(Gm, n // 2)
        haar.append({"n": n, "S_half": S, "S_half/(n/2 ln2)": S / ((n // 2) * math.log(2)),
                     "purity_residual": float((Gm @ Gm + torch.eye(2 * n, device=DEV, dtype=torch.float64)).abs().max())})
        print("B haar-Gaussian:", haar[-1], flush=True)
    out["haar_gaussian_volume_law"] = haar
    return out


# =============================================================================================== C
def lie_closure(gens, max_dim=5000, tol=1e-9):
    d = gens[0].shape[0]
    L = 2 * d * d
    Bm = np.zeros((min(max_dim, d * d), L))
    mats = []

    def add(M):
        v = np.concatenate([M.real.ravel(), M.imag.ravel()])
        k = len(mats)
        if k:
            B = Bm[:k]
            v = v - B.T @ (B @ v)
            v = v - B.T @ (B @ v)
        nv = np.linalg.norm(v)
        if nv > tol and k < Bm.shape[0]:
            v = v / nv
            Bm[k] = v
            mats.append((v[: d * d] + 1j * v[d * d:]).reshape(d, d))
            return True
        return False

    for g in gens:
        add(g)
    i = 0
    while i < len(mats) and len(mats) < max_dim:
        A = mats[i]
        for g in gens:
            add(A @ g - g @ A)
        i += 1
    return len(mats), mats


def two_local(n, j, a, b):
    ops = ["I"] * n
    ops[j], ops[j + 1] = a, b
    return kron(*[PAULI[o] for o in ops])


def one_local(n, j, a):
    ops = ["I"] * n
    ops[j] = a
    return kron(*[PAULI[o] for o in ops])


def k_local(n, j, labels):
    ops = ["I"] * n
    for t, a in enumerate(labels):
        ops[j + t] = a
    return kron(*[PAULI[o] for o in ops])


def sec_c(rng) -> dict:
    res = []
    for n in (2, 3, 4, 5):
        sets = {}
        gauss = [1j * one_local(n, j, "Z") for j in range(n)]
        for j in range(n - 1):
            gauss += [1j * two_local(n, j, a, b) for a, b in (("X", "X"), ("Y", "Y"), ("X", "Y"), ("Y", "X"))]
        sets["gaussian (matchgate)"] = gauss
        sets["gaussian + ZZ"] = gauss + [1j * two_local(n, j, "Z", "Z") for j in range(n - 1)]
        quat = [1j * one_local(n, j, a) for j in range(n) for a in "XYZ"]
        quat += [1j * k_local(n, j, lab) for j in range(n - 2) for lab in ("ZZZ", "XXX", "YYY")]
        sets["J-commuting (odd Pauli weight: 1- and 3-local)"] = quat
        teven = []
        for j in range(n - 1):
            teven += [1j * two_local(n, j, a, b) for a in "XYZ" for b in "XYZ"]
        sets["T-even Hamiltonians (2-local even weight)"] = teven
        generic = [1j * one_local(n, j, a) for j in range(n) for a in "XZ"] + \
                  [1j * two_local(n, j, "Z", "Z") for j in range(n - 1)]
        sets["generic (X,Z,ZZ)"] = generic
        m = 2 ** (n - 1)
        row = {"n": n, "so(2n)=n(2n-1)": n * (2 * n - 1), "su(2^n)=4^n-1": 4 ** n - 1,
               "parity-preserving u(2^(n-1))+u(2^(n-1)) = 2*4^(n-1)": 2 * 4 ** (n - 1),
               "sp(m)=m(2m+1) [n odd, J^2=-1] / so(2^n) [n even, J^2=+1]":
                   m * (2 * m + 1) if n % 2 else (2 ** n) * (2 ** n - 1) // 2}
        Theta = kron(*([1j * PY] * n))  # antiunitary J = Theta K, J^2 = (-1)^n
        Tinv = np.linalg.inv(Theta)
        row["J^2"] = float(np.real((Theta @ Theta.conj())[0, 0]))
        for name, gens in sets.items():
            t0 = time.time()
            dim, basis = lie_closure(gens)
            row[name] = dim
            if name.startswith("J-commuting"):
                row["max|J A J^-1 - A| over closure"] = float(max(np.abs(Theta @ A.conj() @ Tinv - A).max() for A in basis))
            row[name + " seconds"] = round(time.time() - t0, 3)
        res.append(row)
        print("C:", row, flush=True)
    return {"lie_closure": res}


# =============================================================================================== D
class Tableau:
    """Aaronson-Gottesman CHP tableau (rows 0..n-1 destabilisers, n..2n-1 stabilisers)."""

    def __init__(self, n: int):
        self.n = n
        self.x = np.zeros((2 * n, n), dtype=bool)
        self.z = np.zeros((2 * n, n), dtype=bool)
        self.r = np.zeros(2 * n, dtype=bool)
        self.x[np.arange(n), np.arange(n)] = True
        self.z[n + np.arange(n), np.arange(n)] = True

    def h(self, a):
        self.r ^= self.x[:, a] & self.z[:, a]
        self.x[:, a], self.z[:, a] = self.z[:, a].copy(), self.x[:, a].copy()

    def s(self, a):
        self.r ^= self.x[:, a] & self.z[:, a]
        self.z[:, a] ^= self.x[:, a]

    def cx(self, a, b):
        self.r ^= self.x[:, a] & self.z[:, b] & ~(self.x[:, b] ^ self.z[:, a])
        self.x[:, b] ^= self.x[:, a]
        self.z[:, a] ^= self.z[:, b]

    def stabilizer_strings(self):
        out = []
        for i in range(self.n, 2 * self.n):
            s = "".join("Y" if (xx and zz) else "X" if xx else "Z" if zz else "I" for xx, zz in zip(self.x[i], self.z[i]))
            out.append((-1 if self.r[i] else 1, s))
        return out

    def entropy_bits(self, l: int) -> int:
        M = np.concatenate([self.x[self.n:, :l], self.z[self.n:, :l]], axis=1).copy()
        return gf2_rank(M) - l


def gf2_rank(M: np.ndarray) -> int:
    M = M.copy()
    rows, cols = M.shape
    r = 0
    for c in range(cols):
        piv = np.nonzero(M[r:, c])[0]
        if piv.size == 0:
            continue
        p = r + piv[0]
        if p != r:
            M[[r, p]] = M[[p, r]]
        mask = M[:, c].copy()
        mask[r] = False
        M[mask] ^= M[r]
        r += 1
        if r == rows:
            break
    return r


def random_clifford_ops(rng, n, m):
    ops = []
    for _ in range(m):
        k = rng.integers(3)
        if k == 0:
            ops.append(("h", int(rng.integers(n))))
        elif k == 1:
            ops.append(("s", int(rng.integers(n))))
        else:
            a, b = rng.choice(n, 2, replace=False)
            ops.append(("cx", int(a), int(b)))
    return ops


def binary_octahedral():
    SQ = 1 / math.sqrt(2)
    gens = [np.array([0, SQ, 0, SQ]), np.array([math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)])]
    key = lambda q: tuple(np.round(q, 9) + 0.0)
    elems = {key(np.array([1.0, 0, 0, 0])): np.array([1.0, 0, 0, 0])}
    frontier = list(elems.values())
    while frontier:
        new = []
        for a in frontier:
            for g in gens:
                c = qmat.qmul(a, g)
                k = key(c)
                if k not in elems:
                    elems[k] = c
                    new.append(c)
        frontier = new
    E = np.array(list(elems.values()))
    hurwitz = sum(1 for q in E if np.allclose(np.sort(np.abs(q)), [0, 0, 0, 1]) or np.allclose(np.abs(q), 0.5))
    proj = len({tuple(np.round(q * (1 if (q[np.nonzero(np.abs(q) > 1e-9)[0][0]] > 0) else -1), 9) + 0.0) for q in E})
    return {"order": len(E), "projective_order(mod +-1)": proj, "hurwitz_units_contained(2T)": hurwitz}


def sec_d(rng) -> dict:
    out = {"binary_octahedral_from_H_S": binary_octahedral()}
    print("D 2O:", out["binary_octahedral_from_H_S"], flush=True)
    n = 12
    ops = random_clifford_ops(rng, n, 300)
    tab = Tableau(n)
    sv = QuatSV(n, "fp64")
    for op in ops:
        getattr(tab, op[0])(*op[1:])
        getattr(sv, op[0])(*op[1:])
    errs = [abs(sv.expect_pauli(s) - sign) for sign, s in tab.stabilizer_strings()]
    st = sv.state.to(torch.float64)
    ent = []
    for l in range(1, n):
        psi = torch.complex(st[..., 0], st[..., 1]).reshape(2 ** l, -1)
        s = torch.linalg.svdvals(psi) ** 2
        s = s[s > 1e-14]
        ent.append(abs(float(-(s * torch.log2(s)).sum()) - tab.entropy_bits(l)))
    out["n12_validation"] = {"max|<g_i>-sign_i|": float(max(errs)), "max|S_engine - S_tableau| (bits)": float(max(ent))}
    print("D n=12:", out["n12_validation"], flush=True)
    scale = []
    for n in (64, 256, 1024, 2048, 4096):
        m = 20 * n
        ops = random_clifford_ops(rng, n, m)
        tab = Tableau(n)
        t0 = time.time()
        for op in ops:
            getattr(tab, op[0])(*op[1:])
        dt = time.time() - t0
        t1 = time.time()
        S = tab.entropy_bits(n // 2) if n <= 2048 else None
        scale.append({"n": n, "gates": m, "seconds": dt, "S_half_bits": S, "rank_seconds": time.time() - t1,
                      "folded_bits": 2 * n * (2 * n + 1)})
        print("D scale:", scale[-1], flush=True)
    out["tableau_scaling"] = scale
    return out


# =============================================================================================== E
def heisenberg_tables():
    labels = ["I", "X", "Y", "Z"]

    def decompose(M, k):
        res = []
        for idx in range(4 ** k):
            lab = [labels[(idx >> (2 * (k - 1 - t))) & 3] for t in range(k)]
            P = kron(*[PAULI[c] for c in lab])
            c = np.trace(P @ M) / 2 ** k
            if abs(c) > 1e-12:
                assert abs(c.imag) < 1e-12
                res.append((idx, float(c.real)))
        return res

    T = np.diag([1, np.exp(1j * math.pi / 4)])
    H = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    S = np.diag([1, 1j])
    CX = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    tabs = {}
    for name, U, k in (("h", H, 1), ("s", S, 1), ("t", T, 1), ("cx", CX, 2)):
        tab = []
        for idx in range(4 ** k):
            lab = [labels[(idx >> (2 * (k - 1 - t))) & 3] for t in range(k)]
            P = kron(*[PAULI[c] for c in lab])
            tab.append(decompose(U.conj().T @ P @ U, k))
        tabs[name] = tab
    return tabs


def pauli_propagate(n, ops, obs_qubit, tabs, cap=1 << 22):
    """Heisenberg picture O -> U^dag O U, U = ops[-1]...ops[0]; Pauli string = base-4 digits per qubit."""
    terms = {3 << (2 * (n - 1 - obs_qubit)): 1.0}  # Z on obs_qubit
    counts = []
    t_seen = 0
    for op in reversed(ops):
        name, qs = op[0], op[1:]
        tab = tabs[name]
        new = {}
        if len(qs) == 1:
            sh = 2 * (n - 1 - qs[0])
            for key, c in terms.items():
                loc = (key >> sh) & 3
                base = key & ~(3 << sh)
                for idx, cc in tab[loc]:
                    k2 = base | (idx << sh)
                    new[k2] = new.get(k2, 0.0) + c * cc
        else:
            a, b = qs
            sa, sb = 2 * (n - 1 - a), 2 * (n - 1 - b)
            for key, c in terms.items():
                loc = (((key >> sa) & 3) << 2) | ((key >> sb) & 3)
                base = key & ~(3 << sa) & ~(3 << sb)
                for idx, cc in tab[loc]:
                    k2 = base | ((idx >> 2) << sa) | ((idx & 3) << sb)
                    new[k2] = new.get(k2, 0.0) + c * cc
        terms = {k: v for k, v in new.items() if abs(v) > 1e-14}
        if name == "t":
            t_seen += 1
            counts.append((t_seen, len(terms)))
        if len(terms) > cap:
            break
    # <0|P|0> = 1 iff P has only I/Z
    ev = 0.0
    for key, c in terms.items():
        ok = True
        for q in range(n):
            d = (key >> (2 * q)) & 3
            if d in (1, 2):
                ok = False
                break
        if ok:
            ev += c
    return ev, counts, len(terms)


def clifford_t_layers(rng, n, layers):
    """Each layer: random H or S (or both) on every qubit, CX brickwork, then ONE T gate on a random qubit."""
    ops = []
    for d in range(layers):
        for q in range(n):
            k = rng.integers(3)
            if k == 0:
                ops.append(("h", q))
            elif k == 1:
                ops.append(("s", q))
            else:
                ops += [("h", q), ("s", q)]
        for j in range(d % 2, n - 1, 2):
            ops.append(("cx", j, j + 1))
        ops.append(("t", int(rng.integers(n))))
    return ops


def sec_e(rng) -> dict:
    tabs = heisenberg_tables()
    res = []
    for n, layers in ((8, 40), (12, 40)):
        ops = clifford_t_layers(rng, n, layers)
        t0 = time.time()
        ev, counts, nterms = pauli_propagate(n, ops, n // 2, tabs, cap=1 << 21)
        dt = time.time() - t0
        sv = QuatSV(n, "fp64")
        for op in ops:
            getattr(sv, op[0])(*op[1:])
        ev_engine = sv.expect_pauli("I" * (n // 2) + "Z" + "I" * (n - n // 2 - 1))
        cl_ops = [op for op in ops if op[0] != "t"]
        _, _, n_cl = pauli_propagate(n, cl_ops, n // 2, tabs)
        row = {"n": n, "layers": layers, "T_gates": sum(1 for o in ops if o[0] == "t"),
               "pauli_terms_final": nterms, "terms_cap_4^n": 4 ** n, "counts_vs_T": counts,
               "<Z>_pauli": ev, "<Z>_engine": ev_engine, "|diff|": abs(ev - ev_engine),
               "same circuit without T: terms": n_cl, "seconds": dt}
        pts = [(t, c) for t, c in counts if 1 < c < 4 ** n / 8]
        if len(pts) > 3:
            row["log2(terms) per T (fit, pre-saturation)"] = float(np.polyfit([a for a, _ in pts],
                                                                             np.log2([b for _, b in pts]), 1)[0])
        res.append(row)
        print(f"E n={n}: T={row['T_gates']} terms={nterms} (Clifford-only {n_cl}) diff={abs(ev - ev_engine):.1e} "
              f"slope={row.get('log2(terms) per T (fit, pre-saturation)')} {dt:.1f}s", flush=True)
    return {"pauli_paths": res}


# =============================================================================================== F
def page_entropy(m: int, n: int) -> float:
    """Page (1993): S_{m,n} = sum_{k=n+1}^{mn} 1/k - (m-1)/(2n), m <= n, natural log."""
    k = np.arange(n + 1, m * n + 1, dtype=np.float64)
    return float(np.sum(1.0 / k) - (m - 1) / (2 * n))


def sec_f(rng) -> dict:
    rows = []
    for n in (8, 12, 16, 20, 22, 24, 26):
        depth = 4 * n if n <= 24 else 2 * n
        sv = QuatSV(n, "fp64")
        cuda_sync()
        t0 = time.time()
        for d in range(depth):
            qs = haar_quats(rng, n)
            for j in range(n):
                sv.apply(j, qs[j])
            for j in range(d % 2, n - 1, 2):
                sv.cz(j, j + 1)
        cuda_sync()
        dt = time.time() - t0
        p = sv.probabilities()
        coll = float((2 ** n) * torch.sum(p * p))
        row = {"n": n, "depth": depth, "seconds": dt, "seconds_per_layer": dt / depth,
               "collision 2^n sum p^2": coll, "Porter-Thomas 2*2^n/(2^n+1)": 2 * 2 ** n / (2 ** n + 1),
               "norm": sv.norm2(), "state_bytes": sv.state.numel() * sv.state.element_size()}
        if n <= 24:
            st = sv.state.to(torch.float64)
            psi = torch.complex(st[..., 0], st[..., 1]).reshape(2 ** (n // 2), -1)
            s = torch.linalg.svdvals(psi) ** 2
            s = s[s > 1e-300]
            row["S_half"] = float(-(s * torch.log(s)).sum())
            row["S_Page"] = page_entropy(2 ** (n // 2), 2 ** (n - n // 2))
            cs = torch.cumsum(torch.sort(s, descending=True).values, 0)
            row["chi_99"] = int(torch.searchsorted(cs, torch.tensor(0.99, dtype=cs.dtype, device=cs.device)).item()) + 1
            row["chi_max"] = 2 ** (n // 2)
        rows.append(row)
        print("F:", row, flush=True)
        del sv
        torch.cuda.empty_cache()
    return {"rcs": rows}


def main():
    t0 = time.time()
    rng = np.random.default_rng(20260704)
    out = {}
    out["A_matchgate_quaternion_SO4"] = sec_a(rng)
    print("A:", out["A_matchgate_quaternion_SO4"], flush=True)
    out["B_gaussian_folding"] = sec_b(rng)
    out["C_lie_closure"] = sec_c(rng)
    out["D_stabilizer"] = sec_d(rng)
    out["E_clifford_T"] = sec_e(rng)
    out["F_rcs"] = sec_f(rng)
    out["runtime_s"] = time.time() - t0
    with open(OUT / "q4_fold.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"done {out['runtime_s']:.1f}s")


if __name__ == "__main__":
    main()
