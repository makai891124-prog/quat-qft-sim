"""Q3 - 1+1D transverse-field Ising chain: quaternion state-vector engine vs. Clifford/Majorana (free fermion) form.

H = -J sum_j X_j X_{j+1} - h sum_j Z_j  (periodic).  At J = h = 1 the continuum limit is the c = 1/2 Ising CFT
(a free Majorana field theory), i.e. the simplest interacting-looking spin model that is secretly a QFT.

(a) exact ground/first-excited energies on the quaternion engine (Lanczos, matvec = Pauli strings applied by the
    Hamilton-product kernel of qsv.QuatSV, N <= 20), against the closed form E0 = -2/sin(pi/2N),
    E_odd = -2 cot(pi/2N)  (derived from the Majorana form, verified here);
(b) Jordan-Wigner: 2N Majorana generators of Cl(2N, 0); H = (i/4) c^T A c, ground covariance
    Gamma = -A (-A^2)^(-1/2), so the 2^N problem folds to a 2N x 2N real antisymmetric matrix;
(c) CFT data: c from the 1/N energy correction and from entanglement S(l) = (c/3) ln[(N/pi) sin(pi l/N)] + c1',
    scaling dimension x_sigma = 1/8 from the gap; area law away from criticality.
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
from qsv import QuatSV, cuda_sync  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)


# ------------------------------------------------------------------------------------------- quaternion engine part
def tfim_matvec_factory(N: int, J: float, h: float):
    sv = QuatSV(N, "fp64")

    def matvec(v: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(v)
        for j in range(N):
            sv.state = v.clone()
            sv.x(j)
            sv.x((j + 1) % N)
            out -= J * sv.state
            sv.state = v.clone()
            sv.z(j)
            out -= h * sv.state
        return out

    return matvec, sv


def lanczos(matvec, v0: torch.Tensor, m_max: int = 300, tol: float = 1e-12):
    """Lanczos with full re-orthogonalisation in the REAL inner product <a,b> = sum(a*b) (realified Hermitian H)."""
    V = []
    alphas, betas = [], []
    v = v0 / torch.sqrt(torch.sum(v0 * v0))
    w_prev = None
    beta = 0.0
    E_old = None
    for it in range(m_max):
        V.append(v)
        w = matvec(v)
        a = float(torch.sum(w * v))
        alphas.append(a)
        w = w - a * v - (beta * w_prev if w_prev is not None else 0.0)
        for u in V:  # full reorthogonalisation
            w = w - torch.sum(w * u) * u
        beta = float(torch.sqrt(torch.sum(w * w)))
        T = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
        ev, evec = np.linalg.eigh(T)
        E = ev[0]
        if (E_old is not None and abs(E - E_old) < tol and it > 10) or beta < 1e-13:
            break
        E_old = E
        betas.append(beta)
        w_prev = v
        v = w / beta
    T = np.diag(alphas) + np.diag(betas[: len(alphas) - 1], 1) + np.diag(betas[: len(alphas) - 1], -1)
    ev, evec = np.linalg.eigh(T)
    psi = sum(float(evec[k, 0]) * V[k] for k in range(len(V)))
    psi = psi / torch.sqrt(torch.sum(psi * psi))
    res = matvec(psi) - ev[0] * psi
    return float(ev[0]), psi, len(alphas), float(torch.sqrt(torch.sum(res * res)))


def parity_projected_start(N: int, parity: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    sv = QuatSV(N, "fp64")
    st = torch.randn(sv.state.shape, generator=g, dtype=torch.float64)
    st[..., 1] = 0.0  # H is real in the Z basis; a real start keeps the Krylov space real
    sv.state = st.to(sv.device)
    sv.project_pauli("Z" * N, sign=parity, renorm=True)
    return sv.state


def schmidt_entropy(state: torch.Tensor, N: int, l: int) -> float:
    s = state.to(torch.float64)
    psi = torch.complex(s[..., 0], s[..., 1]).reshape(2 ** l, 2 ** (N - l))
    sv = torch.linalg.svdvals(psi)
    p = (sv * sv).cpu().numpy()
    p = p[p > 1e-300]
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


# ------------------------------------------------------------------------------------------- Majorana / Clifford part
def majorana_A(N: int, J: float, h: float, parity: int = +1) -> np.ndarray:
    """H = (i/4) sum A_ab c_a c_b, c_{2j-1} = (prod_{k<j} Z_k) X_j, c_{2j} = (prod_{k<j} Z_k) Y_j  (0-based below).
    Z_j = -i c_{2j} c_{2j+1};  X_j X_{j+1} = -i c_{2j+1} c_{2j+2};  X_{N-1} X_0 = i P c_{2N-1} c_0."""
    A = np.zeros((2 * N, 2 * N))
    for j in range(N):
        A[2 * j, 2 * j + 1] += 2 * h
    for j in range(N - 1):
        A[2 * j + 1, 2 * j + 2] += 2 * J
    A[2 * N - 1, 0] += -2 * J * parity
    return A - A.T


def ground_covariance(A: np.ndarray) -> np.ndarray:
    M = -A @ A
    w, U = np.linalg.eigh(M)
    w = np.clip(w, 1e-300, None)
    return -A @ (U * (1.0 / np.sqrt(w))) @ U.T


def gaussian_energy(A: np.ndarray, G: np.ndarray) -> float:
    return float(0.25 * np.sum(A * G))


def block_entropy(G: np.ndarray, l: int) -> float:
    GB = G[: 2 * l, : 2 * l]
    nu = np.abs(np.linalg.eigvals(GB).imag)
    nu = np.sort(nu)[::2]  # each nu appears as +-i nu
    p = np.clip((1 + nu) / 2, 1e-300, 1.0)
    q = np.clip((1 - nu) / 2, 1e-300, 1.0)
    return float(np.sum(-p * np.log(p) - q * np.log(q)))


def majorana_check_small(N: int = 4) -> dict:
    """Explicit 2^N matrices: the JW Majoranas are a Cl(2N,0) basis and H built from A reproduces the spin H."""
    I2, X, Y, Z = (np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0]))

    def op(lst):
        out = np.array([[1.0 + 0j]])
        for m in lst:
            out = np.kron(out, m)
        return out

    c = []
    for j in range(N):
        pre = [Z] * j
        post = [I2] * (N - j - 1)
        c.append(op(pre + [X] + post))
        c.append(op(pre + [Y] + post))
    anti = max(np.abs(c[a] @ c[b] + c[b] @ c[a] - 2 * (a == b) * np.eye(2 ** N)).max()
               for a in range(2 * N) for b in range(2 * N))
    J, h = 1.0, 0.7
    Hs = sum(-J * op([I2] * j + [X, X] + [I2] * (N - j - 2)) for j in range(N - 1))
    Hs = Hs - J * op([X] + [I2] * (N - 2) + [X]) - h * sum(op([I2] * j + [Z] + [I2] * (N - j - 1)) for j in range(N))
    P = op([Z] * N)
    res = {}
    for par in (+1, -1):
        A = majorana_A(N, J, h, par)
        Hf = sum(0.25j * A[a, b] * c[a] @ c[b] for a in range(2 * N) for b in range(2 * N))
        proj = (np.eye(2 ** N) + par * P) / 2
        res[f"sector{par:+d}_|P(Hspin-Hfermion)P|max"] = float(np.abs(proj @ (Hs - Hf) @ proj).max())
    res["Cl(2N) anticommutator residual"] = float(anti)
    return res


def main():
    t0 = time.time()
    out = {"majorana_dictionary_N4": majorana_check_small(4)}
    print("JW/Cl(2N) check:", out["majorana_dictionary_N4"], flush=True)

    # (a) quaternion-engine Lanczos at criticality
    rows = []
    for N in (4, 6, 8, 10, 12, 14, 16, 18, 20):
        matvec, _ = tfim_matvec_factory(N, 1.0, 1.0)
        ts = time.time()
        E0, psi0, it0, r0 = lanczos(matvec, parity_projected_start(N, +1, 11 + N))
        E1, _, it1, r1 = lanczos(matvec, parity_projected_start(N, -1, 99 + N))
        cuda_sync()
        dt = time.time() - ts
        ex0 = -2.0 / math.sin(math.pi / (2 * N))
        ex1 = -2.0 / math.tan(math.pi / (2 * N))
        A = majorana_A(N, 1.0, 1.0, +1)
        G = ground_covariance(A)
        Ef = gaussian_energy(A, G)
        ent_q = [schmidt_entropy(psi0, N, l) for l in range(1, N // 2 + 1)]
        ent_f = [block_entropy(G, l) for l in range(1, N // 2 + 1)]
        row = {"N": N, "E0_quat": E0, "E0_exact": ex0, "E0_majorana": Ef, "E_odd_quat": E1, "E_odd_exact": ex1,
               "dE0": abs(E0 - ex0), "dE1": abs(E1 - ex1), "lanczos_iters": [it0, it1], "residual_norm": [r0, r1],
               "gap_quat": E1 - E0, "x_sigma_est": (E1 - E0) * N / (2 * math.pi * 2.0),
               "S_quat": ent_q, "S_majorana": ent_f,
               "max|S_quat-S_majorana|": float(np.max(np.abs(np.array(ent_q) - np.array(ent_f)))), "seconds": dt}
        rows.append(row)
        print(f"N={N:2d} E0={E0:.12f} exact={ex0:.12f} |d|={row['dE0']:.1e} Eodd|d|={row['dE1']:.1e} "
              f"x_sigma={row['x_sigma_est']:.5f} max|dS|={row['max|S_quat-S_majorana|']:.1e} it={it0},{it1} {dt:.1f}s",
              flush=True)
    out["quaternion_engine"] = rows

    # finite-size fit E0(N)/N = e_inf - pi c v / (6 N^2) + O(N^-4) using exact quaternion-engine energies
    Ns = np.array([r["N"] for r in rows if r["N"] >= 8], dtype=float)
    E = np.array([r["E0_quat"] for r in rows if r["N"] >= 8])
    Xd = np.stack([Ns, 1 / Ns, 1 / Ns ** 3], axis=1)
    coef, *_ = np.linalg.lstsq(Xd, E, rcond=None)
    out["fss_fit"] = {"e_inf": coef[0], "e_inf_exact": -4 / math.pi, "c_from_1/N": -coef[1] * 6 / (math.pi * 2.0)}
    print("finite-size fit:", out["fss_fit"], flush=True)

    # (b) large-N Majorana/Clifford folding: entanglement scaling, c from S(l)
    big = {}
    for N in (256, 1024, 2048):
        ts = time.time()
        A = majorana_A(N, 1.0, 1.0, +1)
        G = ground_covariance(A)
        Ef = gaussian_energy(A, G)
        ls = np.unique(np.round(np.geomspace(1, N // 2, 40)).astype(int))
        S = np.array([block_entropy(G, int(l)) for l in ls])
        xs = np.log((N / math.pi) * np.sin(math.pi * ls / N))
        sel = ls >= 8
        slope, icpt = np.polyfit(xs[sel], S[sel], 1)
        big[N] = {"E0": Ef, "E0_exact": -2 / math.sin(math.pi / (2 * N)), "l": ls.tolist(), "S": S.tolist(),
                  "c_fit": 3 * slope, "c1prime": icpt, "seconds": time.time() - ts,
                  "majorana_dim": 2 * N, "hilbert_log2_dim": N}
        print(f"Majorana N={N}: E0 err={abs(Ef - big[N]['E0_exact']):.1e}  c_fit={3 * slope:.5f}  {time.time() - ts:.1f}s",
              flush=True)
    out["majorana_large_N"] = big

    # (c) off-critical area law
    off = {}
    N = 1024
    for h in (0.5, 0.9, 1.0, 1.1, 2.0):
        A = majorana_A(N, 1.0, h, +1)
        G = ground_covariance(A)
        ls = np.unique(np.round(np.geomspace(1, N // 2, 30)).astype(int))
        off[h] = {"l": ls.tolist(), "S": [block_entropy(G, int(l)) for l in ls]}
    out["majorana_off_critical_N1024"] = off
    out["runtime_s"] = time.time() - t0
    with open(OUT / "q3_ising.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"done in {out['runtime_s']:.1f}s")


if __name__ == "__main__":
    main()
