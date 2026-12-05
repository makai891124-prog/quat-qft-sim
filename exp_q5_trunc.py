"""Q5 - 'Self cross-product' (mean-field) and bond-dimension truncation: when does suppressing entanglement still
reproduce the quantum dynamics?

Mean field = product-state ansatz.  For pure quaternions b, s:  b s - s b = 2 b x s, so the Heisenberg equation
dsigma/dt = 2 B x sigma for H = B . sigma becomes ds/dt = b s - s b, integrated EXACTLY by s -> e^{b dt} s e^{-b dt}.
With B depending on the neighbours' s (self-consistent field) this is the nonlinear 'self cross-product' flow; it
carries zero entanglement by construction.

A  1D mixed-field Ising chain H = J sum Z Z + hx sum X + hz sum Z (chaotic, coordination 2): mean field vs exact
   (quaternion engine, 2nd-order Trotter, certified against scipy expm_multiply at n = 12)
B  fully connected H = -(J/n)(sum Z)^2 - h sum X (coordination n-1): exact in the n+1 dim Dicke space
   (certified against the quaternion engine at n = 10), mean-field error vs n -> classical limit
C  MPS with bond dimension chi (entanglement cap ln chi): fidelity vs chi for the quench and for random circuits
D  long run of the folded (mean-field) model: |s| = 1 and energy conservation over 10^5 steps, n = 4096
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
from scipy.linalg import expm
from scipy.sparse import csr_matrix, identity, kron as skron
from scipy.sparse.linalg import expm_multiply

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qsv import QuatSV  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

J, HX, HZ = 1.0, 1.05, 0.5  # Banuls-Cirac-Hastings chaotic point


# ------------------------------------------------------------------------------- quaternion helpers (numpy)
def qmul(p, q):
    w1, x1, y1, z1 = np.moveaxis(p, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(q, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)


def qexp_pure(v):
    """exp of pure quaternion v (..., 3)."""
    th = np.linalg.norm(v, axis=-1, keepdims=True)
    s = np.where(th > 0, np.sin(th) / np.where(th > 0, th, 1), 1.0)
    return np.concatenate([np.cos(th), s * v], axis=-1)


def rotate(s, B, dt):
    """s (...,3) -> e^{B dt} s e^{-B dt}  (solves ds/dt = B s - s B = 2 B x s exactly for constant B)."""
    q = qexp_pure(B * dt)
    qc = q * np.array([1, -1, -1, -1])
    S = np.concatenate([np.zeros(s.shape[:-1] + (1,)), s], axis=-1)
    return qmul(qmul(q, S), qc)[..., 1:]


def check_cross_identity(rng):
    b, s = rng.normal(size=(2, 1000, 3))
    B = np.concatenate([np.zeros((1000, 1)), b], -1)
    S = np.concatenate([np.zeros((1000, 1)), s], -1)
    comm = qmul(B, S) - qmul(S, B)
    return float(np.abs(comm[:, 1:] - 2 * np.cross(b, s)).max()), float(np.abs(comm[:, 0]).max())


# ------------------------------------------------------------------------------- A: 1D chain
def mf_chain_step(s, dt, n_open=True):
    """Strang splitting: half X+Z field rotation, full ZZ rotation (about z, exact), half field rotation."""
    Bf = np.array([HX, 0.0, HZ])
    s = rotate(s, np.broadcast_to(Bf, s.shape), dt / 2)
    zn = np.zeros(len(s))
    zn[1:] += s[:-1, 2]
    zn[:-1] += s[1:, 2]
    Bzz = np.zeros_like(s)
    Bzz[:, 2] = J * zn
    s = rotate(s, Bzz, dt)
    s = rotate(s, np.broadcast_to(Bf, s.shape), dt / 2)
    return s


def mf_chain_energy(s):
    return float(J * np.sum(s[:-1, 2] * s[1:, 2]) + HX * s[:, 0].sum() + HZ * s[:, 2].sum())


def engine_chain_step(sv: QuatSV, n, dt):
    for q in range(n):
        sv.rx(q, HX * dt)          # exp(-i hx X dt/2) = U(x-axis, hx dt)
    for q in range(n - 1):
        th = J * dt
        sv.rz(q, 2 * th)
        sv.rz(q + 1, 2 * th)
        sv.cphase(q, q + 1, -4 * th)   # exp(-i J dt Z_q Z_q+1) up to a global phase
    for q in range(n):
        sv.rz(q, 2 * HZ * dt)
    for q in range(n):
        sv.rx(q, HX * dt)


def sparse_chain_H(n):
    X = csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    Z = csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
    I = identity(2, dtype=complex, format="csr")

    def site(op, j):
        out = None
        for k in range(n):
            m = op if k == j else I
            out = m if out is None else skron(out, m, format="csr")
        return out

    H = sum(J * (site(Z, j) @ site(Z, j + 1)) for j in range(n - 1))
    H = H + sum(HX * site(X, j) + HZ * site(Z, j) for j in range(n))
    return H.tocsr()


def mags_engine(sv: QuatSV, n):
    mx = np.mean([sv.expect_pauli("I" * j + "X" + "I" * (n - j - 1)) for j in range(n)])
    mz = np.mean([sv.expect_pauli("I" * j + "Z" + "I" * (n - j - 1)) for j in range(n)])
    return float(mx), float(mz)


def half_entropy(sv: QuatSV, n):
    st = sv.state.to(torch.float64)
    psi = torch.complex(st[..., 0], st[..., 1]).reshape(2 ** (n // 2), -1)
    s = torch.linalg.svdvals(psi) ** 2
    s = s[s > 1e-300]
    return float(-(s * torch.log(s)).sum())


def sec_a() -> dict:
    out = {}
    # certification of the engine Trotter circuit at n = 12
    n, dt, T = 12, 0.01, 10.0
    H = sparse_chain_H(n)
    psi0 = np.zeros(2 ** n, dtype=complex)
    psi0[0] = 1.0
    sv = QuatSV(n, "fp64")
    worst = 0.0
    ts = np.arange(0, T + 1e-9, 1.0)
    ref = expm_multiply(-1j * H, psi0, start=0, stop=T, num=len(ts), endpoint=True)
    step = 0
    for k, t in enumerate(ts):
        while step * dt < t - 1e-9:
            engine_chain_step(sv, n, dt)
            step += 1
        worst = max(worst, 1 - sv.fidelity_with(ref[k]))
    out["engine_vs_expm_n12"] = {"dt": dt, "T": T, "max_infidelity": worst}
    print("A cert:", out["engine_vs_expm_n12"], flush=True)
    # mean field vs exact, n = 20
    n, dt, T = 20, 0.01, 10.0
    sv = QuatSV(n, "fp64")
    s = np.tile([0.0, 0.0, 1.0], (n, 1))
    rec = []
    t0 = time.time()
    for k in range(int(round(T / dt)) + 1):
        if k % 20 == 0:
            mx, mz = mags_engine(sv, n)
            rec.append({"t": k * dt, "mx_exact": mx, "mz_exact": mz, "S_half_exact": half_entropy(sv, n),
                        "mx_mf": float(s[:, 0].mean()), "mz_mf": float(s[:, 2].mean()),
                        "E_mf": mf_chain_energy(s)})
        engine_chain_step(sv, n, dt)
        s = mf_chain_step(s, dt)
    out["chain_n20"] = {"n": n, "dt": dt, "series": rec, "seconds": time.time() - t0,
                        "E_exact_const": float(HZ * n + J * (n - 1))}
    err = [abs(r["mz_exact"] - r["mz_mf"]) for r in rec]
    out["chain_n20"]["first_t_err>0.1"] = next((r["t"] for r, e in zip(rec, err) if e > 0.1), None)
    print("A chain: first t with |dmz|>0.1:", out["chain_n20"]["first_t_err>0.1"],
          " S_half(T)=", rec[-1]["S_half_exact"], flush=True)
    return out


# ------------------------------------------------------------------------------- B: fully connected
def dicke_split_isometry(n: int, m: int) -> np.ndarray:
    """Embed K_(n+m) into K_n tensor K_m in normalized Dicke bases (small-system check)."""
    if n < 0 or m < 0:
        raise ValueError("Dicke block sizes must be nonnegative")
    embedding = np.zeros(((n + 1) * (m + 1), n + m + 1))
    for a in range(n + 1):
        for b in range(m + 1):
            embedding[a * (m + 1) + b, a + b] = math.sqrt(
                math.comb(n, a) * math.comb(m, b) / math.comb(n + m, a + b))
    return embedding


def dicke_ops(n):
    j = n / 2
    m = np.arange(j, -j - 1, -1)  # |j, m>, m = j ... -j  (index 0 = all up = |0...0>)
    Jz = np.diag(m)
    jp = np.zeros((n + 1, n + 1))
    for k in range(1, n + 1):
        mm = m[k]
        jp[k - 1, k] = math.sqrt(j * (j + 1) - mm * (mm + 1))
    Jx = (jp + jp.T) / 2
    return Jz, Jx


def fc_H_dicke(n, Jc, h):
    Jz, Jx = dicke_ops(n)
    return -(Jc / n) * (2 * Jz) @ (2 * Jz) - h * 2 * Jx, Jz, Jx


def mf_fc(s, n, Jc, h, dt, steps, every):
    out = []
    for k in range(steps + 1):
        if k % every == 0:
            out.append(float(s[2]))
        Bz = -(2 * Jc / n) * (n - 1) * s[2]
        s = rotate(s[None], np.array([[-h, 0, 0]]), dt / 2)[0]
        s = rotate(s[None], np.array([[0, 0, Bz]]), dt)[0]
        s = rotate(s[None], np.array([[-h, 0, 0]]), dt / 2)[0]
    return np.array(out)


def sec_b() -> dict:
    out = {}
    Jc, h = 1.0, 0.5
    # certification Dicke vs quaternion engine (all-to-all ZZ gates), n = 10
    n, dt, T = 10, 0.005, 4.0
    Hd, Jz, Jx = fc_H_dicke(n, Jc, h)
    psi = np.zeros(n + 1, dtype=complex)
    psi[0] = 1
    sv = QuatSV(n, "fp64")
    worst = 0.0
    steps = int(round(T / dt))
    U = expm(-1j * Hd * dt)
    for k in range(steps):
        for q in range(n):
            sv.rx(q, -h * dt)                      # exp(+i h X dt/2)
        th = -(Jc / n) * 2 * dt                    # exp(-i (-(J/n) 2 Z_a Z_b) dt) for each pair a<b
        for a in range(n):
            for b in range(a + 1, n):
                sv.rz(a, 2 * th)
                sv.rz(b, 2 * th)
                sv.cphase(a, b, -4 * th)
        for q in range(n):
            sv.rx(q, -h * dt)
        psi = U @ psi
        if (k + 1) % 100 == 0:
            mz_e = np.mean([sv.expect_pauli("I" * j + "Z" + "I" * (n - j - 1)) for j in range(n)])
            mz_d = float(np.real(psi.conj() @ (2 * Jz / n) @ psi))
            worst = max(worst, abs(mz_e - mz_d))
    out["dicke_vs_engine_n10"] = {"dt": dt, "T": T, "max|dmz|": worst}
    print("B cert:", out["dicke_vs_engine_n10"], flush=True)
    # mean-field error vs n.  Exact side: exact diagonalisation in the Dicke space (no time step).
    # Mean-field side: Strang splitting; dt = 1e-4 keeps its O(dt^2) error (~5e-4 at dt = 0.01) below the
    # physical 1/n error up to n = 4096; the dt = 0.01 error is stored as well to document that floor.
    T, dt, dt_coarse = 10.0, 1e-4, 0.01
    times = np.arange(0, T + 1e-9, 0.1)
    rows = []
    for n in (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        Hd, Jz, Jx = fc_H_dicke(n, Jc, h)
        w, V = np.linalg.eigh(Hd)
        psi0 = np.zeros(n + 1)
        psi0[0] = 1
        c0 = V.T @ psi0
        mz = []
        for t in times:
            psi = V @ (np.exp(-1j * w * t) * c0)
            mz.append(float(np.real(psi.conj() @ (2 * np.diag(Jz) * psi)) / n))
        mf = mf_fc(np.array([0.0, 0.0, 1.0]), n, Jc, h, dt, int(round(T / dt)), int(round(0.1 / dt)))
        mf_c = mf_fc(np.array([0.0, 0.0, 1.0]), n, Jc, h, dt_coarse, int(round(T / dt_coarse)), int(round(0.1 / dt_coarse)))
        err = np.abs(np.array(mz) - mf)
        err_c = np.abs(np.array(mz) - mf_c)
        rows.append({"n": n, "dicke_dim": n + 1, "max_err_t<=2": float(err[times <= 2].max()),
                     "max_err_t<=10": float(err.max()), "max_err_t<=2 (mf dt=0.01)": float(err_c[times <= 2].max()),
                     "mz_exact": mz, "mz_mf": mf.tolist()})
        print(f"B n={n}: max|dmz| t<=2 {rows[-1]['max_err_t<=2']:.2e}  t<=10 {rows[-1]['max_err_t<=10']:.2e}"
              f"  (mf dt=0.01: t<=2 {rows[-1]['max_err_t<=2 (mf dt=0.01)']:.2e})", flush=True)
    out["fc_series"] = {"J": Jc, "h": h, "dt_mf": dt, "times": times.tolist(), "rows": rows}
    ns = np.array([r["n"] for r in rows], float)
    e2 = np.array([r["max_err_t<=2"] for r in rows])
    e10 = np.array([r["max_err_t<=10"] for r in rows])
    out["fc_series"]["fit_exponent_err_t<=2_vs_n"] = float(np.polyfit(np.log(ns), np.log(e2), 1)[0])
    out["fc_series"]["fit_exponent_err_t<=10_vs_n"] = float(np.polyfit(np.log(ns), np.log(e10), 1)[0])
    big = ns >= 64
    out["fc_series"]["fit_exponent_err_t<=2_vs_n (n>=64)"] = float(np.polyfit(np.log(ns[big]), np.log(e2[big]), 1)[0])
    return out


# ------------------------------------------------------------------------------- C: MPS
class MPS:
    def __init__(self, n, chi):
        self.n, self.chi = n, chi
        self.A = [np.zeros((1, 2, 1), dtype=complex) for _ in range(n)]
        for a in self.A:
            a[0, 0, 0] = 1
        self.center = 0
        self.log_fid = 0.0
        self.discarded = 0.0

    def move_center(self, j):
        while self.center < j:
            c = self.center
            l, d, r = self.A[c].shape
            Q, R = np.linalg.qr(self.A[c].reshape(l * d, r))
            self.A[c] = Q.reshape(l, d, -1)
            self.A[c + 1] = np.einsum("ab,bdc->adc", R, self.A[c + 1])
            self.center += 1
        while self.center > j:
            c = self.center
            l, d, r = self.A[c].shape
            Q, R = np.linalg.qr(self.A[c].reshape(l, d * r).T)
            self.A[c] = Q.T.reshape(-1, d, r)
            self.A[c - 1] = np.einsum("adb,cb->adc", self.A[c - 1], R)
            self.center -= 1

    def apply1(self, j, U):
        self.A[j] = np.einsum("ed,adb->aeb", U, self.A[j])

    def apply2(self, j, U4):
        self.move_center(j)
        a, b = self.A[j], self.A[j + 1]
        th = np.einsum("adb,bec->adec", a, b)
        l, _, _, r = th.shape
        th = np.einsum("xyde,adec->axyc", U4.reshape(2, 2, 2, 2), th).reshape(l * 2, 2 * r)
        Uu, S, Vh = np.linalg.svd(th, full_matrices=False)
        keep = min(self.chi, int(np.sum(S > 1e-14 * S[0])))
        tot = float(np.sum(S ** 2))
        kept = float(np.sum(S[:keep] ** 2))
        self.discarded += tot - kept
        self.log_fid += math.log(max(kept / tot, 1e-300))
        S = S[:keep] / math.sqrt(kept)
        self.A[j] = Uu[:, :keep].reshape(l, 2, keep)
        self.A[j + 1] = (S[:, None] * Vh[:keep]).reshape(keep, 2, r)
        self.center = j + 1

    def to_vector(self):
        v = self.A[0].reshape(2, -1)
        for a in self.A[1:]:
            v = np.einsum("pb,bdc->pdc", v, a).reshape(-1, a.shape[2])
        return v.reshape(-1)


def su2_np(u):
    w, x, y, z = u
    return np.array([[w - 1j * z, -1j * x - y], [-1j * x + y, w + 1j * z]])


CZ4 = np.diag([1, 1, 1, -1]).astype(complex)


def zz4(theta):
    return np.diag(np.exp(-1j * theta * np.array([1, -1, -1, 1])))


def rx2(theta):  # exp(-i theta X /2)
    return np.array([[math.cos(theta / 2), -1j * math.sin(theta / 2)], [-1j * math.sin(theta / 2), math.cos(theta / 2)]])


def rz2(theta):
    return np.diag([np.exp(-1j * theta / 2), np.exp(1j * theta / 2)])


def sec_c(rng) -> dict:
    out = {}
    n = 20
    # (i) quench of the chaotic chain, Trotter dt = 0.05: identical circuits in engine and MPS
    dt, steps = 0.05, 200
    chis = (2, 4, 8, 16, 32, 64, 128, 256)
    sv = QuatSV(n, "fp64")
    mps = {c: MPS(n, c) for c in chis}
    rec = []
    Rx, Rz, ZZ = rx2(HX * dt), rz2(2 * HZ * dt), zz4(J * dt)
    t0 = time.time()
    for k in range(1, steps + 1):
        engine_chain_step(sv, n, dt)
        for m in mps.values():
            for q in range(n):
                m.apply1(q, Rx)
            for q in range(n - 1):
                m.apply2(q, ZZ)
            for q in range(n):
                m.apply1(q, Rz)
            for q in range(n):
                m.apply1(q, Rx)
        if k % 10 == 0:
            row = {"t": k * dt, "S_half_exact": half_entropy(sv, n)}
            for c, m in mps.items():
                row[f"F_chi{c}"] = sv.fidelity_with(m.to_vector())
                row[f"Fest_chi{c}"] = math.exp(m.log_fid)
            rec.append(row)
            print(f"C quench t={k * dt:.1f} S={row['S_half_exact']:.3f} " +
                  " ".join(f"{c}:{row[f'F_chi{c}']:.4f}" for c in chis), flush=True)
    out["quench_n20"] = {"dt": dt, "series": rec, "seconds": time.time() - t0}
    # (ii) random circuit (Haar unit quaternions + CZ brickwork), depth 40
    depth = 40
    sv = QuatSV(n, "fp64")
    chis = (4, 16, 64, 128, 256, 512)
    mps = {c: MPS(n, c) for c in chis}
    rec = []
    n2q = 0
    for d in range(depth):
        qs = rng.normal(size=(n, 4))
        qs /= np.linalg.norm(qs, axis=1, keepdims=True)
        for j in range(n):
            sv.apply(j, qs[j])
            U = su2_np(qs[j])
            for m in mps.values():
                m.apply1(j, U)
        for j in range(d % 2, n - 1, 2):
            sv.cz(j, j + 1)
            n2q += 1
            for m in mps.values():
                m.apply2(j, CZ4)
        if (d + 1) % 4 == 0:
            row = {"depth": d + 1, "two_qubit_gates": n2q, "S_half_exact": half_entropy(sv, n)}
            for c, m in mps.items():
                F = sv.fidelity_with(m.to_vector())
                row[f"F_chi{c}"] = F
                row[f"per_gate_fid_chi{c}"] = F ** (1 / n2q) if F > 0 else 0.0
            rec.append(row)
            print(f"C rcs depth={d + 1} S={row['S_half_exact']:.3f} " +
                  " ".join(f"{c}:{row[f'F_chi{c}']:.4f}" for c in chis), flush=True)
    out["rcs_n20"] = {"series": rec}
    return out


# ------------------------------------------------------------------------------- D: long run of folded model
def sec_d() -> dict:
    n, dt, steps = 4096, 0.01, 100000
    rng = np.random.default_rng(5)
    s = rng.normal(size=(n, 3))
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    E0 = mf_chain_energy(s)
    t0 = time.time()
    drift = []
    for k in range(1, steps + 1):
        s = mf_chain_step(s, dt)
        if k % 10000 == 0:
            drift.append({"step": k, "max||s|-1|": float(np.abs(np.linalg.norm(s, axis=1) - 1).max()),
                          "|E-E0|/n": abs(mf_chain_energy(s) - E0) / n})
    return {"n": n, "dt": dt, "steps": steps, "seconds": time.time() - t0, "E0/n": E0 / n, "checks": drift}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", default="ABCD",
                    help="subset of ABCD to (re)compute; other sections are kept from results/q5_trunc.json. "
                         "Only C consumes the shared PRNG, after the cross-product check, so a subset run "
                         "reproduces the same numbers as a full run.")
    args = ap.parse_args()
    secs = set(args.sections.upper())
    path = OUT / "q5_trunc.json"
    out = {}
    if secs != set("ABCD") and path.exists():
        with open(path, encoding="utf-8") as f:
            out = json.load(f)
    t0 = time.time()
    rng = np.random.default_rng(424242)
    out["cross_product_identity"] = dict(zip(["max|bs-sb-2bxs|", "max|scalar part|"], check_cross_identity(rng)))
    print(out["cross_product_identity"], flush=True)
    timing = out.setdefault("section_seconds", {})
    for key, name, fn in (("A", "A_chain", sec_a), ("B", "B_fully_connected", sec_b),
                          ("C", "C_mps", lambda: sec_c(rng)), ("D", "D_long_run", sec_d)):
        if key in secs:
            ts = time.time()
            out[name] = fn()
            timing[key] = time.time() - ts
    if "D" in secs:
        print("D:", out["D_long_run"]["checks"][-1], out["D_long_run"]["seconds"], flush=True)
    if secs == set("ABCD"):
        out["runtime_s"] = time.time() - t0
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"done {time.time() - t0:.1f}s (sections {''.join(sorted(secs))})")


if __name__ == "__main__":
    main()
