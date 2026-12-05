"""Q6 - Emergence of classical behaviour from closed, noiseless quaternion/complex unitary dynamics.

A  kicked top  U = exp(-i k Jz^2/(2j)) exp(-i p Jy), p = pi/2: quantum <J>/j vs the classical map; Ehrenfest time
   ~ ln j (chaotic) vs power law (regular); spin-j Dicke dynamics certified against the n = 2j qubit quaternion engine
B  decoherence without injected noise: system qubit + N_E environment qubits, H = sum_k g_k Z_S Z_k, everything is one
   pure state evolved exactly; pointer basis (predictability sieve), purity, quantum-Darwinism plateau of I(S:F)
C  free Dirac wave packet in M2(H) (left action of quaternion gammas, complex unit = right multiplication by i):
   centre-of-mass motion -> classical v = p/E; Zitterbewegung amplitude ~ 1/m disappears in the heavy/classical limit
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
from scipy.linalg import eigh_tridiagonal
from scipy.special import gammaln

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qmat  # noqa: E402
from qsv import QuatSV  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
P_KICK = math.pi / 2


# =============================================================================================== A kicked top
class SpinJ:
    def __init__(self, twoj: int):
        self.twoj = twoj
        self.j = twoj / 2
        self.m = self.j - np.arange(twoj + 1)  # index 0 = m = j
        k = np.arange(1, twoj + 1)
        mm = self.m[k]
        off = np.sqrt(self.j * (self.j + 1) - mm * (mm + 1)) / 2  # <m+1|Jx|m>
        self.off = off
        lam, V = eigh_tridiagonal(np.zeros(twoj + 1), off)
        ph = np.exp(-1j * (math.pi / 2) * self.m)
        # exp(-i p Jy) = e^{-i pi/2 Jz} exp(-i p Jx) e^{+i pi/2 Jz}
        self.Up = (ph[:, None] * (V * np.exp(-1j * P_KICK * lam)) @ V.T) * ph.conj()[None, :]

    def coherent(self, th, ph):
        jj = self.twoj
        r = np.arange(jj + 1)  # r = j - m (number of down spins)
        logc = 0.5 * (gammaln(jj + 1) - gammaln(r + 1) - gammaln(jj - r + 1)) + \
            (jj - r) * np.log(max(math.cos(th / 2), 1e-300)) + r * np.log(max(math.sin(th / 2), 1e-300))
        return np.exp(logc) * np.exp(-1j * self.m * ph)

    def kick(self, psi, k):
        psi = self.Up @ psi
        return np.exp(-1j * k * self.m ** 2 / (2 * self.j)) * psi

    def mean(self, psi):
        p = np.abs(psi) ** 2
        jz = float(np.sum(p * self.m))
        # index 0 is m = j, so J+ maps index i+1 -> i;  <J+> = <Jx> + i<Jy>
        jp = complex(np.sum(np.conj(psi[:-1]) * self.off * 2 * psi[1:]))
        return np.array([jp.real, jp.imag, jz]) / self.j

    def spread(self, psi):
        v = self.mean(psi)
        p = np.abs(psi) ** 2
        jz2 = float(np.sum(p * self.m ** 2)) / self.j ** 2
        return v, jz2 - v[2] ** 2


def classical_kick(v, k):
    x, y, z = v
    x1 = x * math.cos(P_KICK) + z * math.sin(P_KICK)
    z1 = -x * math.sin(P_KICK) + z * math.cos(P_KICK)
    y1 = y
    a = k * z1
    return np.array([x1 * math.cos(a) - y1 * math.sin(a), x1 * math.sin(a) + y1 * math.cos(a), z1])


def lyapunov(v0, k, n=20000, eps=1e-8):
    v = np.array(v0, float)
    rng = np.random.default_rng(1)
    d = rng.normal(size=3)
    d -= d.dot(v) * v
    d *= eps / np.linalg.norm(d)
    s = 0.0
    for _ in range(n):
        w = classical_kick(v + d, k)
        w /= np.linalg.norm(w)
        v = classical_kick(v, k)
        d = w - v
        nd = np.linalg.norm(d)
        s += math.log(nd / eps)
        d *= eps / nd
    return s / n


def bloch(th, ph):
    return np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])


def engine_kicked_top_check(twoj=12, k=3.0, th=1.0, ph=1.0, kicks=20):
    n = twoj
    j = n / 2
    sv = QuatSV(n, "fp64")
    for q in range(n):
        sv.ry(q, th)
        sv.rz(q, ph)
    S = SpinJ(twoj)
    psi = S.coherent(th, ph)
    worst = 0.0
    theta = k / (4 * j)
    for t in range(kicks):
        for q in range(n):
            sv.ry(q, P_KICK)
        for a in range(n):
            for b in range(a + 1, n):
                sv.rz(a, 2 * theta)
                sv.rz(b, 2 * theta)
                sv.cphase(a, b, -4 * theta)
        psi = S.kick(psi, k)
        vq = np.array([sum(sv.expect_pauli("I" * q + P + "I" * (n - q - 1)) for q in range(n)) / 2 / j for P in "XYZ"])
        worst = max(worst, float(np.abs(vq - S.mean(psi)).max()))
    return worst


def ehrenfest(S: SpinJ, k, th, ph, max_kicks, tol=0.1):
    psi = S.coherent(th, ph)
    v = bloch(th, ph)
    trace = []
    for t in range(1, max_kicks + 1):
        psi = S.kick(psi, k)
        v = classical_kick(v, k)
        d = float(np.linalg.norm(S.mean(psi) - v))
        trace.append(d)
        if d > tol:
            return t, trace
    return None, trace


def sec_a() -> dict:
    out = {"engine_vs_dicke_n12_max|d<J>/j|": engine_kicked_top_check()}
    print("A cert:", out, flush=True)
    S = SpinJ(64)
    out["coherent_state_mean_check"] = float(np.abs(S.mean(S.coherent(1.0, 1.0)) - bloch(1.0, 1.0)).max())
    cases = {"chaotic k=6": (6.0, 2.0, 0.5), "regular k=0.5": (0.5, 1.0, 1.0), "mixed k=3": (3.0, 0.3, 0.3)}
    twojs = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
    rows = {name: [] for name in cases}
    traj = {}
    for twoj in twojs:
        S = SpinJ(twoj)
        for name, (k, th, ph) in cases.items():
            tE, tr = ehrenfest(S, k, th, ph, max_kicks=3000)
            rows[name].append({"j": twoj / 2, "t_E": tE, "trace_first50": tr[:50]})
        if twoj in (32, 512, 4096):
            psi = S.coherent(2.0, 0.5)
            v = bloch(2.0, 0.5)
            zq, zc = [], []
            for t in range(40):
                zq.append(float(S.mean(psi)[2]))
                zc.append(float(v[2]))
                psi = S.kick(psi, 6.0)
                v = classical_kick(v, 6.0)
            traj[str(twoj / 2)] = {"z_quantum": zq, "z_classical": zc}
        print(f"A j={twoj / 2}: " + ", ".join(f"{n}: tE={rows[n][-1]['t_E']}" for n in cases), flush=True)
    res = {}
    for name, (k, th, ph) in cases.items():
        lam = lyapunov(bloch(th, ph), k)
        rr = rows[name]
        js = np.array([r["j"] for r in rr if r["t_E"]], float)
        tE = np.array([r["t_E"] for r in rr if r["t_E"]], float)
        fit_log = np.polyfit(np.log(js), tE, 1).tolist() if len(js) > 2 else None
        fit_pow = np.polyfit(np.log(js), np.log(tE), 1).tolist() if len(js) > 2 else None
        res[name] = {"k": k, "theta": th, "phi": ph, "classical_lyapunov_per_kick": lam, "rows": rr,
                     "fit t_E = a ln j + b": fit_log, "fit ln t_E = alpha ln j + c": fit_pow,
                     "1/lambda": 1 / lam if lam > 1e-3 else None, "1/(2 lambda)": 1 / (2 * lam) if lam > 1e-3 else None}
        print(f"A {name}: lambda={lam:.4f} tE={[r['t_E'] for r in rr]} fit_log={fit_log} fit_pow={fit_pow}",
              flush=True)
    out["ehrenfest"] = res
    out["trajectories_chaotic"] = traj
    return out


# =============================================================================================== B decoherence
def entropy_of(state: torch.Tensor, keep, n) -> float:
    """von Neumann entropy (nats) of the qubits in `keep` for a pure n-qubit state (complex tensor (2,)*n)."""
    rest = [q for q in range(n) if q not in keep]
    psi = state.permute(*keep, *rest).reshape(2 ** len(keep), -1)
    s = torch.linalg.svdvals(psi) ** 2
    s = s[s > 1e-15]
    return float(-(s * torch.log(s)).sum())


def zz_exact(sv: QuatSV, a, b, theta):
    sv.rz(a, 2 * theta)
    sv.rz(b, 2 * theta)
    sv.cphase(a, b, -4 * theta)


def sec_b() -> dict:
    out = {}
    NE = 14
    n = NE + 1
    rng = np.random.default_rng(77)
    g = rng.uniform(0.5, 1.5, NE)
    times = np.linspace(0, 3.0, 61)

    def evolve(prep_s, t):
        sv = QuatSV(n, "fp64")
        prep_s(sv)
        for k in range(NE):
            sv.h(k + 1)
        for k in range(NE):
            zz_exact(sv, 0, k + 1, g[k] * t)
        st = sv.state.to(torch.float64)
        return torch.complex(st[..., 0], st[..., 1])

    preps = {"|0> (pointer)": lambda sv: None, "|+>": lambda sv: sv.h(0),
             "|+i>": lambda sv: (sv.h(0), sv.s(0)), "cos(0.3)|0>+sin(0.3)|1>": lambda sv: sv.ry(0, 0.6)}
    pur = {}
    for name, prep in preps.items():
        vals = []
        for t in times:
            psi = evolve(prep, t)
            r = psi.reshape(2, -1)
            rho = r @ r.conj().T
            vals.append(float(torch.real(torch.trace(rho @ rho))))
        pur[name] = vals
    r_pred = [float(np.prod(np.cos(2 * g * t))) for t in times]
    psi_plus = [evolve(preps["|+>"], t).reshape(2, -1) for t in times]
    coh = [float(torch.abs(p[0] @ p[1].conj()).item()) * 2 for p in psi_plus]
    out["purity"] = {"times": times.tolist(), "purity": pur, "coherence_|+>": coh,
                     "r_pred_prod_cos(2 g t)": r_pred,
                     "max|coh - |r_pred||": float(np.max(np.abs(np.array(coh) - np.abs(r_pred))))}
    print("B coherence vs prod cos:", out["purity"]["max|coh - |r_pred||"], flush=True)
    # quantum Darwinism: I(S:F) vs fragment size at two times
    dar = {}
    for t in (0.15, 0.4, 2.0):
        psi = evolve(preps["|+>"], t).reshape((2,) * n)
        SS = entropy_of(psi, [0], n)
        rows = []
        for f in range(0, NE + 1):
            vals = []
            for rep in range(6 if 0 < f < NE else 1):
                F = sorted((rng.choice(NE, f, replace=False) + 1).tolist()) if f else []
                SF = entropy_of(psi, F, n) if f else 0.0
                SSF = entropy_of(psi, [0] + F, n)
                vals.append(SS + SF - SSF)
            rows.append({"f": f, "I_mean": float(np.mean(vals)), "I_min": float(np.min(vals)), "I_max": float(np.max(vals))})
        dar[t] = {"S_system": SS, "rows": rows, "r(t)": float(np.prod(np.cos(2 * g * t)))}
        print(f"B Darwinism t={t}: S_S={SS:.4f} I(f)= " + " ".join(f"{r['I_mean']:.3f}" for r in rows), flush=True)
    out["darwinism"] = dar
    out["g"] = g.tolist()
    return out


# =============================================================================================== C Dirac wave packet
def dirac_gammas():
    one = np.array([1.0, 0, 0, 0])
    e = [np.array([0, 1.0, 0, 0]), np.array([0, 0, 1.0, 0]), np.array([0, 0, 0, 1.0])]
    z = np.zeros(4)
    g0 = np.array([[one, z], [z, -one]])
    gk = [np.array([[z, ek], [ek, z]]) for ek in e]
    return g0, gk


def qm_left(M, psi):
    """(2,2,4) quaternion matrix acting on psi (..., 2, 4) from the left."""
    out = np.zeros_like(psi)
    for a in range(2):
        for b in range(2):
            out[..., a, :] += qmat.qmul(np.broadcast_to(M[a, b], psi[..., b, :].shape), psi[..., b, :])
    return out


def right_i(psi, c, s):
    """psi * (c + s i) componentwise (right multiplication by a complex number of the i-subfield)."""
    q = np.zeros(psi.shape[:-1] + (4,))
    q[..., 0] = c
    q[..., 1] = s
    return qmat.qmul(psi, q)


def to_complex(psi):
    """right-i complex coordinates: q = z1 + j z2,  z1 = w + x i, z2 = y - z i."""
    return psi[..., 0] + 1j * psi[..., 1], psi[..., 2] - 1j * psi[..., 3]


def sec_c() -> dict:
    g0, gk = dirac_gammas()
    a1 = np.zeros((2, 2, 4))
    for a in range(2):
        for b in range(2):
            for c in range(2):
                a1[a, b] += qmat.qmul(g0[a, c], gk[0][c, b])
    rng = np.random.default_rng(0)
    v = rng.normal(size=(7, 2, 4))
    checks = {"alpha1^2 - 1": float(np.abs(qm_left(a1, qm_left(a1, v)) - v).max()),
              "{alpha1, beta}": float(np.abs(qm_left(a1, qm_left(g0, v)) + qm_left(g0, qm_left(a1, v))).max()),
              "[alpha1, R_i]": float(np.abs(qm_left(a1, right_i(v, 0.0, 1.0)) - right_i(qm_left(a1, v), 0.0, 1.0)).max())}
    gram = []
    for mu, gm in enumerate([g0] + gk):
        for nu, gn in enumerate([g0] + gk):
            eta = (1 if mu == 0 else -1) if mu == nu else 0
            gram.append(float(np.abs(qm_left(gm, qm_left(gn, v)) + qm_left(gn, qm_left(gm, v)) - 2 * eta * v).max()))
    checks["max|{g_mu,g_nu} - 2 eta|"] = max(gram)
    print("C checks:", checks, flush=True)
    N, L = 16384, 3200.0
    x = (np.arange(N) - N // 2) * (L / N)
    p = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    p0, sp = 0.5, 0.02
    times = np.linspace(0, 12, 1201)
    res = {}
    for m in (0.25, 0.35, 0.5, 1.0, 2.0, 4.0, 8.0):
        H = a1[None] * p[:, None, None, None] + g0[None] * m
        E = np.sqrt(p ** 2 + m ** 2)
        env = np.exp(-((p - p0) ** 2) / (4 * sp ** 2))
        u = np.zeros((N, 2, 4))
        u[:, 0, 0] = env
        u_pos = 0.5 * (u + qm_left_batch(H, u) / E[:, None, None])
        w = env ** 2
        x_exact_mixed = np.array([np.sum(w * (m * p / E ** 2) * (t - np.sin(2 * E * t) / (2 * E))) / np.sum(w)
                                  for t in times])
        wp = w * 0.5 * (1 + m / E)
        v_pos_exact = float(np.sum(wp * p / E) / np.sum(wp))
        out = {}
        for label, u0 in (("mixed", u), ("positive-energy", u_pos)):
            Hu0 = qm_left_batch(H, u0) / E[:, None, None]
            xs = []
            for t in times:
                c, s = np.cos(E * t), np.sin(E * t)
                psi_p = u0 * c[:, None, None] - right_i(Hu0 * s[:, None, None], 0.0, 1.0)
                z1, z2 = to_complex(psi_p)
                dens = (np.abs(np.fft.ifft(z1, axis=0)) ** 2 + np.abs(np.fft.ifft(z2, axis=0)) ** 2).sum(axis=1)
                dens = np.fft.fftshift(dens)
                xs.append(float(np.sum(x * dens) / np.sum(dens)))
            xs = np.array(xs)
            E0 = math.sqrt(p0 ** 2 + m ** 2)
            A = np.vstack([np.ones_like(times), times, np.sin(2 * E0 * times), np.cos(2 * E0 * times)]).T
            coef, *_ = np.linalg.lstsq(A, xs, rcond=None)
            out[label] = {"drift_velocity_fit": float(coef[1]), "zb_amplitude_fit": float(math.hypot(coef[2], coef[3])),
                          "x_t": xs[::20].tolist()}
            if label == "mixed":
                out[label]["max|x_sim - x_exact|"] = float(np.abs(xs - x_exact_mixed).max())
            else:
                out[label]["max|x_sim - x0 - v t|"] = float(np.abs(xs - xs[0] - v_pos_exact * times).max())
                out[label]["v_exact_weighted"] = v_pos_exact
        E0 = math.sqrt(p0 ** 2 + m ** 2)
        res[str(m)] = {"m": m, "E0": E0, "classical v = p0/E0": p0 / E0,
                       "zb_pred m p0/(2 E0^3)": m * p0 / (2 * E0 ** 3),
                       "mixed drift pred (m/E0)(p0/E0)": (m / E0) * (p0 / E0), **out}
        print(f"C m={m}: v_pos={out['positive-energy']['drift_velocity_fit']:.6f} (p/E={p0 / E0:.6f}) "
              f"ZB mixed={out['mixed']['zb_amplitude_fit']:.5f} pred={m * p0 / (2 * E0 ** 3):.5f} "
              f"pos={out['positive-energy']['zb_amplitude_fit']:.1e} "
              f"exact-dev mixed={out['mixed']['max|x_sim - x_exact|']:.1e} pos={out['positive-energy']['max|x_sim - x0 - v t|']:.1e}",
              flush=True)
    return {"checks": checks, "p0": p0, "sigma_p": sp, "packets": res, "times_every20": times[::20].tolist()}


def qm_left_batch(H, psi):
    """H (N,2,2,4), psi (N,2,4)."""
    out = np.zeros_like(psi)
    for a in range(2):
        for b in range(2):
            out[:, a, :] += qmat.qmul(H[:, a, b, :], psi[:, b, :])
    return out


def main():
    t0 = time.time()
    out = {"A_kicked_top": sec_a(), "B_decoherence": sec_b(), "C_dirac_packet": sec_c()}
    out["runtime_s"] = time.time() - t0
    with open(OUT / "q6_emerge.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"done {out['runtime_s']:.1f}s")


if __name__ == "__main__":
    main()
