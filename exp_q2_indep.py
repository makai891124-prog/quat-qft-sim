"""Independent cross-check for Q2: SU(2) Wilson action with plain complex 2x2 matrices.

Shares no code with exp_q2_lgt.py (no quaternions, no Kennedy-Pendleton heat bath):
checkerboard multi-hit Metropolis in numpy on the CPU. Used to decide whether a
disagreement between exp_q2_lgt.py and a literature value is a simulation error.
Results are merged into results/q2_indep.json, keyed by (L, Nt, beta).

    python exp_q2_indep.py --L 6 --betas 1.88 2.2986       # symmetric 6^4
    python exp_q2_indep.py --L 6 --betas 2.1768
    python exp_q2_indep.py --L 8 --Nt 2 --betas 1.88       # finite-temperature 2 x 8^3
    python exp_q2_indep.py --L 8 --Nt 3 --betas 2.1768
    python exp_q2_indep.py --L 8 --Nt 4 --betas 2.2986
"""
import argparse
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIG = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=np.complex128)


def dag(M):
    return np.conj(np.swapaxes(M, -1, -2))


def su2_from_vec(a):
    """a[..., 4] unit real vector -> a0 I + i a.sigma."""
    return a[..., 0, None, None] * np.eye(2) + 1j * np.einsum("...k,kij->...ij", a[..., 1:], SIG)


def shift(X, mu, s):
    return np.roll(X, -s, axis=mu)


def staple(U, mu):
    A = np.zeros_like(U[mu])
    for nu in range(4):
        if nu == mu:
            continue
        A += shift(U[nu], mu, 1) @ dag(shift(U[mu], nu, 1)) @ dag(U[nu])
        Unm = shift(U[nu], nu, -1)
        A += dag(shift(Unm, mu, 1)) @ dag(shift(U[mu], nu, -1)) @ Unm
    return A


def plaquette(U):
    tot = 0.0
    for mu in range(4):
        for nu in range(mu + 1, 4):
            P = U[mu] @ shift(U[nu], mu, 1) @ dag(shift(U[mu], nu, 1)) @ dag(U[nu])
            tot += np.trace(P, axis1=-2, axis2=-1).real.mean() / 2
    return tot / 6


def run(L, beta, n_therm, n_meas, hits, eps, seed, Nt=None):
    rng = np.random.default_rng(seed)
    dims = (Nt or L, L, L, L)
    U = np.broadcast_to(np.eye(2, dtype=np.complex128), (4,) + dims + (2, 2)).copy()
    co = np.indices(dims)
    if dims[0] % 2 == 0:
        masks = [co.sum(0) % 2 == p for p in (0, 1)]
    else:  # odd periodic time extent: no two sites in a (spatial parity, time slice) set are neighbours
        sp = co[1:].sum(0) % 2
        masks = [(sp == p) & (co[0] == t) for p in (0, 1) for t in range(dims[0])]
    acc = tot = 0
    plaq = []
    t0 = time.time()
    for sweep in range(n_therm + n_meas):
        for mu in range(4):
            for m in masks:
                A = staple(U, mu)[m]
                Um = U[mu][m]
                for _ in range(hits):
                    v = rng.normal(size=(Um.shape[0], 3))
                    v *= eps / np.linalg.norm(v, axis=1, keepdims=True)
                    R = su2_from_vec(np.concatenate([np.sqrt(1 - eps * eps) * np.ones((len(v), 1)), v], 1))
                    Un = R @ Um
                    dS = beta / 2 * np.trace((Un - Um) @ A, axis1=-2, axis2=-1).real
                    ok = rng.random(len(dS)) < np.exp(np.minimum(dS, 0.0))
                    Um[ok] = Un[ok]
                    acc += int(ok.sum())
                    tot += len(ok)
                # re-unitarise (det = 1, U^dag U = 1) to stop rounding drift
                a0 = (Um[:, 0, 0] + Um[:, 1, 1]).real / 2
                av = np.stack([np.trace(Um @ s, axis1=-2, axis2=-1).imag / 2 for s in SIG], 1)
                a = np.concatenate([a0[:, None], av], 1)
                Um = su2_from_vec(a / np.linalg.norm(a, axis=1, keepdims=True))
                Umu = U[mu]
                Umu[m] = Um
        if sweep >= n_therm:
            plaq.append(plaquette(U))
    p = np.asarray(plaq)
    nb = 10
    b = p[: len(p) // nb * nb].reshape(nb, -1).mean(1)
    return {"L": L, "Nt": dims[0], "beta": beta, "n_therm": n_therm, "n_meas": n_meas, "hits": hits, "eps": eps, "seed": seed,
            "plaquette": float(p.mean()), "plaquette_err": float(b.std(ddof=1) / math.sqrt(nb)),
            "acceptance": acc / tot, "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=6)
    ap.add_argument("--Nt", type=int, default=None, help="temporal extent (default L, i.e. symmetric)")
    ap.add_argument("--betas", type=float, nargs="+", default=[1.88, 2.2986])
    ap.add_argument("--therm", type=int, default=300)
    ap.add_argument("--meas", type=int, default=1500)
    ap.add_argument("--hits", type=int, default=6)
    ap.add_argument("--eps", type=float, default=0.6)
    args = ap.parse_args()
    path = os.path.join(HERE, "results", "q2_indep.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            out = json.load(f)
    for i, b in enumerate(args.betas):
        r = run(args.L, b, args.therm, args.meas, args.hits, args.eps, seed=777 + i, Nt=args.Nt)
        print(json.dumps(r), flush=True)
        out = [o for o in out if (o["L"], o["Nt"], o["beta"]) != (r["L"], r["Nt"], r["beta"])] + [r]
    out.sort(key=lambda o: (o["beta"], o["Nt"], o["L"]))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
