"""Q2 - 4D SU(2) Wilson lattice gauge theory with unit-quaternion link variables (GPU, torch).

U_mu(x) in S^3 subset H is a unit quaternion; the dictionary U(q) = w I - i (x X + y Y + z Z) maps the Hamilton
product to the SU(2) matrix product (verified against complex matrices in ``cross_check_complex``).
Wilson action S = beta * sum_P (1 - Re U_P), Re U_P = (1/2) Tr U_P.

Algorithm (standard, all in quaternion arithmetic):
  * heat bath for every link: staple sum S_mu(x) = k V (k = |S|, V unit), X = U V is drawn from
    exp(beta k X_0) dHaar(X) with the Kennedy-Pendleton method, then U = X V^-1 = X conj(V)
  * overrelaxation U -> conj(V) conj(U) conj(V)  (keeps Re(U S) fixed, microcanonical)
  * checkerboard: all mu-links on one parity are independent and updated in parallel
The random numbers come from a seeded torch.Generator (part of the Markov-chain algorithm; nothing is added
to the field configuration besides the heat-bath moves themselves).
"""

from __future__ import annotations

import argparse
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
from quat_prims import quat_mul  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
CONJ = torch.tensor([1.0, -1.0, -1.0, -1.0])


def qc(q):
    return q * CONJ.to(q)


def sh(X, mu, step):
    """Field at x + step*mu (periodic)."""
    return torch.roll(X, shifts=-step, dims=mu)


class SU2Lattice:
    def __init__(self, L: int, beta: float, dtype=torch.float64, device="cuda", seed=0, hot=False):
        self.L, self.beta, self.dtype, self.device = L, beta, dtype, torch.device(device)
        self.g = torch.Generator(device=self.device)
        self.g.manual_seed(seed)
        shape = (4, L, L, L, L, 4)
        if hot:
            U = torch.randn(shape, generator=self.g, dtype=dtype, device=self.device)
            U = U / U.norm(dim=-1, keepdim=True)
        else:
            U = torch.zeros(shape, dtype=dtype, device=self.device)
            U[..., 0] = 1.0
        self.U = U
        ar = torch.arange(L, device=self.device)
        grid = torch.meshgrid(ar, ar, ar, ar, indexing="ij")
        self.parity = (sum(grid) % 2).to(torch.bool)

    # -------------------------------------------------------------------------- staples / plaquettes
    def staple(self, mu: int) -> torch.Tensor:
        U = self.U
        S = torch.zeros_like(U[mu])
        for nu in range(4):
            if nu == mu:
                continue
            Unu, Umu = U[nu], U[mu]
            # forward: U_nu(x+mu) U_mu(x+nu)^+ U_nu(x)^+
            a = quat_mul(quat_mul(sh(Unu, mu, 1), qc(sh(Umu, nu, 1))), qc(Unu))
            # backward: U_nu(x+mu-nu)^+ U_mu(x-nu)^+ U_nu(x-nu)
            Unu_m = sh(Unu, nu, -1)
            b = quat_mul(quat_mul(qc(sh(Unu_m, mu, 1)), qc(sh(Umu, nu, -1))), Unu_m)
            S = S + a + b
        return S

    def plaquette(self) -> float:
        U = self.U
        tot = 0.0
        for mu in range(4):
            for nu in range(mu + 1, 4):
                P = quat_mul(quat_mul(U[mu], sh(U[nu], mu, 1)), quat_mul(qc(sh(U[mu], nu, 1)), qc(U[nu])))
                tot += float(P[..., 0].mean())
        return tot / 6.0

    def wilson_loops(self, Rmax: int = 3, Tmax: int = 3) -> np.ndarray:
        """W[R-1, T-1] = < Re tr loop R x T >/1, averaged over all positions and all 12 ordered planes."""
        U = self.U
        W = np.zeros((Rmax, Tmax))
        cnt = 0
        for mu in range(4):
            for nu in range(4):
                if mu == nu:
                    continue
                # line products along mu of length r starting at x
                lines_mu = [U[mu]]
                for r in range(1, Rmax):
                    lines_mu.append(quat_mul(lines_mu[-1], sh(U[mu], mu, r)))
                lines_nu = [U[nu]]
                for t in range(1, Tmax):
                    lines_nu.append(quat_mul(lines_nu[-1], sh(U[nu], nu, t)))
                for R in range(1, Rmax + 1):
                    for T in range(1, Tmax + 1):
                        A = lines_mu[R - 1]                               # x -> x + R mu
                        B = sh(lines_nu[T - 1], mu, R)                     # x+R mu -> x + R mu + T nu
                        C = sh(lines_mu[R - 1], nu, T)                     # x+T nu -> x+T nu+R mu (to be conj)
                        D = lines_nu[T - 1]                                # x -> x+T nu (to be conj)
                        loop = quat_mul(quat_mul(A, B), quat_mul(qc(C), qc(D)))
                        W[R - 1, T - 1] += float(loop[..., 0].mean())
                cnt += 1
        return W / cnt

    # -------------------------------------------------------------------------- updates
    def _kp_sample_x0(self, a: torch.Tensor, use_hybrid: bool = False) -> torch.Tensor:
        """Kennedy-Pendleton: x0 with density ~ sqrt(1-x0^2) exp(a x0) (zero-staple safe; optional Creutz hybrid)."""
        x0 = torch.zeros_like(a)
        zero_mask = a <= 1e-12
        if zero_mask.any():
            nz = int(zero_mask.sum())
            g4 = torch.randn((nz, 4), generator=self.g, dtype=a.dtype, device=a.device)
            x0[zero_mask] = g4[:, 0] / g4.norm(dim=-1)
        todo = ~zero_mask
        for _ in range(10000):
            n = int(todo.sum())
            if n == 0:
                break
            aa = a[todo]
            idx = torch.nonzero(todo, as_tuple=False).reshape(-1)
            if use_hybrid:
                small = aa <= 1.5
                vals = torch.empty_like(aa)
                acc = torch.zeros_like(aa, dtype=torch.bool)
                if small.any():
                    aas = aa[small]
                    ns = int(small.sum())
                    u1 = torch.rand(ns, generator=self.g, dtype=a.dtype, device=a.device)
                    z = 1.0 + torch.log1p(u1 * torch.expm1(-2.0 * aas)) / aas
                    u2 = torch.rand(ns, generator=self.g, dtype=a.dtype, device=a.device)
                    vals[small] = z
                    acc[small] = u2 * u2 <= torch.clamp(1.0 - z * z, min=0.0)
                big = ~small
                if big.any():
                    aab = aa[big]
                    nb = int(big.sum())
                    r1 = 1.0 - torch.rand(nb, generator=self.g, dtype=a.dtype, device=a.device)
                    r2 = torch.rand(nb, generator=self.g, dtype=a.dtype, device=a.device)
                    r3 = 1.0 - torch.rand(nb, generator=self.g, dtype=a.dtype, device=a.device)
                    r4 = torch.rand(nb, generator=self.g, dtype=a.dtype, device=a.device)
                    lam2 = -(torch.log(r1) + torch.cos(2 * math.pi * r2) ** 2 * torch.log(r3)) / (2.0 * aab)
                    vals[big] = 1.0 - 2.0 * lam2
                    acc[big] = r4 * r4 <= 1.0 - lam2
            else:
                r1 = 1.0 - torch.rand(n, generator=self.g, dtype=a.dtype, device=a.device)
                r2 = torch.rand(n, generator=self.g, dtype=a.dtype, device=a.device)
                r3 = 1.0 - torch.rand(n, generator=self.g, dtype=a.dtype, device=a.device)
                r4 = torch.rand(n, generator=self.g, dtype=a.dtype, device=a.device)
                lam2 = -(torch.log(r1) + torch.cos(2 * math.pi * r2) ** 2 * torch.log(r3)) / (2.0 * aa)
                acc = r4 * r4 <= 1.0 - lam2
                vals = 1.0 - 2.0 * lam2
            sel = idx[acc]
            x0[sel] = vals[acc]
            todo[sel] = False
        else:
            raise RuntimeError("Kennedy-Pendleton did not converge")
        return x0

    def heatbath(self, mu: int, par: int, use_hybrid: bool = False) -> None:
        S = self.staple(mu)
        mask = self.parity == bool(par)
        Sm = S[mask]
        k = Sm.norm(dim=-1)
        id_q = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=Sm.dtype, device=Sm.device)
        V = torch.where((k > 1e-12).unsqueeze(-1), Sm / torch.clamp(k, min=1e-30).unsqueeze(-1), id_q)
        x0 = self._kp_sample_x0(self.beta * k, use_hybrid=use_hybrid)
        v = torch.randn(Sm.shape[:-1] + (3,), generator=self.g, dtype=Sm.dtype, device=Sm.device)
        v = v / torch.clamp(v.norm(dim=-1, keepdim=True), min=1e-30) * torch.sqrt(torch.clamp(1 - x0 * x0, min=0.0)).unsqueeze(-1)
        X = torch.cat([x0.unsqueeze(-1), v], dim=-1)
        Unew = quat_mul(X, qc(V))
        Unew = Unew / Unew.norm(dim=-1, keepdim=True)
        Umu = self.U[mu]
        Umu[mask] = Unew

    def overrelax(self, mu: int, par: int) -> None:
        S = self.staple(mu)
        mask = self.parity == bool(par)
        Sm = S[mask]
        k = Sm.norm(dim=-1, keepdim=True)
        Vc = qc(Sm / torch.clamp(k, min=1e-30))
        Unew = quat_mul(quat_mul(Vc, qc(self.U[mu][mask])), Vc)
        Unew = torch.where(k > 1e-12, Unew / Unew.norm(dim=-1, keepdim=True), self.U[mu][mask])
        Umu = self.U[mu]
        Umu[mask] = Unew

    def sweep(self, n_or: int = 3, use_hybrid: bool = False) -> None:
        for mu in range(4):
            for par in (0, 1):
                self.heatbath(mu, par, use_hybrid=use_hybrid)
        for _ in range(n_or):
            for mu in range(4):
                for par in (0, 1):
                    self.overrelax(mu, par)


def cross_check_complex(lat: SU2Lattice) -> float:
    """Recompute the average plaquette with complex 2x2 matrices U = w I - i(x X + y Y + z Z)."""
    U = lat.U.to(torch.float64)
    I = torch.eye(2, dtype=torch.complex128, device=U.device)
    X = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128, device=U.device)
    Y = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128, device=U.device)
    Z = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128, device=U.device)
    M = (U[..., 0, None, None] * I - 1j * (U[..., 1, None, None] * X + U[..., 2, None, None] * Y
                                           + U[..., 3, None, None] * Z))
    tot = 0.0
    for mu in range(4):
        for nu in range(mu + 1, 4):
            P = M[mu] @ sh(M[nu], mu, 1) @ sh(M[mu], nu, 1).conj().transpose(-1, -2) @ M[nu].conj().transpose(-1, -2)
            tot += float((P.diagonal(dim1=-2, dim2=-1).sum(-1).real / 2).mean())
    return tot / 6.0


def binned_error(x: np.ndarray, nbins: int = 10):
    x = np.asarray(x)
    m = len(x) // nbins
    b = x[: m * nbins].reshape(nbins, m).mean(axis=1)
    return float(x.mean()), float(b.std(ddof=1) / math.sqrt(nbins))


def strong_coupling_u(beta: float) -> float:
    from scipy.special import iv
    return float(iv(2, beta) / iv(1, beta))


def strong_series_4d(b: float) -> float:
    """Denbleyker et al. PRD 78 054503 (2008) Table I: <P> = b/4 - b^3/96 + 7 b^5/1536 - 31 b^7/23040."""
    return b / 4 - b ** 3 / 96 + 7 * b ** 5 / 1536 - 31 * b ** 7 / 23040


def weak_series(b: float) -> float:
    """Fingberg-Heller-Karsch NPB 392 (1993) Eq. B.1 for N = 2."""
    N = 2
    c1 = (N * N - 1) / 4
    c2 = (N * N - 1) * N * N * (0.0204277 - 1 / (32 * N * N))
    c3 = (N * N - 1) * N ** 4 * (4 / 3) * (0.0066599 - 0.020411 / N ** 2 + 0.0343399 / N ** 4)
    return 1 - c1 / b - c2 / b ** 2 - c3 / b ** 3


FHK_TABLE8 = {1.88: 0.47363, 2.1768: 0.56842, 2.2986: 0.60254, 2.3726: 0.62339, 2.4265: 0.63648,
              2.5115: 0.65436, 2.7395: 0.69131}


def run_beta(L, beta, n_therm, n_meas, seed, hot=False, dtype=torch.float64, loops_every=0):
    lat = SU2Lattice(L, beta, dtype=dtype, seed=seed, hot=hot)
    t0 = time.time()
    hist = []
    for _ in range(n_therm):
        lat.sweep()
        hist.append(lat.plaquette())
    plaq = []
    loops = []
    for i in range(n_meas):
        lat.sweep()
        plaq.append(lat.plaquette())
        if loops_every and (i % loops_every == 0):
            loops.append(lat.wilson_loops())
    torch.cuda.synchronize()
    dt = time.time() - t0
    mean, err = binned_error(plaq)
    out = {"L": L, "beta": beta, "start": "hot" if hot else "cold", "dtype": str(dtype).replace("torch.", ""),
           "n_therm": n_therm, "n_meas": n_meas, "plaquette": mean, "plaquette_err": err,
           "therm_history_every10": hist[::10], "seconds": dt,
           "strong_coupling_I2/I1": strong_coupling_u(beta), "weak_coupling_1-3/(4b)": 1 - 3 / (4 * beta),
           "strong_series_4d_b7": strong_series_4d(beta), "weak_series_b3": weak_series(beta),
           "FHK_table8": FHK_TABLE8.get(beta),
           "complex_matrix_cross_check_diff": abs(cross_check_complex(lat) - lat.plaquette()),
           "max_unit_norm_dev": float((lat.U.norm(dim=-1) - 1).abs().max())}
    if loops:
        W = np.array(loops)
        Wm = W.mean(axis=0)
        We = W.std(axis=0, ddof=1) / math.sqrt(len(W))
        out["wilson_loops_mean"] = Wm.tolist()
        out["wilson_loops_err"] = We.tolist()
        cr = {}
        for R in (2, 3):
            num = Wm[R - 1, R - 1] * Wm[R - 2, R - 2]
            den = Wm[R - 1, R - 2] * Wm[R - 2, R - 1]
            # large loops are noise-dominated at strong coupling; a non-positive ratio means "not resolved"
            cr[f"chi({R},{R})"] = float(-math.log(num / den)) if num > 0 and den > 0 else float("nan")
        # jackknife over measurements for Creutz ratios
        for R in (2, 3):
            vals = []
            for j in range(len(W)):
                Wj = np.delete(W, j, axis=0).mean(axis=0)
                num = Wj[R - 1, R - 1] * Wj[R - 2, R - 2]
                den = Wj[R - 1, R - 2] * Wj[R - 2, R - 1]
                vals.append(-math.log(num / den) if num > 0 and den > 0 else float("nan"))
            vals = np.array(vals)
            cr[f"chi({R},{R})_jk_err"] = float(math.sqrt((len(vals) - 1) * np.nanvar(vals)))
        out["creutz"] = cr
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--shard", default=None, help="k/K: run only task indices t with t %% K == k (seeds are per task, "
                                                   "so results do not depend on sharding); writes a separate part file")
    ap.add_argument("--merge", action="store_true", help="merge part files into q2_lgt.json and exit")
    args = ap.parse_args()
    name = "q2_lgt_quick.json" if args.quick else "q2_lgt.json"
    main_path = OUT / name
    if args.merge:
        merge_parts(main_path)
        return
    assert torch.cuda.is_available(), "this experiment expects a CUDA GPU"
    torch.backends.cuda.matmul.allow_tf32 = False
    shard_k, shard_n = (int(x) for x in args.shard.split("/")) if args.shard else (0, 1)
    path = main_path if shard_n == 1 else main_path.with_name(f"{main_path.stem}.part{shard_k}of{shard_n}.json")
    res = {"device": torch.cuda.get_device_name(0), "runs": [], "checks": []}
    skip = {"runs": [], "checks": []}
    for p in {main_path, path}:  # resume: a finished (L, beta, start, dtype) point is never recomputed
        if p.exists():
            with open(p, encoding="utf-8") as f:
                old = json.load(f)
            target = res if p == path else skip
            target["runs"] += old.get("runs", [])
            target["checks"] += old.get("checks", [])

    def save():
        with open(path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)

    def done(key, L, b, start, dt):
        return any(r["L"] == L and r["beta"] == b and r["start"] == start and r["dtype"] == dt
                   for r in res[key] + skip[key])

    betas = [0.25, 0.5, 0.75, 1.0, 1.5, 1.88, 2.0, 2.1768, 2.2986, 2.3726, 2.4265, 2.5115, 2.7395, 3.0, 3.5, 4.0, 6.0]
    loop_betas = (1.5, 2.0, 2.2986, 2.5115, 2.7395)
    n_therm, n_meas = (20, 40) if args.quick else (200, 400)
    for i, b in enumerate(betas):
        if i % shard_n != shard_k or done("runs", 8, b, "cold", "float64"):
            continue
        r = run_beta(8, b, n_therm, n_meas, seed=1000 + i, loops_every=10 if b in loop_betas else 0)
        res["runs"].append(r)
        save()
        print(f"L=8 beta={b:4.2f} <P>={r['plaquette']:.5f}+-{r['plaquette_err']:.5f}  strong={r['strong_coupling_I2/I1']:.4f}"
              f" sc7={r['strong_series_4d_b7']:.4f} wc3={r['weak_series_b3']:.4f} FHK={r['FHK_table8']}  cc={r['complex_matrix_cross_check_diff']:.1e}  {r['seconds']:.1f}s"
              + (f"  creutz={r['creutz']}" if 'creutz' in r else ""), flush=True)
    # hot vs cold start, fp32 vs fp64, larger volume
    extra = [
        dict(L=8, beta=2.2986, hot=True, seed=7, dtype=torch.float64),
        dict(L=8, beta=2.2986, hot=False, seed=8, dtype=torch.float32),
        dict(L=12, beta=2.2986, hot=False, seed=9, dtype=torch.float64),
        dict(L=12, beta=2.5115, hot=False, seed=10, dtype=torch.float64),
        dict(L=16, beta=2.5115, hot=False, seed=11, dtype=torch.float64),
    ]
    for j, e in enumerate(extra):
        if (len(betas) + j) % shard_n != shard_k:
            continue
        if done("checks", e["L"], e["beta"], "hot" if e["hot"] else "cold", str(e["dtype"]).replace("torch.", "")):
            continue
        big = e["L"] >= 12
        r = run_beta(e["L"], e["beta"], n_therm // 2 if big else n_therm, n_meas // 4 if big else n_meas, seed=e["seed"],
                     hot=e["hot"], dtype=e["dtype"], loops_every=5 if big else 0)
        res["checks"].append(r)
        save()
        print(f"check L={e['L']} beta={e['beta']} {r['start']} {r['dtype']}: <P>={r['plaquette']:.5f}+-{r['plaquette_err']:.5f}"
              f" FHK={r['FHK_table8']} {r['seconds']:.1f}s" + (f"  creutz={r['creutz']}" if 'creutz' in r else ""), flush=True)
    save()


def merge_parts(main_path: Path) -> None:
    res = {"device": None, "runs": [], "checks": []}
    parts = sorted(main_path.parent.glob(f"{main_path.stem}.part*of*.json"))
    for p in ([main_path] if main_path.exists() else []) + parts:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        res["device"] = res["device"] or d.get("device")
        for key in ("runs", "checks"):
            for r in d.get(key, []):
                if not any(o["L"] == r["L"] and o["beta"] == r["beta"] and o["start"] == r["start"] and o["dtype"] == r["dtype"]
                           for o in res[key]):
                    res[key].append(r)
    res["runs"].sort(key=lambda r: r["beta"])
    res["checks"].sort(key=lambda r: (r["L"], r["beta"], r["start"], r["dtype"]))
    with open(main_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    for p in parts:
        p.unlink()
    print(f"merged {len(parts)} part files: {len(res['runs'])} runs, {len(res['checks'])} checks -> {main_path.name}")


if __name__ == "__main__":
    main()
