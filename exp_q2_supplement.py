"""Q2 Supplement - Resolving the FHK Table 8 discrepancy, Quaternion APE Smearing string tension,
and Hybrid Creutz + Kennedy-Pendleton strong-coupling / zero-staple hardening.

Outputs ``results/q2_supplement.json`` (deterministic GPU float64, seeded torch.Generator).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quat_prims import quat_mul  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
_CONJ_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def qc(q: torch.Tensor) -> torch.Tensor:
    key = (q.device, q.dtype)
    c = _CONJ_CACHE.get(key)
    if c is None:
        c = torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=q.dtype, device=q.device)
        _CONJ_CACHE[key] = c
    return q * c


@torch.jit.script
def _qmul_jit(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    pw, px, py, pz = p.unbind(-1)
    qw, qx, qy, qz = q.unbind(-1)
    return torch.stack([
        pw * qw - px * qx - py * qy - pz * qz,
        pw * qx + px * qw + py * qz - pz * qy,
        pw * qy - px * qz + py * qw + pz * qx,
        pw * qz + px * qy - py * qx + pz * qw,
    ], dim=-1)


@torch.jit.script
def _staple_jit(U: torch.Tensor, mu: int, c: torch.Tensor) -> torch.Tensor:
    Umu = U[mu]
    S = torch.zeros_like(Umu)
    for nu in range(4):
        if nu != mu:
            Unu = U[nu]
            a = _qmul_jit(_qmul_jit(torch.roll(Unu, -1, mu), torch.roll(Umu, -1, nu) * c), Unu * c)
            Unu_m = torch.roll(Unu, 1, nu)
            b = _qmul_jit(_qmul_jit(torch.roll(Unu_m, -1, mu) * c, torch.roll(Umu, 1, nu) * c), Unu_m)
            S = S + a + b
    return S


def sh(X: torch.Tensor, mu: int, step: int) -> torch.Tensor:
    return torch.roll(X, shifts=-step, dims=mu)


class AsymSU2Lattice:
    """4D SU(2) lattice gauge field on dims = (Nt, Lx, Ly, Lz) with hybrid Creutz+KP & zero-staple safety."""

    def __init__(self, dims: tuple[int, int, int, int], beta: float, dtype=torch.float64,
                 device: str = "cuda", seed: int = 0, hot: bool = False):
        self.dims = dims
        self.beta = beta
        self.dtype = dtype
        self.device = torch.device(device)
        self.g = torch.Generator(device=self.device).manual_seed(seed)
        shape = (4,) + dims + (4,)
        if hot:
            U = torch.randn(shape, generator=self.g, dtype=dtype, device=self.device)
            U = U / U.norm(dim=-1, keepdim=True)
        else:
            U = torch.zeros(shape, dtype=dtype, device=self.device)
            U[..., 0] = 1.0
        self.U = U
        self.id_q = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=dtype, device=self.device)
        grids = torch.meshgrid(*[torch.arange(d, device=self.device) for d in dims], indexing="ij")
        if all(d % 2 == 0 for d in dims):
            self.masks = [sum(grids) % 2 == p for p in (0, 1)]
        else:
            sp = sum(grids[1:]) % 2
            self.masks = [(sp == p) & (grids[0] == t) for p in (0, 1) for t in range(dims[0])]

    def staple(self, mu: int, U_field: torch.Tensor | None = None) -> torch.Tensor:
        U = self.U if U_field is None else U_field
        key = (U.device, U.dtype)
        c = _CONJ_CACHE.get(key)
        if c is None:
            c = torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=U.dtype, device=U.device)
            _CONJ_CACHE[key] = c
        return _staple_jit(U, mu, c)

    def sample_x0(self, a: torch.Tensor, hybrid: bool = True) -> torch.Tensor:
        """Sync-minimized parallel-candidate exact heatbath sampler on S^3 (Creutz + KP + zero-staple Haar)."""
        orig_shape = a.shape
        af = a.reshape(-1)
        n_tot = af.numel()
        K = 24  # 24 parallel trials/site -> > (1 - 0.35^24) = 1 - 1.1e-11 acceptance in single sync-free shot!
        aa = af.unsqueeze(1).expand(n_tot, K)
        zero = aa <= 1e-12
        safe_a = torch.clamp(aa, min=1e-12)

        if hybrid:
            # Creutz candidate for a <= 1.5
            u1 = torch.rand((n_tot, K), generator=self.g, dtype=a.dtype, device=a.device)
            u2 = torch.rand((n_tot, K), generator=self.g, dtype=a.dtype, device=a.device)
            z_cr = 1.0 + torch.log1p(u1 * torch.expm1(-2.0 * safe_a)) / safe_a
            acc_cr = (u2 * u2) <= torch.clamp(1.0 - z_cr * z_cr, min=0.0)

            # KP candidate for a > 1.5
            r1 = 1.0 - torch.rand((n_tot, K), generator=self.g, dtype=a.dtype, device=a.device)
            r2 = torch.rand((n_tot, K), generator=self.g, dtype=a.dtype, device=a.device)
            r3 = 1.0 - torch.rand((n_tot, K), generator=self.g, dtype=a.dtype, device=a.device)
            r4 = torch.rand((n_tot, K), generator=self.g, dtype=a.dtype, device=a.device)
            lam2 = -(torch.log(r1) + torch.cos(2.0 * math.pi * r2) ** 2 * torch.log(r3)) / (2.0 * safe_a)
            z_kp = 1.0 - 2.0 * lam2
            acc_kp = (r4 * r4) <= (1.0 - lam2)

            small = aa <= 1.5
            vals = torch.where(small, z_cr, z_kp)
            acc = torch.where(small, acc_cr, acc_kp)
        else:
            r1 = 1.0 - torch.rand((n_tot, K), generator=self.g, dtype=a.dtype, device=a.device)
            r2 = torch.rand((n_tot, K), generator=self.g, dtype=a.dtype, device=a.device)
            r3 = 1.0 - torch.rand((n_tot, K), generator=self.g, dtype=a.dtype, device=a.device)
            r4 = torch.rand((n_tot, K), generator=self.g, dtype=a.dtype, device=a.device)
            lam2 = -(torch.log(r1) + torch.cos(2.0 * math.pi * r2) ** 2 * torch.log(r3)) / (2.0 * safe_a)
            vals = 1.0 - 2.0 * lam2
            acc = (r4 * r4) <= (1.0 - lam2)

        # Uniform S^3 Haar fallback for exact zero-staple frustration (a <= 1e-12) - sync-free
        g4 = torch.randn((n_tot, 4), generator=self.g, dtype=a.dtype, device=a.device)
        z_haar = (g4[:, 0] / torch.clamp(g4.norm(dim=-1), min=1e-30)).unsqueeze(1).expand_as(vals)
        vals = torch.where(zero, z_haar, vals)
        acc = acc | zero

        # Pick the first accepted column k in 0..K-1 (unbiased exact conditional sample!)
        first_idx = acc.to(torch.int64).argmax(dim=1, keepdim=True)
        x0 = vals.gather(1, first_idx).squeeze(1)
        # Only run rare fallback loop when pure_KP is tested at tiny beta (hybrid has >1 - 1e-11 hit rate at K=24)
        if not hybrid:
            done = acc.any(dim=1)
            while not bool(done.all()):
                rem = torch.nonzero(~done, as_tuple=False).reshape(-1)
                m = rem.numel()
                ar = torch.clamp(af[rem], min=1e-12)
                r1r = 1.0 - torch.rand(m, generator=self.g, dtype=a.dtype, device=a.device)
                r2r = torch.rand(m, generator=self.g, dtype=a.dtype, device=a.device)
                r3r = 1.0 - torch.rand(m, generator=self.g, dtype=a.dtype, device=a.device)
                r4r = torch.rand(m, generator=self.g, dtype=a.dtype, device=a.device)
                l2r = -(torch.log(r1r) + torch.cos(2.0 * math.pi * r2r) ** 2 * torch.log(r3r)) / (2.0 * ar)
                vr = 1.0 - 2.0 * l2r
                ar_acc = (r4r * r4r) <= (1.0 - l2r)
                hit = rem[ar_acc]
                x0[hit] = vr[ar_acc]
                done[hit] = True
        return x0.reshape(orig_shape)

    def sweep(self, n_or: int = 3, hybrid: bool = True) -> None:
        id_q = self.id_q
        for mu in range(4):
            for mask in self.masks:
                m_exp = mask.unsqueeze(-1)
                Sm = self.staple(mu)
                k = Sm.norm(dim=-1)
                V = torch.where((k > 1e-12).unsqueeze(-1), Sm / torch.clamp(k, min=1e-30).unsqueeze(-1), id_q)
                x0 = self.sample_x0(self.beta * k, hybrid=hybrid)
                v = torch.randn(Sm.shape[:-1] + (3,), generator=self.g, dtype=Sm.dtype, device=Sm.device)
                v = v / torch.clamp(v.norm(dim=-1, keepdim=True), min=1e-30) * torch.sqrt(torch.clamp(1.0 - x0 * x0, min=0.0)).unsqueeze(-1)
                X = torch.cat([x0.unsqueeze(-1), v], dim=-1)
                Unew = quat_mul(X, qc(V))
                Unew = Unew / Unew.norm(dim=-1, keepdim=True)
                self.U[mu] = torch.where(m_exp, Unew, self.U[mu])
        for _ in range(n_or):
            for mu in range(4):
                for mask in self.masks:
                    m_exp = mask.unsqueeze(-1)
                    Sm = self.staple(mu)
                    k = Sm.norm(dim=-1, keepdim=True)
                    Vc = qc(Sm / torch.clamp(k, min=1e-30))
                    Unew = quat_mul(quat_mul(Vc, qc(self.U[mu])), Vc)
                    Unew = torch.where(k > 1e-12, Unew / Unew.norm(dim=-1, keepdim=True), self.U[mu])
                    self.U[mu] = torch.where(m_exp, Unew, self.U[mu])

    def plaquette_split(self) -> tuple[float, float, float, float]:
        """Return (P_all, P_temporal, P_spatial, <|Polyakov|>)."""
        U = self.U
        pt, ps = 0.0, 0.0
        for nu in (1, 2, 3):
            P = quat_mul(quat_mul(U[0], sh(U[nu], 0, 1)), quat_mul(qc(sh(U[0], nu, 1)), qc(U[nu])))
            pt += float(P[..., 0].mean())
        for mu in (1, 2, 3):
            for nu in range(mu + 1, 4):
                P = quat_mul(quat_mul(U[mu], sh(U[nu], mu, 1)), quat_mul(qc(sh(U[mu], nu, 1)), qc(U[nu])))
                ps += float(P[..., 0].mean())
        pt /= 3.0
        ps /= 3.0
        Lp = U[0][0]
        for t in range(1, self.dims[0]):
            Lp = quat_mul(Lp, U[0][t])
        poly = abs(float(Lp[..., 0].mean()))
        return 0.5 * (pt + ps), pt, ps, poly

    def ape_smeared_field(self, steps: int = 8, alpha: float = 0.5) -> torch.Tensor:
        """4D Quaternion APE smearing: U_mu <- proj_{S^3}((1 - alpha) U_mu + (alpha/6) S_mu).

        Because a linear combination of quaternions is still a quaternion, projection onto SU(2) = S^3
        is exact radial normalization q / |q| (no iterative SU(3) polar projection required).
        """
        U = self.U.clone()
        for _ in range(steps):
            U_next = torch.empty_like(U)
            for mu in range(4):
                S = self.staple(mu, U_field=U)
                # staple(mu) transforms as U_mu^dag(x); qc(S) transforms covariantly with U_mu(x)!
                comb = (1.0 - alpha) * U[mu] + (alpha / 6.0) * qc(S)
                nrm = comb.norm(dim=-1, keepdim=True)
                U_next[mu] = torch.where(nrm > 1e-15, comb / torch.clamp(nrm, min=1e-30), U[mu])
            U = U_next
        return U

    def wilson_loops(self, Rmax: int = 5, Tmax: int = 5, U_field: torch.Tensor | None = None) -> np.ndarray:
        U = self.U if U_field is None else U_field
        W = np.zeros((Rmax, Tmax))
        cnt = 0
        for mu in range(4):
            for nu in range(4):
                if mu == nu:
                    continue
                lines_mu = [U[mu]]
                for r in range(1, Rmax):
                    lines_mu.append(quat_mul(lines_mu[-1], sh(U[mu], mu, r)))
                lines_nu = [U[nu]]
                for t in range(1, Tmax):
                    lines_nu.append(quat_mul(lines_nu[-1], sh(U[nu], nu, t)))
                for R in range(1, Rmax + 1):
                    for T in range(1, Tmax + 1):
                        A = lines_mu[R - 1]
                        B = sh(lines_nu[T - 1], mu, R)
                        C = sh(lines_mu[R - 1], nu, T)
                        D = lines_nu[T - 1]
                        loop = quat_mul(quat_mul(A, B), quat_mul(qc(C), qc(D)))
                        W[R - 1, T - 1] += float(loop[..., 0].mean())
                cnt += 1
        return W / cnt


def binned(x: np.ndarray, nbins: int = 10) -> tuple[float, float]:
    x = np.asarray(x, float)
    m = len(x) // nbins
    b = x[: m * nbins].reshape(nbins, m).mean(axis=1)
    return float(x.mean()), float(b.std(ddof=1) / math.sqrt(nbins))


def sec_a_fhk_finite_temp() -> list[dict]:
    """High-precision GPU finite-temperature scan on Nt x Ls^3 separating P_tau and P_sigma."""
    fhk8 = {1.88: 0.47363, 2.1768: 0.56842, 2.2986: 0.60254}
    configs = [
        ((2, 8, 8, 8), 1.88, False),
        ((2, 16, 16, 16), 1.88, False),
        ((3, 8, 8, 8), 2.1768, False),
        ((3, 16, 16, 16), 2.1768, False),
        ((3, 16, 16, 16), 2.1768, True),
        ((3, 24, 24, 24), 2.1768, False),
        ((4, 16, 16, 16), 2.2986, False),
        ((16, 16, 16, 16), 2.20, False),  # zero-T check at beta=2.20 (close to 0.5689!)
    ]
    rows = []
    for i, (dims, beta, hot) in enumerate(configs):
        t0 = time.time()
        lat = AsymSU2Lattice(dims, beta, seed=500 + i, hot=hot)
        n_therm = 80 if (dims[0] % 2 == 1) else 100
        n_meas = 150 if (dims[0] % 2 == 1) else 200
        for _ in range(n_therm):
            lat.sweep()
        obs = []
        for _ in range(n_meas):
            lat.sweep()
            obs.append(lat.plaquette_split())
        torch.cuda.synchronize()
        arr = np.array(obs)
        pall, eall = binned(arr[:, 0])
        ptau, etau = binned(arr[:, 1])
        psig, esig = binned(arr[:, 2])
        poly, _ = binned(arr[:, 3])
        row = {
            "dims": list(dims), "beta": beta, "start": "hot" if hot else "cold",
            "P_all": pall, "P_all_err": eall,
            "P_tau": ptau, "P_tau_err": etau,
            "P_sigma": psig, "P_sigma_err": esig,
            "abs_Polyakov": poly,
            "FHK_table8": fhk8.get(beta),
            "seconds": time.time() - t0,
        }
        rows.append(row)
        print(f"[FHK] {dims} {row['start']} beta={beta}: P_all={pall:.5f}({eall:.5f}) "
              f"P_tau={ptau:.5f} P_sig={psig:.5f} FHK={row['FHK_table8']} ({row['seconds']:.1f}s)", flush=True)
    return rows


def sec_b_ape_string_tension() -> list[dict]:
    """Extract asymptotic string tension sigma*a^2 via Quaternion APE smearing vs FHK Table 3."""
    fhk3_sqrt_sigma = {2.30: 0.3690, 2.40: 0.2660, 2.50: 0.1905}
    rows = []
    for i, (L, beta, smear_steps) in enumerate([(12, 2.30, 6), (12, 2.40, 8), (16, 2.50, 10)]):
        t0 = time.time()
        lat = AsymSU2Lattice((L, L, L, L), beta, seed=800 + i, hot=False)
        for _ in range(120):
            lat.sweep()
        W_raw_list, W_sm_list = [], []
        for m in range(160):
            lat.sweep()
            if (m + 1) % 4 == 0:
                W_raw_list.append(lat.wilson_loops(Rmax=5, Tmax=5))
                U_sm = lat.ape_smeared_field(steps=smear_steps, alpha=0.45)
                W_sm_list.append(lat.wilson_loops(Rmax=5, Tmax=5, U_field=U_sm))
        torch.cuda.synchronize()

        def creutz_jk(W_arr: np.ndarray, R: int) -> tuple[float, float]:
            Wm = W_arr.mean(axis=0)
            num = Wm[R - 1, R - 1] * Wm[R - 2, R - 2]
            den = Wm[R - 1, R - 2] * Wm[R - 2, R - 1]
            val = float(-math.log(num / den)) if num > 0 and den > 0 else float("nan")
            jks = []
            for j in range(len(W_arr)):
                Wj = np.delete(W_arr, j, axis=0).mean(axis=0)
                n_j = Wj[R - 1, R - 1] * Wj[R - 2, R - 2]
                d_j = Wj[R - 1, R - 2] * Wj[R - 2, R - 1]
                if n_j > 0 and d_j > 0:
                    jks.append(-math.log(n_j / d_j))
            err = float(math.sqrt((len(jks) - 1) * np.var(jks))) if len(jks) > 2 else float("nan")
            return val, err

        W_raw = np.array(W_raw_list)
        W_sm = np.array(W_sm_list)
        raw_cr, sm_cr = {}, {}
        for R in (2, 3, 4, 5):
            v_r, e_r = creutz_jk(W_raw, R)
            v_s, e_s = creutz_jk(W_sm, R)
            raw_cr[f"chi({R},{R})"] = {"val": v_r, "err": e_r, "sqrt": math.sqrt(v_r) if v_r > 0 else float("nan")}
            sm_cr[f"chi({R},{R})"] = {"val": v_s, "err": e_s, "sqrt": math.sqrt(v_s) if v_s > 0 else float("nan")}
        ref = fhk3_sqrt_sigma[beta]
        best_R = 4 if L == 12 else 5
        row = {
            "L": L, "beta": beta, "ape_steps": smear_steps, "ape_alpha": 0.45,
            "FHK_table3_sqrt_sigma": ref, "FHK_table3_sigma_a2": ref ** 2,
            "raw_creutz": raw_cr, "smeared_creutz": sm_cr,
            "best_smeared_sqrt_sigma": sm_cr[f"chi({best_R},{best_R})"]["sqrt"],
            "seconds": time.time() - t0,
        }
        rows.append(row)
        print(f"[APE] L={L} beta={beta}: raw sqrt(chi33)={raw_cr['chi(3,3)']['sqrt']:.4f} -> "
              f"smeared sqrt(chi{best_R}{best_R})={row['best_smeared_sqrt_sigma']:.4f} vs FHK={ref:.4f} ({row['seconds']:.1f}s)", flush=True)
    return rows


def sec_c_sampler_hardening() -> dict:
    """Verify zero-staple frustration safety (no NaN) and Creutz+KP strong-coupling speedup."""
    # 1. Artificial frustrated Z2 configuration where forward & backward staples cancel to exact k = 0.0
    lat = AsymSU2Lattice((4, 4, 4, 4), beta=2.0, seed=99)
    lat.U.zero_()
    lat.U[..., 0] = 1.0
    # At spatial origin (0,0,0), backward neighbors in x,y,z are (3,0,0), (0,3,0), (0,0,3).
    # Setting U_0 at those three spatial lines to -I makes the 3 backward staples -I while the 3 forward remain +I!
    lat.U[0][:, 3, 0, 0, 0] = -1.0
    lat.U[0][:, 0, 3, 0, 0] = -1.0
    lat.U[0][:, 0, 0, 3, 0] = -1.0
    S0 = lat.staple(0)
    zero_count = int((S0.norm(dim=-1) < 1e-14).sum())
    lat.sweep(n_or=2, hybrid=True)
    has_nan = bool(torch.isnan(lat.U).any())
    max_norm_err = float((lat.U.norm(dim=-1) - 1.0).abs().max())

    # 2. Strong-coupling speedup benchmark: pure KP suffers O(a^(3/2)) acceptance collapse as a -> 0,
    # whereas hybrid Creutz+KP maintains >= pi/4 (~78.5%) acceptance down to a = 0!
    bench = {}
    lat_probe = AsymSU2Lattice((8, 8, 8, 8), beta=0.20, seed=1234, hot=True)
    k_sample = lat_probe.staple(0).norm(dim=-1).reshape(-1)
    for b_test in (0.10, 0.20, 0.50):
        a_vec = b_test * k_sample
        row_b = {"min_a": float(a_vec.min()), "median_a": float(a_vec.median())}
        for mode, hyb in (("pure_KP", False), ("hybrid_Creutz_KP", True)):
            lat_probe.g.manual_seed(777)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(10):
                _ = lat_probe.sample_x0(a_vec, hybrid=hyb)
            torch.cuda.synchronize()
            row_b[f"{mode}_10calls_s"] = time.time() - t0
        row_b["speedup_factor"] = row_b["pure_KP_10calls_s"] / max(row_b["hybrid_Creutz_KP_10calls_s"], 1e-9)
        bench[f"beta_{b_test:.2f}"] = row_b

    # Full Markov chain strong-coupling verification at beta = 0.20 using hybrid Creutz+KP
    lat_b = AsymSU2Lattice((8, 8, 8, 8), beta=0.20, seed=1234, hot=True)
    torch.cuda.synchronize()
    t0 = time.time()
    ps = []
    for sw in range(120):
        lat_b.sweep(n_or=3, hybrid=True)
        if sw >= 40:
            ps.append(lat_b.plaquette_split()[0])
    torch.cuda.synchronize()
    m, e = binned(np.array(ps), nbins=8)
    bench["hybrid_chain_beta0.20"] = {
        "seconds_120_sweeps": time.time() - t0,
        "plaquette": m,
        "plaquette_err": e,
        "exact_strong_series": 0.20 / 4 - (0.20 ** 3) / 96 + 7 * (0.20 ** 5) / 1536,
    }
    print(f"[Sampler] zero_staples={zero_count} nan={has_nan} beta=0.20 P={m:.5f}({e:.5f}) "
          f"speedup@0.10={bench['beta_0.10']['speedup_factor']:.1f}x", flush=True)
    return {
        "frustrated_zero_staples_tested": zero_count,
        "post_sweep_has_nan": has_nan,
        "post_sweep_max_unit_norm_dev": max_norm_err,
        "strong_coupling_beta0.20_benchmark": bench,
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    out = {
        "device": torch.cuda.get_device_name(0),
        "C_sampler_hardening": sec_c_sampler_hardening(),
        "A_fhk_finite_temperature": sec_a_fhk_finite_temp(),
        "B_ape_smeared_string_tension": sec_b_ape_string_tension(),
    }
    out["runtime_s"] = time.time() - t0
    with open(OUT / "q2_supplement.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results/q2_supplement.json in {out['runtime_s']:.1f}s")


if __name__ == "__main__":
    main()
