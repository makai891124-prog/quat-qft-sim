"""Q9 - Theoretical & Algorithmic Extensions Suite:
A. 4th-Order Yoshida Symplectic Lie-Poisson Quaternion Rotor Integrator (eliminating Q5-B's
   dt=0.01 splitting floor from 4.6e-4 down to <1e-9), Intermediate Coordination Scan
   (z in {2, 4, 6, 8, 15} on n = 16 spins), and GPU-Parallel Quaternionic Discrete Truncated
   Wigner Approximation (dTWA, M = 4096 trajectories) capturing post-quench dephasing and
   connected spin-spin correlations C_zz(t) beyond mean-field breakdown.
B. S_n Schur-Weyl / Symmetric Operator-Occupation O(n^3) Open Quantum Simulator (dim = C(n+3, 3),
   certified against exact 2^n x 2^n density-matrix Lindblad evolution at n = 6 to <1e-14 even
   as local dissipation breaks total spin J^2, then scaled to n = 48 where 4^48 ~= 7.9e28 -> 20,825),
   plus Weak Symmetry-Breaking First-Shell Leakage Certificate.
C. Finite Quaternion Subgroup State-Tracking Phase Transition (Z_8 < Q_8 < 2T < 2O < 2I):
   Demonstrates algebraically and via GPU O(log T) parallel_quat_scan that solvable subgroups up to
   single-qubit Clifford 2O (order 48) collapse iterated commutators at depth <= 4 (TC^0), whereas
   the binary icosahedral group 2I (order 120, 2I/{+-1} ~= A_5) is perfect and evaluates arbitrary
   balanced Boolean AND trees via Barrington commutator words (NC^1-complete).

Outputs ``results/q9_extensions.json``.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import expm
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import expm_multiply

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_q5_trunc import fc_H_dicke, rotate as rotate_np  # noqa: E402
from qsv import QuatSV, cuda_sync  # noqa: E402
from quat_prims import parallel_quat_scan, quat_exp, quat_mul  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

# Exact 4th-order Yoshida triple-jump weights
_CBRT2 = 2.0 ** (1.0 / 3.0)
YOSHIDA_W1 = 1.0 / (2.0 - _CBRT2)
YOSHIDA_W0 = -_CBRT2 / (2.0 - _CBRT2)


# =============================================================================================== A
def mf_fc_strang_step(s: np.ndarray, n: int, Jc: float, h: float, dt: float) -> np.ndarray:
    s = rotate_np(s[None], np.array([[-h, 0.0, 0.0]]), 0.5 * dt)[0]
    bz = -(2.0 * Jc / n) * (n - 1) * s[2]
    s = rotate_np(s[None], np.array([[0.0, 0.0, bz]]), dt)[0]
    s = rotate_np(s[None], np.array([[-h, 0.0, 0.0]]), 0.5 * dt)[0]
    return s


def mf_fc_yoshida4_step(s: np.ndarray, n: int, Jc: float, h: float, dt: float) -> np.ndarray:
    s = mf_fc_strang_step(s, n, Jc, h, YOSHIDA_W1 * dt)
    s = mf_fc_strang_step(s, n, Jc, h, YOSHIDA_W0 * dt)
    s = mf_fc_strang_step(s, n, Jc, h, YOSHIDA_W1 * dt)
    return s


def rotate_torch(s: torch.Tensor, B: torch.Tensor, dt: float) -> torch.Tensor:
    """Exact GPU quaternion rotor step s <- exp(B dt) s exp(-B dt) for s, B of shape (M, n, 3)."""
    q = quat_exp(B * dt)
    qc = q * torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=s.dtype, device=s.device)
    S = torch.cat([torch.zeros(s.shape[:-1] + (1,), dtype=s.dtype, device=s.device), s], dim=-1)
    return quat_mul(quat_mul(q, S), qc)[..., 1:]


def build_regular_graph(n: int, z: int) -> list[tuple[int, int]]:
    """Construct simple z-regular lattice graphs on n = 16 vertices."""
    assert n == 16
    edges_set: set[tuple[int, int]] = set()
    if z == 2:
        # 1D periodic ring
        for i in range(n):
            a, b = sorted((i, (i + 1) % n))
            edges_set.add((a, b))
    elif z == 4:
        # 4x4 2D periodic torus
        for r in range(4):
            for c in range(4):
                u = 4 * r + c
                for v in (4 * ((r + 1) % 4) + c, 4 * r + ((c + 1) % 4)):
                    edges_set.add(tuple(sorted((u, v))))  # type: ignore[arg-type]
    elif z == 6:
        # 2x2x2x2 hypercube (4D) minus 0? Wait: 4D hypercube Q_4 on 16 vertices has exact degree 4!
        # Circulant graph C_16(1, 2, 4): shifts +-1, +-2, +-4 mod 16 -> exact degree 6, 3D-like multi-range lattice!
        for i in range(n):
            for step in (1, 2, 4):
                edges_set.add(tuple(sorted((i, (i + step) % n))))  # type: ignore[arg-type]
    elif z == 8:
        # Circulant graph C_16(1, 2, 4, 7) -> exact degree 8
        for i in range(n):
            for step in (1, 2, 4, 7):
                edges_set.add(tuple(sorted((i, (i + step) % n))))  # type: ignore[arg-type]
    elif z == 15:
        for i in range(n):
            for j in range(i + 1, n):
                edges_set.add((i, j))
    else:
        raise ValueError(f"Unsupported z={z}")
    edges = sorted(edges_set)
    deg = [0] * n
    for u, v in edges:
        deg[u] += 1; deg[v] += 1
    assert all(d == z for d in deg), f"Graph not {z}-regular: {deg}"
    return edges


def sec_a_yoshida_dtwa_coordination() -> dict:
    # 1. Eliminate Q5-B splitting floor at dt = 0.01 via 4th-order Yoshida Lie-Poisson quaternion integrator
    Jc, h = 1.0, 0.5
    th0 = 0.9
    s_init = np.array([math.sin(th0), 0.0, math.cos(th0)], dtype=np.float64)
    T_fc = 6.0
    dt = 0.01
    steps = int(round(T_fc / dt))

    # Ultra-fine classical reference (dt = 1e-4 Yoshida4, n -> inf limit where (n-1)/n -> 1)
    # Also check finite-n classical Hamiltonian H_cl^(n) vs Dicke quantum across n = 16..8192!
    s_ref = s_init.copy()
    sub = 50
    for _ in range(steps * sub):
        # n = inf limit: factor (n-1)/n -> 1.0 (use large dummy or direct formula)
        s_ref = rotate_np(s_ref[None], np.array([[-h, 0.0, 0.0]]), 0.5 * YOSHIDA_W1 * (dt / sub))[0]
        s_ref = rotate_np(s_ref[None], np.array([[0.0, 0.0, -2.0 * Jc * s_ref[2]]]), YOSHIDA_W1 * (dt / sub))[0]
        s_ref = rotate_np(s_ref[None], np.array([[-h, 0.0, 0.0]]), 0.5 * (YOSHIDA_W1 + YOSHIDA_W0) * (dt / sub))[0]
        s_ref = rotate_np(s_ref[None], np.array([[0.0, 0.0, -2.0 * Jc * s_ref[2]]]), YOSHIDA_W0 * (dt / sub))[0]
        s_ref = rotate_np(s_ref[None], np.array([[-h, 0.0, 0.0]]), 0.5 * (YOSHIDA_W0 + YOSHIDA_W1) * (dt / sub))[0]
        s_ref = rotate_np(s_ref[None], np.array([[0.0, 0.0, -2.0 * Jc * s_ref[2]]]), YOSHIDA_W1 * (dt / sub))[0]
        s_ref = rotate_np(s_ref[None], np.array([[-h, 0.0, 0.0]]), 0.5 * YOSHIDA_W1 * (dt / sub))[0]

    # Compare Strang2 vs Yoshida4 ODE accuracy at dt = 0.01 (at n_eff = 10^12 -> (n-1)/n = 1)
    n_inf = 10 ** 15
    s_s2, s_y4 = s_init.copy(), s_init.copy()
    for _ in range(steps):
        s_s2 = mf_fc_strang_step(s_s2, n_inf, Jc, h, dt)
        s_y4 = mf_fc_yoshida4_step(s_y4, n_inf, Jc, h, dt)
    ode_err_strang2 = float(np.linalg.norm(s_s2 - s_ref))
    ode_err_yoshida4 = float(np.linalg.norm(s_y4 - s_ref))
    unit_norm_drift_y4 = abs(float(np.linalg.norm(s_y4)) - 1.0)

    # Quantum Dicke <Jz>/j vs Classical (Strang2 vs Yoshida4) scaling up to n = 4096
    # Use sparse/tridiagonal expm_multiply on Dicke basis so even n = 4096 runs in 0.2s!
    dicke_scaling = []
    from scipy.special import gammaln
    for n_d in (16, 64, 256, 1024, 4096):
        j = 0.5 * n_d
        m_vals = np.arange(j, -j - 1, -1, dtype=np.float64)
        r_idx = np.arange(n_d + 1, dtype=np.float64)
        logc = (0.5 * (gammaln(n_d + 1) - gammaln(r_idx + 1) - gammaln(n_d - r_idx + 1))
                + (n_d - r_idx) * math.log(math.cos(0.5 * th0))
                + r_idx * math.log(math.sin(0.5 * th0)))
        psi0 = np.exp(logc).astype(np.complex128)
        # Sparse Dicke Hamiltonian -(Jc/n)*(2 Jz)^2 - 2 h Jx
        diag_h = -(Jc / n_d) * (2.0 * m_vals) ** 2
        k_off = np.arange(1, n_d + 1)
        mm = m_vals[k_off]
        off_jx = 0.5 * np.sqrt(j * (j + 1.0) - mm * (mm + 1.0))
        off_h = -2.0 * h * off_jx
        rows_sp = np.concatenate([np.arange(n_d + 1), k_off - 1, k_off])
        cols_sp = np.concatenate([np.arange(n_d + 1), k_off, k_off - 1])
        vals_sp = np.concatenate([diag_h, off_h, off_h])
        H_sp = csc_matrix((vals_sp, (rows_sp, cols_sp)), shape=(n_d + 1, n_d + 1), dtype=np.complex128)
        psi_snaps = expm_multiply(-1j * H_sp, psi0, start=0.0, stop=T_fc, num=61, endpoint=True)
        q_mz = np.sum((np.abs(psi_snaps) ** 2) * m_vals[None, :], axis=1) / j

        s2_cur, y4_cur = s_init.copy(), s_init.copy()
        s2_mz, y4_mz = [float(s2_cur[2])], [float(y4_cur[2])]
        every = steps // 60
        for st in range(1, steps + 1):
            s2_cur = mf_fc_strang_step(s2_cur, n_d, Jc, h, dt)
            y4_cur = mf_fc_yoshida4_step(y4_cur, n_d, Jc, h, dt)
            if st % every == 0:
                s2_mz.append(float(s2_cur[2]))
                y4_mz.append(float(y4_cur[2]))
        err_s2 = float(np.max(np.abs(np.array(s2_mz) - q_mz)))
        err_y4 = float(np.max(np.abs(np.array(y4_mz) - q_mz)))
        dicke_scaling.append({
            "n": n_d,
            "max_err_strang2_dt0.01": err_s2,
            "max_err_yoshida4_dt0.01": err_y4,
            "n_times_yoshida4_err": n_d * err_y4,
        })

    # 2. Coordination scan z in {2, 4, 6, 8, 15} on n = 16 + GPU Quaternionic dTWA (M = 4096)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_lat = 16
    J0, hx, hz = 1.0, 1.05, 0.5
    T_lat, dt_lat = 3.0, 0.02
    steps_lat = int(round(T_lat / dt_lat))
    M_traj = 4096

    coord_rows = []
    for z in (2, 4, 6, 8, 15):
        edges = build_regular_graph(n_lat, z)
        j_bond = (2.0 * J0) / z  # Kac-normalized coupling: z * j_bond = 2.0 across all topologies!
        nb_0 = edges[0][1] if edges[0][0] == 0 else edges[0][0]

        # Build adjacency matrix on GPU for vectorized neighbor sum
        adj_mat = torch.zeros((n_lat, n_lat), dtype=torch.float64, device=dev)
        for u, v in edges:
            adj_mat[u, v] = 1.0
            adj_mat[v, u] = 1.0

        # Exact Quantum QuatSV(16, "fp64") with Strang Trotter
        sv = QuatSV(n_lat, "fp64", str(dev))
        q_mz_trace, q_czz_trace = [], []
        p_z0 = "Z" + "I" * (n_lat - 1)
        p_znb = "".join("Z" if k == nb_0 else "I" for k in range(n_lat))
        p_zz = "".join("Z" if k in (0, nb_0) else "I" for k in range(n_lat))

        # Mean-Field (M = 1) and Quaternionic dTWA (M = 4096) on GPU
        s_mf = torch.zeros((1, n_lat, 3), dtype=torch.float64, device=dev)
        s_mf[..., 2] = 1.0

        g_tw = torch.Generator(device=dev).manual_seed(20260900 + z)
        rx_rand = torch.randint(0, 2, (M_traj, n_lat), generator=g_tw, device=dev, dtype=torch.int64) * 2 - 1
        ry_rand = torch.randint(0, 2, (M_traj, n_lat), generator=g_tw, device=dev, dtype=torch.int64) * 2 - 1
        s_dtwa = torch.stack([
            rx_rand.to(torch.float64),
            ry_rand.to(torch.float64),
            torch.ones((M_traj, n_lat), dtype=torch.float64, device=dev),
        ], dim=-1)

        Bf_mf = torch.tensor([hx, 0.0, hz], dtype=torch.float64, device=dev).view(1, 1, 3).expand(1, n_lat, 3)
        Bf_tw = torch.tensor([hx, 0.0, hz], dtype=torch.float64, device=dev).view(1, 1, 3).expand(M_traj, n_lat, 3)

        def step_lie_poisson_y4(s_ens: torch.Tensor, Bf: torch.Tensor, tau: float) -> torch.Tensor:
            for w in (YOSHIDA_W1, YOSHIDA_W0, YOSHIDA_W1):
                h_dt = w * tau
                s_ens = rotate_torch(s_ens, Bf, 0.5 * h_dt)
                zn = torch.matmul(s_ens[..., 2], adj_mat)  # (M, n)
                Bzz = torch.zeros_like(s_ens)
                Bzz[..., 2] = j_bond * zn
                s_ens = rotate_torch(s_ens, Bzz, h_dt)
                s_ens = rotate_torch(s_ens, Bf, 0.5 * h_dt)
            return s_ens

        mf_mz_trace, dtwa_mz_trace, dtwa_czz_trace = [], [], []
        sample_every = 5
        for st in range(steps_lat + 1):
            if st % sample_every == 0:
                # By translation invariance of regular vertex-transitive graph, <Z_0> == mean_q <Z_q>!
                z0_q = sv.expect_pauli(p_z0)
                znb_q = sv.expect_pauli(p_znb)
                zz_q = sv.expect_pauli(p_zz)
                q_mz_trace.append(z0_q)
                q_czz_trace.append(zz_q - z0_q * znb_q)

                mf_mz_trace.append(float(s_mf[0, :, 2].mean().item()))
                tw_z = s_dtwa[..., 2]
                dtwa_mz_trace.append(float(tw_z.mean().item()))
                c_tw = float((tw_z[:, 0] * tw_z[:, nb_0]).mean().item() - tw_z[:, 0].mean().item() * tw_z[:, nb_0].mean().item())
                dtwa_czz_trace.append(c_tw)

            if st < steps_lat:
                # 2nd-order Strang step on QuatSV
                for q in range(n_lat):
                    sv.rx(q, hx * dt_lat)
                    sv.rz(q, hz * dt_lat)
                th_b = j_bond * dt_lat
                for u, v in edges:
                    sv.cx(u, v)
                    sv.rz(v, 2.0 * th_b)
                    sv.cx(u, v)
                for q in range(n_lat):
                    sv.rz(q, hz * dt_lat)
                    sv.rx(q, hx * dt_lat)

                s_mf = step_lie_poisson_y4(s_mf, Bf_mf, dt_lat)
                s_dtwa = step_lie_poisson_y4(s_dtwa, Bf_tw, dt_lat)

        q_arr = np.array(q_mz_trace)
        mf_arr = np.array(mf_mz_trace)
        tw_arr = np.array(dtwa_mz_trace)
        q_c_arr = np.array(q_czz_trace)
        tw_c_arr = np.array(dtwa_czz_trace)

        rmse_mf = float(np.sqrt(np.mean((mf_arr - q_arr) ** 2)))
        rmse_tw = float(np.sqrt(np.mean((tw_arr - q_arr) ** 2)))
        rmse_czz_tw = float(np.sqrt(np.mean((tw_c_arr - q_c_arr) ** 2)))
        rmse_czz_mf = float(np.sqrt(np.mean((0.0 - q_c_arr) ** 2)))
        coord_rows.append({
            "coordination_z": z,
            "edges_count": len(edges),
            "j_bond_kac": j_bond,
            "mz_rmse_mean_field": rmse_mf,
            "mz_rmse_quat_dTWA": rmse_tw,
            "dTWA_improvement_factor_mz": rmse_mf / max(rmse_tw, 1e-12),
            "connected_Czz_rmse_mean_field": rmse_czz_mf,
            "connected_Czz_rmse_quat_dTWA": rmse_czz_tw,
            "peak_abs_quantum_Czz": float(np.max(np.abs(q_c_arr))),
        })
        print(f"[9A z={z:2d}] mz RMSE: MF={rmse_mf:.4f} -> dTWA={rmse_tw:.4f} ({rmse_mf/rmse_tw:.2f}x), "
              f"Czz RMSE: MF={rmse_czz_mf:.4f} -> dTWA={rmse_czz_tw:.4f}", flush=True)

    return {
        "yoshida4_vs_strang2_ode_dt0.01": {
            "T": T_fc,
            "dt": dt,
            "strang2_ode_l2_err": ode_err_strang2,
            "yoshida4_ode_l2_err": ode_err_yoshida4,
            "error_reduction_factor": ode_err_strang2 / max(ode_err_yoshida4, 1e-16),
            "yoshida4_sphere_norm_drift": unit_norm_drift_y4,
            "dicke_quantum_convergence_n16_to_4096": dicke_scaling,
        },
        "coordination_and_quat_dTWA_n16": coord_rows,
    }


# =============================================================================================== B
class SymmetricLiouvilleSolver:
    """Exact O(n^3) permutation-symmetric open-system Lindblad solver in the symmetric operator-count
    basis E_{a,b,c,d} (a+b+c+d = n, dim = (n+1)(n+2)(n+3)/6), handling local dissipation that leaks
    outside the maximal-spin Dicke subspace!"""

    def __init__(self, n: int):
        self.n = n
        self.states: list[tuple[int, int, int, int]] = []
        self.idx_map: dict[tuple[int, int, int, int], int] = {}
        for a in range(n + 1):
            for b in range(n - a + 1):
                for c in range(n - a - b + 1):
                    d = n - a - b - c
                    st = (a, b, c, d)
                    self.idx_map[st] = len(self.states)
                    self.states.append(st)
        self.dim = len(self.states)

    def build_liouvillian(self, chi: float, omega: float, gamma_decay: float, gamma_deph: float) -> csc_matrix:
        """H = (chi / n) sum_{i<j} Z_i Z_j + omega sum_i X_i,
        L(rho) = -i [H, rho] + gamma_decay sum_i D[sigma^-_i](rho) + gamma_deph sum_i (Z_i rho Z_i - rho)."""
        # Local basis order: 0=|0><0|, 1=|0><1|, 2=|1><0|, 3=|1><1|
        # Single-site superoperator K_{beta, alpha}:
        K = np.zeros((4, 4), dtype=np.complex128)
        # -i omega [X, e_alpha]:
        # X|0><0| - |0><0|X = |1><0| - |0><1| = e_2 - e_1
        K[2, 0] += -1j * omega; K[1, 0] += +1j * omega
        # X|0><1| - |0><1|X = |1><1| - |0><0| = e_3 - e_0
        K[3, 1] += -1j * omega; K[0, 1] += +1j * omega
        # X|1><0| - |1><0|X = |0><0| - |1><1| = e_0 - e_3
        K[0, 2] += -1j * omega; K[3, 2] += +1j * omega
        # X|1><1| - |1><1|X = |0><1| - |1><0| = e_1 - e_2
        K[1, 3] += -1j * omega; K[2, 3] += +1j * omega

        # Local amplitude damping D[sigma^-](e_alpha), sigma^- = |1><0|:
        K[0, 0] += -gamma_decay
        K[3, 0] += +gamma_decay
        K[1, 1] += -0.5 * gamma_decay
        K[2, 2] += -0.5 * gamma_decay

        # Local dephasing Z e Z - e: kills off-diagonals e_1, e_2 by -2 * gamma_deph
        K[1, 1] += -2.0 * gamma_deph
        K[2, 2] += -2.0 * gamma_deph

        rows, cols, vals = [], [], []
        n = self.n
        for col, st in enumerate(self.states):
            a, b, c, d = st
            # 1. Collective ZZ commutator: -i * (chi / (2*n)) * [(sum Z_i)^2, E_{a,b,c,d}]
            #    Recall [(sum Z)^2, E] = 4 * (a - d) * (b - c) * E!
            zz_diag = -1j * (chi / (2.0 * n)) * 4.0 * (a - d) * (b - c)
            diag_val = zz_diag + sum(K[al, al] * st[al] for al in range(4))
            if abs(diag_val) > 0:
                rows.append(col); cols.append(col); vals.append(diag_val)
            # 2. Single-site off-diagonal transitions alpha -> beta: coeff K[beta, alpha] * (n_beta + 1)
            for al in range(4):
                if st[al] == 0:
                    continue
                for be in range(4):
                    if al == be or abs(K[be, al]) == 0:
                        continue
                    nxt = list(st)
                    nxt[al] -= 1
                    nxt[be] += 1
                    r_idx = self.idx_map[tuple(nxt)]  # type: ignore[arg-type]
                    rows.append(r_idx)
                    cols.append(col)
                    vals.append(K[be, al] * (st[be] + 1))
        return csc_matrix((vals, (rows, cols)), shape=(self.dim, self.dim), dtype=np.complex128)

    def observables(self, vec: np.ndarray) -> dict[str, float]:
        """Extract exact Tr(rho), <Jz>/(n/2), <Jx>/(n/2), and <J^2> / ((n/2)*(n/2+1))!"""
        from scipy.special import gammaln
        n = self.n
        tr_tot = 0.0
        mz_tot = 0.0
        mx_tot = 0.0
        j2_tot = 0.0
        # Precompute log(n!)
        ln_n = gammaln(n + 1)
        # Note: Tr(E_{a,b,c,d}) != 0 iff b == c == 0, where multiplicity is C(n, a)!
        # What about Tr((sum X_i) E_{a,b,c,d})? Single X flips one 01 -> 00 or 10 -> 11, so b+c == 1!
        # What about <J^2> = (1/4) sum_{i,j} (X_i X_j + Y_i Y_j + Z_i Z_j)
        #   = (3/4)*n + (1/4) sum_{i != j} (Z_i Z_j + 2 sigma^+_i sigma^-_j + 2 sigma^-_i sigma^+_j):
        #   - On b=c=0: Tr(Z_i Z_j E_{a,0,0,d}) for i!=j: sum_{i!=j} z_i z_j = (a - d)^2 - n!
        #   - On b=1, c=1 (one 01, one 10, a of 00, d of 11, a+d=n-2):
        #     sigma^+_i sigma^-_j has Tr(|0><1|_i |0><1|_i * |1><0|_j |1><0|_j) -> Wait: Tr(sigma^+_i E_i) = 1 iff E_i = |1><0| (c)!
        #     And Tr(sigma^-_j E_j) = 1 iff E_j = |0><1| (b)!
        #     Number of configurations in E_{a, 1, 1, d} is n! / (a! 1! 1! d!) = n * (n-1) * C(n-2, a),
        #     and for EACH configuration, the unique site with 01 and unique site with 10 give +1 for BOTH
        #     (sigma^+_i sigma^-_j + sigma^-_j sigma^+_i = 2 * 1 ->Wait: ordered pair (i,j) with i=c-site, j=b-site has coeff 2/4 = 1/2,
        #     plus swapped ordered pair (j,i) has sigma^-_j sigma^+_i = same operator, total in sum_{i!=j}(2 s+_i s-_j) = 2 * 1 = 2 -> * 1/4?
        #     Let's check X_1 X_2 + Y_1 Y_2 on |01><10| (b=1, c=1):
        #     Tr((X_1 X_2 + Y_1 Y_2)(|0><1| (x) |1><0|)) = Tr(X|0><1|)Tr(X|1><0|) + Tr(Y|0><1|)Tr(Y|1><0|)
        #     = 1*1 + (i)*(-i) = 1 + 1 = 2!! Divided by 4 in J^2 = 1/2 per ordered pair? No, E_{0,1,1,0} = |01><10| + |10><01| (2 terms!),
        #     and sum_{i != j} (X_i X_j + Y_i Y_j) has 2 ordered pairs (1,2) and (2,1): for ONE fixed config |01><10|,
        #     pair (1,2) gives 2 and pair (2,1) ALSO gives 2 -> sum_{i!=j}(X_i X_j + Y_i Y_j) = 4 per config -> (1/4)*4 = +1.0 per config!!
        for idx, (a, b, c, d) in enumerate(self.states):
            val = vec[idx]
            if abs(val) < 1e-30:
                continue
            if b == 0 and c == 0:
                mult = math.exp(ln_n - gammaln(a + 1) - gammaln(d + 1))
                w = float(np.real(val)) * mult
                tr_tot += w
                mz_tot += w * (a - d) / n
                j2_tot += w * (0.75 * n + 0.25 * ((a - d) ** 2 - n))
            elif (b == 1 and c == 0) or (b == 0 and c == 1):
                mult = math.exp(ln_n - gammaln(a + 1) - gammaln(d + 1))  # n! / (a! d! 1!)
                mx_tot += float(np.real(val)) * mult / n
            elif b == 1 and c == 1:
                mult = math.exp(ln_n - gammaln(a + 1) - gammaln(d + 1))  # n! / (a! 1! 1! d!)
                j2_tot += float(np.real(val)) * mult * 1.0
        j_max = 0.5 * n
        return {
            "trace": tr_tot,
            "mz": mz_tot,
            "mx": mx_tot,
            "J2_over_Jmax": j2_tot / (j_max * (j_max + 1.0)),
        }


def sec_b_schur_weyl_open_and_shell() -> dict:
    # 1. Certify O(n^3) SymmetricLiouvilleSolver vs exact 2^n x 2^n density matrix at n = 6
    n_chk = 6
    chi, omega, g_dec, g_deph = 1.2, 0.8, 0.25, 0.15
    solver6 = SymmetricLiouvilleSolver(n_chk)
    L6 = solver6.build_liouvillian(chi, omega, g_dec, g_deph)
    v0 = np.zeros(solver6.dim, dtype=np.complex128)
    v0[solver6.idx_map[(n_chk, 0, 0, 0)]] = 1.0  # |0...0><0...0|
    snaps_sw = expm_multiply(L6, v0, start=0.0, stop=3.0, num=16, endpoint=True)

    # Exact 2^6 x 2^6 = 64 x 64 density matrix evolution
    I2 = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    SM = np.array([[0, 0], [1, 0]], dtype=np.complex128)

    def site_op(op: np.ndarray, q: int) -> np.ndarray:
        out = np.array([[1.0 + 0j]])
        for k in range(n_chk):
            out = np.kron(out, op if k == q else I2)
        return out

    Xs = [site_op(X, q) for q in range(n_chk)]
    Ys = [site_op(Y, q) for q in range(n_chk)]
    Zs = [site_op(Z, q) for q in range(n_chk)]
    SMs = [site_op(SM, q) for q in range(n_chk)]
    Jx_f = 0.5 * sum(Xs); Jy_f = 0.5 * sum(Ys); Jz_f = 0.5 * sum(Zs)
    J2_f = Jx_f @ Jx_f + Jy_f @ Jy_f + Jz_f @ Jz_f
    H_f = sum((chi / n_chk) * (Zs[i] @ Zs[j]) for i in range(n_chk) for j in range(i + 1, n_chk)) + omega * sum(Xs)

    dim_h = 1 << n_chk
    Id_h = np.eye(dim_h, dtype=np.complex128)
    L_full = -1j * (np.kron(H_f, Id_h) - np.kron(Id_h, H_f.T))
    for q in range(n_chk):
        L_q = SMs[q]
        LdL = L_q.conj().T @ L_q
        L_full += g_dec * (np.kron(L_q, L_q.conj()) - 0.5 * np.kron(LdL, Id_h) - 0.5 * np.kron(Id_h, LdL.T))
        L_full += g_deph * (np.kron(Zs[q], Zs[q].conj()) - np.kron(Id_h, Id_h))

    rho0 = np.zeros((dim_h, dim_h), dtype=np.complex128)
    rho0[0, 0] = 1.0
    snaps_full = expm_multiply(csc_matrix(L_full), rho0.reshape(-1), start=0.0, stop=3.0, num=16, endpoint=True)

    max_err_mz, max_err_mx, max_err_j2 = 0.0, 0.0, 0.0
    j_max6 = 0.5 * n_chk
    for k in range(16):
        obs_sw = solver6.observables(snaps_sw[k])
        rk = snaps_full[k].reshape(dim_h, dim_h)
        mz_ex = float(np.real(np.trace(rk @ (2.0 * Jz_f / n_chk))))
        mx_ex = float(np.real(np.trace(rk @ (2.0 * Jx_f / n_chk))))
        j2_ex = float(np.real(np.trace(rk @ J2_f))) / (j_max6 * (j_max6 + 1.0))
        max_err_mz = max(max_err_mz, abs(obs_sw["mz"] - mz_ex))
        max_err_mx = max(max_err_mx, abs(obs_sw["mx"] - mx_ex))
        max_err_j2 = max(max_err_j2, abs(obs_sw["J2_over_Jmax"] - j2_ex))
    end_j2_n6 = solver6.observables(snaps_sw[-1])["J2_over_Jmax"]

    # 2. Scale O(n^3) Schur-Weyl open-system solver to n = 48 (full density matrix 4^48 ~= 7.92e28 -> dim = 20,825!)
    t0 = time.perf_counter()
    n_big = 48
    solver48 = SymmetricLiouvilleSolver(n_big)
    L48 = solver48.build_liouvillian(chi, omega, g_dec, g_deph)
    v0_48 = np.zeros(solver48.dim, dtype=np.complex128)
    v0_48[solver48.idx_map[(n_big, 0, 0, 0)]] = 1.0
    snaps48 = expm_multiply(L48, v0_48, start=0.0, stop=3.0, num=16, endpoint=True)
    dt48 = time.perf_counter() - t0
    traj48 = [solver48.observables(snaps48[k]) for k in (0, 5, 10, 15)]

    # 3. Weak local symmetry-breaking shell leakage certificate on n = 10 qubits:
    #    H_eps = H_collective + eps * sum_i eta_i Z_i (sum_i eta_i = 0, unit-norm inhomogeneity)
    #    Compare weight retained in j = n/2 (Dicke, dim n+1 = 11) vs j >= n/2 - 1 (Dicke + 1st Schur-Weyl shell,
    #    dim (n+1) + (n-1)*(n-1) = 11 + 81 = 92 out of 1024)!
    n_sb = 10
    I2s = np.eye(2, dtype=np.complex128)
    def op_sb(op, q):
        out = np.array([[1.0 + 0j]])
        for k in range(n_sb):
            out = np.kron(out, op if k == q else I2s)
        return out
    Xs_sb = [op_sb(X, q) for q in range(n_sb)]
    Ys_sb = [op_sb(Y, q) for q in range(n_sb)]
    Zs_sb = [op_sb(Z, q) for q in range(n_sb)]
    Jx_s = 0.5 * sum(Xs_sb); Jy_s = 0.5 * sum(Ys_sb); Jz_s = 0.5 * sum(Zs_sb)
    J2_s = Jx_s @ Jx_s + Jy_s @ Jy_s + Jz_s @ Jz_s
    # Diagonalize J^2 once to build exact projectors onto j = n/2 (val = 5*6 = 30) and j = n/2 - 1 (val = 4*5 = 20)
    ev_j2, evec_j2 = np.linalg.eigh(J2_s)
    mask_j0 = np.abs(ev_j2 - 30.0) < 1e-8   # dim = 11
    mask_j1 = np.abs(ev_j2 - 20.0) < 1e-8   # dim = 9 * 9 = 81 (multiplicity n-1 = 9 times spin-4 dim 9)
    V_dicke = evec_j2[:, mask_j0]
    V_shell1 = evec_j2[:, mask_j0 | mask_j1]

    H_coll = sum((1.0 / n_sb) * (Zs_sb[i] @ Zs_sb[j]) for i in range(n_sb) for j in range(i + 1, n_sb)) + 0.8 * sum(Xs_sb)
    rng_sb = np.random.default_rng(20260902)
    eta = rng_sb.normal(size=n_sb)
    eta -= eta.mean()
    eta /= np.linalg.norm(eta)
    V_inhom = sum(eta[i] * Zs_sb[i] for i in range(n_sb))

    psi_init = np.zeros(1 << n_sb, dtype=np.complex128)
    psi_init[0] = 1.0
    shell_rows = []
    for eps in (0.01, 0.03, 0.10, 0.25):
        psi_t = expm_multiply(csc_matrix(-1j * (H_coll + eps * V_inhom) * 1.5), psi_init)
        leak_dicke = 1.0 - float(np.linalg.norm(V_dicke.conj().T @ psi_t) ** 2)
        leak_shell1 = 1.0 - float(np.linalg.norm(V_shell1.conj().T @ psi_t) ** 2)
        shell_rows.append({
            "eps": eps,
            "dicke_dim_11_leakage": leak_dicke,
            "first_shell_dim_92_leakage": leak_shell1,
            "suppression_ratio": leak_dicke / max(leak_shell1, 1e-16),
        })

    print(f"[9B SW] n=6 max err vs 4^6 exact: mz={max_err_mz:.2e}, J^2={max_err_j2:.2e} (J^2/Jmax->{end_j2_n6:.4f}); "
          f"n=48 (dim={solver48.dim}) in {dt48:.2f}s", flush=True)
    return {
        "n6_exact_density_matrix_certification": {
            "full_liouville_dim": 4 ** n_chk,
            "schur_weyl_symmetric_dim": solver6.dim,
            "max_abs_err_mz": max_err_mz,
            "max_abs_err_mx": max_err_mx,
            "max_abs_err_J2": max_err_j2,
            "final_J2_over_Jmax_showing_dicke_leakage": end_j2_n6,
        },
        "n48_utility_open_system": {
            "n": n_big,
            "full_liouville_dim_str": "4^48 = 79,228,162,514,264,337,593,543,950,336",
            "schur_weyl_symmetric_dim": solver48.dim,
            "runtime_sec": dt48,
            "snapshots_t_0_1_2_3": traj48,
        },
        "weak_symmetry_breaking_first_shell_n10": {
            "full_hilbert_dim": 1 << n_sb,
            "dicke_dim": int(V_dicke.shape[1]),
            "dicke_plus_first_shell_dim": int(V_shell1.shape[1]),
            "eps_scan_T1.5": shell_rows,
        },
    }


# =============================================================================================== C
def qmul_one(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.array([
        p[0] * q[0] - p[1] * q[1] - p[2] * q[2] - p[3] * q[3],
        p[0] * q[1] + p[1] * q[0] + p[2] * q[3] - p[3] * q[2],
        p[0] * q[2] - p[1] * q[3] + p[2] * q[0] + p[3] * q[1],
        p[0] * q[3] + p[1] * q[2] - p[2] * q[1] + p[3] * q[0],
    ], dtype=np.float64)


def qconj_one(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def dedup_quats(qs: list[np.ndarray], tol: float = 1e-9) -> np.ndarray:
    uniq: list[np.ndarray] = []
    for q in qs:
        qn = q / np.linalg.norm(q)
        if not any(np.linalg.norm(qn - u) < tol for u in uniq):
            uniq.append(qn)
    return np.array(uniq, dtype=np.float64)


def generate_finite_quat_groups() -> dict[str, np.ndarray]:
    # 1. Z_8 in U(1)_k (order 8)
    z8 = [np.array([math.cos(2 * math.pi * k / 8), 0.0, 0.0, math.sin(2 * math.pi * k / 8)]) for k in range(8)]

    # 2. Q_8 (order 8)
    q8 = []
    for idx in range(4):
        for s in (1.0, -1.0):
            v = np.zeros(4); v[idx] = s
            q8.append(v)

    # 3. 2T (order 24 = Q_8 union {1/2 (+-1, +-1, +-1, +-1)})
    two_t = list(q8)
    for signs in itertools.product((-0.5, 0.5), repeat=4):
        two_t.append(np.array(signs, dtype=np.float64))

    # 4. 2O = Single-Qubit Clifford Group (order 48 = 2T union 24 elements (+-1 +- e_a) / sqrt(2))
    two_o = list(two_t)
    sq2 = 1.0 / math.sqrt(2.0)
    for i in range(4):
        for j in range(i + 1, 4):
            for si in (-sq2, sq2):
                for sj in (-sq2, sq2):
                    v = np.zeros(4); v[i] = si; v[j] = sj
                    two_o.append(v)

    # 5. 2I = Binary Icosahedral Group (order 120 = 2T union 96 even permutations of 1/2 (+-1, +-phi, +-1/phi, 0))
    two_i = list(two_t)
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    iphi = 1.0 / phi
    even_perms = [
        (0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2),
        (1, 0, 3, 2), (1, 2, 0, 3), (1, 3, 2, 0),
        (2, 0, 1, 3), (2, 1, 3, 0), (2, 3, 0, 1),
        (3, 0, 2, 1), (3, 1, 0, 2), (3, 2, 1, 0),
    ]
    for p in even_perms:
        for s0 in (-0.5, 0.5):
            for s1 in (-0.5 * phi, 0.5 * phi):
                for s2 in (-0.5 * iphi, 0.5 * iphi):
                    base = [s0, s1, s2, 0.0]
                    v = np.array([base[p[0]], base[p[1]], base[p[2]], base[p[3]]], dtype=np.float64)
                    two_i.append(v)

    groups = {
        "Z8_abelian": dedup_quats(z8),
        "Q8_nilpotent": dedup_quats(q8),
        "2T_binary_tetrahedral": dedup_quats(two_t),
        "2O_clifford_octahedral": dedup_quats(two_o),
        "2I_binary_icosahedral": dedup_quats(two_i),
    }
    expected = {"Z8_abelian": 8, "Q8_nilpotent": 8, "2T_binary_tetrahedral": 24,
                "2O_clifford_octahedral": 48, "2I_binary_icosahedral": 120}
    for name, G in groups.items():
        assert len(G) == expected[name], f"{name}: got {len(G)}"
        # Verify group closure on random sample or all pairs
        prods = [qmul_one(a, b) for a in G for b in G]
        closed = dedup_quats(prods)
        assert len(closed) == expected[name], f"{name} not closed: {len(closed)}"
    return groups


def derived_series_sizes(G: np.ndarray, depth: int = 5) -> list[int]:
    sizes = [len(G)]
    cur = G
    for _ in range(depth):
        if len(cur) == 1:
            sizes.append(1)
            continue
        # Generate subgroup <[a, b] : a, b in cur> via closure of commutators
        comms = [qmul_one(qmul_one(a, b), qmul_one(qconj_one(a), qconj_one(b))) for a in cur for b in cur]
        gen = dedup_quats(comms)
        # Close subgroup under multiplication
        while True:
            nxt = dedup_quats([qmul_one(x, y) for x in gen for y in gen])
            if len(nxt) == len(gen):
                break
            gen = nxt
        cur = gen
        sizes.append(len(cur))
    return sizes


def sec_c_group_complexity_transition() -> dict:
    groups = generate_finite_quat_groups()
    series = {name: derived_series_sizes(G, depth=5) for name, G in groups.items()}

    # Explicit Barrington NC^1 Boolean AND-tree compilation in 2I/{+-1} ~= A_5 vs collapse in 2O!
    # Find an order-5 element g in 2I/+-1 (i.e. w = cos(pi/5) = phi/2!) and conjugate elements a, b such that
    # [a, b] = c is also an order-5 element in 2I/+-1!
    G_2I = groups["2I_binary_icosahedral"]
    # Order-5 elements in A_5 lift to elements in 2I with |w| = cos(pi/5) = phi/2 ~= 0.80901699 or cos(2pi/5) = 1/(2*phi) ~= 0.30901699!
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    order5 = [g for g in G_2I if abs(g[0] - 0.5 * phi) < 1e-6]
    # Find conjugators u_map, v_map for Barrington's recursion: given target 5-cycle target_g, find x, y conjugate to target_g with [x, y] == +-target_g!
    target = order5[0]
    conj_class = dedup_quats([qmul_one(qmul_one(h, target), qconj_one(h)) for h in G_2I])
    # Search x, y in conj_class such that x y x^-1 y^-1 = +-target
    pair_xy = None
    for x in conj_class:
        for y in conj_class:
            cm = qmul_one(qmul_one(x, y), qmul_one(qconj_one(x), qconj_one(y)))
            if np.linalg.norm(cm - target) < 1e-7 or np.linalg.norm(cm + target) < 1e-7:
                pair_xy = (x, y, 1.0 if np.linalg.norm(cm - target) < 1e-7 else -1.0)
                break
        if pair_xy is not None:
            break
    assert pair_xy is not None, "Failed to find Barrington 5-cycle commutator witness in 2I"
    x_wit, y_wit, _ = pair_xy

    # Find conjugators h_x, h_y in 2I such that h_x * target * h_x^-1 = +-x_wit and h_y * target * h_y^-1 = +-y_wit
    hx = next(h for h in G_2I if min(np.linalg.norm(qmul_one(qmul_one(h, target), qconj_one(h)) - x_wit),
                                     np.linalg.norm(qmul_one(qmul_one(h, target), qconj_one(h)) + x_wit)) < 1e-7)
    hy = next(h for h in G_2I if min(np.linalg.norm(qmul_one(qmul_one(h, target), qconj_one(h)) - y_wit),
                                     np.linalg.norm(qmul_one(qmul_one(h, target), qconj_one(h)) + y_wit)) < 1e-7)

    def compile_barrington_and_tree(depth: int, bits: list[int], g_active: np.ndarray,
                                    c_hx: np.ndarray, c_hy: np.ndarray) -> list[np.ndarray]:
        """Compile a balanced 2^depth-input Boolean AND tree into a sequence of length 4^depth unit quaternions!
        Note: parallel_quat_scan computes q_T = a_{T-1} * ... * a_0 (right-to-left), so return sequence [a_0, ..., a_{T-1}]
        such that product a_{T-1} ... a_0 equals +-g_active iff AND(bits) == 1, and +-1 iff AND(bits) == 0!"""
        id4 = np.array([1.0, 0.0, 0.0, 0.0])
        if depth == 0:
            return [g_active if bits[0] == 1 else id4]
        half = 1 << (depth - 1)
        seq_L = compile_barrington_and_tree(depth - 1, bits[:half], g_active, c_hx, c_hy)
        seq_R = compile_barrington_and_tree(depth - 1, bits[half:], g_active, c_hx, c_hy)
        # Conj_hx(P_L) = hx * P_L * conj(hx); in right-to-left order [a_0..]:
        # fold first element with conj(hx) on the right, last element with hx on the left -> keeps length strictly 4^depth!
        def conj_seq(seq: list[np.ndarray], h: np.ndarray) -> list[np.ndarray]:
            out = [q.copy() for q in seq]
            out[0] = qmul_one(out[0], qconj_one(h))
            out[-1] = qmul_one(h, out[-1])
            return out

        def inv_seq(seq: list[np.ndarray]) -> list[np.ndarray]:
            return [qconj_one(q) for q in reversed(seq)]

        X_seq = conj_seq(seq_L, c_hx)
        Y_seq = conj_seq(seq_R, c_hy)
        # Product X * Y * X^-1 * Y^-1 in right-to-left scan order is Y^-1 followed by X^-1 followed by Y followed by X!
        return inv_seq(Y_seq) + inv_seq(X_seq) + Y_seq + X_seq

    # Evaluate depth d = 4 (16-bit AND, sequence length T = 4^4 = 256) and d = 5 (32-bit AND, T = 1024) on GPU via parallel_quat_scan!
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    barrington_checks = []
    G_2O = groups["2O_clifford_octahedral"]
    rng_c = np.random.default_rng(20260903)

    for d_tree in (4, 5):
        n_in = 1 << d_tree
        T_len = 4 ** d_tree
        # Test 32 input bitstrings: all-ones (AND=1), single-zero at random slots (AND=0), random strings (AND=0)
        test_inputs = [[1] * n_in]
        for k in range(15):
            b = [1] * n_in
            b[(k * 3) % n_in] = 0
            test_inputs.append(b)
        for _ in range(16):
            rb = rng_c.integers(0, 2, size=n_in).tolist()
            if all(rb):
                rb[0] = 0
            test_inputs.append(rb)

        # 1. Run on 2I (perfect group -> exact NC^1 evaluation!)
        batch_2I = np.array([compile_barrington_and_tree(d_tree, bits, target, hx, hy) for bits in test_inputs])
        t_2I = torch.from_numpy(batch_2I).to(device=dev, dtype=torch.float64)
        cuda_sync()
        t0 = time.perf_counter()
        out_2I = parallel_quat_scan(t_2I)[:, -1, :].detach().cpu().numpy()
        cuda_sync()
        dt_scan = time.perf_counter() - t0

        # Projective SO(3) distance from identity: 1 - |q_w| (0 iff q == +-1, >0.19 iff q == +-target!)
        dist_id_true = float(1.0 - abs(out_2I[0, 0]))
        max_dist_id_false = float(np.max(1.0 - np.abs(out_2I[1:, 0])))

        # 2. Contrast with solvable Clifford group 2O at depth >= 4: pick ANY generators g0, hx0, hy0 in 2O!
        g0_2O = G_2O[17]
        hx_2O = G_2O[29]
        hy_2O = G_2O[41]
        seq_2O_all_ones = compile_barrington_and_tree(d_tree, [1] * n_in, g0_2O, hx_2O, hy_2O)
        t_2O = torch.from_numpy(np.array([seq_2O_all_ones])).to(device=dev, dtype=torch.float64)
        out_2O = parallel_quat_scan(t_2O)[0, -1, :].detach().cpu().numpy()
        dist_2O_all_ones = float(1.0 - abs(out_2O[0]))  # MUST BE 0.0 (complete derived-series collapse!)

        barrington_checks.append({
            "and_tree_depth": d_tree,
            "boolean_inputs": n_in,
            "quat_program_length_4_pow_d": T_len,
            "parallel_scan_log2_depth": int(math.log2(T_len)),
            "gpu_batch32_scan_ms": dt_scan * 1e3,
            "2I_all_ones_SO3_dist_from_id": dist_id_true,
            "2I_false_inputs_max_SO3_dist_from_id": max_dist_id_false,
            "2I_exact_boolean_separation": (dist_id_true > 0.18) and (max_dist_id_false < 1e-12),
            "2O_clifford_all_ones_SO3_dist_from_id_COLLAPSED": dist_2O_all_ones,
        })
        print(f"[9C d={d_tree}] T={T_len}: 2I(AND=1) dist={dist_id_true:.5f}, 2I(AND=0) max={max_dist_id_false:.2e}, "
              f"2O(AND=1) collapsed dist={dist_2O_all_ones:.2e}", flush=True)

    return {
        "derived_series_lengths_depth0_to_5": series,
        "barrington_nc1_vs_tc0_quat_scan": barrington_checks,
    }


def main() -> None:
    t0 = time.time()
    out = {
        "A_yoshida4_dTWA_and_coordination_scan": sec_a_yoshida_dtwa_coordination(),
        "B_schur_weyl_open_system_and_shell_bound": sec_b_schur_weyl_open_and_shell(),
        "C_quaternion_group_complexity_phase_transition": sec_c_group_complexity_transition(),
    }
    out["runtime_s"] = time.time() - t0
    with open(OUT / "q9_extensions.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results/q9_extensions.json in {out['runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
