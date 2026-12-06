"""Experiment Q10: Local Quantum-Advantage & Utility Empirical Certification Suite.

Runs 6 cross-verified local pillars on RTX 4070 Ti SUPER (16 GiB sm_89):
  10A: Single-GPU fused sm_89 2D Grid RCS & Porter-Thomas / Linear XEB up to n=28 (fp64) & n=30 (fp32)
  10B: 2026 Doped Clifford Sampling (DCS) magic & Pauli-branching complexity wall (n=16 exact vs SV, n=64 utility)
  10C: Exact [[5,1,3]] QEC coherent-error suppression & CPTP Choi/TP verification (cross-checked vs quat-qec-sim)
  10D: Fixed 1,024-qubit SO(2048) free-fermion Matchgate Lieb-Robinson lightcone (cross-checked vs qcuda)
  10E: Adaptive-Rank MPS entanglement entropy vs bond-dimension chi wall (cross-checked vs qcuda)
  10F: Differentiable GPU Pauli-Propagation (DiffPauliPropLayer) batched forward+backward benchmark

Output: results/q10_advantage.json
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import qcuda
from qagent.operators import DiffPauliPropLayer
from qagent.quantum_advantage import (
    AdaptiveMPS,
    DopedCliffordVerifier,
    MatchgateLightconeSim,
    QEC513ChannelVerifier,
    run_2d_rcs_xeb,
)
from qsv import QuatSV


def run_10a_rcs_xeb() -> list[dict]:
    print("[10A] Running single-GPU fused sm_89 2D Grid RCS & Porter-Thomas/XEB benchmarks...")
    configs = [
        (4, 5, 16, "fp64"),  # n=20
        (4, 6, 16, "fp64"),  # n=24
        (4, 7, 16, "fp64"),  # n=28 (4 GiB fp64)
        (5, 6, 12, "fp32"),  # n=30 (8 GiB fp32)
    ]
    out = []
    for rows, cols, depth, dtype in configs:
        gc.collect()
        torch.cuda.empty_cache()
        res = run_2d_rcs_xeb(rows, cols, depth, dtype=dtype, seed=2026)
        print(
            f"  2D {rows}x{cols} (n={res['n_qubits']}, D={depth}, {dtype}): "
            f"{res['elapsed_s']:.3f}s | {res['effective_dram_bw_gbs']:.1f} GB/s | "
            f"PT={res['porter_thomas_ratio']:.4f} | XEB={res['ideal_linear_xeb']:.4f} | "
            f"norm_err={res['norm2_err']:.2e}"
        )
        out.append(res)
        gc.collect()
        torch.cuda.empty_cache()
    return out


def run_10b_doped_clifford() -> dict:
    print("[10B] Running 2026 Doped Clifford Sampling (DCS) magic & complexity wall...")
    # 1) Exact n=16, depth=6 sweep verified against qcuda QuatSV (both untruncated & truncated w<=6)
    t_counts_16 = [0, 2, 4, 6, 8, 10, 12, 16, 20, 24]
    exact_16 = DopedCliffordVerifier.run_doping_sweep(
        n_qubits=16, depth=6, t_counts=t_counts_16, max_weight=None, eps_trunc=0.0, seed=2026, verify_exact_sv=True
    )
    trunc_16 = DopedCliffordVerifier.run_doping_sweep(
        n_qubits=16, depth=6, t_counts=t_counts_16, max_weight=6, eps_trunc=1e-5, seed=2026, verify_exact_sv=True
    )
    for r_ex, r_tr in zip(exact_16, trunc_16):
        print(
            f"  DCS n=16 N_T={r_ex['n_T']:2d}: exact_terms={r_ex['pauli_terms']:6d} (err={r_ex['pp_vs_sv_err']:.2e}, M2={r_ex['operator_magic_m2_bits']:.2f}b, {r_ex['pp_ms']:.1f}ms) | "
            f"trunc(w<=6) terms={r_tr['pauli_terms']:4d}, rel_disc={r_tr['relative_discarded_ratio']:.4f}, err={r_tr['pp_vs_sv_err']:.3e}"
        )

    # 2) Large-scale n=64, depth=6 DCS sweep: max_weight=6 keeps N_T=0 Clifford EXACT (0.00% disc)
    #    and reveals the genuine non-Clifford T-doping proliferation & truncation wall!
    t_counts_64 = [0, 2, 4, 6, 8, 10, 12, 16, 20, 24]
    sweep_64 = DopedCliffordVerifier.run_doping_sweep(
        n_qubits=64, depth=6, t_counts=t_counts_64, max_weight=6, eps_trunc=1e-4, seed=2026, verify_exact_sv=False
    )
    for r in sweep_64:
        print(
            f"  DCS n=64 N_T={r['n_T']:2d}: terms={r['pauli_terms']:6d}, peak={r['peak_terms']:6d}, "
            f"kept_L2={r['kept_l2_sq']:.4f}, rel_disc={r['relative_discarded_ratio']:.4f}, "
            f"M2={r['operator_magic_m2_bits']:.2f}b, time={r['pp_ms']:.1f}ms"
        )
    return {"n16_exact": exact_16, "n16_trunc_w6": trunc_16, "n64_trunc_w6": sweep_64}


def run_10c_qec513() -> dict:
    print("[10C] Running [[5,1,3]] QEC coherent-error suppression & CPTP certification...")
    qec = QEC513ChannelVerifier()
    rng = np.random.default_rng(2026)
    eps_list = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
    sweep = []
    cross_check_diff = None
    for eps in eps_list:
        axes = rng.standard_normal((16, 5, 3))
        axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
        err_q = np.concatenate([np.full((16, 5, 1), math.cos(eps / 2.0)), math.sin(eps / 2.0) * axes], axis=-1)
        res = qec.evaluate_coherent_error(err_q)
        res["coherent_angle_rad"] = eps
        sweep.append(res)
        print(
            f"  QEC513 eps={eps:5.3f}: 1-F_phys={res['physical_infidelity']:.3e}, "
            f"1-F_log={res['logical_infidelity']:.3e}, supp={res['suppression_factor']:8.2f}x, "
            f"TP_err={res['tp_error']:.1e}, CPTP={res['cptp_valid']}"
        )
        if eps == 0.05 and os.path.isdir(r"d:\manhua\quat-qec-sim"):
            sys.path.insert(0, r"d:\manhua\quat-qec-sim")
            import qec as ext_qec, qec_fast as ext_qf  # type: ignore
            code5 = None
            for k, v in vars(ext_qec).items():
                if isinstance(v, ext_qec.Code) and getattr(v, "n", 0) == 5:
                    code5 = v; break
                if callable(v) and "five" in k.lower():
                    code5 = v(); break
            if code5 is not None:
                fc = ext_qf.FastCode(code5)
                ptm_a = qec.logical_ptm(err_q)
                ptm_b = fc.ptm(err_q)
                cross_check_diff = float(np.max(np.abs(np.trace(ptm_a, axis1=1, axis2=2) - np.trace(ptm_b, axis1=1, axis2=2))))
                print(f"  Cross-check vs quat-qec-sim ({code5.name}) Tr(PTM) max diff = {cross_check_diff:.3e}")
    return {"sweep": sweep, "quat_qec_sim_cross_check_diff": cross_check_diff}


def run_10d_matchgate_lightcone() -> dict:
    print("[10D] Running fixed 1,024-qubit SO(2048) Matchgate Lieb-Robinson lightcone...")
    err_12 = MatchgateLightconeSim.verify_against_qcuda(n_qubits=12, steps=8)
    print(f"  Exact cross-check n=12, T=8 vs qcuda QuatSV: max |d<Z>| = {err_12:.3e}")
    lc_1024 = MatchgateLightconeSim.run_quench(
        n_qubits=1024, steps=50, theta_z=0.35, phi_xx=0.45, psi_yy=0.45,
        snapshot_steps=(0, 5, 15, 30, 50), device="cuda", dtype=torch.float64,
    )
    print(
        f"  1,024Q SO(2048) quench T=50: {lc_1024['elapsed_ms']:.1f}ms, orth_err={lc_1024['orthogonality_err']:.2e}, "
        f"front_radii={lc_1024['front_radii']}, stds={ {k: round(v, 5) for k, v in lc_1024['spatial_stds'].items()} }"
    )
    # Store central 161-qubit window around center=512 for crisp plotting while keeping JSON compact
    c = lc_1024["center"]
    window_snaps = {str(k): v[c - 80 : c + 81] for k, v in lc_1024["snapshots"].items()}
    return {
        "n12_qcuda_max_err": err_12,
        "n_qubits": lc_1024["n_qubits"],
        "steps": lc_1024["steps"],
        "center": c,
        "elapsed_ms": lc_1024["elapsed_ms"],
        "orthogonality_err": lc_1024["orthogonality_err"],
        "front_radii": {str(k): v for k, v in lc_1024["front_radii"].items()},
        "spatial_stds": {str(k): v for k, v in lc_1024["spatial_stds"].items()},
        "window_offset": c - 80,
        "window_snapshots": window_snaps,
    }


def run_10e_mps_entanglement_wall() -> list[dict]:
    print("[10E] Running Adaptive-Rank MPS entanglement entropy vs bond-dimension chi wall (n=14)...")
    n = 14
    depths = [2, 4, 8, 12]
    chis = [4, 8, 16, 32, 64]
    rng = np.random.default_rng(2026)
    max_d = max(depths)
    # Deterministic random brickwork angles
    ry_angles = rng.uniform(-math.pi, math.pi, size=(max_d, n))
    rz_angles = rng.uniform(-math.pi, math.pi, size=(max_d, n))
    cz_mat = np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)

    rows = []
    for D in depths:
        # Ground truth via exact qcuda QuatSV
        sv = QuatSV(n, dtype="fp64", device="cuda")
        for d in range(D):
            for q in range(n):
                sv.ry(q, float(ry_angles[d, q]))
                sv.rz(q, float(rz_angles[d, q]))
            for q in range(d % 2, n - 1, 2):
                sv.cz(q, q + 1)
        probs = sv.probabilities().cpu().numpy()
        idx = np.arange(1 << n)
        z_exact = np.array([float(((1.0 - 2.0 * ((idx >> (n - 1 - q)) & 1)) * probs).sum()) for q in range(n)])

        for chi in chis:
            t0 = time.perf_counter()
            mps = AdaptiveMPS(n, chi_max=chi)
            for d in range(D):
                for q in range(n):
                    th = float(ry_angles[d, q])
                    ph = float(rz_angles[d, q])
                    cy, sy = math.cos(th / 2.0), math.sin(th / 2.0)
                    U_y = np.array([[cy, -sy], [sy, cy]], dtype=np.complex128)
                    U_z = np.array([[np.exp(-0.5j * ph), 0.0], [0.0, np.exp(0.5j * ph)]], dtype=np.complex128)
                    mps.apply_1q(q, U_z @ U_y)
                for q in range(d % 2, n - 1, 2):
                    mps.apply_2q_nn(q, cz_mat)
            z_mps = np.array([mps.expect_z(q) for q in range(n)])
            ms = (time.perf_counter() - t0) * 1000.0
            mae = float(np.mean(np.abs(z_mps - z_exact)))
            max_e = float(np.max(np.abs(z_mps - z_exact)))
            rows.append(
                {
                    "n_qubits": n,
                    "depth": D,
                    "chi_max": chi,
                    "max_bond_reached": mps.max_bond_reached,
                    "mid_entropy_bits": mps.mid_entropy_bits,
                    "discarded_schmidt_weight": mps.total_discarded_weight,
                    "mae_z_vs_qcuda": mae,
                    "max_err_z_vs_qcuda": max_e,
                    "elapsed_ms": ms,
                }
            )
            print(
                f"  MPS n={n} D={D:2d} chi={chi:2d}: reached={mps.max_bond_reached:2d}, "
                f"S_mid={mps.mid_entropy_bits:.3f}b, disc={mps.total_discarded_weight:.3e}, mae={mae:.3e} ({ms:.1f}ms)"
            )
    return rows


def run_10f_diff_pauli_prop_bench() -> dict:
    print("[10F] Benchmarking DiffPauliPropLayer (PADO-Pauli style) batched GPU forward+backward...")
    results = []
    for n_q, depth, max_w in [(8, 2, 4), (12, 2, 3), (16, 2, 3)]:
        edges = [(i, i + 1) for i in range(n_q - 1)]
        t_c0 = time.perf_counter()
        layer = DiffPauliPropLayer(n_q, edges, depth=depth, max_weight=max_w).cuda()
        compile_ms = (time.perf_counter() - t_c0) * 1000.0
        B = 128
        th = torch.randn(B, layer.n_params, device="cuda", dtype=torch.float32, requires_grad=True)
        # warmup
        for _ in range(3):
            out, kept = layer(th)
            out.sum().backward()
            th.grad = None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            out, kept = layer(th)
            out.sum().backward()
            th.grad = None
        torch.cuda.synchronize()
        step_ms = (time.perf_counter() - t0) * 1000.0 / iters
        circuits_per_sec = B / (step_ms / 1000.0)
        row = {
            "n_qubits": n_q,
            "depth": depth,
            "max_weight": max_w,
            "n_params": layer.n_params,
            "final_pauli_terms": layer.final_pauli_count,
            "batch_size": B,
            "compile_ms": compile_ms,
            "fwd_bwd_batch_ms": step_ms,
            "circuits_per_sec_fwd_bwd": circuits_per_sec,
            "mean_kept_l2_sq": float(kept.mean().item()),
        }
        print(
            f"  DiffPauliProp n={n_q:2d} D={depth} w<={max_w}: terms={layer.final_pauli_count:4d}, "
            f"B={B} fwd+bwd={step_ms:.2f}ms ({circuits_per_sec:,.0f} circuits/s), kept_L2={row['mean_kept_l2_sq']:.4f}"
        )
        results.append(row)
    return {"benchmarks": results}


def main():
    t_all = time.perf_counter()
    data = {
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "10a_rcs_xeb": run_10a_rcs_xeb(),
        "10b_doped_clifford": run_10b_doped_clifford(),
        "10c_qec513": run_10c_qec513(),
        "10d_matchgate_1024q_lightcone": run_10d_matchgate_lightcone(),
        "10e_mps_entanglement_wall": run_10e_mps_entanglement_wall(),
        "10f_diff_pauli_prop": run_10f_diff_pauli_prop_bench(),
        "total_wall_s": time.perf_counter() - t_all,
    }
    out_path = ROOT / "results" / "q10_advantage.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"\n[Q10 DONE] Saved {out_path} in {data['total_wall_s']:.2f}s")


if __name__ == "__main__":
    main()
