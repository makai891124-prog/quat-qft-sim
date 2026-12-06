"""Q4 Acceleration & Utility-Scale Exact Verification:
1. Fused CUDA C++ extension (qcuda) certification vs complex128 RefSV & PyTorch fp64 (machine precision).
2. Brickwork RCS throughput (GB/s vs RTX 4070 Ti SUPER 672 GB/s roofline) & scaling exact state-vector
   simulation to n = 28, 29 (fp64) and n = 30 (fp32, >10^9 amplitudes), certified via Porter-Thomas
   collision probability and exact mirror-circuit unitary inversion U^dag U |0^n> = |0^n>.
3. Bit-packed uint64 SIMD Stabilizer Tableau (FastTableau) certified against QuatSV at n = 12,
   completing the previously missing n = 4096 and n = 8192 exact half-chain entanglement entropies.
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qcuda  # noqa: E402
from exp_q4_fold import Tableau as LegacyTableau  # noqa: E402
from fast_tableau import FastTableau  # noqa: E402
from qsv import GATE_TABLE, QuatSV, RefSV, axis_angle_quat, cuda_sync  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
THEORETICAL_BW_GBS = 672.0  # RTX 4070 Ti SUPER (256-bit GDDR6X @ 21 Gbps)


def haar_quats(rng: np.random.Generator, k: int) -> np.ndarray:
    q = rng.normal(size=(k, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


# =============================================================================================== A
def sec_a_cuda_certification() -> dict:
    rng = np.random.default_rng(20260401)
    n = 14
    ref = RefSV(n)
    sv_pt = QuatSV(n, "fp64", "cuda", use_cuda_ext=False)
    sv_cu = QuatSV(n, "fp64", "cuda", use_cuda_ext=True)
    sv_32 = QuatSV(n, "fp32", "cuda", use_cuda_ext=True)
    assert sv_cu._ext is not None, "qcuda extension failed to load"

    names = list(GATE_TABLE.keys())
    for step in range(120):
        kind = step % 6
        if kind == 0:
            q = int(rng.integers(0, n))
            u = haar_quats(rng, 1)[0]
            ph = float(rng.uniform(-math.pi, math.pi))
            ref.apply1(q, np.exp(1j * ph) * ref.su2(u))
            for sv in (sv_pt, sv_cu, sv_32):
                sv.apply(q, u, ph)
        elif kind == 1:
            q = int(rng.integers(0, n))
            nm = names[int(rng.integers(0, len(names)))]
            ref.gate(nm, q)
            for sv in (sv_pt, sv_cu, sv_32):
                sv.named(nm, q)
        elif kind == 2:
            c, t = rng.choice(n, size=2, replace=False).tolist()
            u = haar_quats(rng, 1)[0]
            ph = float(rng.uniform(-math.pi, math.pi))
            ref.apply1(t, np.exp(1j * ph) * ref.su2(u), (c,))
            for sv in (sv_pt, sv_cu, sv_32):
                sv.apply(t, u, ph, (c,))
        elif kind == 3:
            c1, c2, t = rng.choice(n, size=3, replace=False).tolist()
            ref.gate("X", t, (c1, c2))
            for sv in (sv_pt, sv_cu, sv_32):
                sv.ccx(c1, c2, t)
        elif kind == 4:
            a, b = rng.choice(n, size=2, replace=False).tolist()
            phi = float(rng.uniform(-math.pi, math.pi))
            ref.cphase(a, b, phi)
            for sv in (sv_pt, sv_cu, sv_32):
                sv.cphase(a, b, phi)
        else:
            a, b = rng.choice(n, size=2, replace=False).tolist()
            ua, ub = haar_quats(rng, 2)
            ref.apply1(a, ref.su2(ua))
            ref.apply1(b, ref.su2(ub))
            ref.cphase(a, b, math.pi)
            sv_pt.apply(a, ua)
            sv_pt.apply(b, ub)
            sv_pt.cz(a, b)
            sv_cu.apply_2q_cz_fused(a, b, ua, ub, True)
            sv_32.apply_2q_cz_fused(a, b, ua, ub, True)

    cuda_sync()
    psi_ref = ref.flat()
    psi_pt = sv_pt.amplitudes()
    psi_cu = sv_cu.amplitudes()
    return {
        "n_qubits": n,
        "gates_tested": 120,
        "max_abs_diff_qcuda_vs_ref_complex128": float(np.max(np.abs(psi_cu - psi_ref))),
        "max_abs_diff_qcuda_vs_pytorch_fp64": float(np.max(np.abs(psi_cu - psi_pt))),
        "fidelity_qcuda_fp64_vs_ref": sv_cu.fidelity_with(psi_ref),
        "fidelity_qcuda_fp32_vs_ref": sv_32.fidelity_with(psi_ref),
        "norm_drift_qcuda_fp64": abs(sv_cu.norm2() - 1.0),
    }


# =============================================================================================== B
def run_brickwork_rcs(
    n: int,
    depth: int,
    dtype: str,
    mode: str,
    seed: int = 42,
) -> dict:
    """mode in {'pytorch', 'qcuda_1q', 'qcuda_fused2q'}."""
    gc.collect()
    torch.cuda.empty_cache()
    rng = np.random.default_rng(seed + n)
    quats = [haar_quats(rng, n) for _ in range(depth)]
    use_ext = mode != "pytorch"
    sv = QuatSV(n, dtype, "cuda", track_phase=False, use_cuda_ext=use_ext)
    cuda_sync()
    t0 = time.perf_counter()
    for d in range(depth):
        qs = quats[d]
        if mode == "qcuda_fused2q":
            even_pairs = [(k, k + 1) for k in range(0, n - 1, 2)]
            odd_pairs = [(k, k + 1) for k in range(1, n - 1, 2)]
            if d % 2 == 0:
                for idx, (a, b) in enumerate(even_pairs):
                    sv.apply_2q_cz_fused(a, b, qs[a], qs[b], True)
                if n % 2 == 1:
                    sv.apply(n - 1, qs[n - 1])
            else:
                sv.apply(0, qs[0])
                for a, b in odd_pairs:
                    sv.apply_2q_cz_fused(a, b, qs[a], qs[b], True)
                if n % 2 == 0:
                    sv.apply(n - 1, qs[n - 1])
        else:
            for q in range(n):
                sv.apply(q, qs[q])
            start = 0 if (d % 2 == 0) else 1
            for a in range(start, n - 1, 2):
                sv.cz(a, a + 1)
    cuda_sync()
    elapsed = time.perf_counter() - t0
    sec_per_layer = elapsed / depth

    # Effective DRAM bytes read + written per brickwork layer:
    # state bytes = 2^n * 2 * sizeof(dtype).
    bytes_per_amp = 16 if dtype == "fp64" else 8
    state_bytes = (1 << n) * bytes_per_amp
    if mode == "qcuda_fused2q":
        # Even layer: floor(n/2) fused passes + (n%2) 1Q pass; odd layer: floor((n-1)/2) fused passes + (2 - n%2) 1Q passes.
        avg_passes = 0.5 * ((n // 2 + (n % 2)) + ((n - 1) // 2 + (2 - (n % 2))))
    else:
        # n 1Q passes (full state R+W) + ~n/2 CZ passes (1/4 state R+W)
        avg_passes = n + 0.25 * (n // 2)
    eff_bw_gbs = (2.0 * state_bytes * avg_passes) / sec_per_layer / 1e9

    nrm2 = sv.norm2()
    scaled_collision = sv.collision_prob() * float(1 << n)
    haar_expected = (2.0 * float(1 << n)) / (float(1 << n) + 1.0)
    del sv
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "n": n,
        "depth": depth,
        "dtype": dtype,
        "mode": mode,
        "state_gib": state_bytes / (1024 ** 3),
        "total_sec": elapsed,
        "sec_per_layer": sec_per_layer,
        "effective_dram_bw_gbs": eff_bw_gbs,
        "roofline_fraction": eff_bw_gbs / THEORETICAL_BW_GBS,
        "norm_drift": abs(nrm2 - 1.0),
        "scaled_collision_2n_sum_p2": scaled_collision,
        "porter_thomas_expected": haar_expected,
    }


def mirror_inversion_check(n: int = 28, half_depth: int = 6) -> dict:
    """Apply U (half_depth layers of Haar + CZ) then exact U^dag on 2^28 states; verify |<0^n|U^dag U|0^n>|^2 = 1."""
    gc.collect()
    torch.cuda.empty_cache()
    rng = np.random.default_rng(20260428)
    layers = [haar_quats(rng, n) for _ in range(half_depth)]
    sv = QuatSV(n, "fp64", "cuda", track_phase=False, use_cuda_ext=True)
    cuda_sync()
    t0 = time.perf_counter()
    for d in range(half_depth):
        qs = layers[d]
        if d % 2 == 0:
            for a in range(0, n - 1, 2):
                sv.apply_2q_cz_fused(a, a + 1, qs[a], qs[a + 1], True)
        else:
            sv.apply(0, qs[0])
            for a in range(1, n - 1, 2):
                sv.apply_2q_cz_fused(a, a + 1, qs[a], qs[a + 1], True)
            sv.apply(n - 1, qs[n - 1])
    mid_collision = sv.collision_prob() * float(1 << n)
    mid_p0 = float(sv.state.reshape(-1, 2)[0].to(torch.float64).pow(2).sum().item())
    # Apply exact inverse in reverse order: CZ first, then U(q_conj)
    for d in range(half_depth - 1, -1, -1):
        qs = layers[d]
        start = 0 if (d % 2 == 0) else 1
        for a in range(start, n - 1, 2):
            sv.cz(a, a + 1)
        for q in range(n):
            w, x, y, z = qs[q]
            sv.apply(q, (w, -x, -y, -z))
    cuda_sync()
    dt = time.perf_counter() - t0
    p0_return = float(sv.state.reshape(-1, 2)[0].to(torch.float64).pow(2).sum().item())
    nrm2 = sv.norm2()
    del sv
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "n": n,
        "half_depth": half_depth,
        "total_layers": 2 * half_depth,
        "mid_circuit_p0": mid_p0,
        "mid_circuit_scaled_collision": mid_collision,
        "return_prob_p0": p0_return,
        "return_infidelity_1_minus_p0": abs(1.0 - p0_return),
        "norm_drift": abs(nrm2 - 1.0),
        "seconds": dt,
    }


def sec_b_speedup_and_utility_rcs() -> dict:
    comparison = []
    for n in (20, 22, 24, 26):
        d = 10 if n < 26 else 8
        r_pt = run_brickwork_rcs(n, d, "fp64", "pytorch")
        r_c1 = run_brickwork_rcs(n, d, "fp64", "qcuda_1q")
        r_f2 = run_brickwork_rcs(n, d, "fp64", "qcuda_fused2q")
        comparison.append({
            "n": n,
            "depth": d,
            "pytorch_sec_per_layer": r_pt["sec_per_layer"],
            "qcuda_1q_sec_per_layer": r_c1["sec_per_layer"],
            "qcuda_fused2q_sec_per_layer": r_f2["sec_per_layer"],
            "speedup_1q_vs_pytorch": r_pt["sec_per_layer"] / r_c1["sec_per_layer"],
            "speedup_fused2q_vs_pytorch": r_pt["sec_per_layer"] / r_f2["sec_per_layer"],
            "fused2q_dram_bw_gbs": r_f2["effective_dram_bw_gbs"],
            "fused2q_roofline_fraction": r_f2["roofline_fraction"],
            "max_diff_check_collision": abs(r_pt["scaled_collision_2n_sum_p2"] - r_f2["scaled_collision_2n_sum_p2"]),
        })
        print(f"[RCS cmp] n={n}: PyTorch={r_pt['sec_per_layer']*1e3:.2f}ms -> "
              f"Fused2Q={r_f2['sec_per_layer']*1e3:.2f}ms ({comparison[-1]['speedup_fused2q_vs_pytorch']:.1f}x, "
              f"{r_f2['effective_dram_bw_gbs']:.1f} GB/s)", flush=True)

    frontier = []
    for n, d, dt in ((27, 12, "fp64"), (28, 12, "fp64"), (29, 10, "fp64"), (30, 10, "fp32")):
        row = run_brickwork_rcs(n, d, dt, "qcuda_fused2q")
        frontier.append(row)
        print(f"[RCS frontier] n={n} ({dt}, {row['state_gib']:.1f} GiB): "
              f"{row['sec_per_layer']:.3f}s/layer ({row['effective_dram_bw_gbs']:.1f} GB/s), "
              f"2^n sum p^2 = {row['scaled_collision_2n_sum_p2']:.5f} (Haar=2.0)", flush=True)

    mirror28 = mirror_inversion_check(28, 6)
    print(f"[Mirror n=28] mid 2^n sum p^2={mirror28['mid_circuit_scaled_collision']:.4f}, "
          f"1 - p(0^28)={mirror28['return_infidelity_1_minus_p0']:.3e} ({mirror28['seconds']:.2f}s)", flush=True)

    # 2D 4x7 torus brickwork at n = 28 (fp64, depth 20 = 5 cycles of 4-direction 2D bonds -> global Porter-Thomas = 2.0!)
    gc.collect()
    torch.cuda.empty_cache()
    rng2d = np.random.default_rng(20262802)
    sv2d = QuatSV(28, "fp64", "cuda", track_phase=False, use_cuda_ext=True)
    bonds_2d = [
        [(4 * r + c, 4 * r + c + 1) for r in range(7) for c in (0, 2)],
        [(4 * r + c, 4 * r + ((c + 1) % 4)) for r in range(7) for c in (1, 3)],
        [(4 * r + c, 4 * (r + 1) + c) for r in range(0, 6, 2) for c in range(4)],
        [(4 * r + c, 4 * ((r + 1) % 7) + c) for r in (1, 3, 5) for c in range(4)],
    ]
    cuda_sync()
    t2d = time.perf_counter()
    pt_trace = []
    for layer_idx in range(20):
        qs = haar_quats(rng2d, 28)
        used = set()
        for a, b in bonds_2d[layer_idx % 4]:
            sv2d.apply_2q_cz_fused(a, b, qs[a], qs[b], True)
            used.add(a); used.add(b)
        for q in range(28):
            if q not in used:
                sv2d.apply(q, qs[q])
        if (layer_idx + 1) in (4, 8, 12, 16, 20):
            pt_trace.append({"depth": layer_idx + 1, "scaled_collision": sv2d.collision_prob() * float(1 << 28)})
    cuda_sync()
    dt2d = time.perf_counter() - t2d
    del sv2d
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[2D 4x7 n=28] Porter-Thomas trace: {[(r['depth'], round(r['scaled_collision'], 4)) for r in pt_trace]} ({dt2d:.2f}s)", flush=True)

    return {
        "speedup_comparison_n20_to_26": comparison,
        "frontier_n27_to_30": frontier,
        "mirror_inversion_n28_fp64": mirror28,
        "porter_thomas_2d_4x7_n28_fp64": {"seconds": dt2d, "trace": pt_trace},
    }


# =============================================================================================== C
def exact_sv_entropy_bits(psi: np.ndarray, n: int, l: int) -> float:
    M = psi.reshape(1 << l, 1 << (n - l))
    s = np.linalg.svd(M, compute_uv=False)
    p = s * s
    p = p[p > 1e-15]
    return float(-np.sum(p * np.log2(p)))


def sec_c_fast_tableau() -> dict:
    rng = np.random.default_rng(20260403)
    # 1. Exact cross-certification vs QuatSV at n = 12
    n_chk = 12
    max_stab_err = 0.0
    max_ent_err = 0.0
    for _ in range(15):
        ft = FastTableau(n_chk)
        sv = QuatSV(n_chk, "fp64", "cuda", use_cuda_ext=True)
        for _ in range(60):
            op = int(rng.integers(0, 5))
            if op == 0:
                q = int(rng.integers(0, n_chk))
                ft.h(q); sv.h(q)
            elif op == 1:
                q = int(rng.integers(0, n_chk))
                ft.s(q); sv.s(q)
            elif op == 2:
                q = int(rng.integers(0, n_chk))
                ft.sdg(q); sv.sdg(q)
            elif op == 3:
                a, b = rng.choice(n_chk, size=2, replace=False).tolist()
                ft.cx(a, b); sv.cx(a, b)
            else:
                a, b = rng.choice(n_chk, size=2, replace=False).tolist()
                ft.cz(a, b); sv.cz(a, b)
        for sign, pstr in ft.stabilizer_strings():
            exp_val = sign * sv.expect_pauli(pstr)
            max_stab_err = max(max_stab_err, abs(exp_val - 1.0))
        psi = sv.amplitudes()
        for cut in (3, 6):
            e_ft = float(ft.entropy_bits(cut))
            e_sv = exact_sv_entropy_bits(psi, n_chk, cut)
            max_ent_err = max(max_ent_err, abs(e_ft - e_sv))

    # 2. Scaling benchmark vs LegacyTableau & n = 4096, 8192 exact half-chain entropy
    scaling = []
    for n in (128, 256, 512, 1024, 2048, 4096, 8192):
        depth = min(n, 256)
        rng_s = np.random.default_rng(9000 + n)
        # Pre-generate brickwork Clifford circuit choices so both engines execute identical gates
        ops_1q = rng_s.integers(0, 3, size=(depth, n))  # 0: H, 1: S, 2: H then S
        t0 = time.perf_counter()
        ft = FastTableau(n)
        for q in range(n):
            ft.h(q)
        for d in range(depth):
            row_ops = ops_1q[d]
            for q in range(n):
                op = int(row_ops[q])
                if op == 0:
                    ft.h(q)
                elif op == 1:
                    ft.s(q)
                else:
                    ft.h(q); ft.s(q)
            start = 0 if (d % 2 == 0) else 1
            for a in range(start, n - 1, 2):
                ft.cx(a, a + 1)
        t_sim = time.perf_counter() - t0
        t1 = time.perf_counter()
        ent_half = int(ft.entropy_bits(n // 2))
        t_ent = time.perf_counter() - t1

        leg_sim, leg_ent = None, None
        if n <= 1024:
            tl0 = time.perf_counter()
            lt = LegacyTableau(n)
            for q in range(n):
                lt.h(q)
            for d in range(depth):
                row_ops = ops_1q[d]
                for q in range(n):
                    op = int(row_ops[q])
                    if op == 0:
                        lt.h(q)
                    elif op == 1:
                        lt.s(q)
                    else:
                        lt.h(q); lt.s(q)
                start = 0 if (d % 2 == 0) else 1
                for a in range(start, n - 1, 2):
                    lt.cx(a, a + 1)
            leg_sim = time.perf_counter() - tl0
            tl1 = time.perf_counter()
            ent_leg = int(lt.entropy_bits(n // 2))
            leg_ent = time.perf_counter() - tl1
            assert ent_leg == ent_half, f"Mismatch at n={n}: {ent_leg} != {ent_half}"

        row = {
            "n": n,
            "depth": depth,
            "entropy_half_bits": ent_half,
            "fast_sim_sec": t_sim,
            "fast_entropy_sec": t_ent,
            "fast_total_sec": t_sim + t_ent,
            "legacy_sim_sec": leg_sim,
            "legacy_entropy_sec": leg_ent,
            "total_speedup_vs_legacy": ((leg_sim + leg_ent) / (t_sim + t_ent)) if leg_sim is not None else None,
        }
        scaling.append(row)
        sp_str = f" ({row['total_speedup_vs_legacy']:.1f}x vs legacy)" if row["total_speedup_vs_legacy"] else ""
        print(f"[FastTableau] n={n} d={depth}: S_half={ent_half} bits, "
              f"sim={t_sim:.3f}s, rank={t_ent:.3f}s{sp_str}", flush=True)

    return {
        "n12_certification_vs_quatsv": {
            "circuits_tested": 15,
            "max_stabilizer_expectation_err": max_stab_err,
            "max_entropy_bits_err": max_ent_err,
        },
        "scaling_up_to_8192": scaling,
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    t0 = time.time()
    out = {
        "device": torch.cuda.get_device_name(0),
        "theoretical_dram_bw_gbs": THEORETICAL_BW_GBS,
        "A_cuda_kernel_certification": sec_a_cuda_certification(),
        "B_quatsv_speedup_and_utility_rcs": sec_b_speedup_and_utility_rcs(),
        "C_fast_tableau_8192_certification": sec_c_fast_tableau(),
    }
    out["runtime_s"] = time.time() - t0
    with open(OUT / "q4_accel.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results/q4_accel.json in {out['runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
