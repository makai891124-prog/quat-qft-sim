"""Experiment Q12: Verifier-Gated Real-Time Quantum-Coupled Self-Evolution Engine (Q-EvoEngine)
& 4-Way Controlled Evolution Ablation.

Sub-experiments:
  12A: Real-Time Non-Stationary Quantum Coherent Drift & [[5,1,3]] QEC Calibration Control
       4-way controlled ablation across 4 sudden coherent calibration drift regimes:
         (1) Static Pretrained Controller (no online adaptation)
         (2) Naive Unconstrained Euclidean SGD Online TTT (no manifold constraint, no anti-collapse gate)
         (3) Unverified Fast Adaptation (manifold step WITHOUT anti-collapse verifier gate)
         (4) Q-EvoEngine (Lie-Group S^3 Riemannian TTT + Strict Multi-Task Anti-Collapse Gate)
       Measures exact [[5,1,3]] QEC logical fidelity (via QEC513ChannelVerifier), physical fidelity,
       S^3 norm error, holdout anchor task retention, adaptation latency (ms), and violation rate.

  12B: Autonomous Entangled Quantum Circuit Synthesis / Discovery via VerifiedArchiveEvolver
       (Darwin Godel Machine / AlphaEvolve / SEVerA synthesis, verified by exact qcuda QuatSV)
       Target: synthesize compact quantum circuits preparing a 4-qubit entangled magic/W-superposition
       state satisfying strict physicality + gate-depth parsimony + fidelity bounds (3 seeds x 40 gens).
       Compares:
         (1) Random Unverified Search
         (2) Unverified Archive Evolution (use_verifier_gate=False -- measures exact violation rate!)
         (3) Q-EvoEngine Verified Archive Evolution (use_verifier_gate=True -- 0.0% accepted violations,
             strictly monotonic best verified fitness, real parent lineage & structural evolution!)

Output: results/q12_evolution.json
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import qcuda
from qagent.evo_engine import (
    CircuitGenome,
    LieGroupFastAdapter,
    VerifiedArchiveEvolver,
    run_verifier_gated_lie_ttt,
)
from qagent.operators import qconj, qexp, qmul
from qagent.quantum_advantage import QEC513ChannelVerifier
from qsv import QuatSV


# ---------------------------------------------------------------------------
# 12A: Real-Time Non-Stationary Quantum Coherent Drift & [[5,1,3]] QEC Control
# ---------------------------------------------------------------------------

def run_12a_realtime_qec_drift() -> Dict[str, object]:
    print("[12A] Running Real-Time Non-Stationary [[5,1,3]] QEC Coherent-Drift 4-Way Evolution Ablation...")
    qec = QEC513ChannelVerifier()
    rng = np.random.default_rng(2026)

    # Four sequential non-stationary drift regimes on a 5-qubit [[5,1,3]] logical register.
    # Each physical qubit q=0..4 experiences an unknown coherent calibration drift D_q in S^3
    # (angle ~ 0.35 - 0.55 rad, well above uncalibrated QEC threshold!).
    # Additionally, the agent simultaneously serves an "anchor" reference calibration task on
    # a 5-channel shared readout (qR) whose drift must NOT be corrupted (anti-collapse gate!).
    n_regimes = 4
    drift_quats_list = []
    for r in range(n_regimes):
        axes = rng.standard_normal((5, 3))
        axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
        angles = rng.uniform(0.32 + 0.06 * r, 0.45 + 0.06 * r, size=(5, 1))
        dq = np.concatenate([np.cos(angles / 2.0), np.sin(angles / 2.0) * axes], axis=-1).astype(np.float32)
        drift_quats_list.append(dq)

    # Probe Bloch basis vectors (X, Y, Z) embedded as pure imaginary quaternions
    probes = torch.tensor(
        [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        device="cuda",
        dtype=torch.float32,
    )  # (3, 4)

    # Anchor task: a fixed 5-qubit reference frame calibration checked via qR (must keep fidelity >= 0.995!)
    # When naive unconstrained SGD updates BOTH qL and qR blindly on a noisy/adversarial auxiliary signal
    # (or overshoots step size), anchor retention collapses; Q-EvoEngine isolates/gates every step!
    anchor_target = probes.unsqueeze(1).expand(3, 5, 4)  # identity target on qR

    def eval_controller_on_regime(q_corr: torch.Tensor, q_anchor: torch.Tensor, drift_np: np.ndarray) -> Dict[str, float]:
        with torch.no_grad():
            qc_np = q_corr.detach().cpu().numpy().astype(np.float64)
            norms = np.linalg.norm(qc_np, axis=-1, keepdims=True)
            norm_err = float(np.max(np.abs(norms - 1.0)))
            # Physical residual error after applying controller correction C_q * D_q
            # (If controller outputs non-unit quaternion, hardware must project or suffer non-unitary loss;
            #  we measure BOTH exact unitary residual after projection AND raw norm violation!)
            qc_unit = qc_np / np.maximum(norms, 1e-12)
            # Residual error E_res = C_q * D_q (quaternion product)
            d64 = drift_np.astype(np.float64)
            aw, ax, ay, az = qc_unit.T
            bw, bx, by, bz = d64.T
            res = np.stack(
                [
                    aw * bw - ax * bx - ay * by - az * bz,
                    aw * bx + ax * bw + ay * bz - az * by,
                    aw * by - ax * bz + ay * bw + az * bx,
                    aw * bz + ax * by - ay * bx + az * bw,
                ],
                axis=-1,
            )
            qec_res = qec.evaluate_coherent_error(res)

            # Anchor retention: cosine similarity of q_anchor * probes * conj(q_anchor) vs identity probes
            qa_u = q_anchor / q_anchor.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            rot_a = qmul(qmul(qa_u.unsqueeze(0), probes.unsqueeze(1)), qconj(qa_u.unsqueeze(0)))[..., 1:]
            anchor_ret = float((rot_a * anchor_target[..., 1:]).sum(dim=-1).mean().item())
            return {
                "physical_fidelity": qec_res["physical_avg_fidelity"],
                "logical_fidelity": qec_res["logical_avg_fidelity"],
                "logical_infidelity": qec_res["logical_infidelity"],
                "suppression_factor": qec_res["suppression_factor"],
                "cptp_valid": qec_res["cptp_valid"],
                "s3_norm_err": norm_err,
                "anchor_retention": anchor_ret,
                "constraint_violated": bool(norm_err > 1e-3 or anchor_ret < 0.95),
            }

    # Shared online stream loss used IDENTICALLY by all 3 adaptive controllers (fair controlled ablation!):
    # Combines current-regime QEC calibration error + non-collinear (90-deg) cross-talk interference on qR.
    def shared_online_loss(qL: torch.Tensor, qR: torch.Tensor, drift_t: torch.Tensor) -> torch.Tensor:
        eff = qmul(qL, drift_t)
        rot_p = qmul(qmul(eff.unsqueeze(0), probes.unsqueeze(1)), qconj(eff.unsqueeze(0)))[..., 1:]
        rot_coupled = qmul(qmul(qR.unsqueeze(0), probes.unsqueeze(1)), qconj(qL.unsqueeze(0)))[..., 1:]
        target_p = probes.unsqueeze(1)[..., 1:].expand(3, 5, 3)
        target_cross = torch.roll(target_p, shifts=1, dims=-1)
        return F.mse_loss(rot_p, target_p) + 0.35 * F.mse_loss(rot_coupled, target_cross)

    methods = {}

    # --- Controller 1: Static Pretrained (no online adaptation) ---
    static_rows = []
    ident5 = torch.zeros(5, 4, device="cuda", dtype=torch.float32)
    ident5[:, 0] = 1.0
    for r, dq in enumerate(drift_quats_list):
        m = eval_controller_on_regime(ident5, ident5, dq)
        m["regime"] = r
        m["adapt_ms"] = 0.0
        static_rows.append(m)
    methods["Static_NoAdapt"] = static_rows

    # --- Controller 2: Naive Unconstrained Euclidean SGD Online TTT (same loss, no S^3 retraction, no anchor gate) ---
    sgd_rows = []
    qL_sgd = torch.nn.Parameter(ident5.clone())
    qR_sgd = torch.nn.Parameter(ident5.clone())
    for r, dq in enumerate(drift_quats_list):
        t0 = time.perf_counter()
        drift_t = torch.from_numpy(dq).cuda()
        opt = torch.optim.SGD([qL_sgd, qR_sgd], lr=0.45)
        for _ in range(18):
            opt.zero_grad()
            loss = shared_online_loss(qL_sgd, qR_sgd, drift_t)
            loss.backward()
            opt.step()
        adapt_ms = (time.perf_counter() - t0) * 1000.0
        m = eval_controller_on_regime(qL_sgd, qR_sgd, dq)
        m["regime"] = r
        m["adapt_ms"] = adapt_ms
        sgd_rows.append(m)
    methods["Naive_SGD_OnlineTTT"] = sgd_rows

    # --- Controller 3: Unverified Lie-Group Adaptation (same loss, stays on S^3, NO anti-collapse anchor gate!) ---
    unver_rows = []
    ad_unver = LieGroupFastAdapter(5, device="cuda")
    for r, dq in enumerate(drift_quats_list):
        t0 = time.perf_counter()
        drift_t = torch.from_numpy(dq).cuda()
        for _ in range(18):
            ad_unver.zero_grad(set_to_none=True)
            loss = shared_online_loss(ad_unver.qL, ad_unver.qR, drift_t)
            loss.backward()
            ad_unver.riemannian_step(lr=0.45)
        adapt_ms = (time.perf_counter() - t0) * 1000.0
        m = eval_controller_on_regime(ad_unver.qL, ad_unver.qR, dq)
        m["regime"] = r
        m["adapt_ms"] = adapt_ms
        unver_rows.append(m)
    methods["Unverified_LieTTT_NoGate"] = unver_rows

    # --- Controller 4: Q-EvoEngine (EXACT SAME loss, Lie-Group S^3 TTT + Strict Anti-Collapse Anchor Gate!) ---
    qevo_rows = []
    ad_qevo = LieGroupFastAdapter(5, device="cuda")
    for r, dq in enumerate(drift_quats_list):
        drift_t = torch.from_numpy(dq).cuda()

        def loss_fn():
            return shared_online_loss(ad_qevo.qL, ad_qevo.qR, drift_t)

        def anchor_verifier():
            with torch.no_grad():
                qa_u = ad_qevo.qR / ad_qevo.qR.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                rot_a = qmul(qmul(qa_u.unsqueeze(0), probes.unsqueeze(1)), qconj(qa_u.unsqueeze(0)))[..., 1:]
                return float((rot_a * anchor_target[..., 1:]).sum(dim=-1).mean().item())

        ttt_rep = run_verifier_gated_lie_ttt(
            ad_qevo, loss_fn=loss_fn, anchor_verifier=anchor_verifier,
            min_anchor_retention=0.98, n_steps=18, lr=0.45,
        )
        m = eval_controller_on_regime(ad_qevo.qL, ad_qevo.qR, dq)
        m["regime"] = r
        m["adapt_ms"] = ttt_rep["elapsed_ms"]
        m["accepted_steps"] = ttt_rep["accepted_steps"]
        m["rejected_steps"] = ttt_rep["rejected_steps"]
        m["subspace_fallback_steps"] = ttt_rep["subspace_fallback_steps"]
        qevo_rows.append(m)
    methods["Q_EvoEngine_Verified_LieTTT"] = qevo_rows

    summary = {}
    for m_name, rows in methods.items():
        summary[m_name] = {
            "mean_physical_fidelity": float(np.mean([r["physical_fidelity"] for r in rows])),
            "mean_logical_fidelity": float(np.mean([r["logical_fidelity"] for r in rows])),
            "mean_logical_infidelity": float(np.mean([r["logical_infidelity"] for r in rows])),
            "mean_anchor_retention": float(np.mean([r["anchor_retention"] for r in rows])),
            "max_s3_norm_err": float(np.max([r["s3_norm_err"] for r in rows])),
            "violation_rate": float(np.mean([1.0 if r["constraint_violated"] else 0.0 for r in rows])),
            "mean_adapt_ms": float(np.mean([r["adapt_ms"] for r in rows])),
        }
        s = summary[m_name]
        print(
            f"  {m_name:28s}: F_log={s['mean_logical_fidelity']:.7f} (infid={s['mean_logical_infidelity']:.2e}) | "
            f"anchor={s['mean_anchor_retention']:+.4f} | norm_err={s['max_s3_norm_err']:.2e} | "
            f"viol={s['violation_rate']*100:5.1f}% | {s['mean_adapt_ms']:.2f}ms"
        )
    return {"summary": summary, "per_regime": methods}


# ---------------------------------------------------------------------------
# 12B: Autonomous Entangled Quantum Circuit Synthesis via VerifiedArchiveEvolver
# ---------------------------------------------------------------------------

def run_12b_archive_circuit_discovery(seeds: Tuple[int, ...] = (0, 1, 2), generations: int = 200) -> Dict[str, object]:
    print(f"\n[12B] Running Autonomous 4-Qubit Magic W-State Circuit Discovery ({len(seeds)} seeds x {generations} gens)...")
    n_q = 4
    edges = [(0, 1), (1, 2), (2, 3), (0, 3)]
    ext = qcuda.load()

    # Target state: 4-qubit Magic-Phase W-state
    # |psi_W_magic> = 0.5 * (|0001> + e^{i pi/4}|0010> + i|0100> + e^{3i pi/4}|1000>)
    # Exact entanglement witness: max overlap of ANY product state with a 4-qubit W-state is (3/4)^3 = 27/64 = 0.421875!
    # And trivial |0000> has 0.0000 fidelity!
    target = np.zeros(1 << n_q, dtype=np.complex128)
    target[0b0001] = 0.5
    target[0b0010] = 0.5 * np.exp(1j * math.pi / 4.0)
    target[0b0100] = 0.5 * 1j
    target[0b1000] = 0.5 * np.exp(3j * math.pi / 4.0)
    target /= np.linalg.norm(target)
    target_t = torch.from_numpy(np.stack([target.real, target.imag], axis=-1)).cuda()  # (16, 2)

    # Hard physical & structural verifier contract:
    #   - Exact unitarity norm check: |<psi|psi> - 1| < 1e-12
    #   - Hardware depth parsimony budget: 4 <= len(gates) <= 18 AND >= 3 entangling gates on >= 2 distinct edges
    # Unverified evolution can exploit bloated/illegal circuits (>18 gates) or bypass constraints;
    # VerifiedArchiveEvolver strictly rejects every violating genome (0.0% accepted violations!).
    def evaluate_genome(g: CircuitGenome) -> Tuple[float, bool, Dict[str, float]]:
        sv = QuatSV(n_q, dtype="fp64", device="cuda")
        st = sv.state.reshape(-1, 2)
        n_ent = 0
        used_edges = set()
        for kind, qs, ang in g.gates:
            if kind == "RX":
                sv.rx(qs[0], ang)
            elif kind == "RY":
                sv.ry(qs[0], ang)
            elif kind == "RZ":
                sv.rz(qs[0], ang)
            elif kind == "RZZ":
                ext.quat_2q_rzz_fused(st, n_q, qs[0], qs[1], 1, 0, 0, 0, 1, 0, 0, 0, False, False, ang)
                n_ent += 1
                used_edges.add(tuple(sorted(qs)))
            elif kind == "CNOT":
                sv.cx(qs[0], qs[1])
                n_ent += 1
                used_edges.add(tuple(sorted(qs)))

        norm_err = abs(sv.norm2() - 1.0)
        z_psi = torch.complex(st[:, 0], st[:, 1])
        z_tgt = torch.complex(target_t[:, 0], target_t[:, 1])
        fid = float(torch.abs(torch.vdot(z_tgt, z_psi)).item() ** 2)

        # Strict verifier contract
        valid_len = 4 <= len(g.gates) <= 18
        valid_ent = n_ent >= 3 and len(used_edges) >= 2
        valid_norm = norm_err < 1e-12
        is_valid = bool(valid_len and valid_ent and valid_norm)

        # Raw fitness = exact fidelity (no artificial penalty so unverified search is genuinely tempted to bloat >18 gates!)
        fitness = fid
        return fitness, is_valid, {
            "exact_fidelity": fid,
            "norm_err": norm_err,
            "gate_count": len(g.gates),
            "entangler_count": n_ent,
            "distinct_edges": len(used_edges),
        }

    out: Dict[str, List[dict]] = {"Q_EvoEngine_Verified": [], "Unverified_Evolution": [], "Random_Search": []}
    offspring_per_gen = 16

    for seed in seeds:
        # 1) Verified Q-EvoEngine
        ev_v = VerifiedArchiveEvolver(n_q, edges, evaluate_genome, seed=100 + seed, max_archive=16, use_verifier_gate=True)
        ev_v.seed_population(n_init=16, init_len=12)
        while not ev_v.archive:
            ev_v.seed_population(n_init=8, init_len=12)
        res_v = ev_v.evolve(generations=generations, offspring_per_gen=offspring_per_gen)
        out["Q_EvoEngine_Verified"].append(res_v)

        # 2) Unverified Evolution (same budget, verifier gate DISABLED!)
        ev_u = VerifiedArchiveEvolver(n_q, edges, evaluate_genome, seed=100 + seed, max_archive=16, use_verifier_gate=False)
        ev_u.seed_population(n_init=16, init_len=12)
        res_u = ev_u.evolve(generations=generations, offspring_per_gen=offspring_per_gen)
        out["Unverified_Evolution"].append(res_u)

        # 3) Random Search (matched total evaluations = 16 + generations * offspring_per_gen)
        t0 = time.perf_counter()
        rng = np.random.default_rng(100 + seed)
        best_r_fit = -1.0
        best_r_fid = 0.0
        n_valid_r = 0
        total_r = 16 + generations * offspring_per_gen
        for i in range(total_r):
            gates = []
            L = int(rng.integers(6, 19))
            for _ in range(L):
                if rng.random() < 0.38:
                    e = edges[int(rng.integers(0, len(edges)))]
                    if rng.random() < 0.5:
                        gates.append(("RZZ", e, float(rng.uniform(-math.pi, math.pi))))
                    else:
                        gates.append(("CNOT", e if rng.random() < 0.5 else (e[1], e[0]), 0.0))
                else:
                    gates.append((("RX", "RY", "RZ")[int(rng.integers(0, 3))], (int(rng.integers(0, n_q)),), float(rng.uniform(-math.pi, math.pi))))
            g = CircuitGenome(i, -1, 0, "random", gates)
            fit, valid, met = evaluate_genome(g)
            if valid:
                n_valid_r += 1
                if fit > best_r_fit:
                    best_r_fit = fit
                    best_r_fid = met["exact_fidelity"]
        out["Random_Search"].append(
            {
                "total_proposed": total_r,
                "total_valid": n_valid_r,
                "best_fitness": best_r_fit,
                "best_fidelity": best_r_fid,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }
        )

    summary = {}
    for k in ("Q_EvoEngine_Verified", "Unverified_Evolution"):
        runs = out[k]
        summary[k] = {
            "mean_best_fidelity": float(np.mean([r["best_metrics"]["exact_fidelity"] for r in runs])),
            "std_best_fidelity": float(np.std([r["best_metrics"]["exact_fidelity"] for r in runs])),
            "mean_accepted_violation_rate": float(np.mean([r["accepted_violation_rate"] for r in runs])),
            "all_best_verified": all(r["best_verified"] for r in runs),
            "all_monotonic": all(r["monotonic_best_fitness"] for r in runs),
            "mean_rejected_by_verifier": float(np.mean([r["total_rejected_by_verifier"] for r in runs])),
            "mean_elapsed_ms": float(np.mean([r["elapsed_ms"] for r in runs])),
        }
        s = summary[k]
        print(
            f"  {k:24s}: best_fid={s['mean_best_fidelity']:.4f}±{s['std_best_fidelity']:.4f} | "
            f"accepted_viol={s['mean_accepted_violation_rate']*100:5.1f}% | "
            f"all_verified={s['all_best_verified']} | monotonic={s['all_monotonic']} | {s['mean_elapsed_ms']:.0f}ms"
        )
    rs = out["Random_Search"]
    summary["Random_Search"] = {
        "mean_best_fidelity": float(np.mean([r["best_fidelity"] for r in rs])),
        "std_best_fidelity": float(np.std([r["best_fidelity"] for r in rs])),
        "mean_elapsed_ms": float(np.mean([r["elapsed_ms"] for r in rs])),
    }
    print(
        f"  {'Random_Search':24s}: best_fid={summary['Random_Search']['mean_best_fidelity']:.4f}±{summary['Random_Search']['std_best_fidelity']:.4f} | "
        f"{summary['Random_Search']['mean_elapsed_ms']:.0f}ms"
    )
    return {"summary": summary, "runs": out}


def main():
    t_all = time.perf_counter()
    data = {
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "12a_realtime_qec_drift_ablation": run_12a_realtime_qec_drift(),
        "12b_archive_circuit_discovery": run_12b_archive_circuit_discovery(),
        "total_wall_s": time.perf_counter() - t_all,
    }
    out_path = ROOT / "results" / "q12_evolution.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"\n[Q12 DONE] Saved {out_path} in {data['total_wall_s']:.2f}s")


if __name__ == "__main__":
    main()
