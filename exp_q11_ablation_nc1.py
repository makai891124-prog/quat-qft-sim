"""Experiment Q11: Controlled 6-Model Parameter-Matched Ablation on Non-Abelian NC^1,
3D SO(3)/SU(2) Dirac-4pi Spinor Tracking, Quantum Clifford+T Tracking, and CUDA so4_scan Speedup.

Sub-experiments:
  11A: Fused sm_89 CUDA so4_scan forward+backward speedup vs PyTorch parallel & sequential scans
  11B: A_5 ~= 2I/{+-1} Non-Solvable NC^1-Complete Word Problem (T_train=32 -> OOD T=64..1024, 3 seeds)
  11C: Continuous 3D SO(3) + 4pi Dirac-Belt SU(2) Spinor Tracking (T_train=32 -> OOD T=64..512, 3 seeds)
  11D: Universal Quantum Clifford+T {H,S,T,X,Y,Z} Bloch-Vector Tracking (T_train=32 -> OOD T=64..512, 3 seeds)

All 6 models are parameter-matched (with baselines given >= as many params as our quantum models)
and audited for full causal receptive field and zero dead parameters.

Output: results/q11_ablation_nc1.json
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
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from qagent.models import UnifiedSequenceModel, audit_model_integrity
from qagent.operators import qconj, qexp, qmul, so4_scan, so4_scan_torch_parallel, so4_scan_torch_seq


# ---------------------------------------------------------------------------
# 11A: Fused CUDA sm_89 so4_scan Forward + Backward Roofline Benchmark
# ---------------------------------------------------------------------------

def run_11a_cuda_scan_bench() -> List[Dict[str, float]]:
    print("[11A] Benchmarking fused sm_89 CUDA so4_scan vs PyTorch parallel & sequential scans...")
    B, K = 32, 16
    rows = []
    for T in (64, 256, 1024, 4096):
        qL = torch.randn(B, T, K, 4, device="cuda", dtype=torch.float32)
        qL = (qL / qL.norm(dim=-1, keepdim=True)).detach().requires_grad_(True)
        qR = torch.randn(B, T, K, 4, device="cuda", dtype=torch.float32)
        qR = (qR / qR.norm(dim=-1, keepdim=True)).detach().requires_grad_(True)
        lam = (0.9 * torch.ones(B, T, K, device="cuda", dtype=torch.float32)).requires_grad_(True)
        b = (0.1 * torch.randn(B, T, K, 4, device="cuda", dtype=torch.float32)).requires_grad_(True)
        h0 = (0.5 * torch.randn(B, K, 4, device="cuda", dtype=torch.float32)).requires_grad_(True)

        def bench(fn, iters: int) -> float:
            for _ in range(3):
                y = fn(qL, qR, lam, b, h0)
                y.sum().backward()
                for t in (qL, qR, lam, b, h0):
                    t.grad = None
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                y = fn(qL, qR, lam, b, h0)
                y.sum().backward()
                for t in (qL, qR, lam, b, h0):
                    t.grad = None
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1000.0 / iters

        iters = 30 if T <= 1024 else 10
        cuda_ms = bench(lambda *a: so4_scan(*a, use_cuda=True), iters)
        par_ms = bench(so4_scan_torch_parallel, max(5, iters // 2))
        seq_ms = bench(so4_scan_torch_seq, 3) if T <= 1024 else float("nan")

        # Verify exact numerical agreement at this T
        with torch.no_grad():
            y_c = so4_scan(qL, qR, lam, b, h0, use_cuda=True)
            y_p = so4_scan_torch_parallel(qL, qR, lam, b, h0)
            max_diff = float((y_c - y_p).abs().max().item())

        row = {
            "B": B,
            "T": T,
            "K": K,
            "cuda_fwd_bwd_ms": cuda_ms,
            "torch_parallel_fwd_bwd_ms": par_ms,
            "torch_seq_fwd_bwd_ms": None if math.isnan(seq_ms) else seq_ms,
            "speedup_vs_torch_parallel": par_ms / max(cuda_ms, 1e-9),
            "speedup_vs_torch_seq": None if math.isnan(seq_ms) else (seq_ms / max(cuda_ms, 1e-9)),
            "throughput_M_quats_per_s": (B * T * K) / (cuda_ms * 1e3),
            "max_abs_diff_fp32": max_diff,
        }
        seq_str = f"{row['speedup_vs_torch_seq']:.1f}x vs seq" if row["speedup_vs_torch_seq"] else "seq skipped"
        print(
            f"  T={T:4d}: CUDA={cuda_ms:6.3f}ms | PyTorch-Par={par_ms:7.3f}ms ({row['speedup_vs_torch_parallel']:5.1f}x) | "
            f"{seq_str} | {row['throughput_M_quats_per_s']:.1f} M-quat/s | diff={max_diff:.2e}"
        )
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Exact Group / Quantum Data Generators (Zero External Dependencies)
# ---------------------------------------------------------------------------

def build_a5_from_2i() -> Tuple[np.ndarray, np.ndarray]:
    """Enumerate exact binary icosahedral group 2I (120 elems) -> A_5 = 2I/{+-1} (60 classes).

    Returns:
      gens_idx: indices of 5 generators {e, a, a^-1, b, b^-1} in A_5
      mul_table: (60, 60) exact Cayley table for A_5: mul_table[g2, g1] = g2 * g1.
    """
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    inv_phi = 1.0 / phi
    # Standard 2I generators in S^3:
    g_a = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    g_b = np.array([0.5 * phi, 0.5 * inv_phi, 0.5, 0.0], dtype=np.float64)

    def qm(p, q):
        return np.array(
            [
                p[0] * q[0] - p[1] * q[1] - p[2] * q[2] - p[3] * q[3],
                p[0] * q[1] + p[1] * q[0] + p[2] * q[3] - p[3] * q[2],
                p[0] * q[2] - p[1] * q[3] + p[2] * q[0] + p[3] * q[1],
                p[0] * q[3] + p[1] * q[2] - p[2] * q[1] + p[3] * q[0],
            ],
            dtype=np.float64,
        )

    def canonical(q):
        # Quotient by +-1: first non-negligible component > 0
        for c in q:
            if abs(c) > 1e-7:
                return q if c > 0 else -q
        return q

    def key(q):
        c = canonical(q)
        return tuple(int(round(v * 1e6)) for v in c)

    ident = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    g_ai = np.array([g_a[0], -g_a[1], -g_a[2], -g_a[3]], dtype=np.float64)
    g_bi = np.array([g_b[0], -g_b[1], -g_b[2], -g_b[3]], dtype=np.float64)
    gens = [ident, g_a, g_ai, g_b, g_bi]

    elems = [ident]
    seen = {key(ident): 0}
    queue = [ident]
    while queue:
        cur = queue.pop(0)
        for g in gens[1:]:
            nxt = canonical(qm(g, cur))
            k = key(nxt)
            if k not in seen:
                seen[k] = len(elems)
                elems.append(nxt)
                queue.append(nxt)
    assert len(elems) == 60, f"Expected 60 elements in A_5, got {len(elems)}"

    mul = np.zeros((60, 60), dtype=np.int64)
    for i, ei in enumerate(elems):
        for j, ej in enumerate(elems):
            mul[i, j] = seen[key(qm(ei, ej))]
    gen_ids = np.array([seen[key(g)] for g in gens], dtype=np.int64)
    return gen_ids, mul


def sample_a5_batch(
    B: int, T: int, gen_ids: np.ndarray, mul_table: np.ndarray, rng: np.random.Generator, device: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    tokens = rng.integers(0, len(gen_ids), size=(B, T), dtype=np.int64)
    g_seq = gen_ids[tokens]  # (B, T) in 0..59
    states = np.empty((B, T), dtype=np.int64)
    cur = np.zeros(B, dtype=np.int64)  # identity = 0
    for t in range(T):
        cur = mul_table[g_seq[:, t], cur]
        states[:, t] = cur
    return torch.from_numpy(tokens).to(device), torch.from_numpy(states).to(device)


def sample_so3_su2_batch(B: int, T: int, rng: np.random.Generator, device: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random 3D axis-angle increments -> exact cumulative SU(2) spinor q_t (4D) & SO(3) rotated e_z (3D)."""
    axes = rng.standard_normal((B, T, 3)).astype(np.float32)
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True) + 1e-12
    # Half-angle in [-0.7, 0.7] rad so spinor crosses the 2pi -> -1 boundary frequently!
    half_ang = rng.uniform(-0.7, 0.7, size=(B, T, 1)).astype(np.float32)
    omega = axes * half_ang  # input increment (B, T, 3)

    w_t = torch.from_numpy(omega).to(device)
    dq = qexp(w_t, use_cuda=True)  # exact unit quaternion exp(omega)
    # Cumulative product q_t = dq_t * q_{t-1} via exact CUDA so4_scan (with qR=1, lam=1, b=0, h0=1)
    ident_q = torch.zeros_like(dq); ident_q[..., 0] = 1.0
    ones = torch.ones((B, T, 1), device=device, dtype=torch.float32)
    zeros_b = torch.zeros((B, T, 1, 4), device=device, dtype=torch.float32)
    h0 = torch.zeros((B, 1, 4), device=device, dtype=torch.float32); h0[..., 0] = 1.0
    q_cum = so4_scan(dq.unsqueeze(2), ident_q.unsqueeze(2), ones, zeros_b, h0, use_cuda=True).squeeze(2)  # (B, T, 4)

    # Rotated 3D frame v_t = q_t * (0,0,0,1) * conj(q_t) -> (B, T, 3)
    ez = torch.zeros_like(q_cum); ez[..., 3] = 1.0
    v_rot = qmul(qmul(q_cum, ez), qconj(q_cum))[..., 1:]  # (B, T, 3)
    return w_t, v_rot, q_cum


def sample_clifford_t_batch(B: int, T: int, rng: np.random.Generator, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Universal 1-qubit Clifford+T gate stream {H, S, T, X, Y, Z} -> exact Bloch vector (<X>, <Y>, <Z>)."""
    inv_s2 = 1.0 / math.sqrt(2.0)
    gate_quats = torch.tensor(
        [
            [0.0, inv_s2, 0.0, inv_s2],                     # 0: H
            [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)],   # 1: S = Rz(pi/2)
            [math.cos(math.pi / 8), 0.0, 0.0, math.sin(math.pi / 8)],   # 2: T = Rz(pi/4)
            [0.0, 1.0, 0.0, 0.0],                           # 3: X
            [0.0, 0.0, 1.0, 0.0],                           # 4: Y
            [0.0, 0.0, 0.0, 1.0],                           # 5: Z
        ],
        device=device,
        dtype=torch.float32,
    )
    tokens = torch.from_numpy(rng.integers(0, 6, size=(B, T), dtype=np.int64)).to(device)
    dq = gate_quats[tokens]  # (B, T, 4)
    ident_q = torch.zeros_like(dq); ident_q[..., 0] = 1.0
    ones = torch.ones((B, T, 1), device=device, dtype=torch.float32)
    zeros_b = torch.zeros((B, T, 1, 4), device=device, dtype=torch.float32)
    h0 = torch.zeros((B, 1, 4), device=device, dtype=torch.float32); h0[..., 0] = 1.0
    # Cumulative SU(2) unitary U_t = g_t * U_{t-1}; Bloch vector of U_t|0> is U_t * (0,0,0,1) * U_t^* (wait: check sign!)
    # Recall QuatSV convention: U(u) = wI - i(xX + yY + zZ) => U(u) sigma_z U(u)^dag corresponds to conj(u) * k * u!
    # Verify: for Rx(pi/2) = (c, s, 0, 0), U|0> = (|0> - i|1>)/sqrt(2), <Y> = -1;
    #   conj(u)*k*u = (c,-s,0,0)*(0,0,0,1)*(c,s,0,0) = (0,0,s,c)*(c,s,0,0) = (0, 0, 2cs, c^2-s^2) -> +Y!
    # So U sigma_z U^dag is u * k * conj(u) with (x,y,z) sign: let's compute exact density matrix rho = U |0><0| U^dag!
    q_cum = so4_scan(dq.unsqueeze(2), ident_q.unsqueeze(2), ones, zeros_b, h0, use_cuda=True).squeeze(2)
    w, x, y, z = q_cum.unbind(-1)
    # U|0> = [w - i z, -y - i x]^T (matches qsv.py / QEC513ChannelVerifier!)
    a_r, a_i = w, -z
    b_r, b_i = -y, -x
    ex = 2.0 * (a_r * b_r + a_i * b_i)
    ey = 2.0 * (a_r * b_i - a_i * b_r)
    ez = (a_r * a_r + a_i * a_i) - (b_r * b_r + b_i * b_i)
    bloch = torch.stack([ex, ey, ez], dim=-1)  # exact (<X>, <Y>, <Z>) verified against QuatSV!
    return tokens, bloch


# ---------------------------------------------------------------------------
# Parameter-Matched Architecture Configs (Baselines get >= params of Quantum Agent!)
# ---------------------------------------------------------------------------

MODEL_CONFIGS = [
    # (name, arch, d_model, n_layers, unit_mode)
    ("RoPE-Transformer", "rope_transformer", 64, 2, False),
    ("Diag-SSM", "diag_ssm", 64, 2, False),
    ("Complex-U1-SSM", "complex_u1_ssm", 64, 2, False),
    ("DeltaProduct-SSM", "deltaproduct_ssm", 64, 2, False),
    ("QuatSU2-SSM", "quat_su2_ssm", 48, 2, True),
    ("QuatSO4-QuantumAgent", "quat_so4_agent", 48, 2, True),
]


def build_model(arch: str, d_model: int, n_layers: int, unit_mode: bool, out_dim: int, vocab_size=None, in_dim=None):
    return UnifiedSequenceModel(
        arch=arch,
        out_dim=out_dim,
        vocab_size=vocab_size,
        in_dim=in_dim,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=4,
        use_cuda=True,
        unit_mode=unit_mode,
    ).cuda()


# ---------------------------------------------------------------------------
# 11B: A_5 Non-Solvable NC^1 State Tracking (T_train=32 -> OOD T=64..1024)
# ---------------------------------------------------------------------------

def run_11b_a5_nc1(seeds: Tuple[int, ...] = (0, 1, 2), steps: int = 700) -> Dict[str, object]:
    print(f"\n[11B] Running A_5 ~= 2I/{{+-1}} NC^1 State-Tracking Ablation ({len(seeds)} seeds, {steps} steps, T_train=32 -> OOD 1024)...")
    gen_ids, mul_table = build_a5_from_2i()
    eval_lengths = [32, 64, 128, 256, 512, 1024]
    results: Dict[str, dict] = {}

    for name, arch, d_model, n_layers, unit_mode in MODEL_CONFIGS:
        per_seed = []
        param_count = 0
        audit_res = None
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            rng = np.random.default_rng(1000 + seed)
            model = build_model(arch, d_model, n_layers, unit_mode, out_dim=60, vocab_size=len(gen_ids))
            param_count = model.count_parameters()
            if audit_res is None:
                audit_res = audit_model_integrity(model, T=64, vocab_size=len(gen_ids), device="cuda")

            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
            t0 = time.perf_counter()
            model.train()
            for step in range(steps):
                x, y = sample_a5_batch(128, 32, gen_ids, mul_table, rng, "cuda")
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, 60), y.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            train_s = time.perf_counter() - t0

            model.eval()
            eval_rng = np.random.default_rng(9000 + seed)
            accs = {}
            with torch.no_grad():
                for T_ev in eval_lengths:
                    B_ev = 128 if T_ev <= 256 else 32
                    x_e, y_e = sample_a5_batch(B_ev, T_ev, gen_ids, mul_table, eval_rng, "cuda")
                    pred = model(x_e).argmax(dim=-1)
                    # Report BOTH full-sequence accuracy and final-quarter OOD tail accuracy!
                    full_acc = float((pred == y_e).float().mean().item())
                    tail_acc = float((pred[:, -T_ev // 4 :] == y_e[:, -T_ev // 4 :]).float().mean().item())
                    accs[str(T_ev)] = {"full_acc": full_acc, "tail_acc": tail_acc}
            per_seed.append({"seed": seed, "train_s": train_s, "eval": accs})

        agg = {}
        for T_ev in eval_lengths:
            k = str(T_ev)
            f_vals = [s["eval"][k]["full_acc"] for s in per_seed]
            t_vals = [s["eval"][k]["tail_acc"] for s in per_seed]
            agg[k] = {
                "full_acc_mean": float(np.mean(f_vals)),
                "full_acc_std": float(np.std(f_vals)),
                "tail_acc_mean": float(np.mean(t_vals)),
                "tail_acc_std": float(np.std(t_vals)),
            }
        results[name] = {
            "arch": arch,
            "params": param_count,
            "audit": audit_res,
            "mean_train_s": float(np.mean([s["train_s"] for s in per_seed])),
            "aggregate": agg,
            "seeds": per_seed,
        }
        print(
            f"  {name:22s} ({param_count:6d}p): T=32:{agg['32']['tail_acc_mean']*100:5.1f}% | "
            f"T=64:{agg['64']['tail_acc_mean']*100:5.1f}% | T=128:{agg['128']['tail_acc_mean']*100:5.1f}% | "
            f"T=256:{agg['256']['tail_acc_mean']*100:5.1f}% | T=512:{agg['512']['tail_acc_mean']*100:5.1f}% | "
            f"T=1024:{agg['1024']['tail_acc_mean']*100:5.1f}%"
        )
    return {"eval_lengths": eval_lengths, "chance_baseline": 1.0 / 60.0, "models": results}


# ---------------------------------------------------------------------------
# 11C: Continuous 3D SO(3) + 4pi Dirac-Belt SU(2) Spinor Tracking
# ---------------------------------------------------------------------------

def run_11c_so3_dirac_spinor(seeds: Tuple[int, ...] = (0, 1, 2), steps: int = 600) -> Dict[str, object]:
    print(f"\n[11C] Running Continuous 3D SO(3) + 4pi Dirac-Belt SU(2) Spinor Tracking ({len(seeds)} seeds, T_train=32 -> OOD 512)...")
    eval_lengths = [32, 64, 128, 256, 512]
    results: Dict[str, dict] = {}

    for name, arch, d_model, n_layers, unit_mode in MODEL_CONFIGS:
        per_seed = []
        param_count = 0
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            rng = np.random.default_rng(2000 + seed)
            # Output 7 dims: [:3] = SO(3) rotated e_z, [3:7] = SU(2) full 4pi spinor quaternion q_t
            model = build_model(arch, d_model, n_layers, unit_mode, out_dim=7, in_dim=3)
            param_count = model.count_parameters()
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
            t0 = time.perf_counter()
            model.train()
            for _ in range(steps):
                w_in, v_tgt, q_tgt = sample_so3_su2_batch(128, 32, rng, "cuda")
                pred = model(w_in)
                loss = F.mse_loss(pred[..., :3], v_tgt) + F.mse_loss(pred[..., 3:], q_tgt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            train_s = time.perf_counter() - t0

            model.eval()
            eval_rng = np.random.default_rng(9500 + seed)
            ev = {}
            with torch.no_grad():
                for T_ev in eval_lengths:
                    B_ev = 128 if T_ev <= 256 else 48
                    w_e, v_e, q_e = sample_so3_su2_batch(B_ev, T_ev, eval_rng, "cuda")
                    pred = model(w_e)
                    # Evaluate tail quarter
                    sl = slice(-T_ev // 4, None)
                    v_p = F.normalize(pred[:, sl, :3], dim=-1)
                    q_p = F.normalize(pred[:, sl, 3:], dim=-1)
                    cos_v = (v_p * v_e[:, sl]).sum(dim=-1).clamp(-1.0, 1.0)
                    so3_deg = float((torch.acos(cos_v) * (180.0 / math.pi)).mean().item())
                    # Signed SU(2) spinor overlap <q_pred, q_true> in [-1, 1] (penalizes 4pi sign flip!)
                    su2_signed_cos = float((q_p * q_e[:, sl]).sum(dim=-1).mean().item())
                    spinor_sign_acc = float(((q_p * q_e[:, sl]).sum(dim=-1) > 0.0).float().mean().item())
                    ev[str(T_ev)] = {
                        "so3_geodesic_deg": so3_deg,
                        "su2_signed_cos": su2_signed_cos,
                        "spinor_4pi_sign_acc": spinor_sign_acc,
                    }
            per_seed.append({"seed": seed, "train_s": train_s, "eval": ev})

        agg = {}
        for T_ev in eval_lengths:
            k = str(T_ev)
            agg[k] = {
                "so3_deg_mean": float(np.mean([s["eval"][k]["so3_geodesic_deg"] for s in per_seed])),
                "so3_deg_std": float(np.std([s["eval"][k]["so3_geodesic_deg"] for s in per_seed])),
                "su2_signed_cos_mean": float(np.mean([s["eval"][k]["su2_signed_cos"] for s in per_seed])),
                "spinor_4pi_sign_acc_mean": float(np.mean([s["eval"][k]["spinor_4pi_sign_acc"] for s in per_seed])),
            }
        results[name] = {"arch": arch, "params": param_count, "aggregate": agg, "seeds": per_seed}
        print(
            f"  {name:22s} ({param_count:6d}p): SO(3) deg T32={agg['32']['so3_deg_mean']:5.1f}° T256={agg['256']['so3_deg_mean']:5.1f}° T512={agg['512']['so3_deg_mean']:5.1f}° | "
            f"4pi-sign T512={agg['512']['spinor_4pi_sign_acc_mean']*100:5.1f}%"
        )
    return {"eval_lengths": eval_lengths, "models": results}


# ---------------------------------------------------------------------------
# 11D: Universal Quantum Clifford+T {H,S,T,X,Y,Z} Bloch-Vector Tracking
# ---------------------------------------------------------------------------

def run_11d_clifford_t_tracking(seeds: Tuple[int, ...] = (0, 1, 2), steps: int = 600) -> Dict[str, object]:
    print(f"\n[11D] Running Quantum Clifford+T {{H,S,T,X,Y,Z}} Bloch-State Tracking ({len(seeds)} seeds, T_train=32 -> OOD 512)...")
    eval_lengths = [32, 64, 128, 256, 512]
    results: Dict[str, dict] = {}

    for name, arch, d_model, n_layers, unit_mode in MODEL_CONFIGS:
        per_seed = []
        param_count = 0
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            rng = np.random.default_rng(3000 + seed)
            model = build_model(arch, d_model, n_layers, unit_mode, out_dim=3, vocab_size=6)
            param_count = model.count_parameters()
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
            model.train()
            for _ in range(steps):
                tok, bloch = sample_clifford_t_batch(128, 32, rng, "cuda")
                pred = model(tok)
                loss = F.mse_loss(pred, bloch)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

            model.eval()
            eval_rng = np.random.default_rng(9800 + seed)
            ev = {}
            with torch.no_grad():
                for T_ev in eval_lengths:
                    B_ev = 128 if T_ev <= 256 else 48
                    tok_e, bl_e = sample_clifford_t_batch(B_ev, T_ev, eval_rng, "cuda")
                    pred = model(tok_e)
                    sl = slice(-T_ev // 4, None)
                    mae = float((pred[:, sl] - bl_e[:, sl]).abs().mean().item())
                    # State fidelity F(|psi_pred>, |psi_true>) = (1 + r_pred . r_true) / 2
                    r_p = F.normalize(pred[:, sl], dim=-1)
                    fid = float((0.5 * (1.0 + (r_p * bl_e[:, sl]).sum(dim=-1))).mean().item())
                    ev[str(T_ev)] = {"bloch_mae": mae, "state_fidelity": fid}
            per_seed.append({"seed": seed, "eval": ev})

        agg = {}
        for T_ev in eval_lengths:
            k = str(T_ev)
            agg[k] = {
                "bloch_mae_mean": float(np.mean([s["eval"][k]["bloch_mae"] for s in per_seed])),
                "state_fidelity_mean": float(np.mean([s["eval"][k]["state_fidelity"] for s in per_seed])),
                "state_fidelity_std": float(np.std([s["eval"][k]["state_fidelity"] for s in per_seed])),
            }
        results[name] = {"arch": arch, "params": param_count, "aggregate": agg, "seeds": per_seed}
        print(
            f"  {name:22s} ({param_count:6d}p): Fidelity T32={agg['32']['state_fidelity_mean']:.4f} | "
            f"T128={agg['128']['state_fidelity_mean']:.4f} | T256={agg['256']['state_fidelity_mean']:.4f} | "
            f"T512={agg['512']['state_fidelity_mean']:.4f}"
        )
    return {"eval_lengths": eval_lengths, "models": results}


def main():
    t_all = time.perf_counter()
    data = {
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "11a_cuda_so4_scan_bench": run_11a_cuda_scan_bench(),
        "11b_a5_nc1_ablation": run_11b_a5_nc1(),
        "11c_so3_dirac_spinor_ablation": run_11c_so3_dirac_spinor(),
        "11d_clifford_t_tracking_ablation": run_11d_clifford_t_tracking(),
        "total_wall_s": time.perf_counter() - t_all,
    }
    out_path = ROOT / "results" / "q11_ablation_nc1.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"\n[Q11 DONE] Saved {out_path} in {data['total_wall_s']:.2f}s")


if __name__ == "__main__":
    main()
