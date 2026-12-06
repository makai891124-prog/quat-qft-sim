"""Generate Phase-III publication PDF figures from results/q{10,11,12,13}_*.json.

    python make_phase3_figs.py    # writes results/fig/fig_p3_*.pdf and copies them to report/fig/
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = RES / "fig"
REP = ROOT / "report" / "fig"

plt.rcParams.update({
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "legend.fontsize": 6.8,
    "figure.dpi": 160,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "lines.linewidth": 1.45,
})

# Consistent color palette across all figures
C_NAVY = "#1B365D"
C_TEAL = "#0D7377"
C_CRIM = "#B91C1C"
C_AMBER = "#D97706"
C_VIOLET = "#7C3AED"
C_SLATE = "#475569"
C_CYAN = "#0891B2"

MODEL_STYLE = {
    "RoPE-Transformer": (C_SLATE, "o", "--"),
    "Diag-SSM": (C_AMBER, "s", "-."),
    "Complex-U1-SSM": (C_CYAN, "^", ":"),
    "DeltaProduct-SSM": (C_VIOLET, "D", "--"),
    "QuatSU2-SSM": (C_TEAL, "v", "-"),
    "QuatSO4-QuantumAgent": (C_CRIM, "*", "-"),
    "Hybrid-QuatSO4+Attn": (C_NAVY, "P", "-"),
}


def load(name: str):
    p = RES / name
    if not p.exists():
        print(f"skip: {name} missing")
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name)
    plt.close(fig)
    shutil.copy2(FIG / name, REP / name)
    print("wrote", name)


# ---------------------------------------------------------------------------
# Figure P3-1: Quantum Advantage & Complexity Boundary Suite (Q10)
# ---------------------------------------------------------------------------

def fig_p3_1_advantage() -> None:
    d = load("q10_advantage.json")
    if d is None:
        return

    fig, axes = plt.subplots(2, 3, figsize=(10.6, 5.8))

    # (a) 10A: 2D Grid RCS Roofline Bandwidth & Porter-Thomas / XEB
    ax = axes[0, 0]
    rcs = d["10a_rcs_xeb"]
    labels = [f"{r['rows']}x{r['cols']}\n(n={r['n_qubits']}, {r['dtype']})" for r in rcs]
    bws = [r["effective_dram_bw_gbs"] for r in rcs]
    xebs = [r["ideal_linear_xeb"] for r in rcs]
    x = np.arange(len(rcs))
    bars = ax.bar(x, bws, width=0.55, color=[C_NAVY, C_NAVY, C_TEAL, C_CYAN], alpha=0.88)
    ax.axhline(672.0, color=C_CRIM, ls="--", lw=1.0, label="RTX 4070 Ti SUPER Peak (672 GB/s)")
    for b, bw, xeb, r in zip(bars, bws, xebs, rcs):
        ax.text(b.get_x() + b.get_width() / 2, bw + 14, f"{bw:.0f}\nXEB={xeb:.2f}", ha="center", va="bottom", fontsize=6.3)
    ax.set_xticks(x, labels, fontsize=7.0)
    ax.set_ylabel("Effective DRAM BW (GB/s)")
    ax.set_ylim(0, 740)
    ax.set_title("(a) 10A: Single-GPU 2D Grid RCS Roofline")
    ax.legend(loc="upper right", fontsize=6.2)

    # (b) 10B: 2026 Doped Clifford Sampling (DCS) Magic & Pauli Proliferation
    ax = axes[0, 1]
    dcs_ex = d["10b_doped_clifford"]["n16_exact"]
    dcs_64 = d["10b_doped_clifford"].get("n64_trunc_w6") or d["10b_doped_clifford"].get("n64_trunc_w10")
    nt = [r["n_T"] for r in dcs_ex]
    terms = [r["pauli_terms"] for r in dcs_ex]
    m2 = [r["operator_magic_m2_bits"] for r in dcs_ex]
    l1 = ax.semilogy(nt, terms, "o-", color=C_NAVY, label="Exact Pauli terms (n=16)")
    ax.set_xlabel(r"Non-Clifford $T$-gate count $N_T$")
    ax.set_ylabel("Exact Pauli String Count", color=C_NAVY)
    ax.tick_params(axis="y", labelcolor=C_NAVY)
    ax2 = ax.twinx()
    l2 = ax2.plot(nt, m2, "s--", color=C_CRIM, label=r"Operator magic $M_2$ (bits)")
    nt64 = [r["n_T"] for r in dcs_64]
    rdisc = [r["relative_discarded_ratio"] * 10.0 for r in dcs_64]  # scaled to 0..10 for dual-axis clarity
    l3 = ax2.plot(nt64, [r["relative_discarded_ratio"] * 8.0 for r in dcs_64], "^:", color=C_AMBER, label=r"$8\times$ rel. disc. (n=64, $w\leq 6$)")
    ax2.set_ylabel(r"Magic $M_2$ (bits) / Scaled Trunc.", color=C_CRIM)
    ax2.tick_params(axis="y", labelcolor=C_CRIM)
    ax2.grid(False)
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=6.1)
    ax.set_title("(b) 10B: Doped Clifford Magic & Truncation")

    # (c) 10C: [[5,1,3]] QEC Coherent-Error Suppression
    ax = axes[0, 2]
    qec = d["10c_qec513"]["sweep"]
    eps = [r["coherent_angle_rad"] for r in qec]
    inf_p = [r["physical_infidelity"] for r in qec]
    inf_l = [r["logical_infidelity"] for r in qec]
    ax.loglog(eps, inf_p, "o--", color=C_SLATE, label=r"Physical $1-F_{\mathrm{phys}} \propto \epsilon^2$")
    ax.loglog(eps, inf_l, "s-", color=C_TEAL, label=r"[[5,1,3]] Logical $1-F_{\mathrm{log}} \propto \epsilon^4$")
    ax.annotate(
        f"16,524x\nsuppression",
        xy=(eps[0], inf_l[0]),
        xytext=(0.014, 1.5e-9),
        arrowprops=dict(arrowstyle="->", color=C_CRIM, lw=1.0),
        fontsize=6.8,
        color=C_CRIM,
        fontweight="bold",
    )
    ax.set_xlabel(r"Coherent rotation error $\epsilon$ (rad)")
    ax.set_ylabel("Channel Infidelity (1 - F)")
    ax.set_title(r"(c) 10C: [[5,1,3]] QEC Exact CPTP Suppression")
    ax.legend(loc="lower right", fontsize=6.4)

    # (d) 10D: 1,024-Qubit SO(2048) Matchgate Linear Lieb-Robinson Lightcone
    ax = axes[1, 0]
    lc = d["10d_matchgate_1024q_lightcone"]
    c = lc["center"]
    off = lc["window_offset"]
    snaps = lc["window_snapshots"]
    xs = np.arange(off, off + len(next(iter(snaps.values())))) - c
    pal = [C_SLATE, C_CYAN, C_TEAL, C_AMBER, C_CRIM]
    for (t_str, prof), col in zip(snaps.items(), pal):
        exc = 0.5 * (1.0 - np.array(prof))
        ax.plot(xs, exc, color=col, lw=1.25, label=f"t={t_str} (R={lc['front_radii'][t_str]})")
    ax.set_xlabel("Relative qubit offset (j - 512)")
    ax.set_ylabel(r"Excitation density $(1-\langle Z_j\rangle)/2$")
    ax.set_title(f"(d) 10D: 1,024Q SO(2048) Lightcone ({lc['elapsed_ms']:.0f} ms)")
    ax.set_xlim(-60, 60)
    ax.legend(loc="upper right", fontsize=6.0)

    # (e) 10E: Adaptive-Rank MPS Entanglement Entropy vs Bond-Dim chi Wall
    ax = axes[1, 1]
    mps_rows = d["10e_mps_entanglement_wall"]
    for depth_val, col, mk in ((2, C_SLATE, "o"), (4, C_CYAN, "s"), (8, C_AMBER, "^"), (12, C_CRIM, "D")):
        sub = [r for r in mps_rows if r["depth"] == depth_val]
        chis = [r["chi_max"] for r in sub]
        maes = [max(r["mae_z_vs_qcuda"], 1e-16) for r in sub]
        s_mid = max(r["mid_entropy_bits"] for r in sub)
        ax.semilogy(chis, maes, f"{mk}-", color=col, label=f"D={depth_val:2d} (S={s_mid:.2f}b)")
    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 8, 16, 32, 64], ["4", "8", "16", "32", "64"])
    ax.set_xlabel(r"MPS bond dimension cap $\chi_{\max}$")
    ax.set_ylabel(r"MAE $|\langle Z\rangle_{\mathrm{MPS}} - \langle Z\rangle_{\mathrm{exact}}|$")
    ax.set_title("(e) 10E: MPS Entanglement Wall (n=14)")
    ax.legend(loc="lower left", fontsize=6.2)

    # (f) 10F: DiffPauliPropLayer (PADO-Pauli style) Batched GPU Throughput
    ax = axes[1, 2]
    dpp = d["10f_diff_pauli_prop"]["benchmarks"]
    xs_f = np.arange(len(dpp))
    lbls_f = [f"n={r['n_qubits']}\n(w<={r['max_weight']}, {r['final_pauli_terms']}t)" for r in dpp]
    cps = [r["circuits_per_sec_fwd_bwd"] for r in dpp]
    bars_f = ax.bar(xs_f, cps, width=0.52, color=[C_NAVY, C_TEAL, C_VIOLET], alpha=0.88)
    for b, v in zip(bars_f, cps):
        ax.text(b.get_x() + b.get_width() / 2, v + 120, f"{v:,.0f}/s", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(xs_f, lbls_f, fontsize=7.2)
    ax.set_ylabel("Batched Fwd+Bwd (circuits/s)")
    ax.set_ylim(0, max(cps) * 1.2)
    ax.set_title("(f) 10F: GPU DiffPauliProp Throughput")

    save(fig, "fig_p3_1_advantage_boundary.pdf")


# ---------------------------------------------------------------------------
# Figure P3-2: CUDA so4_scan Speedup & 6-Model NC^1 / SO(3) / Clifford+T Ablations (Q11)
# ---------------------------------------------------------------------------

def fig_p3_2_cuda_nc1() -> None:
    d = load("q11_ablation_nc1.json")
    if d is None:
        return

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.2))

    # (a) 11A: Fused sm_89 CUDA so4_scan latency & speedup
    ax = axes[0, 0]
    b11 = d["11a_cuda_so4_scan_bench"]
    Ts = [r["T"] for r in b11]
    cuda_ms = [r["cuda_fwd_bwd_ms"] for r in b11]
    par_ms = [r["torch_parallel_fwd_bwd_ms"] for r in b11]
    seq_Ts = [r["T"] for r in b11 if r["torch_seq_fwd_bwd_ms"] is not None]
    seq_ms = [r["torch_seq_fwd_bwd_ms"] for r in b11 if r["torch_seq_fwd_bwd_ms"] is not None]
    ax.loglog(Ts, cuda_ms, "o-", color=C_CRIM, lw=1.8, label="Fused CUDA sm_89 so4_scan")
    ax.loglog(Ts, par_ms, "s--", color=C_NAVY, label="PyTorch Parallel Blelloch")
    ax.loglog(seq_Ts, seq_ms, "^:", color=C_SLATE, label="PyTorch Sequential Loop")
    for r in b11:
        ax.annotate(
            f"{r['speedup_vs_torch_parallel']:.1f}x",
            xy=(r["T"], r["cuda_fwd_bwd_ms"]),
            xytext=(0, -13),
            textcoords="offset points",
            ha="center",
            fontsize=6.6,
            color=C_CRIM,
            fontweight="bold",
        )
    ax.set_xlabel("Sequence length T (B=32, K=16)")
    ax.set_ylabel("Fwd + Bwd Latency (ms)")
    ax.set_title("(a) 11A: Fused CUDA sm_89 so4_scan Acceleration")
    ax.legend(loc="upper left", fontsize=6.6)

    # (b) 11B: A_5 ~= 2I/{+-1} NC^1 OOD Tail Accuracy
    ax = axes[0, 1]
    a5 = d["11b_a5_nc1_ablation"]
    lens = a5["eval_lengths"]
    for name, info in a5["models"].items():
        col, mk, ls = MODEL_STYLE.get(name, (C_SLATE, "o", "-"))
        means = [info["aggregate"][str(L)]["tail_acc_mean"] * 100.0 for L in lens]
        stds = [info["aggregate"][str(L)]["tail_acc_std"] * 100.0 for L in lens]
        ax.errorbar(lens, means, yerr=stds, fmt=f"{mk}{ls}", color=col, capsize=2.2, label=f"{name} ({info['params']//1000}k)")
    ax.axhline(100.0 / 60.0, color="#94A3B8", ls=":", lw=0.9, label="Chance (1.67%)")
    ax.axvline(32, color="#64748B", ls="--", lw=0.8, alpha=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(lens, [str(L) for L in lens])
    ax.set_ylim(-3, 107)
    ax.set_xlabel("Evaluation length T (trained at T=32)")
    ax.set_ylabel("OOD Tail Accuracy (%)")
    ax.set_title(r"(b) 11B: $A_5 \cong 2I/\{\pm 1\}$ Non-Solvable $\mathsf{NC}^1$ OOD")
    ax.legend(loc="center left", fontsize=5.9, ncol=1)

    # (c) 11C: Continuous 3D SO(3) Geodesic Error (deg) & 4pi Spinor Tracking
    ax = axes[1, 0]
    so3 = d["11c_so3_dirac_spinor_ablation"]
    lens_c = so3["eval_lengths"]
    for name, info in so3["models"].items():
        col, mk, ls = MODEL_STYLE.get(name, (C_SLATE, "o", "-"))
        means = [info["aggregate"][str(L)]["so3_deg_mean"] for L in lens_c]
        stds = [info["aggregate"][str(L)]["so3_deg_std"] for L in lens_c]
        sign512 = info["aggregate"]["512"]["spinor_4pi_sign_acc_mean"] * 100.0
        ax.errorbar(lens_c, means, yerr=stds, fmt=f"{mk}{ls}", color=col, capsize=2.2, label=f"{name} (4π:{sign512:.0f}%)")
    ax.axhline(90.0, color="#94A3B8", ls=":", lw=0.9, label="Random S^2 (90°)")
    ax.axvline(32, color="#64748B", ls="--", lw=0.8, alpha=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(lens_c, [str(L) for L in lens_c])
    ax.set_xlabel("Evaluation length T (trained at T=32)")
    ax.set_ylabel("3D SO(3) Geodesic Error (deg, lower=better)")
    ax.set_title(r"(c) 11C: Continuous SO(3) + $4\pi$ Dirac-Spinor OOD")
    ax.legend(loc="center right", fontsize=5.9)

    # (d) 11D: Quantum Clifford+T Bloch-State Fidelity
    ax = axes[1, 1]
    ct = d["11d_clifford_t_tracking_ablation"]
    lens_d = ct["eval_lengths"]
    for name, info in ct["models"].items():
        col, mk, ls = MODEL_STYLE.get(name, (C_SLATE, "o", "-"))
        means = [info["aggregate"][str(L)]["state_fidelity_mean"] for L in lens_d]
        stds = [info["aggregate"][str(L)]["state_fidelity_std"] for L in lens_d]
        ax.errorbar(lens_d, means, yerr=stds, fmt=f"{mk}{ls}", color=col, capsize=2.2, label=name)
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=0.9, label="Random Bloch (0.50)")
    ax.axvline(32, color="#64748B", ls="--", lw=0.8, alpha=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(lens_d, [str(L) for L in lens_d])
    ax.set_ylim(0.45, 1.03)
    ax.set_xlabel("Evaluation length T (trained at T=32)")
    ax.set_ylabel("Quantum State Fidelity F")
    ax.set_title("(d) 11D: Universal Clifford+T Bloch-State OOD")
    ax.legend(loc="lower left", fontsize=6.0)

    save(fig, "fig_p3_2_cuda_nc1_ablation.pdf")


# ---------------------------------------------------------------------------
# Figure P3-3: Verifier-Gated Real-Time Self-Evolution Engine (Q12)
# ---------------------------------------------------------------------------

def fig_p3_3_evolution() -> None:
    d = load("q12_evolution.json")
    if d is None:
        return

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.35))

    # (a) 12A: Per-regime [[5,1,3]] QEC logical infidelity across 4 controllers
    ax = axes[0]
    e12a = d["12a_realtime_qec_drift_ablation"]
    ctrl_meta = [
        ("Static_NoAdapt", "Static (No Adapt)", C_SLATE, "o--"),
        ("Naive_SGD_OnlineTTT", "Naive SGD TTT", C_AMBER, "s-."),
        ("Unverified_LieTTT_NoGate", "Unverified Lie-TTT", C_CYAN, "^:"),
        ("Q_EvoEngine_Verified_LieTTT", "Q-EvoEngine (Verified)", C_CRIM, "*-"),
    ]
    for key, lbl, col, fmt in ctrl_meta:
        rows = e12a["per_regime"][key]
        regs = [r["regime"] + 1 for r in rows]
        infs = [max(r["logical_infidelity"], 1e-12) for r in rows]
        ax.semilogy(regs, infs, fmt, color=col, lw=1.6, label=lbl)
    ax.set_xticks([1, 2, 3, 4], ["R1", "R2", "R3", "R4"])
    ax.set_xlabel("Non-stationary coherent drift regime")
    ax.set_ylabel(r"[[5,1,3]] Logical Infidelity $1-F_{\mathrm{log}}$")
    ax.set_title("(a) 12A: Real-Time QEC Drift Suppression")
    ax.legend(loc="lower left", fontsize=6.2)

    # (b) 12A: Multi-task Anchor Retention & Violation Rate (%)
    ax = axes[1]
    names_s = ["Static", "Naive\nSGD", "Unver.\nLie-TTT", "Q-Evo\n(Verif.)"]
    keys_s = ["Static_NoAdapt", "Naive_SGD_OnlineTTT", "Unverified_LieTTT_NoGate", "Q_EvoEngine_Verified_LieTTT"]
    anchors = [e12a["summary"][k]["mean_anchor_retention"] * 100.0 for k in keys_s]
    viols = [e12a["summary"][k]["violation_rate"] * 100.0 for k in keys_s]
    x = np.arange(len(keys_s))
    w = 0.36
    b1 = ax.bar(x - w / 2, anchors, w, color=C_TEAL, alpha=0.88, label="Anchor retention (%)")
    b2 = ax.bar(x + w / 2, viols, w, color=C_CRIM, alpha=0.85, label="Constraint violation (%)")
    for b, v in zip(b1, anchors):
        ax.text(b.get_x() + b.get_width() / 2, max(v, 0) + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.3)
    for b, v in zip(b2, viols):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.3, color=C_CRIM)
    ax.axhline(98.0, color=C_TEAL, ls="--", lw=0.8, alpha=0.7)
    ax.set_xticks(x, names_s, fontsize=7.0)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(min(-10, min(anchors) - 10), 118)
    ax.set_title("(b) 12A: Anti-Collapse & Violation Audit")
    ax.legend(loc="lower right", fontsize=6.1)

    # (c) 12B: Autonomous 4-Qubit Entangled Circuit Discovery
    ax = axes[2]
    e12b = d["12b_archive_circuit_discovery"]
    for key, lbl, col, ls in (
        ("Q_EvoEngine_Verified", "Q-EvoEngine (0% viol.)", C_CRIM, "-"),
        ("Unverified_Evolution", "Unverified Archive", C_AMBER, "--"),
    ):
        runs = e12b["runs"][key]
        gens = [h["generation"] for h in runs[0]["history"]]
        # Plot best verified/raw fidelity curve across generations
        curves = np.array([[h["best_fitness"] for h in r["history"]] for r in runs])
        mean_c = curves.mean(axis=0)
        std_c = curves.std(axis=0)
        v_rate = e12b["summary"][key]["mean_accepted_violation_rate"] * 100.0
        ax.plot(gens, mean_c, ls, color=col, lw=1.6, label=f"{lbl} (acc. viol={v_rate:.1f}%)")
        ax.fill_between(gens, mean_c - std_c, mean_c + std_c, color=col, alpha=0.16)
    rs_fid = e12b["summary"]["Random_Search"]["mean_best_fidelity"]
    ax.axhline(rs_fid, color=C_SLATE, ls=":", lw=1.3, label=f"Random Search ({rs_fid:.3f})")
    ax.set_xlabel("Evolution generation")
    ax.set_ylabel("Best Archive Fitness / Fidelity")
    ax.set_title("(c) 12B: 4Q Entangled Circuit Discovery")
    ax.legend(loc="lower right", fontsize=6.0)

    save(fig, "fig_p3_3_realtime_evolution.pdf")


# ---------------------------------------------------------------------------
# Figure P3-4: Real WikiText-103 Lossless UTF-8 Byte-Level LM Ablation (Q13)
# ---------------------------------------------------------------------------

def fig_p3_4_wikitext() -> None:
    d = load("q13_wikitext_lm.json")
    if d is None:
        return

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.35))
    models = d["models"]

    # (a) Training BPB convergence curve
    ax = axes[0]
    for name, info in models.items():
        col, mk, ls = MODEL_STYLE.get(name, (C_SLATE, "o", "-"))
        steps = [p["step"] for p in info["train_curve"]]
        bpbs = [p["train_bpb"] for p in info["train_curve"]]
        ax.plot(steps, bpbs, f"{mk}{ls}", color=col, label=name)
    ax.set_xlabel("Training step (B=32, T=256)")
    ax.set_ylabel("Train Bits-Per-Byte (BPB)")
    ax.set_title("(a) WikiText-103 Training Convergence")
    ax.legend(loc="upper right", fontsize=6.0)

    # (b) Held-out Valid & Test BPB comparison
    ax = axes[1]
    names = list(models.keys())
    short = [n.replace("-Transformer", "\nTransf.").replace("-QuantumAgent", "\nAgent").replace("-QuatSO4+Attn", "\nSO4+Attn").replace("-SSM", "\nSSM") for n in names]
    val_b = [models[n]["valid_bpb"] for n in names]
    tst_b = [models[n]["test_bpb"] for n in names]
    x = np.arange(len(names))
    w = 0.36
    b1 = ax.bar(x - w / 2, val_b, w, color=C_NAVY, alpha=0.85, label="Valid BPB")
    b2 = ax.bar(x + w / 2, tst_b, w, color=C_TEAL, alpha=0.88, label="Test BPB")
    for b, v in zip(b2, tst_b):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax.set_xticks(x, short, fontsize=6.5)
    ax.set_ylabel("Held-Out BPB (lower = better)")
    ax.set_ylim(0, max(max(val_b), max(tst_b)) * 1.18)
    ax.set_title("(b) Held-Out WikiText-103 BPB (~1.2M params)")
    ax.legend(loc="upper right", fontsize=6.3)

    # (c) Inference Throughput @ T=512 vs Test BPB Pareto Frontier
    ax = axes[2]
    for name, info in models.items():
        col, mk, _ = MODEL_STYLE.get(name, (C_SLATE, "o", "-"))
        tps = info["infer_T512_tok_per_s"] / 1000.0
        bpb = info["test_bpb"]
        vram = info["peak_vram_mb"]
        ax.scatter(tps, bpb, s=max(45, vram * 0.45), color=col, marker=mk, alpha=0.9, edgecolors="white", lw=0.7, zorder=4)
        ax.annotate(
            f"{name.split('-')[0]}\n({vram:.0f}MB)",
            xy=(tps, bpb),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=6.2,
            color=col,
            fontweight="bold",
        )
    ax.set_xlabel("Inference Throughput @ T=512 (k tok/s)")
    ax.set_ylabel("Held-Out Test BPB (lower = better)")
    ax.set_title("(c) Throughput vs Quality Pareto (size=VRAM)")

    save(fig, "fig_p3_4_wikitext_lm.pdf")


def main() -> None:
    fig_p3_1_advantage()
    fig_p3_2_cuda_nc1()
    fig_p3_3_evolution()
    fig_p3_4_wikitext()


if __name__ == "__main__":
    main()
