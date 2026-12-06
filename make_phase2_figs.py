"""Generate Phase-II publication PDF figures from results/q{2_supplement,4_accel,7_topo3d,8_utility,9_extensions}.json.

    python make_phase2_figs.py    # writes results/fig/*.pdf and copies them to report/fig/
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
    "axes.titlesize": 9,
    "legend.fontsize": 7,
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "lines.linewidth": 1.3,
})
C = ["#1B365D", "#0D7377", "#B91C1C", "#D97706", "#7C3AED", "#475569", "#0891B2"]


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


def fig_q2_supp() -> None:
    d = load("q2_supplement.json")
    if d is None:
        return
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 2.95))

    # (a) Finite-T Nt=3 spatial volume convergence vs FHK Table 8
    fhk_rows = d["A_fhk_finite_temperature"]
    nt3 = [r for r in fhk_rows if r["dims"][0] == 3 and r["start"] == "cold"]
    ls = [r["dims"][1] for r in nt3]
    ax[0].errorbar(ls, [r["P_all"] for r in nt3], yerr=[r["P_all_err"] for r in nt3],
                   fmt="o-", color=C[0], capsize=3, label=r"$P_{\mathrm{all}}$ ($3\times L_s^3$)")
    ax[0].plot(ls, [r["P_tau"] for r in nt3], "s--", color=C[1], label=r"$P_\tau$ (temporal)")
    ax[0].plot(ls, [r["P_sigma"] for r in nt3], "^--", color=C[3], label=r"$P_\sigma$ (spatial)")
    ax[0].axhline(0.56121, color=C[5], ls=":", label=r"zero-$T$ $8^4$ (0.56121)")
    ax[0].axhline(0.56842, color=C[2], ls="-.", label="FHK Table 8 (0.56842)")
    ax[0].set_xlabel(r"spatial size $L_s$ ($N_\tau=3,\ \beta=2.1768$)")
    ax[0].set_ylabel(r"$\langle P\rangle$")
    ax[0].set_title(r"(a) $N_\tau=3$ thermodynamic convergence")
    ax[0].legend(loc="center right", fontsize=6.5)

    # (b) Quaternion APE-smeared string tension vs raw Creutz & FHK Table 3
    ape = d["B_ape_smeared_string_tension"]
    betas = [r["beta"] for r in ape]
    raw_sq = [r["raw_creutz"]["chi(3,3)"]["sqrt"] for r in ape]
    sm_sq = [r["best_smeared_sqrt_sigma"] for r in ape]
    fhk_sq = [r["FHK_table3_sqrt_sigma"] for r in ape]
    x = np.arange(len(betas))
    w = 0.25
    ax[1].bar(x - w, raw_sq, w, color=C[2], alpha=0.8, label=r"raw $\sqrt{\chi(3,3)}$")
    ax[1].bar(x, sm_sq, w, color=C[1], alpha=0.9, label=r"Quat-APE smeared")
    ax[1].bar(x + w, fhk_sq, w, color=C[0], alpha=0.85, label=r"FHK Table 3 $\sqrt{\sigma}a$")
    ax[1].set_xticks(x, [f"{b:.2f}" for b in betas])
    ax[1].set_xlabel(r"coupling $\beta$")
    ax[1].set_ylabel(r"$\sqrt{\sigma}\,a$")
    ax[1].set_title("(b) Quaternion APE smearing vs FHK")
    ax[1].legend()

    # (c) Strong-coupling Creutz+KP hybrid speedup over pure KP
    sc = d["C_sampler_hardening"]["strong_coupling_beta0.20_benchmark"]
    bs = ["0.10", "0.20", "0.50"]
    sp = [sc[f"beta_{b}"]["speedup_factor"] for b in bs]
    ax[2].bar(range(3), sp, color=[C[2], C[3], C[1]], alpha=0.88)
    ax[2].set_yscale("log")
    ax[2].set_xticks(range(3), [rf"$\beta={b}$" for b in bs])
    ax[2].set_ylabel("speedup factor (log scale)")
    ax[2].set_title(r"(c) Hybrid Creutz+KP vs pure KP ($O(a^{3/2})$ stall)")
    save(fig, "fig_q2_supp.pdf")


def fig_q4_accel() -> None:
    d = load("q4_accel.json")
    if d is None:
        return
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 2.95))

    cmp_rows = d["B_quatsv_speedup_and_utility_rcs"]["speedup_comparison_n20_to_26"]
    fr_rows = [r for r in d["B_quatsv_speedup_and_utility_rcs"]["frontier_n27_to_30"] if r["dtype"] == "fp64"]
    ns_cmp = [r["n"] for r in cmp_rows]
    ax[0].semilogy(ns_cmp, [r["pytorch_sec_per_layer"] for r in cmp_rows], "o--", color=C[2], label="PyTorch baseline (fp64)")
    ax[0].semilogy(
        ns_cmp + [r["n"] for r in fr_rows],
        [r["qcuda_fused2q_sec_per_layer"] for r in cmp_rows] + [r["sec_per_layer"] for r in fr_rows],
        "s-", color=C[1], label="Fused CUDA 2Q+CZ (fp64)",
    )
    r30 = [r for r in d["B_quatsv_speedup_and_utility_rcs"]["frontier_n27_to_30"] if r["n"] == 30]
    if r30:
        ax[0].semilogy([30], [r30[0]["sec_per_layer"]], "D", color=C[4], markersize=6, label="Fused CUDA n=30 (fp32, 8 GiB)")
    ax[0].set_xlabel("qubits n")
    ax[0].set_ylabel("seconds / brickwork layer")
    ax[0].set_title("(a) 28x speedup & scaling to n=30 (>10^9 states)")
    ax[0].legend(fontsize=6.5)

    # (b) Effective DRAM bandwidth vs RTX 4070 Ti SUPER 672 GB/s roofline
    all_n = ns_cmp + [r["n"] for r in fr_rows]
    all_bw = [r["fused2q_dram_bw_gbs"] for r in cmp_rows] + [r["effective_dram_bw_gbs"] for r in fr_rows]
    ax[1].plot(all_n, all_bw, "o-", color=C[0], label="Measured DRAM BW (fp64)")
    ax[1].axhline(d["theoretical_dram_bw_gbs"], color=C[2], ls="--", label="Hardware peak (672 GB/s)")
    ax[1].set_ylim(0, 720)
    ax[1].set_xlabel("qubits n")
    ax[1].set_ylabel("effective bandwidth (GB/s)")
    ax[1].set_title("(b) Roofline efficiency (~77% peak DRAM BW)")
    ax[1].legend(loc="lower right")

    # (c) FastTableau SIMD scaling up to n = 8192
    st = d["C_fast_tableau_8192_certification"]["scaling_up_to_8192"]
    ns_t = [r["n"] for r in st]
    ax[2].loglog(ns_t, [r["fast_total_sec"] for r in st], "s-", color=C[1], label="FastTableau uint64 (sim+rank)")
    leg = [r for r in st if r["legacy_sim_sec"] is not None]
    ax[2].loglog([r["n"] for r in leg], [r["legacy_sim_sec"] + r["legacy_entropy_sec"] for r in leg],
                 "o--", color=C[2], label="Legacy bool Tableau")
    ax[2].set_xlabel("stabilizer qubits n (up to 8192)")
    ax[2].set_ylabel("wall time (s)")
    ax[2].set_title("(c) SIMD Stabilizer Tableau & GF(2) entropy")
    ax[2].legend()
    save(fig, "fig_q4_accel.pdf")


def fig_q7_topo3d() -> None:
    d = load("q7_topo3d.json")
    if d is None:
        return
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 2.95))

    # (a) Dirac belt Z_2 homotopy periodicity
    rows_a = d["A_dirac_belt_spinor_obstruction"]["z2_homotopy_table"]
    lbls = [r["core_rotation_label"] for r in rows_a]
    e_in = [max(r["initial_twist_energy"], 1e-6) for r in rows_a]
    e_out = [max(r["relaxed_twist_energy"], 1e-6) for r in rows_a]
    x = np.arange(len(lbls))
    ax[0].bar(x - 0.18, e_in, 0.35, color=C[5], alpha=0.65, label="Initial wound energy")
    ax[0].bar(x + 0.18, e_out, 0.35, color=C[2], alpha=0.9, label="Relaxed on $S^3$")
    ax[0].axhline(2 * np.pi ** 2, color=C[0], ls="--", lw=1.0, label=r"$2\pi^2 \approx 19.74$ barrier")
    ax[0].set_yscale("log")
    ax[0].set_xticks(x, lbls)
    ax[0].set_ylabel("3D belt twist energy (log)")
    ax[0].set_title(r"(a) Dirac belt $\pi_1(SO(3))=\mathbb{Z}_2$ relaxation")
    ax[0].legend(fontsize=6.3)

    # (b) Hopf fiber Gauss linking numbers & Q8 non-abelian holonomy
    pairs = d["B_hopf_fibration_linking_and_monopole"]["pair_linking_results"]
    lks = [abs(r["gauss_linking_number"]) for r in pairs]
    ctrl = abs(d["B_hopf_fibration_linking_and_monopole"]["unlinked_circles_control"])
    vals_b = lks[:5] + [ctrl]
    names_b = [f"P{i+1}" for i in range(5)] + ["Unlinked\nctrl"]
    cols_b = [C[1]] * 5 + [C[5]]
    ax[1].bar(range(len(vals_b)), vals_b, color=cols_b, alpha=0.88)
    ax[1].set_xticks(range(len(vals_b)), names_b)
    ax[1].set_ylim(0, 1.2)
    ax[1].set_ylabel(r"$|\mathrm{Link}(\gamma_A,\gamma_B)|$")
    ax[1].set_title(r"(b) 3D Hopf fibers ($|H|=1$, Chern $c_1=1.000$)")

    # (c) 4D BPST Instanton Wilson-Dirac Atiyah-Singer chiral zero-mode flow
    fl_p = d["D_bpst_instanton_and_chiral_zeromode"]["atiyah_singer_spectral_flow_Q_plus1"]
    fl_m = d["D_bpst_instanton_and_chiral_zeromode"]["atiyah_singer_spectral_flow_Q_minus1"]
    ms = [r["m0"] for r in fl_p]
    ax[2].plot(ms, [r["signed_lowest_eig"] for r in fl_p], "o-", color=C[2], label=r"$Q=+1$ lowest $\lambda(H_W)$")
    ax[2].plot(ms, [d["D_bpst_instanton_and_chiral_zeromode"]["spectral_index_shift_vs_m0_minus1"][str(m)] for m in ms],
               "s--", color=C[0], label=r"Index shift $\Delta n_-$ ($Q=-1$)")
    ax[2].plot(ms, [d["D_bpst_instanton_and_chiral_zeromode"]["spectral_index_shift_vs_m0_plus1"][str(m)] for m in ms],
               "^--", color=C[1], label=r"Index shift $\Delta n_-$ ($Q=+1$)")
    ax[2].axhline(0.0, color="k", lw=0.8)
    ax[2].set_xlabel(r"bare Wilson mass $m_0$")
    ax[2].set_ylabel("eigenvalue / spectral index")
    ax[2].set_title(r"(c) $6^4$ BPST instanton Atiyah-Singer flow")
    ax[2].legend(fontsize=6.3)
    save(fig, "fig_q7_topo3d.pdf")


def fig_q8_q9() -> None:
    d8 = load("q8_utility.json")
    d9 = load("q9_extensions.json")
    if d8 is None or d9 is None:
        return
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 2.95))

    # (a) 127-qubit Heavy-Hex Kicked-Ising expectation & Parseval L2 budget
    sw = d8["C_127q_utility_kicked_ising_sweep"]["angles_sweep"]
    ths = [r["theta_h"] for r in sw]
    z_w6 = [r["ladder_Z_center"]["W6"]["expect_Z_center"] for r in sw]
    z_w9 = [r["ladder_Z_center"]["W9"]["expect_Z_center"] for r in sw]
    kept = [r["ladder_Z_center"]["W9"]["kept_L2"] for r in sw]
    ax[0].plot(ths, z_w6, "o--", color=C[3], label=r"$\langle Z_{63}\rangle$ ($W_{\max}=6$)")
    ax[0].plot(ths, z_w9, "s-", color=C[0], label=r"$\langle Z_{63}\rangle$ ($W_{\max}=9$)")
    ax[0].plot(ths, kept, "^:", color=C[1], label=r"Parseval $\mathrm{kept\_L2}$ ($W_{\max}=9$)")
    nc = d8["C_127q_utility_kicked_ising_sweep"]["near_clifford_unbounded_weight_regime"]
    ax[0].scatter([r["theta_h"] for r in nc], [r["kept_L2"] for r in nc], color=C[4], marker="*", s=55,
                  zorder=5, label=r"$\mathrm{kept\_L2}$ ($W=\infty$ near $\pi/2$)")
    ax[0].set_xlabel(r"kick angle $\theta_h$ (rad)")
    ax[0].set_ylabel("expectation / Parseval norm")
    ax[0].set_title("(a) 127-qubit Heavy-Hex Kicked Ising (d=30)")
    ax[0].legend(fontsize=6.1)

    # (b) Coordination scan z in {2,4,6,8,15}: Mean-Field vs Quaternionic dTWA
    rows_c = d9["A_yoshida4_dTWA_and_coordination_scan"]["coordination_and_quat_dTWA_n16"]
    zs = [r["coordination_z"] for r in rows_c]
    ax[1].plot(zs, [r["mz_rmse_mean_field"] for r in rows_c], "o--", color=C[2], label=r"$m_z$ RMSE (Mean Field)")
    ax[1].plot(zs, [r["mz_rmse_quat_dTWA"] for r in rows_c], "s-", color=C[1], label=r"$m_z$ RMSE (Quat-dTWA)")
    ax[1].plot(zs, [r["connected_Czz_rmse_mean_field"] for r in rows_c], "^:", color=C[3], label=r"$C_{zz}$ RMSE (MF=0)")
    ax[1].plot(zs, [r["connected_Czz_rmse_quat_dTWA"] for r in rows_c], "d-", color=C[0], label=r"$C_{zz}$ RMSE (Quat-dTWA)")
    ax[1].set_xlabel("lattice coordination number z (n=16)")
    ax[1].set_ylabel("trajectory RMSE vs exact")
    ax[1].set_title("(b) Quaternionic dTWA vs Mean Field")
    ax[1].legend(fontsize=6.2)

    # (c) Finite quaternion group derived series collapse (TC^0 vs NC^1)
    ser = d9["C_quaternion_group_complexity_phase_transition"]["derived_series_lengths_depth0_to_5"]
    ks = list(range(6))
    styles = [
        ("Z8_abelian", "o:", C[5], r"$Z_8 \subset U(1)$ (abelian)"),
        ("Q8_nilpotent", "^--", C[3], r"$Q_8$ (nilpotent)"),
        ("2T_binary_tetrahedral", "d--", C[1], r"$2T$ (solvable)"),
        ("2O_clifford_octahedral", "s-", C[0], r"$2O$ (1Q Clifford, $\mathsf{TC}^0$)"),
        ("2I_binary_icosahedral", "*-", C[2], r"$2I \cong SL(2,5)$ (perfect, $\mathsf{NC}^1$)"),
    ]
    for key, fmt, col, lbl in styles:
        ax[2].semilogy(ks, ser[key], fmt, color=col, label=lbl)
    ax[2].set_xlabel(r"derived series step $k$ ($G^{(k)} = [G^{(k-1)}, G^{(k-1)}]$)")
    ax[2].set_ylabel(r"subgroup order $|G^{(k)}|$")
    ax[2].set_title(r"(c) $SU(2)$ subgroup complexity transition")
    ax[2].legend(fontsize=6.1)
    save(fig, "fig_q8_q9.pdf")


if __name__ == "__main__":
    fig_q2_supp()
    fig_q4_accel()
    fig_q7_topo3d()
    fig_q8_q9()
