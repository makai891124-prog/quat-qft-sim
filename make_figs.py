"""Generate all report figures from results/*.json (no recomputation).

    python make_figs.py            # writes results/fig/*.pdf and copies them to report/fig/
"""
from __future__ import annotations

import json
import math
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
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "legend.fontsize": 7, "figure.dpi": 150,
                     "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 1.2})
C = ["#1B365D", "#0D7377", "#B91C1C", "#D97706", "#7C3AED", "#475569", "#0891B2"]


def load(name):
    p = RES / name
    if not p.exists():
        print(f"skip: {name} missing")
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name)
    plt.close(fig)
    shutil.copy2(FIG / name, REP / name)
    print("wrote", name)


# ---------------------------------------------------------------------------------------------- Q1
def fig_q1():
    d = load("q1_dict.json")
    if d is None:
        return
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.9))
    H = d["H_random_matrix"]
    names = list(H["mean_r"].keys())
    vals = [H["mean_r"][k] for k in names]
    errs = [H["sem_r"][k] for k in names]
    atas = [0.5307, 0.5996, 0.6744]
    x = np.arange(3)
    ax[0].bar(x, vals, yerr=errs, color=C[:3], alpha=0.85, capsize=3, label="measured")
    for i, a in enumerate(atas):
        ax[0].hlines(a, i - 0.4, i + 0.4, colors="k", linestyles="--", lw=1, label="Atas et al. 2013" if i == 0 else None)
    ax[0].set_xticks(x, ["GOE\n(real)", "GUE\n(complex)", "GSE\n(quaternion)"])
    ax[0].set_ylim(0.45, 0.72)
    ax[0].set_ylabel(r"$\langle\tilde r\rangle$")
    ax[0].set_title("(a) Dyson threefold way, N=400")
    ax[0].legend(loc="upper left")

    G = d["G_frobenius_schur"]
    su2 = G["SU(2)"]
    su3 = G["SU(3)"]
    lab = [f"j={r['j']:g}" for r in su2] + [{"3bar": r"$\bar{3}$", "10bar": r"$\overline{10}$"}.get(r["irrep"], r["irrep"]) for r in su3]
    fs = [r["FS"] for r in su2] + [r["FS"] for r in su3]
    col = [C[2] if v < -0.5 else (C[0] if v > 0.5 else C[5]) for v in fs]
    ax[1].bar(range(len(fs)), fs, color=col)
    ax[1].scatter(range(len(fs)), fs, color=col, s=14, zorder=3)
    ax[1].axvline(len(su2) - 0.5, color="k", lw=0.8)
    ax[1].set_xticks(range(len(fs)), lab, rotation=60, fontsize=7)
    ax[1].set_yticks([-1, 0, 1], ["-1\nquaternionic", "0\ncomplex", "+1\nreal"])
    ax[1].set_title("(b) Frobenius-Schur indicator: SU(2) | SU(3)")

    dims = d["I_category"]["naive_vs_shared_real_dims_n_qubits"]
    ns = sorted(int(k) for k in dims)
    ax[2].semilogy(ns, [dims[str(n)]["quaternion_tensor_4^n"] for n in ns], "o-", color=C[2], label=r"independent $\mathbb{H}$ per qubit: $4^n$")
    ax[2].semilogy(ns, [dims[str(n)]["shared_J_2^(n+1)"] for n in ns], "s-", color=C[1], label=r"shared complex structure $J$: $2^{n+1}$")
    ax[2].set_xlabel("qubits n")
    ax[2].set_ylabel("real numbers stored")
    ax[2].set_title("(c) tensor product: naive vs faithful")
    ax[2].legend()
    save(fig, "fig_q1.pdf")


# ---------------------------------------------------------------------------------------------- Q2
FHK8 = {1.88: 0.47363, 2.1768: 0.56842, 2.2986: 0.60254, 2.3726: 0.62339, 2.4265: 0.63648, 2.5115: 0.65436, 2.7395: 0.69131}
# Fingberg-Heller-Karsch NPB 392 (1993), hep-lat/9208012, Table 3 (SU(2) string tension, compiled): beta -> (sqrt(sigma) a, err)
FHK3 = {2.20: (0.4690, 0.0100), 2.30: (0.3690, 0.0030), 2.40: (0.2660, 0.0020), 2.50: (0.1905, 0.0008),
        2.60: (0.1360, 0.0040), 2.70: (0.1015, 0.0010), 2.85: (0.0630, 0.0030)}


def fig_q2():
    d = load("q2_lgt.json")
    if d is None:
        return
    runs = sorted(d["runs"], key=lambda r: r["beta"])
    b = np.array([r["beta"] for r in runs])
    P = np.array([r["plaquette"] for r in runs])
    E = np.array([r["plaquette_err"] for r in runs])
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.9))
    bb = np.linspace(0.05, 6.2, 400)
    sc = bb / 4 - bb ** 3 / 96 + 7 * bb ** 5 / 1536 - 31 * bb ** 7 / 23040
    N = 2
    c1 = (N * N - 1) / 4
    c2 = (N * N - 1) * N * N * (0.0204277 - 1 / (32 * N * N))
    c3 = (N * N - 1) * N ** 4 * (4 / 3) * (0.0066599 - 0.020411 / N ** 2 + 0.0343399 / N ** 4)
    wc = 1 - c1 / bb - c2 / bb ** 2 - c3 / bb ** 3
    ax[0].errorbar(b, P, yerr=E, fmt="o", ms=3, color=C[0], label=r"quaternion links, $8^4$")
    m = bb < 2.0
    ax[0].plot(bb[m], sc[m], "--", color=C[1], label=r"strong coupling $O(\beta^7)$")
    m = bb > 1.8
    ax[0].plot(bb[m], wc[m], ":", color=C[2], label=r"weak coupling $O(\beta^{-3})$")
    fb = sorted(FHK8)
    ax[0].plot(fb, [FHK8[k] for k in fb], "x", color="k", ms=6, label="FHK 1993 Table 8")
    ax[0].set_xlabel(r"$\beta=4/g^2$")
    ax[0].set_ylabel(r"$\langle P\rangle=\frac{1}{2}\mathrm{Tr}\,U_p$")
    ax[0].set_ylim(0, 0.9)
    ax[0].set_title("(a) average plaquette")
    ax[0].legend(loc="lower right")

    fm = [r for r in runs if r["FHK_table8"] is not None]

    def rel(r):
        ref = FHK8[r["beta"]]
        return 100 * (r["plaquette"] - ref) / ref, 100 * r["plaquette_err"] / ref

    def pts(rows, dx=0.0):
        v = [rel(r) for r in rows]
        return [r["beta"] + dx for r in rows], [x[0] for x in v], [x[1] for x in v]

    x, y, e = pts(fm)
    ax[1].errorbar(x, y, yerr=e, fmt="o", ms=3.5, color=C[0], label=r"quaternion heat bath, $8^4$")
    ck = [r for r in d.get("checks", []) if r["beta"] in FHK8]
    for k, r in enumerate(ck):
        x, y, e = pts([r], 0.025 * (k % 3 + 1))
        ax[1].errorbar(x, y, yerr=e, fmt="D", ms=3, mfc="none", color=C[3],
                       label="quaternion checks (hot/fp32/$12^4$/$16^4$)")
    ind = load("q2_indep.json") or []
    for sym, mk, col, lab in ((True, "s", C[1], r"independent complex Metropolis, $6^4$"),
                              (False, "^", C[2], r"independent, $N_t\times 8^3$, $N_t$=2,3,4")):
        rows = [r for r in ind if (r["Nt"] == r["L"]) == sym and r["beta"] in FHK8]
        if rows:
            x, y, e = pts(rows, -0.03 if sym else 0.03)
            ax[1].errorbar(x, y, yerr=e, fmt=mk, ms=3.5, mfc="none", color=col, label=lab)
    ax[1].axhspan(-0.1, 0.1, color="gray", alpha=0.15)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xlabel(r"$\beta$")
    ax[1].set_ylabel(r"$(P-P_{\rm FHK})/P_{\rm FHK}$  [%]")
    ax[1].set_title("(b) deviation from FHK 1993 Table 8")
    h, l = ax[1].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    ax[1].legend(uniq.values(), uniq.keys(), fontsize=5.5, loc="lower right")

    for r in runs + d.get("checks", []):
        if "creutz" not in r:
            continue
        cr = r["creutz"]
        lab = f"L={r['L']}"
        for R, mk in ((2, "o"), (3, "s")):
            v = cr.get(f"chi({R},{R})")
            e = cr.get(f"chi({R},{R})_jk_err")
            if v is None or not np.isfinite(v):
                continue
            ax[2].errorbar(r["beta"] + (0.01 if R == 3 else 0), math.sqrt(max(v, 0)), yerr=(e / (2 * math.sqrt(v)) if v > 0 else 0),
                           fmt=mk, ms=3, color=C[0] if r["L"] == 8 else C[3], mfc="none" if R == 3 else None,
                           label=(rf"$\sqrt{{\chi({R},{R})}}$, {lab}" if r["beta"] == 2.2986 or (r["L"] > 8) else None))
    fb = sorted(FHK3)
    ax[2].errorbar(fb, [FHK3[k][0] for k in fb], yerr=[FHK3[k][1] for k in fb], fmt="x-", color="k", ms=5, lw=0.8,
                   label=r"$\sqrt{\sigma}a$, FHK Table 3")
    h, l = ax[2].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    ax[2].legend(uniq.values(), uniq.keys(), fontsize=6)
    ax[2].set_xlabel(r"$\beta$")
    ax[2].set_ylabel(r"$\sqrt{\chi}$")
    ax[2].set_title("(c) Creutz ratios vs string tension")
    save(fig, "fig_q2.pdf")


# ---------------------------------------------------------------------------------------------- Q3
def fig_q3():
    d = load("q3_ising.json")
    if d is None:
        return
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.9))
    for i, (N, r) in enumerate(sorted(d["majorana_large_N"].items(), key=lambda kv: int(kv[0]))):
        N = int(N)
        l = np.array(r["l"])
        x = np.log(N / math.pi * np.sin(math.pi * l / N))
        ax[0].plot(x, r["S"], "o", ms=2.5, color=C[i], label=f"N={N}: c={r['c_fit']:.5f}")
        ax[0].plot(x, r["c_fit"] / 3 * x + r["c1prime"], "-", lw=0.7, color=C[i])
    ax[0].set_xlabel(r"$\ln[\frac{N}{\pi}\sin\frac{\pi l}{N}]$")
    ax[0].set_ylabel(r"$S(l)$")
    ax[0].set_title("(a) Calabrese-Cardy at criticality")
    ax[0].legend()
    for i, (h, r) in enumerate(sorted(d["majorana_off_critical_N1024"].items(), key=lambda kv: float(kv[0]))):
        ax[1].semilogx(r["l"], r["S"], "o-", ms=2, color=C[i], label=f"h={float(h):g}")
    ax[1].set_xlabel("block length l  (N=1024)")
    ax[1].set_ylabel(r"$S(l)$")
    ax[1].set_title("(b) area law off criticality")
    ax[1].legend()
    q = d["quaternion_engine"]
    Ns = [r["N"] for r in q]
    ax[2].semilogy(Ns, [max(r["dE0"], 1e-17) for r in q], "o-", color=C[0], label=r"$|E_0-E_0^{\rm exact}|$ (engine)")
    ax[2].semilogy(Ns, [max(r["max|S_quat-S_majorana|"], 1e-17) for r in q], "s-", color=C[3], label=r"$\max|S_{\rm quat}-S_{\rm Maj}|$")
    ax2 = ax[2].twinx()
    ax2.plot(Ns, [r["x_sigma_est"] for r in q], "^-", color=C[2], label=r"$x_\sigma$ estimate")
    ax2.axhline(0.125, color=C[2], ls="--", lw=0.8)
    ax2.set_ylabel(r"$x_\sigma$ (CFT: 1/8)", color=C[2])
    ax2.grid(False)
    ax[2].set_xlabel("N (quaternion engine, $2^N$ amplitudes)")
    ax[2].set_title("(c) engine vs exact / Majorana")
    h1, l1 = ax[2].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[2].legend(h1 + h2, l1 + l2, loc="center right", fontsize=6)
    save(fig, "fig_q3.pdf")


# ---------------------------------------------------------------------------------------------- Q4
def bhk_average(N: int, NA: int | None = None) -> float:
    """Bianchi-Hackl-Kieburg, PRB 103, L241118 (2021): Haar average of S_A over pure fermionic Gaussian states."""
    from scipy.special import digamma as Psi
    A = N // 2 if NA is None else NA
    return float((N - 0.5) * Psi(2 * N) + (0.25 - A) * Psi(N) + (0.5 + A - N) * Psi(2 * N - 2 * A) - 0.25 * Psi(N - A) - A)


def fig_q4():
    d = load("q4_fold.json")
    if d is None:
        return
    B, Cc, D, E, F = d["B_gaussian_folding"], d["C_lie_closure"], d["D_stabilizer"], d["E_clifford_T"], d["F_rcs"]
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.6))
    a = ax[0, 0]
    gs = B["gaussian_scaling"]
    a.loglog([r["n"] for r in gs], [r["seconds"] / r["gates"] * 1e6 for r in gs], "o-", color=C[1], label="Gaussian (Cl(2n) covariance)")
    ts = D["tableau_scaling"]
    a.loglog([r["n"] for r in ts], [r["seconds"] / r["gates"] * 1e6 for r in ts], "s-", color=C[0], label="stabilizer tableau")
    rc = F["rcs"]
    a.loglog([r["n"] for r in rc], [r["seconds_per_layer"] / (1.5 * r["n"]) * 1e6 for r in rc], "^-", color=C[2],
             label="state vector, random circuit")
    a.set_xlabel("qubits n")
    a.set_ylabel(r"wall time per gate ($\mu$s)")
    a.set_title("(a) cost per gate: folded vs full")
    a.legend(fontsize=6)
    a = ax[0, 1]
    a.semilogx([r["n"] for r in gs], [r["S_half/(n/2 ln2)"] for r in gs], "o-", color=C[1], label=r"matchgate brickwork ($S\approx0.45\sqrt{\rm depth}$)")
    hg = B["haar_gaussian_volume_law"]
    a.semilogx([r["n"] for r in hg], [r["S_half/(n/2 ln2)"] for r in hg], "D", color=C[3], label="Haar-random Gaussian state")
    nb = np.unique(np.geomspace(8, 4096, 40).astype(int) // 2 * 2)
    a.semilogx(nb, [bhk_average(int(N)) / (N // 2 * math.log(2)) for N in nb], "-", color=C[3], lw=0.8,
               label="Bianchi-Hackl-Kieburg average")
    tsS = [r for r in ts if r["S_half_bits"] is not None]
    a.semilogx([r["n"] for r in tsS], [r["S_half_bits"] / (r["n"] // 2) for r in tsS], "s-", color=C[0], label="random stabilizer")
    rS = [r for r in rc if "S_half" in r]
    a.semilogx([r["n"] for r in rS], [r["S_half"] / ((r["n"] // 2) * math.log(2)) for r in rS], "^-", color=C[2],
               label="random circuit (Page)")
    a.set_ylim(0, 1.05)
    a.set_xlabel("qubits n")
    a.set_ylabel(r"$S_{n/2}/(\frac{n}{2}\ln 2)$")
    a.set_title("(b) volume law does not imply hardness")
    a.legend(fontsize=5.2, loc="lower right", bbox_to_anchor=(1.0, 0.19), borderpad=0.3, labelspacing=0.3)
    a = ax[0, 2]
    rows = Cc["lie_closure"]
    ns = [r["n"] for r in rows]
    keys = [("gaussian (matchgate)", "o", C[1]), ("J-commuting (odd Pauli weight: 1- and 3-local)", "D", C[3]),
            ("gaussian + ZZ", "s", C[0]), ("generic (X,Z,ZZ)", "^", C[2])]
    for k, mk, col in keys:
        a.semilogy(ns, [r[k] for r in rows], mk, color=col, ms=5, label=k.replace(" (odd Pauli weight: 1- and 3-local)", " (quaternionic)"))
    a.semilogy(ns, [r["so(2n)=n(2n-1)"] for r in rows], "-", color=C[1], lw=0.8, label=r"$\mathfrak{so}(2n)$")
    a.semilogy(ns, [r["su(2^n)=4^n-1"] for r in rows], "--", color=C[2], lw=0.8, label=r"$\mathfrak{su}(2^n)$")
    a.semilogy(ns, [r["sp(m)=m(2m+1) [n odd, J^2=-1] / so(2^n) [n even, J^2=+1]"] for r in rows], ":", color=C[3], lw=1,
               label=r"$\mathfrak{sp}$ / $\mathfrak{so}(2^n)$")
    a.set_xlabel("qubits n")
    a.set_ylabel("dimension of generated Lie algebra")
    a.set_title("(c) dynamical Lie algebras")
    a.legend(fontsize=5.5)
    a = ax[1, 0]
    for i, r in enumerate(E["pauli_paths"]):
        cv = r["counts_vs_T"]
        a.semilogy([t for t, _ in cv], [c for _, c in cv], "o-", ms=2, color=C[i], label=f"n={r['n']} (Clifford only: {r['same circuit without T: terms']} term)")
        a.axhline(4 ** r["n"], color=C[i], ls=":", lw=0.8)
    a.set_xlabel("number of T gates")
    a.set_ylabel("Pauli terms in Heisenberg operator")
    a.set_title(r"(d) Clifford+T: cost $\sim 2^{\alpha t}$")
    a.legend(fontsize=6)
    a = ax[1, 1]
    a.semilogy([r["n"] for r in rc], [r["seconds_per_layer"] for r in rc], "^-", color=C[2], label="seconds / layer")
    a.semilogy([r["n"] for r in rc], [r["state_bytes"] / 2 ** 30 for r in rc], "s--", color=C[5], label="state memory (GiB)")
    nn = np.array([r["n"] for r in rc], float)
    a.semilogy(nn, rc[-1]["state_bytes"] / 2 ** 30 * 2.0 ** (nn - nn[-1]), ":", color="k", lw=0.8, label=r"$\propto 2^n$")
    a.set_xlabel("qubits n")
    a.set_title("(e) random circuits: no folding, cost $\\propto 2^n$")
    a.legend(fontsize=6)
    a = ax[1, 2]
    a.plot([r["n"] for r in rS], [r["S_half"] / r["S_Page"] for r in rS], "^-", color=C[2], label=r"$S_{n/2}/S_{\rm Page}$")
    a.plot([r["n"] for r in rc], [r["collision 2^n sum p^2"] / r["Porter-Thomas 2*2^n/(2^n+1)"] for r in rc], "o-", color=C[0],
           label="collision / Porter-Thomas")
    a2 = a.twinx()
    a2.plot([r["n"] for r in rS], [r["chi_99"] / r["chi_max"] for r in rS], "s:", color=C[3], label=r"$\chi_{99\%}/\chi_{\max}$")
    a2.set_ylabel(r"$\chi_{99\%}/\chi_{\max}$", color=C[3])
    a2.set_ylim(0.70, 0.85)
    a2.grid(False)
    a.set_ylim(0.9, 1.08)
    a.set_xlabel("qubits n")
    a.set_title("(f) random-circuit fingerprints")
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=6, loc="lower left")
    save(fig, "fig_q4.pdf")


# ---------------------------------------------------------------------------------------------- Q5
def fig_q5():
    d = load("q5_trunc.json")
    if d is None:
        return
    A, B, Cm, D = d["A_chain"], d["B_fully_connected"], d["C_mps"], d["D_long_run"]
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.6))
    a = ax[0, 0]
    s = A["chain_n20"]["series"]
    t = [r["t"] for r in s]
    a.plot(t, [r["mz_exact"] for r in s], "-", color=C[0], label=r"$m_z$ exact (engine)")
    a.plot(t, [r["mz_mf"] for r in s], "--", color=C[0], label=r"$m_z$ mean field")
    a.plot(t, [r["mx_exact"] for r in s], "-", color=C[2], label=r"$m_x$ exact")
    a.plot(t, [r["mx_mf"] for r in s], "--", color=C[2], label=r"$m_x$ mean field")
    a.plot(t, [r["S_half_exact"] for r in s], ":", color="k", label=r"$S_{n/2}$ exact")
    a.set_xlabel("t")
    a.set_title("(a) chaotic chain n=20 (coordination 2)")
    a.legend(fontsize=6)
    a = ax[0, 1]
    fc = B["fc_series"]
    tt = fc["times"]
    for i, r in enumerate([r for r in fc["rows"] if r["n"] in (16, 128, 2048)]):
        a.plot(tt, r["mz_exact"], "-", color=C[i], label=f"exact n={r['n']}")
        a.plot(tt, r["mz_mf"], "--", color=C[i], lw=0.8)
    a.set_xlabel("t")
    a.set_ylabel(r"$m_z$")
    a.set_title("(b) fully connected: dashed = mean field")
    a.legend(fontsize=6)
    a = ax[0, 2]
    ns = [r["n"] for r in fc["rows"]]
    a.loglog(ns, [r["max_err_t<=2"] for r in fc["rows"]], "o-", color=C[0], label=rf"$t\leq 2$ (MF dt={fc['dt_mf']:g})")
    a.loglog(ns, [r["max_err_t<=10"] for r in fc["rows"]], "s-", color=C[2], label=r"$t\leq 10$")
    a.loglog(ns, [r["max_err_t<=2 (mf dt=0.01)"] for r in fc["rows"]], "^:", ms=3, color=C[1],
             label=r"$t\leq 2$ (MF dt=0.01: splitting floor)")
    nn = np.array(ns, float)
    a.loglog(nn, 0.5 / nn, ":", color="k", lw=0.8, label=r"$\propto 1/n$")
    a.set_xlabel("n (coordination n-1)")
    a.set_ylabel(r"$\max|m_z^{\rm exact}-m_z^{\rm MF}|$")
    a.set_title(f"(c) MF error vs n, slope {fc['fit_exponent_err_t<=2_vs_n (n>=64)']:.2f} (n>=64)")
    a.legend(fontsize=5.5)
    a = ax[1, 0]
    q = Cm["quench_n20"]["series"]
    chis = sorted({int(k[5:]) for k in q[0] if k.startswith("F_chi")})
    tq = [r["t"] for r in q]
    for i, c in enumerate(chis):
        a.plot(tq, [1 - r[f"F_chi{c}"] for r in q], "-", color=plt.cm.viridis(i / max(1, len(chis) - 1)), label=rf"$\chi$={c}")
    a.set_yscale("symlog", linthresh=1e-6)
    a.set_xlabel("t")
    a.set_ylabel("infidelity 1-F")
    a.set_title("(d) MPS truncation: quench")
    a.legend(fontsize=5.5, ncol=2)
    a = ax[1, 1]
    rr = Cm["rcs_n20"]["series"]
    chis = sorted({int(k[5:]) for k in rr[0] if k.startswith("F_chi")})
    for i, c in enumerate(chis):
        a.plot([r["depth"] for r in rr], [r[f"F_chi{c}"] for r in rr], "o-", ms=2.5,
               color=plt.cm.viridis(i / max(1, len(chis) - 1)), label=rf"$\chi$={c}")
    a2 = a.twinx()
    a2.plot([r["depth"] for r in rr], [r["S_half_exact"] for r in rr], "k:", label=r"$S_{n/2}$")
    a2.set_ylabel(r"$S_{n/2}$ exact")
    a2.grid(False)
    a.set_xlabel("circuit depth")
    a.set_ylabel("fidelity F")
    a.set_title("(e) MPS truncation: random circuit n=20")
    a.legend(fontsize=5.5, ncol=2, loc="center left")
    a = ax[1, 2]
    ck = D["checks"]
    a.semilogy([c["step"] for c in ck], [max(c["max||s|-1|"], 1e-17) for c in ck], "o-", color=C[0], label=r"$\max||s|-1|$")
    a.semilogy([c["step"] for c in ck], [max(c["|E-E0|/n"], 1e-17) for c in ck], "s-", color=C[2], label=r"$|E-E_0|/n$")
    a.set_xlabel("step (dt = 0.01)")
    a.set_title(f"(f) folded model n={D['n']}, $10^5$ steps")
    a.legend(fontsize=6)
    save(fig, "fig_q5.pdf")


# ---------------------------------------------------------------------------------------------- Q6
def fractional_tE(trace, tol=0.1):
    """Interpolate log(deviation) between the last kick below tol and the first above it.
    Undefined (nan) if already above tol at kick 1 or if t_E lies beyond the stored 50 kicks."""
    tr = np.asarray(trace, float)
    if not np.any(tr > tol):
        return float("nan")
    k = int(np.argmax(tr > tol))
    if k == 0:
        return float("nan")
    a, b = math.log(max(tr[k - 1], 1e-300)), math.log(tr[k])
    return k + (math.log(tol) - a) / (b - a)


def fig_q6():
    d = load("q6_emerge.json")
    if d is None:
        return
    A, B, Cd = d["A_kicked_top"], d["B_decoherence"], d["C_dirac_packet"]
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.6))
    a = ax[0, 0]
    tr = A["trajectories_chaotic"]
    zc = tr[next(iter(tr))]["z_classical"]
    a.plot(range(len(zc)), zc, "k-", lw=1.6, label="classical map")
    for i, (j, v) in enumerate(sorted(tr.items(), key=lambda kv: float(kv[0]))):
        a.plot(range(len(v["z_quantum"])), v["z_quantum"], "-", color=C[i + 1], lw=0.9, label=f"quantum j={float(j):g}")
    a.set_xlabel("kick")
    a.set_ylabel(r"$\langle J_z\rangle/j$")
    a.set_title("(a) chaotic kicked top k=6")
    a.legend(fontsize=6)
    a = ax[0, 1]
    for i, (name, v) in enumerate(A["ehrenfest"].items()):
        js = np.array([r["j"] for r in v["rows"]])
        tE = np.array([r["t_E"] for r in v["rows"]])
        a.semilogx(js, tE, "o", ms=3, color=C[i], label=f"{name}, $\\lambda$={v['classical_lyapunov_per_kick']:.3f}")
        if v["fit t_E = a ln j + b"] and name.startswith(("chaotic", "mixed")):
            aa, bb = v["fit t_E = a ln j + b"]
            a.semilogx(js, aa * np.log(js) + bb, "-", lw=0.8, color=C[i])
        else:
            al, cc = v["fit ln t_E = alpha ln j + c"]
            a.semilogx(js, np.exp(cc) * js ** al, "-", lw=0.8, color=C[i])
    a.set_yscale("log")
    a.set_xlabel(r"$j=1/\hbar_{\rm eff}$")
    a.set_ylabel(r"Ehrenfest time $t_E$ (kicks)")
    a.set_title(r"(b) $t_E\sim\ln j$ (chaos) vs $j^{0.52}$ (regular)")
    a.legend(fontsize=6)
    a = ax[0, 2]
    P = B["purity"]
    t = P["times"]
    for i, (k, v) in enumerate(P["purity"].items()):
        a.plot(t, v, "-", color=C[i], label=f"purity {k}")
    a.plot(t, P["coherence_|+>"], "k:", lw=1, label=r"$|\rho_{01}|$ for $|+\rangle$")
    a.set_xlabel("t")
    a.set_title("(c) closed 15-qubit decoherence (no noise)")
    a.legend(fontsize=6)
    a = ax[1, 0]
    for i, (tt, v) in enumerate(B["darwinism"].items()):
        f = [r["f"] for r in v["rows"]]
        I = [r["I_mean"] for r in v["rows"]]
        a.plot(f, I, "o-", ms=3, color=C[i], label=f"t={tt}, $S_S$={v['S_system']:.3f}")
    a.axhline(math.log(2), color="k", ls="--", lw=0.8)
    a.text(0.2, math.log(2) + 0.03, r"$\ln 2$", fontsize=7)
    a.set_xlabel("environment fragment size f (of 14)")
    a.set_ylabel(r"$\overline{I(S{:}F)}$ (nats)")
    a.set_title("(d) quantum Darwinism plateau")
    a.legend(fontsize=6)
    a = ax[1, 1]
    times = Cd["times_every20"]
    for i, m in enumerate(("0.5", "2.0", "8.0")):
        pk = Cd["packets"][m]
        a.plot(times, pk["mixed"]["x_t"], "-", color=C[i], label=f"m={float(m):g} localized")
        a.plot(times, pk["positive-energy"]["x_t"], "--", color=C[i], lw=0.8, label=f"m={float(m):g} positive-energy")
    a.set_xlabel("t")
    a.set_ylabel(r"$\langle x\rangle(t)$")
    a.set_title(r"(e) Dirac packet in $M_2(\mathbb{H})$")
    a.legend(fontsize=5.5, ncol=2)
    a = ax[1, 2]
    ms = sorted(Cd["packets"], key=float)
    mm = np.array([float(m) for m in ms])
    amp = [Cd["packets"][m]["mixed"]["zb_amplitude_fit"] for m in ms]
    pred = [Cd["packets"][m]["zb_pred m p0/(2 E0^3)"] for m in ms]
    pos = [max(Cd["packets"][m]["positive-energy"]["zb_amplitude_fit"], 1e-17) for m in ms]
    a.loglog(mm, amp, "o", color=C[0], label="Zitterbewegung, localized packet")
    a.loglog(mm, pred, "-", color=C[0], lw=0.8, label=r"$mp_0/2E_0^3$")
    a.loglog(mm, pos, "s", color=C[2], ms=3, label="positive-energy packet")
    a.loglog(mm, 0.5 / (2 * mm ** 2), ":", color="k", lw=0.8, label=r"$p_0/2m^2$")
    a.set_xlabel("mass m")
    a.set_ylabel("oscillation amplitude")
    a.set_title("(f) Zitterbewegung vanishes as $1/m^2$")
    a.legend(fontsize=6)
    save(fig, "fig_q6.pdf")
    # fractional Ehrenfest times (printed for the report)
    for name, v in A["ehrenfest"].items():
        fr = np.array([fractional_tE(r["trace_first50"]) for r in v["rows"]])
        js = np.array([r["j"] for r in v["rows"]])
        ok = np.isfinite(fr)
        sl = np.polyfit(np.log(js[ok]), fr[ok], 1) if ok.sum() >= 3 else [float("nan")]
        print(f"  fractional t_E {name}: " + ", ".join(f"{x:.2f}" for x in fr) + f"   slope vs ln j (finite pts) = {sl[0]:.3f}")


if __name__ == "__main__":
    import traceback
    for f in (fig_q1, fig_q2, fig_q3, fig_q4, fig_q5, fig_q6):
        try:
            f()
        except Exception:
            print(f"FAILED {f.__name__}")
            traceback.print_exc()
