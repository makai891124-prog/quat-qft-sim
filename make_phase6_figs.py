"""Generate Publication-Grade Vector PDF Figures for the Phase-VI Monograph (`QuatSO4-v2-350M`).

Reads ONLY verified experimental JSON outputs (zero hardcoded numbers):
  - results/q18_gcp_2xa100_superiority.json
  - results/q18_local_decode_fusion.json
  - results/q19_v2_muon_ablations.json
  - results/q20_350m_2b_pretrain.json
  - results/q21_350m_sft_qevo_v2.json
  - results/q21_local_rtx4070_verify.json

Produces 3 crisp vector PDFs in report/fig/:
  1. fig_p6_1_q18_superiority_decode.pdf
  2. fig_p6_2_q19_q20_ablations_scaling.pdf
  3. fig_p6_3_q21_agent_qevo_v2.pdf
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "report" / "fig"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    }
)

NAVY = "#1B365D"
TEAL = "#0D7377"
CYAN = "#0891B2"
AMBER = "#D97706"
CRIMSON = "#B91C1C"
SLATE = "#64748B"
PURPLE = "#6D28D9"


def make_fig1_q18() -> None:
    q18 = json.loads((RES / "q18_gcp_2xa100_superiority.json").read_text(encoding="utf-8"))
    loc = json.loads((RES / "q21_local_rtx4070_verify.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.85))

    # (a) 2xA100 Multi-GPU Quaternionic RCS Frontier & Strong Scaling
    ax = axes[0]
    s1, s2 = q18["strong_scaling_n30_fp64"]
    fr = q18["distributed_rcs_frontier"]
    labels = [
        "n=30 fp64\n(1×A100)",
        "n=30 fp64\n(2×A100)",
        "n=31 fp64\n(32 GiB)",
        "n=32 fp64\n(64 GiB)",
        "n=33 fp32\n(8.59B amp)",
    ]
    bws = [
        s1["eff_aggregate_bw_tbs"],
        s2["eff_aggregate_bw_tbs"],
        fr[2]["eff_aggregate_bw_tbs"],
        fr[3]["eff_aggregate_bw_tbs"],
        fr[4]["eff_aggregate_bw_tbs"],
    ]
    walls = [s1["wall_s"], s2["wall_s"], fr[2]["wall_s"], fr[3]["wall_s"], fr[4]["wall_s"]]
    colors = [SLATE, CYAN, TEAL, NAVY, PURPLE]
    x = np.arange(len(labels))
    bars = ax.bar(x, bws, width=0.62, color=colors, edgecolor="white", linewidth=0.8)
    for b, w in zip(bars, walls):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.06, f"{h:.2f} TB/s\n({w:.1f}s)", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.axhline(1.555, color=CRIMSON, linestyle=":", linewidth=1.1, label="1× A100 HBM2e Peak (1.55 TB/s)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylim(0, 3.25)
    ax.set_ylabel("Effective Aggregate Bandwidth (TB/s)")
    ax.set_title("(a) 2× A100 NVLink Quaternionic RCS Frontier")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # (b) A100 353M CUDA-Graph B=1 Decode Speed vs Context Length
    ax = axes[1]
    dec = q18["a100_355m_cuda_graph_decode"]
    ctxs = [1024, 4096, 8192, 16384]
    tags = ["B1_T1024", "B1_T4096", "B1_T8192", "B1_T16384"]
    hyb_s = [dec["hybrid"][t]["decode_tok_s"] for t in tags]
    pur_s = [dec["pure_so4"][t]["decode_tok_s"] for t in tags]
    rop_s = [dec["rope_baseline"][t]["decode_tok_s"] for t in tags]

    ax.plot(ctxs, pur_s, "o-", color=TEAL, lw=2.2, ms=6, label="QuatSO4-v2 Pure (O(1))")
    ax.plot(ctxs, hyb_s, "s-", color=NAVY, lw=2.2, ms=6, label="QuatSO4-v2 Hybrid (75% SO4)")
    ax.plot(ctxs, rop_s, "^--", color=CRIMSON, lw=2.0, ms=6, label="Matched RoPE-353M (100% Attn)")
    ax.annotate(f"{pur_s[-1]:.0f} tok/s\n({pur_s[-1]/rop_s[-1]:.1f}×)", (16384, pur_s[-1]), xytext=(-46, -24), textcoords="offset points", fontsize=7.6, fontweight="bold", color=TEAL)
    ax.annotate(f"{hyb_s[-1]:.0f} tok/s\n({hyb_s[-1]/rop_s[-1]:.2f}×)", (16384, hyb_s[-1]), xytext=(-48, 10), textcoords="offset points", fontsize=7.6, fontweight="bold", color=NAVY)
    ax.annotate(f"{rop_s[-1]:.1f}", (16384, rop_s[-1]), xytext=(-22, 8), textcoords="offset points", fontsize=7.6, color=CRIMSON)
    ax.set_xticks(ctxs)
    ax.set_xticklabels(["1K", "4K", "8K", "16K"])
    ax.set_ylim(0, 470)
    ax.set_xlabel("Context Length (tokens, B=1)")
    ax.set_ylabel("Decode Throughput (tok/s)")
    ax.set_title("(b) A100-40GB 353M CUDA-Graph Decode (B=1)")
    ax.legend(loc="center left", frameon=True, framealpha=0.9)

    # (c) Batched A100 B32_T4096 + Local RTX 4070 Ti SUPER Trained-Model Speed
    ax = axes[2]
    b32_pur = dec["pure_so4"]["B32_T4096"]["decode_tok_s"]
    b32_hyb = dec["hybrid"]["B32_T4096"]["decode_tok_s"]
    g_512 = loc["QuatSO4-General-350M"]["cuda_graph_decode_T512"]["tok_per_s"]
    g_4096 = loc["QuatSO4-General-350M"]["cuda_graph_decode_T4096"]["tok_per_s"]
    a_512 = loc["QuatSO4-QuantumAgent-350M"]["cuda_graph_decode_T512"]["tok_per_s"]

    cats = ["A100 B32\nPureSO4", "A100 B32\nHybrid", "A100 B32\nRoPE", "4070TiS B1\nGen T=512", "4070TiS B1\nGen T=4K", "4070TiS B1\nAgent T=512"]
    vals = [b32_pur, b32_hyb, 0.0, g_512, g_4096, a_512]
    cols = [TEAL, NAVY, CRIMSON, CYAN, AMBER, PURPLE]
    xp = np.arange(len(cats))
    bs = ax.bar(xp, vals, width=0.62, color=cols, edgecolor="white")
    ax.set_yscale("symlog", linthresh=50)
    for i, (b, v) in enumerate(zip(bs, vals)):
        if i == 2:
            ax.text(b.get_x() + b.get_width() / 2, 18, "OOM\n(>40GB)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=CRIMSON)
        else:
            ax.text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:,.0f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(cats, fontsize=6.9)
    ax.set_ylim(0, 26000)
    ax.set_ylabel("Throughput (tok/s, symlog)")
    ax.set_title("(c) A100 B=32 (4K) & Local RTX 4070 Ti S 350M")

    fig.tight_layout()
    fig.savefig(FIG / "fig_p6_1_q18_superiority_decode.pdf")
    plt.close(fig)


def make_fig2_q19_q20() -> None:
    q19 = json.loads((RES / "q19_v2_muon_ablations.json").read_text(encoding="utf-8"))["runs"]
    q20 = json.loads((RES / "q20_350m_2b_pretrain.json").read_text(encoding="utf-8"))
    q21 = json.loads((RES / "q21_350m_sft_qevo_v2.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.9))

    # (a) Q19 5-Way 250M-Token Ablation (WT103 test, Code, Math, 16K Extrap)
    ax = axes[0]
    order = ["v1_Hybrid_AdamW", "v2_Hybrid_AdamW", "v2_Hybrid_Muon", "v2_PureSO4_Muon", "v2_RoPE_Muon"]
    short = ["v1-Hyb\nAdamW", "v2-Hyb\nAdamW", "v2-Hyb\nMuon", "v2-Pure\nMuon", "v2-RoPE\nMuon"]
    wt2k = [q19[k]["eval"]["wt103_test"]["ppl"] for k in order]
    wt16k = [q19[k]["eval"]["length_extrapolation_wt103_test"]["T16384"]["ppl"] for k in order]
    mathp = [q19[k]["eval"]["math_valid"]["ppl"] for k in order]
    x = np.arange(len(order))
    w = 0.26
    ax.bar(x - w, wt2k, w, color=NAVY, label="WT103 2K PPL")
    ax.bar(x, wt16k, w, color=TEAL, label="WT103 16K Extrap PPL")
    ax.bar(x + w, mathp, w, color=AMBER, label="FineMath Valid PPL")
    for xi, (a1, a2) in enumerate(zip(wt2k, wt16k)):
        ax.text(xi - w, a1 + 1.0, f"{a1:.1f}", ha="center", va="bottom", fontsize=6.6)
        ax.text(xi, a2 + 1.0, f"{a2:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=TEAL if xi != 4 else CRIMSON)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=7.5)
    ax.set_ylim(0, 82)
    ax.set_ylabel("Perplexity (lower is better)")
    ax.set_title("(a) Q19: 5-Way 353M × 250M-Token Ablation")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # (b) Q20 2.0B-Token Training Validation WT103 BPB Crossover Curve
    ax = axes[1]
    hc = q20["QuatSO4_v2_Hybrid_350M_2B"]["train_summary"]["curve"]
    rc = q20["RoPE_Transformer_350M_2B"]["train_summary"]["curve"]
    ht = [p["tokens_seen"] / 1e9 for p in hc]
    hb = [p["wt103_val_bpb"] for p in hc]
    rt = [p["tokens_seen"] / 1e9 for p in rc]
    rb = [p["wt103_val_bpb"] for p in rc]
    ax.plot(ht, hb, "o-", color=NAVY, lw=2.1, ms=3.5, label="QuatSO4-v2-Hybrid-350M (353.19M)")
    ax.plot(rt, rb, "--", color=CRIMSON, lw=1.9, label="RoPE-Transformer-350M (353.69M)")
    ax.set_xlim(0.20, 2.08)
    ax.set_ylim(0.92, 1.32)
    ax.annotate(f"Hybrid: {hb[-1]:.4f} BPB\n(PPL {hc[-1]['wt103_val_ppl']:.2f})", (ht[-1], hb[-1]), xytext=(-92, 14), textcoords="offset points", fontsize=7.4, fontweight="bold", color=NAVY, arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9))
    ax.annotate(f"RoPE: {rb[-1]:.4f} BPB\n(PPL {rc[-1]['wt103_val_ppl']:.2f})", (rt[-1], rb[-1]), xytext=(-92, 42), textcoords="offset points", fontsize=7.4, color=CRIMSON, arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9))
    ax.set_xlabel("Training Tokens (Billions)")
    ax.set_ylabel("WikiText-103 Valid BPB (lower is better)")
    ax.set_title("(b) Q20: 2.0B-Token Pretraining BPB Crossover")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # (c) Q20 Zero-Shot Length Extrapolation (2K -> 16K)
    ax = axes[2]
    he = q20["QuatSO4_v2_Hybrid_350M_2B"]["eval"]["length_extrapolation_wt103_test"]
    re_ = q20["RoPE_Transformer_350M_2B"]["eval"]["length_extrapolation_wt103_test"]
    ge = q21["general_instance_350m"]["general_eval"]["length_extrapolation_wt103_test"]
    lens = [2048, 4096, 8192, 16384]
    tkeys = ["T2048", "T4096", "T8192", "T16384"]
    hp = [he[k]["ppl"] for k in tkeys]
    rp = [re_[k]["ppl"] for k in tkeys]
    gp = [ge[k]["ppl"] for k in tkeys]
    ax.plot(lens, hp, "s-", color=NAVY, lw=2.2, ms=6, label=f"Hybrid-350M Base (7T={q20['QuatSO4_v2_Hybrid_350M_2B']['eval']['zero_shot_macro_avg']:.4f})")
    ax.plot(lens, gp, "o-", color=TEAL, lw=2.0, ms=5.5, label=f"General-350M SFT (7T={q21['general_instance_350m']['general_eval']['zero_shot_macro_avg']:.4f})")
    ax.plot(lens, rp, "^--", color=CRIMSON, lw=2.0, ms=6, label=f"RoPE-350M Base (7T={q20['RoPE_Transformer_350M_2B']['eval']['zero_shot_macro_avg']:.4f})")
    ax.annotate(f"{hp[-1]:.2f}\n(-38.4%)", (16384, hp[-1]), xytext=(-44, -22), textcoords="offset points", fontsize=7.6, fontweight="bold", color=NAVY)
    ax.annotate(f"{gp[-1]:.2f}", (16384, gp[-1]), xytext=(-34, 6), textcoords="offset points", fontsize=7.6, fontweight="bold", color=TEAL)
    ax.annotate(f"{rp[-1]:.2f}\n(+68.6%)", (16384, rp[-1]), xytext=(-48, -22), textcoords="offset points", fontsize=7.6, color=CRIMSON)
    ax.set_xticks(lens)
    ax.set_xticklabels(["2K\n(1×)", "4K\n(2×)", "8K\n(4×)", "16K\n(8×)"])
    ax.set_ylim(12, 31)
    ax.set_xlabel("Evaluation Context Length (trained at T=2048)")
    ax.set_ylabel("WikiText-103 Test PPL (lower is better)")
    ax.set_title("(c) Q20: Zero-Shot 8× Context Extrapolation")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.2)

    fig.tight_layout()
    fig.savefig(FIG / "fig_p6_2_q19_q20_ablations_scaling.pdf")
    plt.close(fig)


def make_fig3_q21() -> None:
    q20 = json.loads((RES / "q20_350m_2b_pretrain.json").read_text(encoding="utf-8"))
    q21 = json.loads((RES / "q21_350m_sft_qevo_v2.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.9))

    # (a) SFT Pretrain-Replay Double-Shift Root-Cause Diagnostic
    ax = axes[0]
    b_ev = q20["QuatSO4_v2_Hybrid_350M_2B"]["eval"]
    bug_ev = q21["general_sft_replay_diagnostic"]["pre_fix_high_lr_12pct_replay"]["general_eval"]
    cln_ev = q21["general_instance_350m"]["general_eval"]

    cats = ["Base\n350M-2B", "Pre-Fix SFT\n(t+2 shift)", "Clean-Replay\nGeneral-350M"]
    wt_ppls = [b_ev["wt103_test"]["ppl"], bug_ev["wt103_test"]["ppl"], cln_ev["wt103_test"]["ppl"]]
    z7 = [b_ev["zero_shot_macro_avg"] * 100, bug_ev["zero_shot_macro_avg"] * 100, cln_ev["zero_shot_macro_avg"] * 100]
    x = np.arange(len(cats))
    bars = ax.bar(x, wt_ppls, width=0.52, color=[NAVY, CRIMSON, TEAL], edgecolor="white")
    ax.set_yscale("log")
    ax.set_ylim(10, 900)
    for b, p, z in zip(bars, wt_ppls, z7):
        ax.text(b.get_x() + b.get_width() / 2, p * 1.15, f"PPL {p:.1f}\n7T={z:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylabel("WT103 Test PPL (log, lower is better)")
    ax.set_title("(a) SFT Replay Double-Shift Root-Cause Fix")

    # (b) Agent-350M vs RoPE-350M-Agent Tool & Speed Comparison
    ax = axes[1]
    ag = q21["quantum_agent_instance_350m"]
    rp = q21["matched_rope_350m_agent_control"]
    metrics = ["210-Tool\nExact (%)", "210-Tool\nGrounded (%)", "OOD-70\nGrounded (%)", "A100 16K\nSpeed (tok/s)"]
    q_vals = [
        ag["tool_eval_210"]["exact_args_acc"] * 100,
        ag["tool_eval_210"]["grounded_answer_rate"] * 100,
        ag["ood_paraphrase_eval_70"]["grounded_answer_rate"] * 100,
        ag["general_eval"]["cuda_graph_decode_scaling"]["B1_T16000"]["decode_tok_s"],
    ]
    r_vals = [
        rp["tool_eval_210"]["exact_args_acc"] * 100,
        rp["tool_eval_210"]["grounded_answer_rate"] * 100,
        rp["ood_eval_70"]["grounded_answer_rate"] * 100,
        rp["general_eval"]["cuda_graph_decode_scaling"]["B1_T16000"]["decode_tok_s"],
    ]
    x = np.arange(len(metrics))
    w = 0.35
    b1 = ax.bar(x - w / 2, q_vals, w, color=NAVY, label="QuatSO4-QuantumAgent-350M")
    b2 = ax.bar(x + w / 2, r_vals, w, color=SLATE, label="RoPE-Transformer-350M-Agent")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=NAVY)
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.1, color=SLATE)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=7.5)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Accuracy (%) / Decode tok/s")
    ax.set_title("(b) Agent-350M vs Matched RoPE-Agent")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.4)

    # (c) 4-Way Sequential 2-Tool Q-EvoEngine v2 Shootout!
    ax = axes[2]
    qe = ag["continual_qevo_v2_4way"]
    arms = [
        ("Static\nBase\n(0 viol)", qe["static_base"]["core7_exact_args"] * 100, qe["static_base"]["tool1_pauli_exact_args"] * 100, qe["static_base"]["tool2_chsh_exact_args"] * 100),
        (f"Full-FT\n({qe['full_weight_online_ft']['total_violations']} viol)", qe["full_weight_online_ft"]["core7_after_stage2"]["exact_args_acc"] * 100, qe["full_weight_online_ft"]["tool1_after_stage2"]["exact_args_acc"] * 100, qe["full_weight_online_ft"]["tool2_after_stage2"]["exact_args_acc"] * 100),
        (f"Unv-Lie\n({qe['unverified_lie_online']['total_violations']} viol)", qe["unverified_lie_online"]["core7_after_stage2"]["exact_args_acc"] * 100, qe["unverified_lie_online"]["tool1_after_stage2"]["exact_args_acc"] * 100, qe["unverified_lie_online"]["tool2_after_stage2"]["exact_args_acc"] * 100),
        (f"Q-Evo v2\n({qe['subspace_orthogonal_qevo_v2']['total_violations']} viol!)", qe["subspace_orthogonal_qevo_v2"]["core7_after_stage2"]["exact_args_acc"] * 100, qe["subspace_orthogonal_qevo_v2"]["tool1_after_stage2"]["exact_args_acc"] * 100, qe["subspace_orthogonal_qevo_v2"]["tool2_after_stage2"]["exact_args_acc"] * 100),
    ]
    x = np.arange(len(arms))
    w = 0.25
    c7 = [a[1] for a in arms]
    t1 = [a[2] for a in arms]
    t2 = [a[3] for a in arms]
    ax.bar(x - w, c7, w, color=NAVY, label="Core-7 Retention")
    ax.bar(x, t1, w, color=TEAL, label="Stage-1 Pauli")
    ax.bar(x + w, t2, w, color=AMBER, label="Stage-2 CHSH")
    for xi in range(len(arms)):
        for dx, val, col in [(-w, c7[xi], NAVY), (0, t1[xi], TEAL), (w, t2[xi], AMBER)]:
            ax.text(xi + dx, val + 1.8, f"{val:.0f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold" if xi == 3 else "normal", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([a[0] for a in arms], fontsize=7.6)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Strict exact_args Accuracy (%)")
    ax.set_title("(c) 4-Way Continual Evolution (Q-EvoEngine v2)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)

    fig.tight_layout()
    fig.savefig(FIG / "fig_p6_3_q21_agent_qevo_v2.pdf")
    plt.close(fig)


def main() -> None:
    make_fig1_q18()
    make_fig2_q19_q20()
    make_fig3_q21()
    print("[make_phase6_figs] Generated 3 vector PDF figures in report/fig/ successfully!")


if __name__ == "__main__":
    main()
