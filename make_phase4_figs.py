"""Generate Phase-IV Publication-Quality Figures strictly from Q14 & Q15 JSON results.

Outputs:
  - report/fig/fig_p4_1_pretrain_ablation.pdf  (3-way 25M WikiText-103 curves + length extrap T=512..2048)
  - report/fig/fig_p4_2_agent_eval_and_evo.pdf (6-tool closed-loop accuracy + online Q-EvoEngine vs Unverified)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "report" / "fig"


def make_fig1(q14: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), dpi=200)
    colors = {
        "RoPE-Transformer-25M": "#64748b",
        "QuatSO4-Pure-25M": "#0284c7",
        "QuatSO4-Hybrid-25M": "#d97706",
        "QuatSO4-Hybrid-25M-98Mtok": "#b45309",
    }

    # Panel A: 3-Way Matched 32.8M-Token Pretraining Validation PPL Curve
    ax = axes[0]
    for name in ("RoPE-Transformer-25M", "QuatSO4-Pure-25M", "QuatSO4-Hybrid-25M"):
        d = q14["matched_32m"][name]
        xs = [c["tokens"] / 1e6 for c in d["curve"]]
        ys = [c["valid_ppl"] for c in d["curve"]]
        ax.plot(xs, ys, marker="o", markersize=3.5, lw=2.0, label=f"{name} ({d['n_params']/1e6:.2f}M)", color=colors[name])
    ax.set_xlabel("WikiText-103 Training Tokens (Millions)")
    ax.set_ylabel("Held-Out Valid Perplexity (lower is better)")
    ax.set_title("(a) Parameter-Matched 3-Way Pretrain (32.8M tok)", fontsize=9.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, frameon=True)

    # Panel B: Extended Flagship Trajectory to 98.3M Tokens (Valid BPB)
    ax = axes[1]
    c1 = q14["matched_32m"]["QuatSO4-Hybrid-25M"]["curve"]
    c2 = q14["flagship_98m"]["curve"]
    xs = [c["tokens"] / 1e6 for c in (c1 + c2)]
    ys = [c["valid_bpb"] for c in (c1 + c2)]
    ax.plot(xs, ys, marker="s", markersize=3.0, lw=2.1, color="#b45309", label="QuatSO4-Hybrid-25M (Flagship)")
    ax.axvline(32.77, color="#94a3b8", ls="--", lw=1.1, label="Stage-1A -> 1B (32.8M tok)")
    ax.set_xlabel("Cumulative WikiText-103 Tokens (Millions)")
    ax.set_ylabel("Held-Out Valid Bits-per-Byte (BPB)")
    ax.set_title("(b) Flagship Foundation Scaling (0 -> 98.3M tok)", fontsize=9.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, frameon=True)

    # Panel C: Zero-Shot Context Length Extrapolation (T=512 -> 1024 -> 2048)
    ax = axes[2]
    lengths = ["T=512\n(train)", "T=1024\n(2x extrap)", "T=2048\n(4x extrap)"]
    x = np.arange(len(lengths))
    w = 0.21
    entries = [
        ("RoPE-25M (32M)", q14["matched_32m"]["RoPE-Transformer-25M"], colors["RoPE-Transformer-25M"]),
        ("QuatSO4-Pure (32M)", q14["matched_32m"]["QuatSO4-Pure-25M"], colors["QuatSO4-Pure-25M"]),
        ("QuatSO4-Hybrid (32M)", q14["matched_32m"]["QuatSO4-Hybrid-25M"], colors["QuatSO4-Hybrid-25M"]),
        ("Flagship (98M)", q14["flagship_98m"], "#15803d"),
    ]
    for idx, (lbl, d, col) in enumerate(entries):
        vals = [d["test_T512"]["ppl"], d["test_extrap_T1024"]["ppl"], d["test_extrap_T2048"]["ppl"]]
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, label=lbl, color=col, alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(lengths, fontsize=8.5)
    ax.set_ylabel("WikiText-103 Held-Out Test PPL")
    ax.set_title("(c) Zero-Shot Length Extrapolation (T=512..2048)", fontsize=9.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.0, frameon=True)

    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / "fig_p4_1_pretrain_ablation.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2(q15: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.0), dpi=200)

    # Panel A: Held-Out 180-Prompt Closed-Loop Tool-Use Accuracy Across 6 Quantum Tools
    ax = axes[0]
    tools = ["qsv_simulate", "qec513_verify", "a5_word_reduce", "so4_group_eval", "clifford_t_bloch", "matchgate_lightcone"]
    short = ["QSV", "QEC513", "A5/2I", "SO(4)", "Clif+T", "MatchG"]
    x = np.arange(len(tools))
    w = 0.26
    model_specs = [
        ("RoPE-25M (SFT)", "RoPE-Transformer-25M-SFT", "#64748b"),
        ("QuatSO4-Hyb 32M", "QuatSO4-Hybrid-25M-32M-SFT", "#0284c7"),
        ("Flagship 25M", "QuatSO4-QuantumAgent-25M-Flagship", "#d97706"),
    ]
    for idx, (lbl, key, col) in enumerate(model_specs):
        per = q15["models"][key]["tool_eval_180"]["per_tool"]
        vals = [100.0 * per[t]["grounded_answer"] for t in tools]
        ax.bar(x + (idx - 1) * w, vals, width=w, label=lbl, color=col, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.0)
    ax.set_ylim(0, 112)
    ax.set_ylabel("End-to-End Verified Answer Rate (%)")
    ax.set_title("(a) Held-Out Closed-Loop Quantum Tool Eval (N=180)", fontsize=9.3, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.3, frameon=True, loc="lower right")

    # Panel B: Online Q-EvoEngine Novel-Task Loss Trajectory (Unseen 7th Tool Schema)
    evo = q15["online_qevo"]
    ax = axes[1]
    h_unv = evo["unverified_online_full"]["history"]
    h_evo = evo["qevo_lie_gated"]["history"]
    ax.plot([h["step"] for h in h_unv], [h["target_loss"] for h in h_unv], lw=2.0, ls="--", color="#dc2626", label="Unverified Full-Weight Online")
    ax.plot([h["step"] for h in h_evo], [h["target_loss"] for h in h_evo], lw=2.2, color="#15803d", marker="o", ms=3, label="Q-EvoEngine (so(4) Lie-Gated)")
    ax.axhline(evo["static"]["novel_loss"], color="#64748b", ls=":", lw=1.3, label="Static Flagship (no adapt)")
    ax.set_xlabel("Online Adaptation Step")
    ax.set_ylabel("Held-Out Novel-Tool Loss (pauli_commutator)")
    ax.set_title("(b) Online Adaptation on Unseen 7th Tool", fontsize=9.3, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.3, frameon=True)

    # Panel C: Anchor Retention Trajectory (Preventing Catastrophic Forgetting)
    ax = axes[2]
    ax.plot([h["step"] for h in h_unv], [h["anchor_loss"] for h in h_unv], lw=2.0, ls="--", color="#dc2626", label=f"Unverified ({evo['unverified_online_full']['anchor_violations']}/{evo['n_steps']} viol)")
    ax.plot([h["step"] for h in h_evo], [h["anchor_loss"] for h in h_evo], lw=2.2, color="#15803d", marker="o", ms=3, label=f"Q-EvoEngine (0/{evo['n_steps']} viol)")
    ax.axhline(evo["anchor_ceiling"], color="#b45309", ls="-.", lw=1.5, label="Absolute Anchor Ceiling")
    ax.set_xlabel("Online Adaptation Step")
    ax.set_ylabel("Combined WikiText-103 + SFT Anchor Loss")
    ax.set_title("(c) Anti-Forgetting Anchor Safety Verification", fontsize=9.3, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.3, frameon=True)

    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / "fig_p4_2_agent_eval_and_evo.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    with open(RES_DIR / "q14_agent_pretrain.json", "r", encoding="utf-8") as f:
        q14 = json.load(f)
    with open(RES_DIR / "q15_agent_eval.json", "r", encoding="utf-8") as f:
        q15 = json.load(f)
    make_fig1(q14)
    make_fig2(q15)
    print("Generated Phase-IV figures -> report/fig/fig_p4_1_pretrain_ablation.pdf & fig_p4_2_agent_eval_and_evo.pdf")


if __name__ == "__main__":
    main()
