"""Experiment Q13: Real-Corpus Lossless UTF-8 Byte-Level Language Modeling Ablation on WikiText-103.

Directly evaluates our Quantum-Coupled SO(4) + Matchgate + CPTP architecture and Hybrid SO(4)+Attention
against strictly parameter-matched baselines on REAL natural language (`wt103_{train,valid,test}.u8`
from local `d:\\manhua\\data_wikitext103_full`, with an explicit reproducible fallback corpus if absent):
  1. RoPE-Transformer
  2. Diag-SSM (real diagonal selective SSM)
  3. DeltaProduct-SSM (2025 generalized Householder product SSM)
  4. QuatSO4-QuantumAgent (pure non-abelian SO(4) scan + Matchgate + CPTP, zero self-attention)
  5. Hybrid-QuatSO4+Attn (alternating fused SO(4) scan + RoPE causal self-attention)

Reports honest held-out validation & test Bits-Per-Byte (BPB), throughput (tokens/sec),
peak VRAM, full causal receptive-field audit (T=256), and lossless CJK+English UTF-8 codec check.

Output: results/q13_wikitext_lm.json
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from qagent.models import UnifiedSequenceModel, audit_model_integrity
from qagent.operators import UTF8ByteCodec


def load_wikitext103_bytes() -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    wt_dir = Path(os.environ.get("WIKITEXT103_DIR", r"d:\manhua\data_wikitext103_full"))
    tr_p = wt_dir / "wt103_train.u8"
    va_p = wt_dir / "wt103_valid.u8"
    te_p = wt_dir / "wt103_test.u8"
    if tr_p.exists() and va_p.exists() and te_p.exists():
        # Memory-map full 538 MB train corpus cleanly without copying to RAM!
        tr = np.memmap(tr_p, dtype=np.uint8, mode="r")
        va = np.fromfile(va_p, dtype=np.uint8)
        te = np.fromfile(te_p, dtype=np.uint8)
        return tr, va, te, f"WikiText-103 ({wt_dir})"
    # Reproducible fallback using repository source files if WikiText-103 is not on disk
    blob = bytearray()
    for p in sorted(ROOT.glob("*.py")):
        blob.extend(p.read_bytes())
    arr = np.frombuffer(bytes(blob), dtype=np.uint8)
    n1, n2 = int(len(arr) * 0.8), int(len(arr) * 0.9)
    return arr[:n1], arr[n1:n2], arr[n2:], "Local-Python-Corpus-Fallback"


def sample_lm_batch(arr: np.ndarray, B: int, T: int, rng: np.random.Generator, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = len(arr) - T - 1
    starts = rng.integers(0, max_start, size=B)
    buf = np.stack([arr[s : s + T + 1] for s in starts], axis=0).astype(np.int64)
    t = torch.from_numpy(buf).to(device)
    return t[:, :-1], t[:, 1:]


@torch.no_grad()
def evaluate_bpb(model: torch.nn.Module, arr: np.ndarray, T: int = 256, n_batches: int = 40, B: int = 32) -> float:
    model.eval()
    rng = np.random.default_rng(20260)
    total_nll = 0.0
    total_tok = 0
    for _ in range(n_batches):
        x, y = sample_lm_batch(arr, B, T, rng, "cuda")
        logits = model(x)
        nll = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="sum")
        total_nll += float(nll.item())
        total_tok += int(y.numel())
    return (total_nll / total_tok) / math.log(2.0)


def main():
    t_all = time.perf_counter()
    tr, va, te, corpus_name = load_wikitext103_bytes()
    print(f"[Q13] Loaded corpus: {corpus_name} | train={len(tr):,}B, valid={len(va):,}B, test={len(te):,}B")

    # Verify lossless UTF-8 CJK + Greek + ASCII round-trip (fixing H2Q-Transformer bug!)
    cjk_sample = "四元数矩阵量子场论与强人工智能耦合引擎 (Quat-SO4 2026) αβγ!"
    cjk_ids = UTF8ByteCodec.encode(cjk_sample)
    cjk_rt = UTF8ByteCodec.decode(cjk_ids)
    assert cjk_rt == cjk_sample
    print(f"[Q13] UTF8ByteCodec lossless CJK+Greek round-trip verified ({len(cjk_ids)} bytes)")

    # Parameter-matched configs (~850k - 1.00M params, with baselines given >= params than our quantum models!)
    configs = [
        ("RoPE-Transformer", "rope_transformer", 168, 4),
        ("Diag-SSM", "diag_ssm", 168, 4),
        ("DeltaProduct-SSM", "deltaproduct_ssm", 168, 4),
        ("QuatSO4-QuantumAgent", "quat_so4_agent", 144, 4),
        ("Hybrid-QuatSO4+Attn", "hybrid_so4_attn", 152, 4),
    ]

    T_seq = 256
    B_train = 32
    steps = 500  # 500 * 32 * 256 = 4.096M real WikiText-103 bytes per model!
    results: Dict[str, dict] = {}

    for name, arch, d_model, n_layers in configs:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(2026)
        rng = np.random.default_rng(2026)

        model = UnifiedSequenceModel(
            arch=arch,
            out_dim=256,
            vocab_size=256,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=4,
            use_cuda=True,
            unit_mode=False,
        ).cuda()
        n_params = model.count_parameters()
        audit = audit_model_integrity(model, T=256, vocab_size=256, device="cuda")
        assert audit["full_receptive_field_pass"] and audit["strict_causality_pass"] and audit["zero_dead_branches_pass"]

        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.train()
        train_curve = []
        for step in range(1, steps + 1):
            x, y = sample_lm_batch(tr, B_train, T_seq, rng, "cuda")
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step in (1, 100, 250, 400, 500):
                train_curve.append({"step": step, "train_bpb": float(loss.item() / math.log(2.0))})
        torch.cuda.synchronize()
        train_s = time.perf_counter() - t0
        toks_per_sec = (steps * B_train * T_seq) / max(train_s, 1e-9)
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

        val_bpb = evaluate_bpb(model, va, T=T_seq, n_batches=40, B=32)
        test_bpb = evaluate_bpb(model, te, T=T_seq, n_batches=40, B=32)

        # Inference throughput benchmark at T=512 (2x training length!)
        model.eval()
        x_inf = torch.randint(0, 256, (16, 512), device="cuda")
        with torch.no_grad():
            for _ in range(3):
                _ = model(x_inf)
            torch.cuda.synchronize()
            ti0 = time.perf_counter()
            for _ in range(20):
                _ = model(x_inf)
            torch.cuda.synchronize()
            inf_tok_s = (20 * 16 * 512) / max(time.perf_counter() - ti0, 1e-9)

        results[name] = {
            "arch": arch,
            "d_model": d_model,
            "n_layers": n_layers,
            "params": n_params,
            "train_tokens": steps * B_train * T_seq,
            "train_s": train_s,
            "train_tok_per_s": toks_per_sec,
            "infer_T512_tok_per_s": inf_tok_s,
            "peak_vram_mb": peak_vram_mb,
            "valid_bpb": val_bpb,
            "test_bpb": test_bpb,
            "train_curve": train_curve,
            "audit": audit,
            "cptp_stats": model.last_cptp_stats if arch == "quat_so4_agent" else {},
        }
        print(
            f"  {name:22s} ({n_params:9,d}p): val_BPB={val_bpb:.4f} | test_BPB={test_bpb:.4f} | "
            f"train={toks_per_sec:8,.0f} tok/s | inf@512={inf_tok_s:9,.0f} tok/s | VRAM={peak_vram_mb:5.1f}MB | RF_d={audit['receptive_field_t0_to_end_delta']:.2e}"
        )

    data = {
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "corpus": corpus_name,
        "utf8_cjk_roundtrip_pass": True,
        "T_train": T_seq,
        "steps": steps,
        "batch_size": B_train,
        "models": results,
        "total_wall_s": time.perf_counter() - t_all,
    }
    out_path = ROOT / "results" / "q13_wikitext_lm.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"\n[Q13 DONE] Saved {out_path} in {data['total_wall_s']:.2f}s")


if __name__ == "__main__":
    main()
