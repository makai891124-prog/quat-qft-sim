"""Phase-V Comprehensive General, Length-Extrapolation, Efficiency & Physicality Evaluator.

Evaluates any saved 125M QuatSO4ForCausalLM checkpoint (Hybrid / Pure-SO4 / RoPE-Transformer) on:
  1. WikiText-103 valid & test PPL + tokenizer-independent BPB (bits/byte)
  2. Held-out FineWeb-Edu & Chinese validation PPL
  3. Zero-Shot Length Extrapolation on WikiText-103 test at T = 1024, 2048, 4096, 8192
  4. Standard Zero-Shot Multiple-Choice Benchmarks (exact lm-eval length-normalized log-likelihood):
     HellaSwag, PIQA, ARC-Easy, ARC-Challenge, SciQ, WinoGrande, MMLU-STEM
  5. Long-Context Prefill/Decode Latency & Peak VRAM Scaling (T = 1024 .. 16384)
  6. Zero-Trust Physicality & Integrity Audit (CPTP ||r||<=1, scalar leak=0, Matchgate M^T M=I,
     strict causality leak=0, O(1) QuatSO4Cache exact step-by-step parity)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerFast

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from modeling_quat_so4 import MatchgateOrthogonalMixer, QuatSO4ForCausalLM


@torch.no_grad()
def eval_u16_ppl(
    model: QuatSO4ForCausalLM,
    u16_path: Path,
    seq_len: int = 1024,
    batch_size: int = 8,
    max_tokens: Optional[int] = None,
    raw_bytes: Optional[int] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    model.eval()
    arr = np.fromfile(u16_path, dtype=np.uint16)
    if max_tokens is not None and len(arr) > max_tokens:
        arr = arr[:max_tokens]
    n_chunks = (len(arr) - 1) // seq_len
    if n_chunks == 0:
        return {"ppl": float("nan"), "loss": float("nan"), "tokens": 0}

    total_nll = 0.0
    total_toks = 0
    for i in range(0, n_chunks, batch_size):
        b_end = min(i + batch_size, n_chunks)
        xs = np.stack([arr[j * seq_len : j * seq_len + seq_len + 1] for j in range(i, b_end)], axis=0).astype(np.int64)
        t = torch.from_numpy(xs).to(device, non_blocking=True)
        inp, tgt = t[:, :-1], t[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=inp, use_cache=False).logits
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_toks += int(tgt.numel())

    avg_nll = total_nll / max(total_toks, 1)
    ppl = math.exp(min(avg_nll, 30.0))
    res: Dict[str, Any] = {
        "seq_len": seq_len,
        "loss": round(avg_nll, 5),
        "ppl": round(ppl, 3),
        "tokens": total_toks,
    }
    if raw_bytes is not None and raw_bytes > 0:
        # Scale raw_bytes proportionally if a tiny remainder of tokens wasn't included in integer chunks
        eff_bytes = raw_bytes * (total_toks / max(len(arr) - 1, 1))
        res["bpb"] = round(total_nll / (eff_bytes * math.log(2.0)), 5)
    return res


@torch.no_grad()
def eval_mc_benchmark(
    model: QuatSO4ForCausalLM,
    tokenizer: PreTrainedTokenizerFast,
    jsonl_path: Path,
    max_items: Optional[int] = None,
    max_seq_len: int = 1024,
    batch_size: int = 32,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Exact length-normalized and unnormalized log-likelihood multiple-choice evaluation."""
    if not jsonl_path.exists():
        return {"error": f"missing {jsonl_path.name}"}

    items: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
            if max_items is not None and len(items) >= max_items:
                break

    model.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1

    # Flatten (item_idx, choice_idx, full_ids, ctx_len, choice_bytes)
    flat: List[tuple[int, int, List[int], int, int]] = []
    for idx, it in enumerate(items):
        ctx_ids = tokenizer.encode(it["context"], add_special_tokens=False)
        for c_idx, ch in enumerate(it["choices"]):
            ch_ids = tokenizer.encode(ch, add_special_tokens=False)
            if not ch_ids:
                ch_ids = [tokenizer.eos_token_id]
            full = ctx_ids + ch_ids
            if len(full) > max_seq_len:
                overflow = len(full) - max_seq_len
                full = full[overflow:]
                c_start = max(1, len(ctx_ids) - overflow)
            else:
                c_start = max(1, len(ctx_ids))
            flat.append((idx, c_idx, full, c_start, max(len(ch.encode("utf-8")), 1)))

    # Sort by sequence length to minimize padding waste
    order = sorted(range(len(flat)), key=lambda k: len(flat[k][2]))
    scores_raw: List[List[float]] = [[-1e30] * len(it["choices"]) for it in items]
    scores_norm: List[List[float]] = [[-1e30] * len(it["choices"]) for it in items]

    for start in range(0, len(order), batch_size):
        batch_indices = order[start : start + batch_size]
        max_l = max(len(flat[k][2]) for k in batch_indices)
        max_l = ((max_l + 7) // 8) * 8
        B = len(batch_indices)
        inp = torch.full((B, max_l), pad_id, dtype=torch.long)
        for bi, k in enumerate(batch_indices):
            seq = flat[k][2]
            inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        inp = inp.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=inp, use_cache=False).logits
        log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        targets = inp[:, 1:]
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).cpu()

        for bi, k in enumerate(batch_indices):
            item_idx, c_idx, seq, c_start, ch_bytes = flat[k]
            L = len(seq)
            # Token at position p in `seq` is predicted at index p-1 in `tok_lp`
            ll = float(tok_lp[bi, c_start - 1 : L - 1].sum().item())
            scores_raw[item_idx][c_idx] = ll
            scores_norm[item_idx][c_idx] = ll / ch_bytes

    correct_raw = sum(1 for i, it in enumerate(items) if int(np.argmax(scores_raw[i])) == int(it["label"]))
    correct_norm = sum(1 for i, it in enumerate(items) if int(np.argmax(scores_norm[i])) == int(it["label"]))
    n = max(len(items), 1)
    return {
        "n": len(items),
        "acc": round(correct_raw / n, 4),
        "acc_norm": round(correct_norm / n, 4),
    }


@torch.no_grad()
def audit_physicality_and_integrity(model: QuatSO4ForCausalLM, device: str = "cuda") -> Dict[str, Any]:
    """Zero-trust check: causality leak, O(1) cache parity, CPTP Bloch bound, Matchgate M^T M = I."""
    model.eval()
    torch.manual_seed(123)
    vocab = model.config.vocab_size

    # 1. Strict causality leak test
    x1 = torch.randint(4, vocab, (2, 64), device=device)
    x2 = x1.clone()
    x2[:, 32:] = torch.randint(4, vocab, (2, 32), device=device)
    l1 = model(input_ids=x1, use_cache=False).logits.float()
    l2 = model(input_ids=x2, use_cache=False).logits.float()
    causal_leak = float((l1[:, :32] - l2[:, :32]).abs().max().item())

    # 2. CPTP Bloch physicality stats (captured during forward in eval mode)
    cptp = model.get_cptp_stats()

    # 3. Exact O(1) QuatSO4Cache sequential vs full-sequence parity
    xp = torch.randint(4, vocab, (1, 32), device=device)
    full_logits = model(input_ids=xp, use_cache=False).logits.float()
    out = model(input_ids=xp[:, :24], use_cache=True)
    cache = out.past_key_values
    step_logits = []
    for t in range(24, 32):
        o = model(input_ids=xp[:, t : t + 1], past_key_values=cache, use_cache=True)
        cache = o.past_key_values
        step_logits.append(o.logits.float())
    step_cat = torch.cat(step_logits, dim=1)
    cache_parity_err = float((full_logits[:, 24:] - step_cat).abs().max().item())

    # 4. Exact Cl(2d) Matchgate SO(d) orthogonality check: ||M(x)|| == ||x|| for all Matchgate layers
    max_mg_err = 0.0
    n_mg = 0
    probe = torch.randn(4, 16, model.config.hidden_size, device=device, dtype=torch.float32)
    probe_norm = probe.norm(dim=-1)
    for mod in model.modules():
        if isinstance(mod, MatchgateOrthogonalMixer) or type(mod).__name__ == "MatchgateOrthogonalMixer":
            n_mg += 1
            out_mg = mod(probe.to(next(mod.parameters()).dtype)).float()
            err = float((out_mg.norm(dim=-1) - probe_norm).abs().max().item())
            max_mg_err = max(max_mg_err, err)

    return {
        "causal_leak_max_abs": causal_leak,
        "cache_parity_max_abs_err": round(cache_parity_err, 7),
        "cptp": cptp,
        "n_matchgate_mixers": n_mg,
        "matchgate_isometry_max_err": round(max_mg_err, 8),
        "all_passed": (
            causal_leak < 1e-4
            and cache_parity_err < 1e-3
            and (cptp["n_cptp_layers"] == 0 or (cptp["max_bloch_norm"] <= 1.0 + 1e-5 and cptp["max_scalar_leak"] < 1e-5))
            and max_mg_err < 1e-4
        ),
    }


@torch.no_grad()
def benchmark_long_context_scaling(
    model: QuatSO4ForCausalLM,
    lengths: List[int] = [1024, 2048, 4096, 8192, 16384],
    decode_steps: int = 64,
    device: str = "cuda",
) -> List[Dict[str, Any]]:
    """Measure prefill latency, decode tok/s, and peak VRAM across long sequence lengths."""
    model.eval()
    rows: List[Dict[str, Any]] = []
    vocab = model.config.vocab_size

    for T in lengths:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            x = torch.randint(4, vocab, (1, T), device=device)
            # Warmup prefill
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=x, use_cache=True)
            torch.cuda.synchronize()

            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=x, use_cache=True)
            torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - t0) * 1000.0
            cache = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(dim=-1)

            t1 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(decode_steps):
                    o = model(input_ids=nxt, past_key_values=cache, use_cache=True)
                    cache = o.past_key_values
                    nxt = o.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()
            decode_s = time.perf_counter() - t1

            # Compute exact cache memory footprint in MB
            cache_bytes = 0
            if cache is not None:
                for s in cache.so4_states:
                    if s is not None:
                        cache_bytes += s.numel() * s.element_size()
                for c in cache.cptp_states:
                    if c is not None:
                        cache_bytes += c.numel() * c.element_size()
                for kv in cache.kv_cache:
                    if kv is not None:
                        cache_bytes += kv[0].numel() * kv[0].element_size() + kv[1].numel() * kv[1].element_size()

            rows.append(
                {
                    "seq_len": T,
                    "prefill_ms": round(prefill_ms, 2),
                    "prefill_tok_s": round(T / max(prefill_ms / 1000.0, 1e-6), 1),
                    "decode_tok_s": round(decode_steps / max(decode_s, 1e-6), 1),
                    "cache_mb": round(cache_bytes / (1024**2), 3),
                    "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
                }
            )
        except Exception as e:
            rows.append({"seq_len": T, "error": f"{type(e).__name__}: {e}"})
    return rows


def evaluate_model_full(
    model_dir: Path,
    data_dir: Path,
    out_json: Path,
    device: str = "cuda",
) -> Dict[str, Any]:
    t0 = time.time()
    meta = json.loads((data_dir / "corpus_meta.json").read_text(encoding="utf-8"))
    tok = PreTrainedTokenizerFast.from_pretrained(str(data_dir / "tokenizer"))
    model = QuatSO4ForCausalLM.from_pretrained(str(model_dir)).to(device)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[eval] Evaluating {model_dir.name} ({n_params:,} params, arch={model.config.arch_mode})...", flush=True)

    # 1. Core LM PPL/BPB
    wt_val = eval_u16_ppl(
        model,
        data_dir / "wt103_valid.u16",
        seq_len=1024,
        batch_size=8,
        raw_bytes=meta["wikitext103"]["validation"]["bytes"],
        device=device,
    )
    wt_test = eval_u16_ppl(
        model,
        data_dir / "wt103_test.u16",
        seq_len=1024,
        batch_size=8,
        raw_bytes=meta["wikitext103"]["test"]["bytes"],
        device=device,
    )
    fw_val = eval_u16_ppl(model, data_dir / "fineweb_valid.u16", seq_len=1024, batch_size=8, device=device)
    zh_val = eval_u16_ppl(model, data_dir / "zh_valid.u16", seq_len=1024, batch_size=8, device=device)
    print(
        f"  LM PPL(T=1024): WT103_val={wt_val['ppl']:.2f} (bpb={wt_val.get('bpb')}) | "
        f"WT103_test={wt_test['ppl']:.2f} | FineWeb_val={fw_val['ppl']:.2f} | ZH_val={zh_val['ppl']:.2f}",
        flush=True,
    )

    # 2. Zero-shot length extrapolation on WikiText-103 test: T = 1024, 2048, 4096, 8192
    extrap: Dict[str, Any] = {"1024": wt_test}
    for T_ext, bs_ext in ((2048, 4), (4096, 2), (8192, 1)):
        extrap[str(T_ext)] = eval_u16_ppl(
            model,
            data_dir / "wt103_test.u16",
            seq_len=T_ext,
            batch_size=bs_ext,
            raw_bytes=meta["wikitext103"]["test"]["bytes"],
            device=device,
        )
        print(f"  Extrap WT103_test T={T_ext}: PPL={extrap[str(T_ext)]['ppl']:.2f}", flush=True)

    # 3. Standard zero-shot general multiple-choice benchmarks
    bench_dir = data_dir / "benchmarks"
    mc_results: Dict[str, Any] = {}
    for bname in ("hellaswag", "piqa", "arc_easy", "arc_challenge", "sciq", "winogrande", "mmlu_stem"):
        bp = bench_dir / f"{bname}.jsonl"
        if bp.exists():
            res = eval_mc_benchmark(model, tok, bp, batch_size=32, device=device)
            mc_results[bname] = res
            print(f"  Benchmark {bname:15s}: acc={res.get('acc')} | acc_norm={res.get('acc_norm')} (n={res.get('n')})", flush=True)

    valid_norms = [v["acc_norm"] for v in mc_results.values() if isinstance(v, dict) and "acc_norm" in v]
    mc_macro_avg = round(float(np.mean(valid_norms)), 4) if valid_norms else 0.0

    # 4. Integrity & physicality audit
    integrity = audit_physicality_and_integrity(model, device=device)
    print(f"  Integrity: passed={integrity['all_passed']} | cptp={integrity['cptp']} | cache_err={integrity['cache_parity_max_abs_err']}", flush=True)

    # 5. Long-context scaling benchmark
    scaling = benchmark_long_context_scaling(model, lengths=[1024, 2048, 4096, 8192, 16384], device=device)

    report = {
        "model_name": model_dir.name,
        "arch_mode": model.config.arch_mode,
        "n_params": n_params,
        "config": {
            "hidden_size": model.config.hidden_size,
            "intermediate_size": model.config.intermediate_size,
            "num_hidden_layers": model.config.num_hidden_layers,
            "attn_layers": model.config.attn_layers,
            "cptp_layers": model.config.cptp_layers,
            "n_quat_channels": model.config.n_quat_channels,
            "vocab_size": model.config.vocab_size,
        },
        "lm_eval": {
            "wt103_valid": wt_val,
            "wt103_test": wt_test,
            "fineweb_valid": fw_val,
            "zh_valid": zh_val,
        },
        "length_extrapolation_wt103_test": extrap,
        "zero_shot_benchmarks": mc_results,
        "zero_shot_macro_acc_norm": mc_macro_avg,
        "integrity_and_physicality": integrity,
        "long_context_scaling": scaling,
        "eval_time_sec": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[eval] Wrote {out_json} (macro_acc_norm={mc_macro_avg:.4f}, time={report['eval_time_sec']}s)", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()
    evaluate_model_full(Path(args.model_dir), Path(args.data_dir), Path(args.out_json))


if __name__ == "__main__":
    main()
