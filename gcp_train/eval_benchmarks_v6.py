"""Phase-VI Comprehensive Evaluator for QuatSO4-v2 & Matched 350M Models.

Evaluates any saved `QuatSO4v2ForCausalLM` checkpoint on:
  1. WikiText-103 valid & test PPL + tokenizer-independent BPB (bits/byte)
  2. Strictly disjoint domain validation PPL: FineWeb-Edu, Python Code, FineMath, Chinese
  3. Zero-Shot Length Extrapolation on WikiText-103 test at T = 2048, 4096, 8192, 16384
  4. Standard Zero-Shot Multiple-Choice Benchmarks (exact lm-eval length-normalized log-likelihood):
     HellaSwag, PIQA, ARC-Easy, ARC-Challenge, SciQ, WinoGrande, MMLU-STEM
  5. CUDA-Graph Decode Latency & Peak VRAM Scaling (B=1 & B=16, T=1024..16000)
  6. Zero-Trust Physicality & Integrity Audit (CPTP ||r||<=1, scalar leak=0, Matchgate M^T M=I,
     Matchgate inference folding parity, causality leak=0, O(1) dynamic & CUDA-Graph cache parity)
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

from modeling_quat_so4_v2 import MatchgateOrthogonalMixer, QuatSO4GraphDecoder, QuatSO4v2ForCausalLM


@torch.no_grad()
def eval_u16_ppl(
    model: QuatSO4v2ForCausalLM,
    u16_path: Path,
    seq_len: int = 2048,
    batch_size: int = 4,
    max_tokens: Optional[int] = None,
    raw_bytes: Optional[int] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    if not u16_path.exists():
        return {"error": f"missing {u16_path.name}"}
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
        eff_bytes = raw_bytes * (total_toks / max(len(arr) - 1, 1))
        res["bpb"] = round(total_nll / (eff_bytes * math.log(2.0)), 5)
    return res


@torch.no_grad()
def eval_mc_benchmark(
    model: QuatSO4v2ForCausalLM,
    tokenizer: PreTrainedTokenizerFast,
    jsonl_path: Path,
    max_items: Optional[int] = None,
    max_seq_len: int = 2048,
    batch_size: int = 16,
    device: str = "cuda",
) -> Dict[str, Any]:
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

    order = sorted(range(len(flat)), key=lambda k: len(flat[k][2]))
    scores_raw: List[List[float]] = [[-1e30] * len(it["choices"]) for it in items]
    scores_norm: List[List[float]] = [[-1e30] * len(it["choices"]) for it in items]

    for start in range(0, len(order), batch_size):
        batch_indices = order[start : start + batch_size]
        max_l = ((max(len(flat[k][2]) for k in batch_indices) + 7) // 8) * 8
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
            ll = float(tok_lp[bi, c_start - 1 : L - 1].sum().item())
            scores_raw[item_idx][c_idx] = ll
            scores_norm[item_idx][c_idx] = ll / ch_bytes

    correct_raw = sum(1 for i, it in enumerate(items) if int(np.argmax(scores_raw[i])) == int(it["label"]))
    correct_norm = sum(1 for i, it in enumerate(items) if int(np.argmax(scores_norm[i])) == int(it["label"]))
    n = max(len(items), 1)
    return {"n": len(items), "acc": round(correct_raw / n, 4), "acc_norm": round(correct_norm / n, 4)}


@torch.no_grad()
def audit_physicality_v6(model: QuatSO4v2ForCausalLM, device: str = "cuda") -> Dict[str, Any]:
    model.eval()
    model.unfold_matchgate()
    torch.manual_seed(123)
    vocab = model.config.vocab_size

    x1 = torch.randint(4, vocab, (2, 64), device=device)
    x2 = x1.clone()
    x2[:, 32:] = torch.randint(4, vocab, (2, 32), device=device)
    l1 = model(input_ids=x1, use_cache=False).logits.float()
    l2 = model(input_ids=x2, use_cache=False).logits.float()
    causal_leak = float((l1[:, :32] - l2[:, :32]).abs().max().item())

    cptp = model.get_cptp_stats()

    # Dynamic cache parity
    xp = torch.randint(4, vocab, (1, 32), device=device)
    full_logits = model(input_ids=xp, use_cache=False).logits.float()
    out = model(input_ids=xp[:, :24], use_cache=True)
    cache = out.past_key_values
    steps = []
    for t in range(24, 32):
        o = model(input_ids=xp[:, t : t + 1], past_key_values=cache, use_cache=True)
        cache = o.past_key_values
        steps.append(o.logits.float())
    dyn_err = float((full_logits[:, 24:] - torch.cat(steps, dim=1)).abs().max().item())

    # Matchgate orthogonality & algebraic inference folding parity
    max_mg_err = 0.0
    n_mg = 0
    probe = torch.randn(4, 16, model.config.hidden_size, device=device, dtype=torch.float32)
    probe_norm = probe.norm(dim=-1)
    for mod in model.modules():
        if isinstance(mod, MatchgateOrthogonalMixer) or type(mod).__name__ == "MatchgateOrthogonalMixer":
            n_mg += 1
            out_n = mod(probe.to(mod.thetas[0].dtype)).float().norm(dim=-1)
            max_mg_err = max(max_mg_err, float((out_n - probe_norm).abs().max().item()))

    model.fold_matchgate_for_inference()
    folded_logits = model(input_ids=xp, use_cache=False).logits.float()
    fold_err = float((full_logits - folded_logits).abs().max().item())

    # CUDA-Graph decoder parity
    gdec = QuatSO4GraphDecoder(model, batch_size=1, max_cache_len=64, dtype=torch.float32)
    _ = gdec.prefill(xp[:, :24])
    g_steps = [gdec.step(xp[:, t : t + 1]).unsqueeze(1).clone() for t in range(24, 32)]
    graph_err = float((full_logits[:, 24:] - torch.cat(g_steps, dim=1)).abs().max().item())
    model.unfold_matchgate()

    all_passed = bool(
        causal_leak <= 1e-4
        and dyn_err <= 5e-3
        and graph_err <= 5e-3
        and fold_err <= 5e-3
        and max_mg_err <= 1e-4
        and cptp["max_bloch_norm"] <= 1.0 + 1e-5
        and cptp["max_scalar_leak"] <= 1e-5
    )
    return {
        "all_passed": all_passed,
        "causal_leak_max": causal_leak,
        "dynamic_cache_parity_max_err": dyn_err,
        "cuda_graph_parity_max_err": graph_err,
        "matchgate_folding_max_err": fold_err,
        "matchgate_layers": n_mg,
        "matchgate_orthogonality_max_err": max_mg_err,
        "cptp": cptp,
    }


@torch.no_grad()
def bench_decode_scaling_v6(model: QuatSO4v2ForCausalLM, device: str = "cuda") -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    orig_dtype = next(model.parameters()).dtype
    model.eval()
    model.to(dtype=torch.bfloat16)
    try:
        for tag, bs, plen, gtok in [
            ("B1_T1024", 1, 1024, 64),
            ("B1_T4096", 1, 4096, 64),
            ("B1_T8192", 1, 8192, 48),
            ("B1_T16000", 1, 16000, 48),
            ("B16_T4096", 16, 4096, 32),
        ]:
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                dec = QuatSO4GraphDecoder(model, batch_size=bs, max_cache_len=plen + gtok + 32, dtype=torch.bfloat16)
                inp = torch.randint(4, model.config.vocab_size, (bs, plen), device=device)
                logits = dec.prefill(inp)
                tok = logits.argmax(dim=-1, keepdim=True)
                for _ in range(4):
                    logits = dec.step(tok)
                    tok = logits.argmax(dim=-1, keepdim=True)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(gtok):
                    logits = dec.step(tok)
                    tok = logits.argmax(dim=-1, keepdim=True)
                torch.cuda.synchronize(device)
                dt = time.perf_counter() - t0
                res[tag] = {
                    "decode_tok_s": round((bs * gtok) / max(dt, 1e-6), 1),
                    "ms_per_step": round(1000.0 * dt / gtok, 3),
                    "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1),
                }
                del dec, inp
            except torch.cuda.OutOfMemoryError:
                res[tag] = {"oom": True}
            torch.cuda.empty_cache()
    finally:
        model.unfold_matchgate()
        model.to(dtype=orig_dtype)
    return res


def evaluate_model_full_v6(
    model_dir: Path,
    data_dir: Path,
    device: str = "cuda",
    seq_len: int = 2048,
    skip_decode_bench: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    meta = json.loads((data_dir / "corpus_meta.json").read_text(encoding="utf-8"))
    tok_dir = model_dir if (model_dir / "tokenizer.json").exists() else (data_dir / "tokenizer")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tok_dir))

    model = QuatSO4v2ForCausalLM.from_pretrained(str(model_dir)).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    out: Dict[str, Any] = {
        "model_dir": str(model_dir),
        "arch_mode": model.config.arch_mode,
        "params": n_params,
        "hidden_size": model.config.hidden_size,
        "num_hidden_layers": model.config.num_hidden_layers,
        "attn_layers": model.config.attn_layers,
        "cptp_layers": model.config.cptp_layers,
        "conv_kernel_size": model.config.conv_kernel_size,
        "use_write_gate": model.config.use_write_gate,
        "qk_norm": model.config.qk_norm,
    }

    # 1. Domain Perplexities & Tokenizer-Independent BPB
    wt_val_bytes = meta["wikitext103"]["validation"]["bytes"]
    wt_test_bytes = meta["wikitext103"]["test"]["bytes"]
    out["wt103_valid"] = eval_u16_ppl(model, data_dir / "wt103_valid.u16", seq_len=seq_len, batch_size=4, raw_bytes=wt_val_bytes, device=device)
    out["wt103_test"] = eval_u16_ppl(model, data_dir / "wt103_test.u16", seq_len=seq_len, batch_size=4, raw_bytes=wt_test_bytes, device=device)
    out["fineweb_valid"] = eval_u16_ppl(model, data_dir / "fineweb_valid.u16", seq_len=seq_len, batch_size=4, max_tokens=524288, device=device)
    out["code_valid"] = eval_u16_ppl(model, data_dir / "code_valid.u16", seq_len=seq_len, batch_size=4, max_tokens=524288, device=device)
    out["math_valid"] = eval_u16_ppl(model, data_dir / "math_valid.u16", seq_len=seq_len, batch_size=4, max_tokens=524288, device=device)
    out["zh_valid"] = eval_u16_ppl(model, data_dir / "zh_valid.u16", seq_len=seq_len, batch_size=4, max_tokens=524288, device=device)

    # 2. Zero-Shot Length Extrapolation (2K -> 4K -> 8K -> 16K!)
    extrap = {}
    for T_eval, bs_eval in [(2048, 4), (4096, 2), (8192, 1), (16384, 1)]:
        try:
            extrap[f"T{T_eval}"] = eval_u16_ppl(
                model, data_dir / "wt103_test.u16", seq_len=T_eval, batch_size=bs_eval, raw_bytes=wt_test_bytes, device=device
            )
        except torch.cuda.OutOfMemoryError:
            extrap[f"T{T_eval}"] = {"oom": True}
        torch.cuda.empty_cache()
    out["length_extrapolation_wt103_test"] = extrap

    # 3. 7-Task Zero-Shot General Benchmarks
    bench_dir = data_dir / "benchmarks"
    benches = {}
    accs = []
    for name in ("hellaswag", "piqa", "arc_easy", "arc_challenge", "sciq", "winogrande", "mmlu_stem"):
        r = eval_mc_benchmark(model, tokenizer, bench_dir / f"{name}.jsonl", max_seq_len=seq_len, batch_size=16, device=device)
        benches[name] = r
        if "acc_norm" in r:
            accs.append(r["acc_norm"] if name in ("hellaswag", "piqa", "arc_easy", "arc_challenge", "sciq") else r["acc"])
    out["zero_shot_benchmarks"] = benches
    out["zero_shot_macro_avg"] = round(sum(accs) / max(len(accs), 1), 4)

    # 4. Physicality & Integrity Audit
    out["physicality_audit"] = audit_physicality_v6(model, device=device)

    # 5. CUDA-Graph Decode Scaling
    if not skip_decode_bench:
        out["cuda_graph_decode_scaling"] = bench_decode_scaling_v6(model, device=device)

    out["eval_time_sec"] = round(time.time() - t0, 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--skip-decode-bench", action="store_true")
    args = ap.parse_args()

    res = evaluate_model_full_v6(
        Path(args.model_dir), Path(args.data_dir), seq_len=args.seq_len, skip_decode_bench=args.skip_decode_bench
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[eval_benchmarks_v6] Saved {out_p}", flush=True)
    print(
        f"  WT103 test BPB={res['wt103_test'].get('bpb')} PPL={res['wt103_test'].get('ppl')} | "
        f"Code PPL={res['code_valid'].get('ppl')} | Math PPL={res['math_valid'].get('ppl')} | "
        f"7-task Macro={res['zero_shot_macro_avg']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
