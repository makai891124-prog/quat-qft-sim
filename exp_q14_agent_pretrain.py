"""Experiment Q14: Parameter-Matched & Token-Matched 25M 3-Way Pretraining Ablation
+ Extended 98.3M-Token Flagship Foundation Pretraining on Full Real WikiText-103.

Controlled 3-way comparison at identical 32.77M real WikiText-103 token budget (B=32, T=512, 2000 steps):
  1. RoPE-Transformer-25M  (26.75M params -- baseline, strictly >= params)
  2. QuatSO4-Pure-25M      (26.14M params -- 100% quantum SO(4)+Matchgate+CPTP, zero attention)
  3. QuatSO4-Hybrid-25M    (25.73M params -- 75% SO(4)+Matchgate+CPTP + 25% sparse RoPE attention)

Followed by Stage-1B extended pretraining of the flagship QuatSO4-Hybrid-25M to 98.30M tokens
(6,000 total steps ~ 73% of full WikiText-103 train epoch) for the public Hugging Face release.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
HF_DIR = ROOT / "hf_release" / "QuatSO4-QuantumAgent-25M"
DATA_DIR = Path(r"d:\manhua\data_wikitext103_full")
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HF_DIR))

from configuration_quat_so4 import QuatSO4Config
from modeling_quat_so4 import QuatSO4ForCausalLM, _get_qcuda


# Exact measured bytes-per-token from wt103_bpe8k pre-tokenization
VALID_BYTES = 1_142_150
TEST_BYTES = 1_285_622


def load_token_shards() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    train = np.memmap(DATA_DIR / "wt103_bpe8k_train.u16", dtype=np.uint16, mode="r")
    valid = np.memmap(DATA_DIR / "wt103_bpe8k_valid.u16", dtype=np.uint16, mode="r")
    test = np.memmap(DATA_DIR / "wt103_bpe8k_test.u16", dtype=np.uint16, mode="r")
    return train, valid, test


def sample_batch(
    data: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: str,
) -> torch.Tensor:
    max_start = len(data) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    arr = np.stack([data[s : s + seq_len] for s in starts], axis=0).astype(np.int64)
    return torch.from_numpy(arr).to(device, non_blocking=True)


@torch.no_grad()
def evaluate_split(
    model: QuatSO4ForCausalLM,
    data: np.ndarray,
    total_bytes: int,
    seq_len: int = 512,
    batch_size: int = 16,
    device: str = "cuda",
) -> Dict[str, float]:
    model.eval()
    n_tok = len(data)
    n_chunks = (n_tok - 1) // seq_len
    total_loss = 0.0
    total_pred_tokens = 0
    for start_c in range(0, n_chunks, batch_size):
        end_c = min(start_c + batch_size, n_chunks)
        batch_np = np.stack(
            [data[c * seq_len : (c + 1) * seq_len] for c in range(start_c, end_c)],
            axis=0,
        ).astype(np.int64)
        xb = torch.from_numpy(batch_np).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=xb, use_cache=False).logits
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = xb[:, 1:].contiguous()
        loss_sum = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="sum",
        ).item()
        total_loss += loss_sum
        total_pred_tokens += shift_labels.numel()

    nll = total_loss / max(total_pred_tokens, 1)
    ppl = math.exp(min(nll, 20.0))
    bpt = total_bytes / len(data)
    bpb = (nll / math.log(2.0)) / bpt
    return {"nll": round(nll, 6), "ppl": round(ppl, 4), "bpb": round(bpb, 6), "seq_len": seq_len}


@torch.no_grad()
def benchmark_inference(model: QuatSO4ForCausalLM, device: str = "cuda") -> Dict[str, float]:
    model.eval()
    stats: Dict[str, float] = {}
    for T, B in [(512, 16), (2048, 4)]:
        x = torch.randint(0, model.config.vocab_size, (B, T), device=device)
        for _ in range(3):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model(x, use_cache=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 10
        for _ in range(iters):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model(x, use_cache=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        stats[f"prefill_tok_per_s_T{T}"] = round((iters * B * T) / dt, 1)

    # Cached autoregressive decode throughput (batch=1, prefill=128, decode=128 tokens)
    pref = torch.randint(0, model.config.vocab_size, (1, 128), device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(pref, use_cache=True)
    cache = out.past_key_values
    tok = torch.argmax(out.logits[:, -1:, :], dim=-1)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_dec = 128
    for _ in range(n_dec):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(tok, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        tok = torch.argmax(out.logits[:, -1:, :], dim=-1)
    torch.cuda.synchronize()
    dt_dec = time.perf_counter() - t0
    stats["cached_decode_tok_per_s"] = round(n_dec / dt_dec, 1)
    stats["cached_decode_ms_per_tok"] = round(1000.0 * dt_dec / n_dec, 3)
    return stats


def audit_integrity(model: QuatSO4ForCausalLM, device: str = "cuda") -> Dict[str, Any]:
    model.eval()
    x = torch.randint(0, model.config.vocab_size, (1, 64), device=device)
    emb = model.model.embed_tokens(x).detach().requires_grad_(True)
    logits = model(inputs_embeds=emb, use_cache=False).logits
    g_last = torch.autograd.grad(logits[0, -1].sum(), emb, retain_graph=True)[0]
    rf = float(g_last[0, 0].abs().max().item())
    g_mid = torch.autograd.grad(logits[0, 16].sum(), emb)[0]
    leak = float(g_mid[0, 17:].abs().max().item())
    return {
        "rf_t0_to_t63": rf,
        "causal_leak": leak,
        "cptp_stats": model.get_cptp_stats(),
        "pass": (rf > 1e-6) and (leak == 0.0),
    }


def make_optimizer(model: QuatSO4ForCausalLM, lr: float, weight_decay: float = 0.1) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in n or "bias" in n or "thetas" in n or "h0" in n:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
        fused=True,
    )


def cosine_lr(step: int, total_steps: int, peak_lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return peak_lr * float(step + 1) / float(max(warmup, 1))
    prog = float(step - warmup) / float(max(total_steps - warmup, 1))
    prog = min(max(prog, 0.0), 1.0)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def train_model(
    name: str,
    cfg: QuatSO4Config,
    train_data: np.ndarray,
    valid_data: np.ndarray,
    test_data: np.ndarray,
    total_steps: int = 2000,
    batch_size: int = 32,
    seq_len: int = 512,
    peak_lr: float = 1.2e-3,
    min_lr: float = 1.2e-4,
    warmup: int = 120,
    seed: int = 42,
    init_model: QuatSO4ForCausalLM | None = None,
    step_offset: int = 0,
    save_dir: Path | None = None,
    device: str = "cuda",
) -> Tuple[QuatSO4ForCausalLM, Dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 1000 + step_offset)

    model = init_model if init_model is not None else QuatSO4ForCausalLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = make_optimizer(model, lr=peak_lr, weight_decay=0.1)

    torch.cuda.reset_peak_memory_stats()
    curve: List[Dict[str, Any]] = []
    tok_per_step = batch_size * seq_len
    t_start = time.perf_counter()
    running_loss = 0.0
    log_every = 200

    print(f"\n=== [{name}] params={n_params:,} | steps={total_steps} ({total_steps*tok_per_step/1e6:.2f}M tok) ===", flush=True)
    for step in range(1, total_steps + 1):
        lr = cosine_lr(step - 1, total_steps, peak_lr, min_lr, warmup)
        for pg in opt.param_groups:
            pg["lr"] = lr

        model.train()
        xb = sample_batch(train_data, batch_size, seq_len, rng, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=xb, labels=xb, use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running_loss += float(loss.item())

        if step % log_every == 0 or step == total_steps:
            avg_train = running_loss / (log_every if step % log_every == 0 else (step % log_every))
            running_loss = 0.0
            val_res = evaluate_split(model, valid_data, VALID_BYTES, seq_len=512, batch_size=16, device=device)
            elapsed = time.perf_counter() - t_start
            tps = (step * tok_per_step) / elapsed
            rec = {
                "step": step_offset + step,
                "tokens": (step_offset + step) * tok_per_step,
                "lr": round(lr, 6),
                "train_loss": round(avg_train, 5),
                "valid_ppl": val_res["ppl"],
                "valid_bpb": val_res["bpb"],
                "elapsed_s": round(elapsed, 1),
            }
            curve.append(rec)
            print(
                f"[{name}] step {step_offset+step:5d} | tok {(step_offset+step)*tok_per_step/1e6:5.2f}M | "
                f"train_loss={avg_train:.4f} | val_ppl={val_res['ppl']:6.2f} | val_bpb={val_res['bpb']:.4f} | "
                f"{tps:,.0f} tok/s ({elapsed:.0f}s)",
                flush=True,
            )

    total_time = time.perf_counter() - t_start
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / 1e6, 1)

    val_512 = evaluate_split(model, valid_data, VALID_BYTES, seq_len=512, batch_size=16, device=device)
    test_512 = evaluate_split(model, test_data, TEST_BYTES, seq_len=512, batch_size=16, device=device)
    test_1024 = evaluate_split(model, test_data, TEST_BYTES, seq_len=1024, batch_size=8, device=device)
    test_2048 = evaluate_split(model, test_data, TEST_BYTES, seq_len=2048, batch_size=4, device=device)
    infer = benchmark_inference(model, device=device)
    audit = audit_integrity(model, device=device)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir)
        print(f"[{name}] Saved checkpoint -> {save_dir}", flush=True)

    summary = {
        "name": name,
        "arch_mode": cfg.arch_mode,
        "n_params": n_params,
        "steps": step_offset + total_steps,
        "tokens_trained": (step_offset + total_steps) * tok_per_step,
        "train_time_s": round(total_time, 1),
        "train_tok_per_s": round((total_steps * tok_per_step) / total_time, 1),
        "peak_vram_mb": peak_vram_mb,
        "valid_T512": val_512,
        "test_T512": test_512,
        "test_extrap_T1024": test_1024,
        "test_extrap_T2048": test_2048,
        "inference": infer,
        "audit": audit,
        "curve": curve,
    }
    print(
        f"==> [{name}] DONE: test_ppl(512)={test_512['ppl']:.2f} (bpb={test_512['bpb']:.4f}) | "
        f"extrap(1024)={test_1024['ppl']:.2f} | extrap(2048)={test_2048['ppl']:.2f} | "
        f"CPTP_bn={audit['cptp_stats']['max_bloch_norm']:.4f}",
        flush=True,
    )
    return model, summary


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = "cuda"
    print(f"[Q14] GPU={torch.cuda.get_device_name(0)} | qcuda={_get_qcuda() is not None}", flush=True)
    train_data, valid_data, test_data = load_token_shards()
    print(f"[Q14] WikiText-103 BPE-8192 shards: train={len(train_data):,}, valid={len(valid_data):,}, test={len(test_data):,}", flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    configs = {
        "RoPE-Transformer-25M": QuatSO4Config(
            arch_mode="rope_baseline",
            vocab_size=8192,
            hidden_size=512,
            intermediate_size=1152,
            num_hidden_layers=8,
            num_attention_heads=8,
            attn_layers=list(range(8)),
            cptp_layers=[],
        ),
        "QuatSO4-Pure-25M": QuatSO4Config(
            arch_mode="pure_so4",
            vocab_size=8192,
            hidden_size=512,
            intermediate_size=896,
            num_hidden_layers=8,
            num_attention_heads=8,
            n_quat_channels=128,
            attn_layers=[],
            cptp_layers=[2, 5],
            n_cptp_qubits=64,
        ),
        "QuatSO4-Hybrid-25M": QuatSO4Config(
            arch_mode="hybrid",
            vocab_size=8192,
            hidden_size=512,
            intermediate_size=896,
            num_hidden_layers=8,
            num_attention_heads=8,
            n_quat_channels=128,
            attn_layers=[3, 7],
            cptp_layers=[2, 5],
            n_cptp_qubits=64,
        ),
    }

    matched_results: Dict[str, Any] = {}
    flagship_model = None

    # Stage 1A: Strictly Parameter-Matched & Token-Matched 3-Way Pretraining Ablation (2000 steps = 32.77M tok)
    for model_name, cfg in configs.items():
        save_p = None
        if model_name == "RoPE-Transformer-25M":
            save_p = CKPT_DIR / "rope_baseline_25m_32m"
        elif model_name == "QuatSO4-Hybrid-25M":
            save_p = CKPT_DIR / "quat_so4_hybrid_25m_32m"
        elif model_name == "QuatSO4-Pure-25M":
            save_p = CKPT_DIR / "quat_so4_pure_25m_32m"

        m, res = train_model(
            name=model_name,
            cfg=cfg,
            train_data=train_data,
            valid_data=valid_data,
            test_data=test_data,
            total_steps=2000,
            batch_size=32,
            seq_len=512,
            peak_lr=1.2e-3,
            min_lr=1.2e-4,
            warmup=120,
            seed=42,
            save_dir=save_p,
            device=device,
        )
        matched_results[model_name] = res
        if model_name == "QuatSO4-Hybrid-25M":
            flagship_model = m
        else:
            del m
            torch.cuda.empty_cache()

        # Persist incremental JSON after each model so nothing is ever lost
        with open(RESULTS_DIR / "q14_agent_pretrain.json", "w", encoding="utf-8") as f:
            json.dump({"gpu": torch.cuda.get_device_name(0), "matched_32m": matched_results}, f, indent=2)

    # Stage 1B: Extended Foundation Pretraining of Flagship QuatSO4-Hybrid-25M (+4000 steps -> 98.30M total tok!)
    assert flagship_model is not None
    _, flagship_98m_res = train_model(
        name="QuatSO4-Hybrid-25M-98Mtok",
        cfg=configs["QuatSO4-Hybrid-25M"],
        train_data=train_data,
        valid_data=valid_data,
        test_data=test_data,
        total_steps=4000,
        batch_size=32,
        seq_len=512,
        peak_lr=5.0e-4,
        min_lr=5.0e-5,
        warmup=100,
        seed=42,
        init_model=flagship_model,
        step_offset=2000,
        save_dir=CKPT_DIR / "quat_so4_hybrid_25m_98m",
        device=device,
    )

    out_payload = {
        "gpu": torch.cuda.get_device_name(0),
        "qcuda_enabled": _get_qcuda() is not None,
        "corpus": {
            "name": "WikiText-103 (BPE-8192 lossless)",
            "train_tokens": int(len(train_data)),
            "valid_tokens": int(len(valid_data)),
            "test_tokens": int(len(test_data)),
            "valid_bytes_per_tok": round(VALID_BYTES / len(valid_data), 6),
            "test_bytes_per_tok": round(TEST_BYTES / len(test_data), 6),
        },
        "matched_32m": matched_results,
        "flagship_98m": flagship_98m_res,
    }
    out_path = RESULTS_DIR / "q14_agent_pretrain.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\n[Q14] COMPLETE! Saved verified pretraining benchmark -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
