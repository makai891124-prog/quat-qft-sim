"""Phase-VI Multi-GPU DDP Pretraining Engine for QuatSO4-v2 (125M Ablations & 355M Flagship Scale).

Supports:
  - Strict parameter-matched 353M (`L=24, d=1024, H=16, K=256, Q=128`, <0.20% diff) and 124M (`L=12, d=768`) specs
  - Controlled ablation flags: `hybrid` (QuatSO4-v2), `hybrid_v1` (Phase-V ablation: no conv1d, no write gate, no QK-Norm),
    `pure_so4` (0 attention layers!), `rope_baseline` (100% RoPE Transformer)
  - Optimizer selection: `muon` (Muon + AdamW orthogonal momentum) vs `adamw` (fused AdamW)
  - Exact deterministic data cursor over `train_tokens.u16` so ALL compared runs see IDENTICAL token batches
  - Full Spot-VM fault tolerance: periodic GCS checkpointing + SIGTERM handler + automatic exact resume
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from configuration_quat_so4_v2 import QuatSO4v2Config
from eval_benchmarks_v6 import eval_u16_ppl
from modeling_quat_so4_v2 import QuatSO4v2ForCausalLM, reset_qcuda_cache
from muon_optim import build_muon_adamw

SCALE_SPECS = {
    "125m": {
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "n_quat_channels": 192,
        "n_cptp_qubits": 96,
        "intermediate": {"hybrid": 2240, "hybrid_v1": 2240, "pure_so4": 2176, "rope_baseline": 2560},
    },
    "355m": {
        "hidden_size": 1024,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "n_quat_channels": 256,
        "n_cptp_qubits": 128,
        "intermediate": {"hybrid": 2560, "hybrid_v1": 2560, "pure_so4": 2464, "rope_baseline": 2976},
    },
}

_STOP_REQUESTED = False


def _sigterm_handler(signum, frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"[ddp_v6] Signal {signum} received (Spot preemption) -> checkpointing cleanly!", flush=True)


def cosine_lr(step: int, total_steps: int, peak_lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return peak_lr * float(step + 1) / float(max(warmup, 1))
    prog = min(max(float(step - warmup) / float(max(total_steps - warmup, 1)), 0.0), 1.0)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def make_adamw(model: torch.nn.Module, lr: float, weight_decay: float = 0.1) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim < 2 or "norm" in name or "bias" in name or "embed" in name or "thetas" in name or "conv" in name or name.endswith(".h0"):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay, "lr_scale": 1.0},
        {"params": no_decay, "weight_decay": 0.0, "lr_scale": 1.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=torch.cuda.is_available())


def save_ckpt(
    ckpt_dir: Path,
    raw_model: QuatSO4v2ForCausalLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    tokens_seen: int,
    curve: List[Dict[str, Any]],
    elapsed_s: float,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp_opt = ckpt_dir / "optimizer.pt.tmp"
    torch.save(optimizer.state_dict(), tmp_opt)
    os.replace(tmp_opt, ckpt_dir / "optimizer.pt")
    raw_model.save_pretrained(str(ckpt_dir), safe_serialization=True)
    tmp_st = ckpt_dir / "train_state.json.tmp"
    tmp_st.write_text(
        json.dumps({"step": step, "tokens_seen": tokens_seen, "elapsed_s": round(elapsed_s, 2), "curve": curve}, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp_st, ckpt_dir / "train_state.json")


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=str, choices=["125m", "355m"], default="355m")
    ap.add_argument("--arch", type=str, choices=["hybrid", "hybrid_v1", "pure_so4", "rope_baseline"], required=True)
    ap.add_argument("--optim", type=str, choices=["muon", "adamw"], default="muon")
    ap.add_argument("--muon-lr-mult", type=float, default=1.5)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--target-tokens", type=int, default=2_000_000_000)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--peak-lr", type=float, default=4.5e-4)
    ap.add_argument("--min-lr", type=float, default=4.5e-5)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=300)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init-from", type=str, default="")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _sigterm_handler)

    is_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if is_ddp:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = dist.get_world_size()
    else:
        rank, local_rank, world_size = 0, 0, 1

    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if rank == 0:
        try:
            import qcuda  # type: ignore

            qcuda.load(verbose=False)
            cap = torch.cuda.get_device_capability()
            print(f"[ddp_v6] Rank 0 loaded qcuda v3 for sm_{cap[0]}{cap[1]}", flush=True)
        except Exception as e:
            print(f"[ddp_v6] qcuda unavailable ({e}); using PyTorch parallel scan", flush=True)
    if is_ddp:
        dist.barrier()
    reset_qcuda_cache()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) / args.run_name
    ckpt_dir = out_dir / "latest_ckpt"
    meta = json.loads((data_dir / "corpus_meta.json").read_text(encoding="utf-8"))
    vocab_size = int(meta["vocab_size"])

    tokens_per_step = world_size * args.micro_batch_size * args.grad_accum * args.seq_len
    total_steps = max(1, (args.target_tokens + tokens_per_step - 1) // tokens_per_step)
    actual_target_tokens = total_steps * tokens_per_step

    torch.manual_seed(args.seed + rank)
    sp = SCALE_SPECS[args.scale]
    is_v1 = args.arch == "hybrid_v1"
    arch_mode = "hybrid" if is_v1 else args.arch

    start_step = 0
    elapsed_prior = 0.0
    curve: List[Dict[str, Any]] = []

    if (ckpt_dir / "train_state.json").exists() and (ckpt_dir / "model.safetensors").exists():
        st = json.loads((ckpt_dir / "train_state.json").read_text(encoding="utf-8"))
        start_step = int(st["step"])
        elapsed_prior = float(st.get("elapsed_s", 0.0))
        curve = list(st.get("curve", []))
        raw_model = QuatSO4v2ForCausalLM.from_pretrained(str(ckpt_dir)).to(device)
        if rank == 0:
            print(f"[ddp_v6] RESUMED {args.run_name} from step {start_step}/{total_steps}", flush=True)
    elif args.init_from and Path(args.init_from).exists():
        raw_model = QuatSO4v2ForCausalLM.from_pretrained(args.init_from).to(device)
        if rank == 0:
            print(f"[ddp_v6] Initialized {args.run_name} from {args.init_from}", flush=True)
    else:
        cfg = QuatSO4v2Config(
            vocab_size=vocab_size,
            hidden_size=sp["hidden_size"],
            intermediate_size=sp["intermediate"][args.arch],
            num_hidden_layers=sp["num_hidden_layers"],
            num_attention_heads=sp["num_attention_heads"],
            n_quat_channels=sp["n_quat_channels"],
            n_cptp_qubits=sp["n_cptp_qubits"],
            n_matchgate_givens=4,
            conv_kernel_size=0 if is_v1 else 4,
            use_write_gate=not is_v1,
            qk_norm=not is_v1,
            max_position_embeddings=16384,
            rope_theta=50000.0,
            arch_mode=arch_mode,
            bos_token_id=int(meta["eos_token_id"]),
            eos_token_id=int(meta["eos_token_id"]),
            pad_token_id=int(meta["pad_token_id"]),
            use_cuda_scan=True,
        )
        raw_model = QuatSO4v2ForCausalLM(cfg).to(device)

    if args.grad_checkpoint:
        raw_model.gradient_checkpointing_enable()

    n_params = sum(p.numel() for p in raw_model.parameters())
    if args.optim == "muon":
        optimizer = build_muon_adamw(raw_model, adam_lr=args.peak_lr, muon_lr_mult=args.muon_lr_mult, weight_decay=0.1)
    else:
        optimizer = make_adamw(raw_model, lr=args.peak_lr, weight_decay=0.1)

    if start_step > 0 and (ckpt_dir / "optimizer.pt").exists():
        optimizer.load_state_dict(torch.load(ckpt_dir / "optimizer.pt", map_location=device))

    model: torch.nn.Module = DDP(raw_model, device_ids=[local_rank], broadcast_buffers=False) if is_ddp else raw_model

    train_arr = np.memmap(data_dir / meta["train_file"], dtype=np.uint16, mode="r")
    n_train_seqs = (len(train_arr) - 1) // args.seq_len
    seqs_per_rank_step = args.micro_batch_size * args.grad_accum

    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"\n=== [Phase-VI Pretrain] {args.run_name} | scale={args.scale} | arch={args.arch} | optim={args.optim} | "
            f"params={n_params:,} | world={world_size} | tok/step={tokens_per_step:,} | "
            f"steps={start_step}->{total_steps} ({actual_target_tokens / 1e6:.1f}M tok) ===",
            flush=True,
        )

    t_wall0 = time.perf_counter()
    t_log = t_wall0
    toks_since_log = 0
    loss_acc = 0.0
    steps_since_log = 0

    for step in range(start_step + 1, total_steps + 1):
        base_lr = cosine_lr(step - 1, total_steps, args.peak_lr, args.min_lr, args.warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = base_lr * pg.get("lr_scale", 1.0)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        base_seq = ((step - 1) * world_size + rank) * seqs_per_rank_step

        for micro in range(args.grad_accum):
            s0 = base_seq + micro * args.micro_batch_size
            idx_list = [(s0 + b) % n_train_seqs for b in range(args.micro_batch_size)]
            batch_np = np.stack(
                [train_arr[idx * args.seq_len : idx * args.seq_len + args.seq_len + 1] for idx in idx_list], axis=0
            ).astype(np.int64)
            t = torch.from_numpy(batch_np).to(device, non_blocking=True)
            inp, tgt = t[:, :-1], t[:, 1:]

            sync_ctx = model.no_sync() if (is_ddp and micro < args.grad_accum - 1) else _nullcontext()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=inp, use_cache=False).logits
                    loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1))
                    loss_scaled = loss / args.grad_accum
                loss_scaled.backward()
                step_loss += float(loss.item()) / args.grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()

        loss_acc += step_loss
        steps_since_log += 1
        toks_since_log += tokens_per_step

        if rank == 0 and (step % 50 == 0 or step == total_steps):
            dt = time.perf_counter() - t_log
            tps = toks_since_log / max(dt, 1e-6)
            avg_l = loss_acc / max(steps_since_log, 1)
            tokens_seen = step * tokens_per_step
            print(
                f"[{args.run_name}] step {step:5d}/{total_steps} ({tokens_seen / 1e6:7.1f}M tok) | "
                f"loss={avg_l:.4f} | lr={base_lr:.2e} | gnorm={grad_norm:.2f} | {tps / 1e3:6.1f}k tok/s",
                flush=True,
            )
            t_log = time.perf_counter()
            toks_since_log = 0
            loss_acc = 0.0
            steps_since_log = 0

        if step % args.eval_every == 0 or step == total_steps:
            if rank == 0:
                wt_v = eval_u16_ppl(
                    raw_model, data_dir / "wt103_valid.u16", seq_len=args.seq_len, batch_size=4,
                    raw_bytes=meta["wikitext103"]["validation"]["bytes"], device=device,
                )
                code_v = eval_u16_ppl(raw_model, data_dir / "code_valid.u16", seq_len=args.seq_len, batch_size=4, max_tokens=262144, device=device)
                math_v = eval_u16_ppl(raw_model, data_dir / "math_valid.u16", seq_len=args.seq_len, batch_size=4, max_tokens=262144, device=device)
                cptp = raw_model.get_cptp_stats()
                pt = {
                    "step": step,
                    "tokens_seen": step * tokens_per_step,
                    "wt103_val_ppl": wt_v["ppl"],
                    "wt103_val_bpb": wt_v["bpb"],
                    "code_val_ppl": code_v.get("ppl"),
                    "math_val_ppl": math_v.get("ppl"),
                    "cptp_max_bloch": cptp["max_bloch_norm"],
                    "elapsed_s": round(elapsed_prior + (time.perf_counter() - t_wall0), 1),
                }
                curve.append(pt)
                print(
                    f"  >>> [VAL {args.run_name}] step {step} | WT103 BPB={wt_v['bpb']} PPL={wt_v['ppl']} | "
                    f"Code PPL={code_v.get('ppl')} | Math PPL={math_v.get('ppl')} | CPTP ||r||={cptp['max_bloch_norm']:.4f}",
                    flush=True,
                )
            if is_ddp:
                dist.barrier()

        stop_t = torch.tensor([1 if _STOP_REQUESTED else 0], device=device, dtype=torch.int32)
        if is_ddp:
            dist.all_reduce(stop_t, op=dist.ReduceOp.MAX)
        need_stop = bool(stop_t.item() > 0)

        if step % args.save_every == 0 or step == total_steps or need_stop:
            if rank == 0:
                save_ckpt(
                    ckpt_dir, raw_model, optimizer, step, step * tokens_per_step, curve,
                    elapsed_prior + (time.perf_counter() - t_wall0),
                )
                print(f"  [ckpt] Saved {ckpt_dir} at step {step}/{total_steps}", flush=True)
            if is_ddp:
                dist.barrier()
            if need_stop:
                break

    if rank == 0 and not _STOP_REQUESTED:
        final_dir = out_dir / "final_model"
        final_dir.mkdir(parents=True, exist_ok=True)
        raw_model.save_pretrained(str(final_dir), safe_serialization=True)
        summary = {
            "run_name": args.run_name,
            "scale": args.scale,
            "arch": args.arch,
            "optim": args.optim,
            "muon_lr_mult": args.muon_lr_mult,
            "params": n_params,
            "tokens_seen": total_steps * tokens_per_step,
            "total_steps": total_steps,
            "seq_len": args.seq_len,
            "world_size": world_size,
            "total_elapsed_s": round(elapsed_prior + (time.perf_counter() - t_wall0), 1),
            "avg_tok_s": round((total_steps * tokens_per_step) / max(elapsed_prior + (time.perf_counter() - t_wall0), 1e-6), 1),
            "curve": curve,
        }
        (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"=== [Phase-VI Pretrain DONE] {args.run_name} | {summary['avg_tok_s']/1e3:.1f}k tok/s ===", flush=True)

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
