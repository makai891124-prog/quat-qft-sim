"""Phase-V Multi-GPU DDP Pretraining Engine for 125M QuatSO4 & Matched Ablations on Vertex AI A100.

Features:
  - PyTorch DistributedDataParallel (`torchrun --nproc_per_node=N`) with fused bf16 Tensor Cores
    and fp32-guarded S^3/SO(4)/CPTP Lie-group fused CUDA `sm_80` kernels.
  - Strictly rank-0-first `qcuda` compilation before `dist.barrier()` (zero Ninja race conditions).
  - Exact deterministic data cursor over shared `train_tokens.u16` so ALL 3 architectures
    (QuatSO4-Hybrid-125M, QuatSO4-Pure-125M, RoPE-Transformer-125M) see IDENTICAL token batches.
  - Full Spot-VM fault tolerance: periodic GCS checkpointing + immediate SIGTERM handler +
    automatic `--resume` from latest GCS checkpoint (exact step, optimizer, LR, and token cursor).
"""

from __future__ import annotations

import argparse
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

from configuration_quat_so4 import QuatSO4Config
from eval_benchmarks import eval_u16_ppl
from modeling_quat_so4 import QuatSO4ForCausalLM, reset_qcuda_cache

# Parameter-matched (~124.3M, within 0.08%) 12-layer d=768 architecture specs
ARCH_SPECS = {
    "hybrid": {"intermediate_size": 2304, "attn_layers": [3, 7, 11], "cptp_layers": [2, 6, 10]},
    "pure_so4": {"intermediate_size": 2256, "attn_layers": [], "cptp_layers": [2, 6, 10]},
    "rope_baseline": {"intermediate_size": 2560, "attn_layers": list(range(12)), "cptp_layers": []},
}

_STOP_REQUESTED = False


def _sigterm_handler(signum, frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"[ddp] Received signal {signum} (Spot preemption warning) -> will checkpoint and exit cleanly!", flush=True)


def cosine_lr(step: int, total_steps: int, peak_lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return peak_lr * float(step + 1) / float(max(warmup, 1))
    prog = float(step - warmup) / float(max(total_steps - warmup, 1))
    prog = min(max(prog, 0.0), 1.0)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def make_optimizer(model: torch.nn.Module, lr: float, weight_decay: float = 0.1) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim < 2 or "norm" in name or "bias" in name or "embed" in name or "thetas" in name or name.endswith(".h0"):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=torch.cuda.is_available())


def save_training_checkpoint(
    ckpt_dir: Path,
    raw_model: QuatSO4ForCausalLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    tokens_seen: int,
    curve: List[Dict[str, Any]],
    elapsed_prior_s: float,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp_opt = ckpt_dir / "optimizer.pt.tmp"
    torch.save(optimizer.state_dict(), tmp_opt)
    os.replace(tmp_opt, ckpt_dir / "optimizer.pt")

    raw_model.save_pretrained(str(ckpt_dir), safe_serialization=True)
    state = {
        "step": step,
        "tokens_seen": tokens_seen,
        "elapsed_s": round(elapsed_prior_s, 2),
        "curve": curve,
    }
    tmp_st = ckpt_dir / "train_state.json.tmp"
    tmp_st.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp_st, ckpt_dir / "train_state.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=str, choices=["hybrid", "pure_so4", "rope_baseline"], required=True)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--target-tokens", type=int, default=300_000_000)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--micro-batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--peak-lr", type=float, default=6.0e-4)
    ap.add_argument("--min-lr", type=float, default=6.0e-5)
    ap.add_argument("--warmup-steps", type=int, default=150)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init-from", type=str, default="")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _sigterm_handler)

    # Initialize DDP if launched via torchrun, else single GPU
    is_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if is_ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = dist.get_world_size()
    else:
        rank = 0
        local_rank = 0
        world_size = 1

    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Compile qcuda ONCE on rank 0 before all other ranks import it!
    if rank == 0:
        try:
            import qcuda  # type: ignore

            qcuda.load(verbose=False)
            print(f"[ddp] Rank 0 compiled & loaded qcuda for sm_{torch.cuda.get_device_capability()[0]}{torch.cuda.get_device_capability()[1]}", flush=True)
        except Exception as e:
            print(f"[ddp] Rank 0 qcuda unavailable ({e}); using exact PyTorch parallel scan", flush=True)
    if is_ddp:
        dist.barrier()
    reset_qcuda_cache()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) / args.run_name
    ckpt_dir = out_dir / "latest_ckpt"
    meta = json.loads((data_dir / "corpus_meta.json").read_text(encoding="utf-8"))
    vocab_size = int(meta["vocab_size"])

    # Compute exact step count for target_tokens
    tokens_per_step = world_size * args.micro_batch_size * args.grad_accum * args.seq_len
    total_steps = max(1, (args.target_tokens + tokens_per_step - 1) // tokens_per_step)
    actual_target_tokens = total_steps * tokens_per_step

    torch.manual_seed(args.seed + rank)
    spec = ARCH_SPECS[args.arch]

    start_step = 0
    elapsed_prior = 0.0
    curve: List[Dict[str, Any]] = []

    if (ckpt_dir / "train_state.json").exists() and (ckpt_dir / "model.safetensors").exists():
        st = json.loads((ckpt_dir / "train_state.json").read_text(encoding="utf-8"))
        start_step = int(st["step"])
        elapsed_prior = float(st.get("elapsed_s", 0.0))
        curve = list(st.get("curve", []))
        raw_model = QuatSO4ForCausalLM.from_pretrained(str(ckpt_dir)).to(device)
        if rank == 0:
            print(f"[ddp] RESUMED {args.run_name} from step {start_step}/{total_steps} ({st['tokens_seen']:,} tokens)", flush=True)
    elif args.init_from and Path(args.init_from).exists():
        raw_model = QuatSO4ForCausalLM.from_pretrained(args.init_from).to(device)
        if rank == 0:
            print(f"[ddp] Initialized {args.run_name} from {args.init_from}", flush=True)
    else:
        cfg = QuatSO4Config(
            vocab_size=vocab_size,
            hidden_size=768,
            intermediate_size=spec["intermediate_size"],
            num_hidden_layers=12,
            num_attention_heads=12,
            n_quat_channels=192,
            attn_layers=spec["attn_layers"],
            cptp_layers=spec["cptp_layers"],
            n_cptp_qubits=96,
            n_matchgate_givens=4,
            max_position_embeddings=8192,
            arch_mode=args.arch,
            bos_token_id=int(meta["eos_token_id"]),
            eos_token_id=int(meta["eos_token_id"]),
            pad_token_id=int(meta["pad_token_id"]),
            use_cuda_scan=True,
        )
        raw_model = QuatSO4ForCausalLM(cfg).to(device)

    n_params = sum(p.numel() for p in raw_model.parameters())
    optimizer = make_optimizer(raw_model, lr=args.peak_lr, weight_decay=0.1)
    if start_step > 0 and (ckpt_dir / "optimizer.pt").exists():
        optimizer.load_state_dict(torch.load(ckpt_dir / "optimizer.pt", map_location=device))

    model: torch.nn.Module = DDP(raw_model, device_ids=[local_rank], broadcast_buffers=False) if is_ddp else raw_model

    # Mmap pretraining shard cleanly (zero RAM overhead across ranks!)
    train_arr = np.memmap(data_dir / meta["train_file"], dtype=np.uint16, mode="r")
    n_train_seqs = (len(train_arr) - 1) // args.seq_len
    seqs_per_rank_step = args.micro_batch_size * args.grad_accum

    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"\n=== [Phase-V Pretrain] {args.run_name} | arch={args.arch} | params={n_params:,} | "
            f"world={world_size} | tok/step={tokens_per_step:,} | steps={start_step}->{total_steps} "
            f"({actual_target_tokens / 1e6:.1f}M tok) ===",
            flush=True,
        )

    t_wall0 = time.perf_counter()
    t_log = t_wall0
    toks_since_log = 0
    loss_acc = 0.0
    steps_since_log = 0

    for step in range(start_step + 1, total_steps + 1):
        lr = cosine_lr(step - 1, total_steps, args.peak_lr, args.min_lr, args.warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        # Exact deterministic sequence index per (step, rank, micro_step) so all architectures see IDENTICAL data
        base_seq = ((step - 1) * world_size + rank) * seqs_per_rank_step

        for micro in range(args.grad_accum):
            s0 = base_seq + micro * args.micro_batch_size
            idx_list = [(s0 + b) % n_train_seqs for b in range(args.micro_batch_size)]
            batch_np = np.stack([train_arr[idx * args.seq_len : idx * args.seq_len + args.seq_len + 1] for idx in idx_list], axis=0).astype(np.int64)
            t = torch.from_numpy(batch_np).to(device, non_blocking=True)
            inp, tgt = t[:, :-1], t[:, 1:]

            sync_ctx = model.no_sync() if (is_ddp and micro < args.grad_accum - 1) else _nullcontext()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=inp, use_cache=False).logits
                    loss = torch.nn.functional.cross_entropy(
                        logits.float().reshape(-1, logits.size(-1)),
                        tgt.reshape(-1),
                    )
                    loss_scaled = loss / args.grad_accum
                loss_scaled.backward()
                step_loss += float(loss.item()) / args.grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()

        loss_acc += step_loss
        steps_since_log += 1
        toks_since_log += tokens_per_step

        # Periodic concise progress print
        if rank == 0 and (step % 50 == 0 or step == total_steps):
            dt = time.perf_counter() - t_log
            tps = toks_since_log / max(dt, 1e-6)
            avg_l = loss_acc / max(steps_since_log, 1)
            tokens_seen = step * tokens_per_step
            print(
                f"[{args.run_name}] step {step:5d}/{total_steps} ({tokens_seen / 1e6:6.1f}M tok) | "
                f"loss={avg_l:.4f} | lr={lr:.2e} | gnorm={grad_norm:.2f} | {tps / 1e3:6.1f}k tok/s",
                flush=True,
            )
            t_log = time.perf_counter()
            toks_since_log = 0
            loss_acc = 0.0
            steps_since_log = 0

        # Periodic validation on rank 0
        if step % args.eval_every == 0 or step == total_steps:
            if rank == 0:
                wt_v = eval_u16_ppl(
                    raw_model,
                    data_dir / "wt103_valid.u16",
                    seq_len=args.seq_len,
                    batch_size=8,
                    raw_bytes=meta["wikitext103"]["validation"]["bytes"],
                    device=device,
                )
                fw_v = eval_u16_ppl(raw_model, data_dir / "fineweb_valid.u16", seq_len=args.seq_len, batch_size=8, max_tokens=262144, device=device)
                zh_v = eval_u16_ppl(raw_model, data_dir / "zh_valid.u16", seq_len=args.seq_len, batch_size=8, max_tokens=262144, device=device)
                cptp = raw_model.get_cptp_stats()
                rec = {
                    "step": step,
                    "tokens_seen": step * tokens_per_step,
                    "elapsed_s": round(elapsed_prior + (time.perf_counter() - t_wall0), 1),
                    "wt103_valid_ppl": wt_v["ppl"],
                    "wt103_valid_bpb": wt_v.get("bpb"),
                    "fineweb_valid_ppl": fw_v["ppl"],
                    "zh_valid_ppl": zh_v["ppl"],
                    "cptp_max_bloch_norm": round(cptp["max_bloch_norm"], 6),
                    "cptp_max_scalar_leak": round(cptp["max_scalar_leak"], 8),
                }
                curve.append(rec)
                print(
                    f"  [EVAL {args.run_name}] step={step} ({rec['tokens_seen'] / 1e6:.1f}M tok) | "
                    f"WT103={wt_v['ppl']:.2f} (bpb={wt_v.get('bpb')}) | FineWeb={fw_v['ppl']:.2f} | "
                    f"ZH={zh_v['ppl']:.2f} | CPTP_norm={cptp['max_bloch_norm']:.4f}",
                    flush=True,
                )
            if is_ddp:
                dist.barrier()

        # Checkpointing (periodic or Spot preemption SIGTERM)
        stop_flag = torch.tensor([1 if _STOP_REQUESTED else 0], device=device)
        if is_ddp:
            dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
        must_stop = int(stop_flag.item()) > 0

        if rank == 0 and (step % args.save_every == 0 or step == total_steps or must_stop):
            total_el = elapsed_prior + (time.perf_counter() - t_wall0)
            save_training_checkpoint(ckpt_dir, raw_model, optimizer, step, step * tokens_per_step, curve, total_el)
            print(f"  [CKPT {args.run_name}] Saved step {step} to {ckpt_dir}", flush=True)
        if is_ddp:
            dist.barrier()

        if must_stop:
            if rank == 0:
                print(f"[ddp] Clean Spot-preemption exit at step {step}/{total_steps}.", flush=True)
            break

    # Export clean final HF model directory when completed
    if rank == 0 and not _STOP_REQUESTED:
        final_dir = out_dir / "final_model"
        final_dir.mkdir(parents=True, exist_ok=True)
        raw_model.save_pretrained(str(final_dir), safe_serialization=True)
        total_el = elapsed_prior + (time.perf_counter() - t_wall0)
        summary = {
            "run_name": args.run_name,
            "arch": args.arch,
            "n_params": n_params,
            "world_size": world_size,
            "seq_len": args.seq_len,
            "tokens_per_step": tokens_per_step,
            "total_steps": total_steps,
            "tokens_trained": actual_target_tokens,
            "train_time_sec": round(total_el, 1),
            "avg_tok_per_sec": round(actual_target_tokens / max(total_el, 1e-3), 1),
            "peak_vram_gb_rank0": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
            "curve": curve,
        }
        (out_dir / "pretrain_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[ddp] FINISHED {args.run_name}: {actual_target_tokens / 1e6:.1f}M tokens in {total_el:.1f}s "
            f"({summary['avg_tok_per_sec'] / 1e3:.1f}k tok/s) -> {final_dir}",
            flush=True,
        )

    if is_ddp:
        dist.destroy_process_group()
    if _STOP_REQUESTED:
        sys.exit(143)


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


if __name__ == "__main__":
    main()
