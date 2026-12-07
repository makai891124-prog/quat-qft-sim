"""Vertex AI Job Entrypoint Orchestrator for Phase-V Multi-GPU Training & Evaluation.

Handles:
  - Fast verification/installation of missing Python packages (`datasets`, `transformers`, `safetensors`, `tokenizers`)
  - Fast local SSD caching of shared corpus shards from GCS FUSE (`/gcs/.../data` -> `/tmp/data`)
  - Clean multi-GPU `torchrun` launch for `train_ddp_pretrain.py`
  - Automatic full benchmark evaluation (`eval_benchmarks.py`) or dual Stage-2 SFT (`train_sft_dual.py`)
  - Atomic sync of all checkpoints, final HF models, and raw JSON reports to GCS
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

GCS_ROOT = Path("/gcs/ai-studio-bucket-708017421858-us-west1/quat_so4_phase5")
WORK_DIR = Path(__file__).resolve().parent


def run_cmd(cmd: list[str], env: dict | None = None) -> None:
    print(f"[orchestrator] EXEC: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def ensure_packages() -> None:
    bin_dir = str(Path(sys.executable).resolve().parent)
    if bin_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")

    needed = []
    for mod, pkg in [
        ("transformers", "transformers>=4.45.0,<5.0.0"),
        ("datasets", "datasets>=2.20.0,<3.5.0"),
        ("tokenizers", "tokenizers>=0.19.0"),
        ("safetensors", "safetensors>=0.4.3"),
        ("huggingface_hub", "huggingface_hub>=0.24.0"),
        ("pyarrow", "pyarrow>=15.0.0"),
    ]:
        try:
            __import__(mod)
        except Exception:
            needed.append(pkg)
    if shutil.which("ninja") is None:
        needed.append("ninja")
    if needed:
        print(f"[orchestrator] Installing missing packages: {needed}", flush=True)
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir"] + needed)
        # Verify ninja is on PATH
        print(f"[orchestrator] ninja binary: {shutil.which('ninja')}", flush=True)


def sync_data_to_local(gcs_data: Path, local_data: Path) -> None:
    local_data.mkdir(parents=True, exist_ok=True)
    if (local_data / "corpus_meta.json").exists() and (local_data / "train_tokens.u16").exists():
        return
    if (gcs_data / "corpus_meta.json").exists() and (gcs_data / "train_tokens.u16").exists():
        print(f"[orchestrator] Copying shared corpus shards from {gcs_data} -> {local_data}...", flush=True)
        t0 = time.time()
        shutil.copytree(gcs_data, local_data, dirs_exist_ok=True)
        print(f"[orchestrator] Local SSD data cache ready in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, choices=["prepare_data", "pretrain", "sft_dual", "eval_only"], required=True)
    ap.add_argument("--arch", type=str, default="hybrid")
    ap.add_argument("--run-name", type=str, default="QuatSO4-Hybrid-125M")
    ap.add_argument("--target-tokens", type=int, default=300_000_000)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--micro-batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--peak-lr", type=float, default=6.0e-4)
    ap.add_argument("--min-lr", type=float, default=6.0e-5)
    ap.add_argument("--warmup-steps", type=int, default=150)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=400)
    ap.add_argument("--init-from-run", type=str, default="")
    ap.add_argument("--base-hybrid-run", type=str, default="QuatSO4-Hybrid-125M-1B")
    ap.add_argument("--base-rope-run", type=str, default="RoPE-Transformer-125M-300M")
    ap.add_argument("--sft-steps-general", type=int, default=1600)
    ap.add_argument("--sft-steps-agent", type=int, default=1800)
    args = ap.parse_args()

    ensure_packages()

    gcs_data = GCS_ROOT / "data"
    gcs_runs = GCS_ROOT / "runs"
    gcs_sft = GCS_ROOT / "sft_release"
    local_data = Path("/tmp/phase5_data")

    if args.mode == "prepare_data":
        local_data.mkdir(parents=True, exist_ok=True)
        run_cmd(
            [
                sys.executable,
                str(WORK_DIR / "prepare_corpus.py"),
                "--out-dir",
                str(local_data),
                "--target-tokens",
                str(args.target_tokens),
                "--vocab-size",
                "32768",
            ]
        )
        gcs_data.mkdir(parents=True, exist_ok=True)
        print(f"[orchestrator] Syncing built corpus shards {local_data} -> {gcs_data}...", flush=True)
        shutil.copytree(local_data, gcs_data, dirs_exist_ok=True)
        print("[orchestrator] prepare_data COMPLETE!", flush=True)
        return

    # Ensure shared data is present locally
    sync_data_to_local(gcs_data, local_data)
    if not (local_data / "corpus_meta.json").exists():
        raise RuntimeError(f"Corpus not prepared yet at {gcs_data}; run --mode prepare_data first.")

    import torch

    ngpu = max(1, torch.cuda.device_count())
    print(f"[orchestrator] Mode={args.mode} | Detected {ngpu} GPUs", flush=True)

    if args.mode == "pretrain":
        gcs_runs.mkdir(parents=True, exist_ok=True)
        cmd = [
            "torchrun",
            "--standalone",
            f"--nproc_per_node={ngpu}",
            str(WORK_DIR / "train_ddp_pretrain.py"),
            "--arch",
            args.arch,
            "--run-name",
            args.run_name,
            "--data-dir",
            str(local_data),
            "--out-dir",
            str(gcs_runs),
            "--target-tokens",
            str(args.target_tokens),
            "--seq-len",
            str(args.seq_len),
            "--micro-batch-size",
            str(args.micro_batch_size),
            "--grad-accum",
            str(args.grad_accum),
            "--peak-lr",
            str(args.peak_lr),
            "--min-lr",
            str(args.min_lr),
            "--warmup-steps",
            str(args.warmup_steps),
            "--eval-every",
            str(args.eval_every),
            "--save-every",
            str(args.save_every),
        ]
        if args.init_from_run:
            init_path = gcs_runs / args.init_from_run / "final_model"
            cmd += ["--init-from", str(init_path)]

        run_cmd(cmd)

        # Immediately run full zero-shot + length extrapolation + physicality benchmark on final_model!
        final_model_dir = gcs_runs / args.run_name / "final_model"
        if final_model_dir.exists():
            run_cmd(
                [
                    sys.executable,
                    str(WORK_DIR / "eval_benchmarks.py"),
                    "--model-dir",
                    str(final_model_dir),
                    "--data-dir",
                    str(local_data),
                    "--out-json",
                    str(gcs_runs / args.run_name / "eval_full.json"),
                ]
            )
        return

    if args.mode == "eval_only":
        final_model_dir = gcs_runs / args.run_name / "final_model"
        run_cmd(
            [
                sys.executable,
                str(WORK_DIR / "eval_benchmarks.py"),
                "--model-dir",
                str(final_model_dir),
                "--data-dir",
                str(local_data),
                "--out-json",
                str(gcs_runs / args.run_name / "eval_full.json"),
            ]
        )
        return

    if args.mode == "sft_dual":
        gcs_sft.mkdir(parents=True, exist_ok=True)
        local_sft = Path("/tmp/phase5_sft")
        local_sft.mkdir(parents=True, exist_ok=True)
        hybrid_base = gcs_runs / args.base_hybrid_run / "final_model"
        rope_base = gcs_runs / args.base_rope_run / "final_model"
        cmd = [
            sys.executable,
            str(WORK_DIR / "train_sft_dual.py"),
            "--base-hybrid-dir",
            str(hybrid_base),
            "--base-rope-dir",
            str(rope_base) if rope_base.exists() else "",
            "--data-dir",
            str(local_data),
            "--out-dir",
            str(local_sft),
            "--sft-steps-general",
            str(args.sft_steps_general),
            "--sft-steps-agent",
            str(args.sft_steps_agent),
        ]
        run_cmd(cmd)
        print(f"[orchestrator] Syncing SFT release models & eval JSONs {local_sft} -> {gcs_sft}...", flush=True)
        shutil.copytree(local_sft, gcs_sft, dirs_exist_ok=True)
        print("[orchestrator] sft_dual COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
