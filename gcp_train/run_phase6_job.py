"""Vertex AI Job Entrypoint Orchestrator for Phase-VI (Q18 8xA100 Quantum Superiority, 2B Corpus, Ablations, 355M Pretrain & Dual SFT)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

GCS_ROOT = Path("/gcs/ai-studio-bucket-708017421858-us-west1/quat_so4_phase6")
WORK_DIR = Path(__file__).resolve().parent


def run_cmd(cmd: list[str], env: dict | None = None) -> None:
    print(f"[phase6-orch] EXEC: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def ensure_packages(need_gpu: bool = True) -> None:
    bin_dir = str(Path(sys.executable).resolve().parent)
    if bin_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    repo_root = str(WORK_DIR.parent)
    cur_pp = os.environ.get("PYTHONPATH", "")
    if repo_root not in cur_pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = repo_root + (os.pathsep + cur_pp if cur_pp else "")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
    if need_gpu and shutil.which("ninja") is None:
        needed.append("ninja")
    if needed:
        print(f"[phase6-orch] Installing: {needed}", flush=True)
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir"] + needed)


def sync_data_to_local(gcs_data: Path, local_data: Path) -> None:
    local_data.mkdir(parents=True, exist_ok=True)
    if (local_data / "corpus_meta.json").exists() and (local_data / "train_tokens.u16").exists():
        return
    if (gcs_data / "corpus_meta.json").exists() and (gcs_data / "train_tokens.u16").exists():
        print(f"[phase6-orch] Caching shared 2B corpus {gcs_data} -> {local_data}...", flush=True)
        t0 = time.time()
        shutil.copytree(gcs_data, local_data, dirs_exist_ok=True)
        print(f"[phase6-orch] Local SSD cache ready in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        type=str,
        choices=["q18_superiority", "prepare_data", "pretrain", "ablation_suite", "eval_only", "sft_dual", "sft_general_lowtax"],
        required=True,
    )
    ap.add_argument("--scale", type=str, default="355m")
    ap.add_argument("--arch", type=str, default="hybrid")
    ap.add_argument("--optim", type=str, default="muon")
    ap.add_argument("--muon-lr-mult", type=float, default=1.5)
    ap.add_argument("--run-name", type=str, default="QuatSO4-v2-Hybrid-350M-2B")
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
    ap.add_argument("--init-from-run", type=str, default="")
    ap.add_argument("--base-hybrid-run", type=str, default="QuatSO4-v2-Hybrid-350M-2B")
    ap.add_argument("--base-rope-run", type=str, default="RoPE-Transformer-350M-2B")
    ap.add_argument("--sft-steps-general", type=int, default=2800)
    ap.add_argument("--sft-steps-agent", type=int, default=2600)
    args = ap.parse_args()

    ensure_packages(need_gpu=(args.mode != "prepare_data"))

    gcs_data = GCS_ROOT / "data"
    gcs_runs = GCS_ROOT / "runs"
    gcs_sft = GCS_ROOT / "sft_release"
    gcs_q18 = GCS_ROOT / "q18"
    local_data = Path("/tmp/phase6_data")

    if args.mode == "prepare_data":
        print(f"[phase6-orch] Mode=prepare_data (CPU worker)", flush=True)
        local_data.mkdir(parents=True, exist_ok=True)
        run_cmd([
            sys.executable, str(WORK_DIR / "prepare_corpus_v6.py"),
            "--out-dir", str(local_data),
            "--target-tokens", str(args.target_tokens),
            "--vocab-size", "32768",
        ])
        gcs_data.mkdir(parents=True, exist_ok=True)
        print(f"[phase6-orch] Syncing 2B corpus {local_data} -> {gcs_data}...", flush=True)
        shutil.copytree(local_data, gcs_data, dirs_exist_ok=True)
        print("[phase6-orch] prepare_data COMPLETE!", flush=True)
        return

    import torch

    ngpu = max(1, torch.cuda.device_count())
    print(f"[phase6-orch] Mode={args.mode} | Detected {ngpu} GPUs", flush=True)

    if args.mode == "q18_superiority":
        gcs_q18.mkdir(parents=True, exist_ok=True)
        out_json = gcs_q18 / f"q18_gcp_{ngpu}xa100_superiority.json"
        cmd = [
            "torchrun", "--standalone", f"--nproc_per_node={ngpu}",
            str(WORK_DIR / "q18_dist_quantum_superiority.py"),
            "--out-json", str(out_json),
        ]
        run_cmd(cmd)
        print(f"[phase6-orch] q18_superiority COMPLETE -> {out_json}", flush=True)
        return

    sync_data_to_local(gcs_data, local_data)
    if not (local_data / "corpus_meta.json").exists():
        raise RuntimeError(f"Corpus not prepared yet at {gcs_data}; run --mode prepare_data first.")

    if args.mode == "ablation_suite":
        # Sequential controlled ablations on identical data (resumable per run!):
        # 1. QuatSO4-v1 (AdamW)  2. QuatSO4-v2 (AdamW)  3. QuatSO4-v2 (Muon+AdamW)  4. QuatSO4-v2-Pure (Muon+AdamW)  5. RoPE-v2 (Muon+AdamW)
        gcs_runs.mkdir(parents=True, exist_ok=True)
        tok_tag = f"{args.target_tokens // 1_000_000}M"
        ablations = [
            (f"Abl350M-v1-Hybrid-AdamW-{tok_tag}", "hybrid_v1", "adamw", 4.5e-4),
            (f"Abl350M-v2-Hybrid-AdamW-{tok_tag}", "hybrid", "adamw", 4.5e-4),
            (f"Abl350M-v2-Hybrid-Muon-{tok_tag}", "hybrid", "muon", 4.5e-4),
            (f"Abl350M-v2-PureSO4-Muon-{tok_tag}", "pure_so4", "muon", 4.5e-4),
            (f"Abl350M-v2-RoPE-Muon-{tok_tag}", "rope_baseline", "muon", 4.5e-4),
        ]
        for rname, arch, opt_name, plr in ablations:
            eval_p = gcs_runs / rname / "eval_full.json"
            if eval_p.exists():
                print(f"[phase6-orch] Skipping completed ablation {rname}", flush=True)
                continue
            final_model_dir = gcs_runs / rname / "final_model"
            train_done = (final_model_dir / "model.safetensors").exists() and (gcs_runs / rname / "train_summary.json").exists()
            if train_done:
                print(f"[phase6-orch] Training already done for {rname}; running eval_benchmarks_v6 directly.", flush=True)
            else:
                cmd = [
                    "torchrun", "--standalone", f"--nproc_per_node={ngpu}",
                    str(WORK_DIR / "train_ddp_pretrain_v6.py"),
                    "--scale", args.scale,
                    "--arch", arch,
                    "--optim", opt_name,
                    "--muon-lr-mult", str(args.muon_lr_mult),
                    "--run-name", rname,
                    "--data-dir", str(local_data),
                    "--out-dir", str(gcs_runs),
                    "--target-tokens", str(args.target_tokens),
                    "--seq-len", str(args.seq_len),
                    "--micro-batch-size", str(args.micro_batch_size),
                    "--grad-accum", str(args.grad_accum),
                    "--peak-lr", str(plr),
                    "--min-lr", str(plr * 0.1),
                    "--warmup-steps", "100",
                    "--eval-every", "200",
                    "--save-every", "250",
                ]
                if args.grad_checkpoint:
                    cmd.append("--grad-checkpoint")
                run_cmd(cmd)
            if final_model_dir.exists():
                run_cmd([
                    sys.executable, str(WORK_DIR / "eval_benchmarks_v6.py"),
                    "--model-dir", str(final_model_dir),
                    "--data-dir", str(local_data),
                    "--out-json", str(eval_p),
                    "--seq-len", str(args.seq_len),
                ])
        print("[phase6-orch] ablation_suite COMPLETE!", flush=True)
        return

    if args.mode == "pretrain":
        gcs_runs.mkdir(parents=True, exist_ok=True)
        cmd = [
            "torchrun", "--standalone", f"--nproc_per_node={ngpu}",
            str(WORK_DIR / "train_ddp_pretrain_v6.py"),
            "--scale", args.scale,
            "--arch", args.arch,
            "--optim", args.optim,
            "--muon-lr-mult", str(args.muon_lr_mult),
            "--run-name", args.run_name,
            "--data-dir", str(local_data),
            "--out-dir", str(gcs_runs),
            "--target-tokens", str(args.target_tokens),
            "--seq-len", str(args.seq_len),
            "--micro-batch-size", str(args.micro_batch_size),
            "--grad-accum", str(args.grad_accum),
            "--peak-lr", str(args.peak_lr),
            "--min-lr", str(args.min_lr),
            "--warmup-steps", str(args.warmup_steps),
            "--eval-every", str(args.eval_every),
            "--save-every", str(args.save_every),
        ]
        if args.grad_checkpoint:
            cmd.append("--grad-checkpoint")
        if args.init_from_run:
            cmd += ["--init-from", str(gcs_runs / args.init_from_run / "final_model")]
        run_cmd(cmd)

        final_model_dir = gcs_runs / args.run_name / "final_model"
        if final_model_dir.exists():
            run_cmd([
                sys.executable, str(WORK_DIR / "eval_benchmarks_v6.py"),
                "--model-dir", str(final_model_dir),
                "--data-dir", str(local_data),
                "--out-json", str(gcs_runs / args.run_name / "eval_full.json"),
                "--seq-len", str(args.seq_len),
            ])
        return

    if args.mode == "eval_only":
        final_model_dir = gcs_runs / args.run_name / "final_model"
        run_cmd([
            sys.executable, str(WORK_DIR / "eval_benchmarks_v6.py"),
            "--model-dir", str(final_model_dir),
            "--data-dir", str(local_data),
            "--out-json", str(gcs_runs / args.run_name / "eval_full.json"),
            "--seq-len", str(args.seq_len),
        ])
        return

    if args.mode in ("sft_dual", "sft_general_lowtax"):
        sync_target = (GCS_ROOT / "sft_release_general_clean") if args.mode == "sft_general_lowtax" else gcs_sft
        sync_target.mkdir(parents=True, exist_ok=True)
        local_sft = Path("/tmp/phase6_sft")
        local_sft.mkdir(parents=True, exist_ok=True)
        hybrid_base = gcs_runs / args.base_hybrid_run / "final_model"
        rope_base = gcs_runs / args.base_rope_run / "final_model"
        cmd = [
            sys.executable, str(WORK_DIR / "train_sft_dual_v6.py"),
            "--base-hybrid-dir", str(hybrid_base),
            "--base-rope-dir", str(rope_base),
            "--data-dir", str(local_data),
            "--out-dir", str(local_sft),
            "--gcs-sync-dir", str(sync_target),
            "--sft-steps-general", str(args.sft_steps_general),
            "--sft-steps-agent", str(args.sft_steps_agent),
        ]
        if args.mode == "sft_general_lowtax":
            cmd.append("--only-general")
        run_cmd(cmd)
        print(f"[phase6-orch] {args.mode} COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
