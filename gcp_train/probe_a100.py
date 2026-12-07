"""60-second Vertex AI A100 hardware, GCS, HF network, and qcuda sm_80 smoke probe."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import torch


def run_cmd(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return (out.stdout + ("\n" + out.stderr if out.stderr else "")).strip()
    except Exception as e:
        return f"ERROR: {e}"


def qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def qconj(a: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    return torch.stack([aw, -ax, -ay, -az], dim=-1)


def so4_act(qL: torch.Tensor, h: torch.Tensor, qR: torch.Tensor) -> torch.Tensor:
    return qmul(qmul(qL, h), qconj(qR))


def so4_scan_torch(qL, qR, lam, b, h0):
    _, T, _, _ = qL.shape
    cL, cR, cl, cb = qL, qR, lam, b
    step = 1
    while step < T:
        pL, pR, pl, pb = cL[:, :-step], cR[:, :-step], cl[:, :-step], cb[:, :-step]
        nL, nR, nl, nb = cL[:, step:], cR[:, step:], cl[:, step:], cb[:, step:]
        mL = qmul(nL, pL)
        mR = qmul(nR, pR)
        ml = nl * pl
        mb = nl.unsqueeze(-1) * so4_act(nL, pb, nR) + nb
        cL = torch.cat([cL[:, :step], mL], dim=1)
        cR = torch.cat([cR[:, :step], mR], dim=1)
        cl = torch.cat([cl[:, :step], ml], dim=1)
        cb = torch.cat([cb[:, :step], mb], dim=1)
        step <<= 1
    return cl.unsqueeze(-1) * so4_act(cL, h0.unsqueeze(1), cR) + cb


def main() -> None:
    t0 = time.time()
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    report: dict = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpus": [],
        "cpu_count": os.cpu_count(),
        "disk_tmp": shutil.disk_usage("/tmp")._asdict(),
        "nvcc": run_cmd(["nvcc", "--version"]),
        "gpp": run_cmd(["g++", "--version"]),
        "nvidia_smi": run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
        "packages": {},
        "gcs_check": {},
        "hf_network": {},
        "qcuda_sm80": {},
    }

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            report["gpus"].append(
                {
                    "index": i,
                    "name": p.name,
                    "major": p.major,
                    "minor": p.minor,
                    "total_memory_gb": round(p.total_memory / (1024**3), 2),
                    "multi_processor_count": p.multi_processor_count,
                }
            )

    for pkg in ["transformers", "datasets", "tokenizers", "safetensors", "huggingface_hub", "ninja", "accelerate", "scipy", "numpy"]:
        try:
            mod = __import__(pkg)
            report["packages"][pkg] = getattr(mod, "__version__", "installed")
        except Exception as e:
            report["packages"][pkg] = f"MISSING ({type(e).__name__})"

    # Test GCS FUSE mount
    gcs_dir = Path("/gcs/ai-studio-bucket-708017421858-us-west1/quat_so4_phase5")
    report["gcs_check"]["mount_exists"] = gcs_dir.parent.exists()
    try:
        gcs_dir.mkdir(parents=True, exist_ok=True)
        probe_file = gcs_dir / "_write_test.txt"
        probe_file.write_text("ok", encoding="utf-8")
        report["gcs_check"]["write_read_ok"] = probe_file.read_text(encoding="utf-8") == "ok"
    except Exception as e:
        report["gcs_check"]["write_read_ok"] = False
        report["gcs_check"]["error"] = f"{type(e).__name__}: {e}"

    # Test Hugging Face Hub network access & download speed
    try:
        t_net = time.time()
        req = urllib.request.Request(
            "https://huggingface.co/makai891124/QuatSO4-QuantumAgent-25M/raw/main/config.json",
            headers={"User-Agent": "quat-so4-probe/1.0"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = resp.read()
        report["hf_network"]["ok"] = True
        report["hf_network"]["status"] = 200
        report["hf_network"]["bytes"] = len(body)
        report["hf_network"]["latency_ms"] = round((time.time() - t_net) * 1000, 1)
    except Exception as e:
        report["hf_network"]["ok"] = False
        report["hf_network"]["error"] = f"{type(e).__name__}: {e}"

    # Compile and benchmark qcuda on A100 sm_80
    if torch.cuda.is_available():
        try:
            bin_dir = str(Path(sys.executable).resolve().parent)
            if bin_dir not in os.environ.get("PATH", ""):
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
            if shutil.which("ninja") is None:
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "ninja"], check=True)
            t_build = time.time()
            import qcuda

            ext = qcuda.load(verbose=True)
            build_s = time.time() - t_build
            device = torch.device("cuda:0")

            # Correctness check (fwd + bwd)
            torch.manual_seed(42)
            B, T, K = 4, 256, 64
            wL = torch.randn(B, T, K, 3, device=device, dtype=torch.float32) * 0.5
            wR = torch.randn(B, T, K, 3, device=device, dtype=torch.float32) * 0.5
            qL = ext.qexp_fwd(wL)
            qR = ext.qexp_fwd(wR)
            lam = torch.sigmoid(torch.randn(B, T, K, device=device, dtype=torch.float32) + 2.0)
            b = torch.randn(B, T, K, 4, device=device, dtype=torch.float32) * 0.2
            h0 = torch.zeros(B, K, 4, device=device, dtype=torch.float32)
            h0[..., 0] = 1.0

            h_cuda = ext.so4_scan_fwd(qL, qR, lam, b, h0)
            qL_ref = qL.clone().requires_grad_(True)
            qR_ref = qR.clone().requires_grad_(True)
            lam_ref = lam.clone().requires_grad_(True)
            b_ref = b.clone().requires_grad_(True)
            h0_ref = h0.clone().requires_grad_(True)
            h_ref = so4_scan_torch(qL_ref, qR_ref, lam_ref, b_ref, h0_ref)
            fwd_err = float((h_cuda - h_ref.detach()).abs().max().item())

            gh = torch.randn_like(h_cuda)
            h_ref.backward(gh)
            dqL, dqR, dlam, db, dh0 = ext.so4_scan_bwd(qL, qR, lam, h_cuda, h0, gh)
            bwd_err = float(
                max(
                    (dqL - qL_ref.grad).abs().max().item(),
                    (dqR - qR_ref.grad).abs().max().item(),
                    (dlam - lam_ref.grad).abs().max().item(),
                    (db - b_ref.grad).abs().max().item(),
                    (dh0 - h0_ref.grad).abs().max().item(),
                )
            )

            # Throughput benchmark at 125M target shape: B=16, T=1024, K=192
            B2, T2, K2 = 16, 1024, 192
            qL2 = ext.qexp_fwd(torch.randn(B2, T2, K2, 3, device=device) * 0.3)
            qR2 = ext.qexp_fwd(torch.randn(B2, T2, K2, 3, device=device) * 0.3)
            lam2 = torch.sigmoid(torch.randn(B2, T2, K2, device=device) + 2.0)
            b2 = torch.randn(B2, T2, K2, 4, device=device) * 0.1
            h02 = torch.zeros(B2, K2, 4, device=device)
            h02[..., 0] = 1.0
            gh2 = torch.randn_like(b2)

            # Warmup
            for _ in range(5):
                hf = ext.so4_scan_fwd(qL2, qR2, lam2, b2, h02)
                ext.so4_scan_bwd(qL2, qR2, lam2, hf, h02, gh2)
            torch.cuda.synchronize()
            iters = 30
            ts = time.time()
            for _ in range(iters):
                hf = ext.so4_scan_fwd(qL2, qR2, lam2, b2, h02)
                ext.so4_scan_bwd(qL2, qR2, lam2, hf, h02, gh2)
            torch.cuda.synchronize()
            cuda_ms = (time.time() - ts) * 1000.0 / iters

            # PyTorch parallel scan timing
            for _ in range(3):
                qL2.requires_grad_(True)
                hr = so4_scan_torch(qL2, qR2, lam2, b2, h02)
                hr.backward(gh2)
                qL2.grad = None
            torch.cuda.synchronize()
            ts = time.time()
            for _ in range(10):
                hr = so4_scan_torch(qL2, qR2, lam2, b2, h02)
                hr.backward(gh2)
                qL2.grad = None
            torch.cuda.synchronize()
            torch_ms = (time.time() - ts) * 1000.0 / 10

            report["qcuda_sm80"] = {
                "ok": True,
                "compile_sec": round(build_s, 2),
                "fwd_max_abs_err": fwd_err,
                "bwd_max_abs_err": bwd_err,
                "bench_shape": [B2, T2, K2],
                "cuda_fwd_bwd_ms": round(cuda_ms, 3),
                "torch_fwd_bwd_ms": round(torch_ms, 3),
                "speedup": round(torch_ms / max(cuda_ms, 1e-6), 2),
            }
        except Exception as e:
            import traceback

            report["qcuda_sm80"] = {
                "ok": False,
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(),
            }

    report["total_probe_sec"] = round(time.time() - t0, 2)
    out_str = json.dumps(report, indent=2)
    print("=== PROBE_RESULT_START ===")
    print(out_str)
    print("=== PROBE_RESULT_END ===")

    out_path = gcs_dir / "probe_a100_sm80.json"
    out_path.write_text(out_str, encoding="utf-8")
    print(f"Saved probe report to {out_path}")


if __name__ == "__main__":
    main()
