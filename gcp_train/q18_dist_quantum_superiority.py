"""Q18: 8x NVIDIA A100-SXM4-40GB (320 GB HBM2e, NVLink) Distributed Quantum Superiority & Fused Operator Scaling.

Launched via `torchrun --standalone --nproc_per_node=8 gcp_train/q18_dist_quantum_superiority.py --out-json ...`

Benchmarks:
  Part A: Distributed Multi-GPU Exact Quaternionic Statevector RCS XEB
    - Cross-validates 8-GPU distributed statevector vs single-GPU exact reference at n=24 fp64 (<1e-13).
    - Strong scaling 1 -> 2 -> 4 -> 8 A100s at n=30 fp64 (16 GiB).
    - Pushes beyond single-GPU HBM limits to n=31 (32 GiB), n=32 (64 GiB), n=33 (128 GiB) in exact fp64,
      AND n=34 (128 GiB, 17.18B amplitudes) & n=35 (256 GiB, 34.36B amplitudes) in fp32!
    - Zero-communication cross-GPU CZ gates + chunked NVLink P2P global 1Q quaternion kernels.
    - Reports exact global |norm^2 - 1|, Porter-Thomas M2 = 2^n * sum(p^2), exact Born-sampled linear XEB,
      and aggregate HBM2e throughput (TB/s).
  Part B: Exact A100 FP64 Tensor-Core Cl(2N) Free-Fermion Matchgate Lightcone at n=1024, 4096, 8192 (2^8192 ~ 10^2466).
  Part C: Fused qcuda v2 QuatSO4-v2-355M vs RoPE-355M A100 CUDA-Graph Decode (B=1 & B=32, T=1K..16K)
          & 8x A100 DDP Training Throughput Scaling.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "gcp_train") not in sys.path:
    sys.path.insert(0, str(ROOT / "gcp_train"))

from configuration_quat_so4_v2 import QuatSO4v2Config
from modeling_quat_so4_v2 import QuatSO4GraphDecoder, QuatSO4v2ForCausalLM, reset_qcuda_cache


def _random_unit_quat(rng: np.random.Generator) -> Tuple[float, float, float, float]:
    v = rng.normal(size=4)
    v /= np.linalg.norm(v)
    return float(v[0]), float(v[1]), float(v[2]), float(v[3])


def build_2d_rcs_circuit(n_qubits: int, depth: int, seed: int = 2026) -> List[Dict[str, Any]]:
    """Deterministic 2D-like brick-wall RCS circuit (SU(2) quaternion layer + CZ entangling layer)."""
    rng = np.random.default_rng(seed + n_qubits * 37 + depth)
    # Factor n_qubits into near-square grid (rows x cols) for realistic 2D entanglement spread
    rows = int(math.isqrt(n_qubits))
    while rows > 1 and n_qubits % rows != 0:
        rows -= 1
    cols = n_qubits // rows

    # Build 4 edge colorings (even/odd horizontal + even/odd vertical) or 1D/ring fallback
    edge_sets: List[List[Tuple[int, int]]] = [[], [], [], []]
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                v = r * cols + (c + 1)
                edge_sets[c % 2].append((u, v))
            if r + 1 < rows:
                v = (r + 1) * cols + c
                edge_sets[2 + (r % 2)].append((u, v))
    edge_sets = [es for es in edge_sets if es]
    if not edge_sets:
        edge_sets = [[(i, i + 1) for i in range(0, n_qubits - 1, 2)], [(i, i + 1) for i in range(1, n_qubits - 1, 2)]]

    layers = []
    for d in range(depth):
        sq = [_random_unit_quat(rng) for _ in range(n_qubits)]
        edges = edge_sets[d % len(edge_sets)]
        layers.append({"sq": sq, "edges": edges})
    return layers


def run_distributed_rcs(
    ext,
    n_qubits: int,
    depth: int,
    dtype: torch.dtype,
    rank: int,
    world_size: int,
    device: str,
    group=None,
    chunk_amps: int = 1 << 26,
    n_xeb_samples: int = 4096,
    return_full_on_rank0: bool = False,
) -> Tuple[Dict[str, Any], torch.Tensor | None]:
    """Execute exact multi-GPU quaternionic RCS on `world_size` GPUs (world_size must be a power of 2)."""
    m_global = int(round(math.log2(world_size)))
    assert (1 << m_global) == world_size, f"world_size must be power of 2, got {world_size}"
    n_local = n_qubits - m_global
    local_amps = 1 << n_local
    bytes_per_amp = 16 if dtype == torch.float64 else 8
    total_gib = (1 << n_qubits) * bytes_per_amp / (1024**3)
    per_gpu_gib = local_amps * bytes_per_amp / (1024**3)

    layers = build_2d_rcs_circuit(n_qubits, depth)

    torch.cuda.empty_cache()
    dist.barrier(group=group)

    # Allocate local shard (2^{n_local}, 2) representing |0...0> on rank 0
    state = torch.zeros((local_amps, 2), device=device, dtype=dtype)
    if rank == 0:
        state[0, 0] = 1.0

    # Reusable P2P chunk buffer for global-qubit 1Q exchanges (only ~0.5-1 GiB!)
    eff_chunk = min(local_amps, chunk_amps)
    recv_buf = torch.empty((eff_chunk, 2), device=device, dtype=dtype) if m_global > 0 else None

    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    t0 = time.perf_counter()

    n_1q_local = 0
    n_1q_global = 0
    n_cz_local = 0
    n_cz_cross = 0
    bytes_comm = 0

    for layer in layers:
        sq = layer["sq"]
        # 1. Single-qubit unit quaternion layer
        for q in range(n_qubits):
            uw, ux, uy, uz = sq[q]
            if q >= m_global:
                ext.quat_1q(state, n_local, q - m_global, 0, uw, ux, uy, uz, 0.0)
                n_1q_local += 1
            else:
                # Global qubit q in [0, m_global - 1]: bit position in rank is (m_global - 1 - q)
                gbit = m_global - 1 - q
                is_high = bool((rank >> gbit) & 1)
                partner = rank ^ (1 << gbit)
                assert recv_buf is not None
                for off in range(0, local_amps, eff_chunk):
                    sz = min(eff_chunk, local_amps - off)
                    loc_slice = state[off : off + sz]
                    rec_slice = recv_buf[:sz]
                    ops = [
                        dist.P2POp(dist.isend, loc_slice, partner, group=group),
                        dist.P2POp(dist.irecv, rec_slice, partner, group=group),
                    ]
                    reqs = dist.batch_isend_irecv(ops)
                    for req in reqs:
                        req.wait()
                    ext.quat_1q_dist_half(loc_slice, rec_slice, uw, ux, uy, uz, 0.0, is_high)
                n_1q_global += 1
                bytes_comm += local_amps * bytes_per_amp

        # 2. Entangling CZ layer (ZERO communication even across GPUs!)
        for qa, qb in layer["edges"]:
            if qa >= m_global and qb >= m_global:
                ext.quat_cphase(state, n_local, qa - m_global, qb - m_global, math.pi, True)
                n_cz_local += 1
            elif qa < m_global and qb < m_global:
                ba = (rank >> (m_global - 1 - qa)) & 1
                bb = (rank >> (m_global - 1 - qb)) & 1
                if ba == 1 and bb == 1:
                    state.neg_()
                n_cz_cross += 1
            else:
                gq = qa if qa < m_global else qb
                lq = qb if qa < m_global else qa
                bg = (rank >> (m_global - 1 - gq)) & 1
                if bg == 1:
                    ext.quat_diag_1q_phase(state, n_local, lq - m_global, 1.0, 0.0, -1.0, 0.0)
                n_cz_cross += 1

    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    dt = time.perf_counter() - t0

    # Exact global norm^2 & Porter-Thomas M2 = 2^n * sum_x p(x)^2 (chunked to keep peak VRAM tiny!)
    local_norm_sq = torch.zeros(1, device=device, dtype=torch.float64)
    local_sum_p2 = torch.zeros(1, device=device, dtype=torch.float64)
    stat_chunk = min(local_amps, 1 << 24)
    for off in range(0, local_amps, stat_chunk):
        sl = state[off : off + stat_chunk]
        p = sl[:, 0].double().square() + sl[:, 1].double().square()
        local_norm_sq += p.sum()
        local_sum_p2 += p.square().sum()

    global_norm_sq = local_norm_sq.clone()
    global_sum_p2 = local_sum_p2.clone()
    if world_size > 1:
        dist.all_reduce(global_norm_sq, op=dist.ReduceOp.SUM, group=group)
        dist.all_reduce(global_sum_p2, op=dist.ReduceOp.SUM, group=group)

    norm_sq_val = float(global_norm_sq.item())
    m2_val = float((2.0**n_qubits) * float(global_sum_p2.item()))

    # Exact global Born-rule sampling for linear XEB: gather per-shard probability mass, sample shard, then sample within shard!
    shard_masses = [torch.zeros(1, device=device, dtype=torch.float64) for _ in range(world_size)]
    if world_size > 1:
        dist.all_gather(shard_masses, local_norm_sq, group=group)
    else:
        shard_masses = [local_norm_sq]
    masses_np = np.array([float(x.item()) for x in shard_masses], dtype=np.float64)
    masses_np /= max(masses_np.sum(), 1e-15)

    rng_s = np.random.default_rng(10007 + n_qubits)
    counts_per_rank = rng_s.multinomial(n_xeb_samples, masses_np)
    my_k = int(counts_per_rank[rank])

    # Stratified exact Born sampling inside local shard via block CDF (exact and O(local_amps) with tiny VRAM!)
    local_xeb_sum = torch.zeros(1, device=device, dtype=torch.float64)
    if my_k > 0:
        n_blocks = max(1, (local_amps + stat_chunk - 1) // stat_chunk)
        block_masses = np.zeros(n_blocks, dtype=np.float64)
        for bi in range(n_blocks):
            off = bi * stat_chunk
            sl = state[off : min(local_amps, off + stat_chunk)]
            p = sl[:, 0].double().square() + sl[:, 1].double().square()
            block_masses[bi] = float(p.sum().item())
        bm_norm = block_masses / max(block_masses.sum(), 1e-15)
        k_per_block = np.random.default_rng(20011 + n_qubits * 13 + rank).multinomial(my_k, bm_norm)
        sampled_ps: List[float] = []
        for bi, kb in enumerate(k_per_block):
            if kb <= 0:
                continue
            off = bi * stat_chunk
            sl = state[off : min(local_amps, off + stat_chunk)]
            p = sl[:, 0].double().square() + sl[:, 1].double().square()
            idx = torch.multinomial(p / p.sum(), int(kb), replacement=True)
            sampled_ps.extend(p[idx].cpu().tolist())
        local_xeb_sum.fill_(sum(sampled_ps))

    if world_size > 1:
        dist.all_reduce(local_xeb_sum, op=dist.ReduceOp.SUM, group=group)
    xeb_val = float((2.0**n_qubits) * (float(local_xeb_sum.item()) / n_xeb_samples) - 1.0)

    # Effective aggregate memory traffic estimate (each 1Q gate reads+writes entire state; CZ touches 1/4 or 1/2)
    n_passes = n_1q_local + n_1q_global + 0.5 * (n_cz_local + n_cz_cross)
    eff_bw_tbs = (2.0 * total_gib * (1024**3) * n_passes) / max(dt, 1e-9) / 1e12

    full_out = None
    if return_full_on_rank0:
        gathered = [torch.empty_like(state) for _ in range(world_size)] if rank == 0 else None
        dist.gather(state, gather_list=gathered, dst=0, group=group)
        if rank == 0 and gathered is not None:
            full_out = torch.cat(gathered, dim=0)

    res = {
        "n_qubits": n_qubits,
        "depth": depth,
        "dtype": "fp64" if dtype == torch.float64 else "fp32",
        "world_size": world_size,
        "hilbert_dim": 1 << n_qubits,
        "total_state_gib": round(total_gib, 3),
        "per_gpu_state_gib": round(per_gpu_gib, 3),
        "wall_s": round(dt, 4),
        "norm_err": float(abs(norm_sq_val - 1.0)),
        "porter_thomas_M2": round(m2_val, 5),
        "linear_xeb": round(xeb_val, 5),
        "n_1q_local": n_1q_local,
        "n_1q_global": n_1q_global,
        "n_cz_local": n_cz_local,
        "n_cz_cross_zero_comm": n_cz_cross,
        "p2p_comm_gib_per_gpu": round(bytes_comm / (1024**3), 3),
        "eff_aggregate_bw_tbs": round(eff_bw_tbs, 3),
    }
    del state, recv_buf
    torch.cuda.empty_cache()
    return res, full_out


@torch.no_grad()
def run_matchgate_a100_fp64(n_qubits_list: List[int], depth: int = 8, device: str = "cuda:0") -> List[Dict[str, Any]]:
    """Exact Cl(2N) free-fermion Matchgate lightcone evolution on A100 FP64 Tensor Cores (up to n=8192)."""
    results = []
    for n in n_qubits_list:
        torch.cuda.empty_cache()
        dim = 2 * n
        theta = 0.37
        c = math.cos(2.0 * theta)
        s = math.sin(2.0 * theta)

        # Build exact single-layer brick-wall SO(2N) orthogonal matrices via dense/sparse blocks or direct Givens!
        # Using direct batched Givens on GPU in fp64: O(depth * N^2) with exact M^T M = I!
        t0 = time.perf_counter()
        M = torch.eye(dim, device=device, dtype=torch.float64)
        for d in range(depth):
            # Nearest-neighbor XX+YY matchgate acts as SO(2) Givens on Majorana pairs (2i+1, 2i+2) and (2i, 2i+3)
            start = 0 if (d % 2 == 0) else 1
            idx_a = torch.arange(start, n - 1, 2, device=device)
            p1 = 2 * idx_a + 1
            q1 = 2 * idx_a + 2
            a1 = M[p1].clone()
            b1 = M[q1].clone()
            M[p1] = c * a1 - s * b1
            M[q1] = s * a1 + c * b1

            p2 = 2 * idx_a
            q2 = 2 * idx_a + 3
            a2 = M[p2].clone()
            b2 = M[q2].clone()
            M[p2] = c * a2 + s * b2
            M[q2] = -s * a2 + c * b2

        # Exact orthogonality audit via A100 FP64 Tensor Cores (GEMM M^T @ M - I)
        gram = M.t() @ M
        gram.diagonal().sub_(1.0)
        orth_err = float(gram.norm().item() / math.sqrt(dim))

        # Exact <Z_k> from Majorana covariance of |0...0>: Gamma_0 has blocks [[0, 1], [-1, 0]]
        # <Z_k> = (M Gamma_0 M^T)_{2k, 2k+1} = sum_j (M_{2k, 2j} M_{2k+1, 2j+1} - M_{2k, 2j+1} M_{2k+1, 2j})
        m_even_rows = M[0::2]
        m_odd_rows = M[1::2]
        z_exp = (m_even_rows[:, 0::2] * m_odd_rows[:, 1::2] - m_even_rows[:, 1::2] * m_odd_rows[:, 0::2]).sum(dim=-1)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        results.append(
            {
                "n_qubits": n,
                "majorana_dim": dim,
                "hilbert_dim_log10": round(n * math.log10(2.0), 1),
                "depth": depth,
                "wall_s": round(dt, 4),
                "orthogonality_fro_err": orth_err,
                "z_edge": round(float(z_exp[0].item()), 6),
                "z_center": round(float(z_exp[n // 2].item()), 6),
                "z_mean": round(float(z_exp.mean().item()), 6),
            }
        )
        del M, gram
        torch.cuda.empty_cache()
    return results


@torch.no_grad()
def bench_a100_355m_decode(device: str = "cuda:0") -> Dict[str, Any]:
    """A100-40GB CUDA-Graph Decode Shootout at 355M scale (B=1 & B=32, T=1K..16K)."""
    specs = {
        "hybrid": 2560,
        "pure_so4": 2464,
        "rope_baseline": 2976,
    }
    out: Dict[str, Any] = {}
    for mode, dff in specs.items():
        cfg = QuatSO4v2Config(
            vocab_size=32768, hidden_size=1024, intermediate_size=dff,
            num_hidden_layers=24, num_attention_heads=16, n_quat_channels=256,
            n_cptp_qubits=128, arch_mode=mode, max_position_embeddings=16384,
        )
        m = QuatSO4v2ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
        m.fold_matchgate_for_inference()
        n_params = sum(p.numel() for p in m.parameters())
        mode_res: Dict[str, Any] = {"params": n_params}

        for tag, bs, plen, gtok in [
            ("B1_T1024", 1, 1024, 64),
            ("B1_T4096", 1, 4096, 64),
            ("B1_T8192", 1, 8192, 48),
            ("B1_T16384", 1, 16000, 48),
            ("B32_T4096", 32, 4096, 32),
            ("B32_T8192", 32, 8192, 24),
        ]:
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                dec = QuatSO4GraphDecoder(m, batch_size=bs, max_cache_len=plen + gtok + 32, dtype=torch.bfloat16)
                inp = torch.randint(4, 32000, (bs, plen), device=device)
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
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
                mode_res[tag] = {
                    "decode_tok_s": round((bs * gtok) / max(dt, 1e-6), 1),
                    "ms_per_step": round(1000.0 * dt / gtok, 3),
                    "peak_vram_mb": round(peak_mb, 1),
                }
                del dec, inp
            except torch.cuda.OutOfMemoryError:
                mode_res[tag] = {"oom": True}
            torch.cuda.empty_cache()
        out[mode] = mode_res
        del m
        torch.cuda.empty_cache()
    return out


def bench_ddp_355m_scaling(rank: int, local_rank: int, world_size: int, device: str) -> Dict[str, Any]:
    """Measure real 8x A100 DDP fused training throughput (tok/s) of QuatSO4-v2-355M vs RoPE-355M at T=2048."""
    from torch.nn.parallel import DistributedDataParallel as DDP

    specs = {"hybrid": 2560, "pure_so4": 2464, "rope_baseline": 2976}
    res: Dict[str, Any] = {}
    seq_len = 2048
    micro_bs = 4
    steps = 8

    for mode, dff in specs.items():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        cfg = QuatSO4v2Config(
            vocab_size=32768, hidden_size=1024, intermediate_size=dff,
            num_hidden_layers=24, num_attention_heads=16, n_quat_channels=256,
            n_cptp_qubits=128, arch_mode=mode,
        )
        raw = QuatSO4v2ForCausalLM(cfg).to(device)
        raw.gradient_checkpointing_enable()
        model = DDP(raw, device_ids=[local_rank], broadcast_buffers=False) if world_size > 1 else raw
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)

        inp = torch.randint(4, 32000, (micro_bs, seq_len), device=device)
        tgt = torch.randint(4, 32000, (micro_bs, seq_len), device=device)

        # Warmup 2 steps
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=inp, labels=tgt, use_cache=False).loss
            loss.backward()
            opt.step()

        torch.cuda.synchronize(device)
        if world_size > 1:
            dist.barrier()
        t0 = time.perf_counter()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=inp, labels=tgt, use_cache=False).loss
            loss.backward()
            opt.step()
        torch.cuda.synchronize(device)
        if world_size > 1:
            dist.barrier()
        dt = time.perf_counter() - t0
        toks = world_size * micro_bs * seq_len * steps
        res[mode] = {
            "world_size": world_size,
            "seq_len": seq_len,
            "micro_bs": micro_bs,
            "tok_s": round(toks / max(dt, 1e-6), 1),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1),
        }
        del model, raw, opt
        torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()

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

    import qcuda

    if rank == 0:
        ext = qcuda.load(verbose=False)
        print(f"[Q18] Compiled qcuda v3 on {torch.cuda.get_device_name(0)} (world_size={world_size})", flush=True)
    if is_ddp:
        dist.barrier()
    reset_qcuda_cache()
    ext = qcuda.load(verbose=False)

    report: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "world_size": world_size,
        "total_hbm_gib": round(world_size * torch.cuda.get_device_properties(0).total_memory / (1024**3), 1),
        "pytorch": torch.__version__,
    }

    # 1. Cross-validate 8-GPU distributed vs 1-GPU reference at n=24 fp64
    if rank == 0:
        print("\n[Q18-A1] Cross-validating multi-GPU vs 1-GPU exact statevector at n=24 fp64...", flush=True)
    res24_dist, full24_dist = run_distributed_rcs(
        ext, 24, depth=8, dtype=torch.float64, rank=rank, world_size=world_size, device=device, return_full_on_rank0=True
    )
    if rank == 0:
        # Run exact 1-GPU reference locally on rank 0
        layers = build_2d_rcs_circuit(24, 8)
        ref = torch.zeros((1 << 24, 2), device=device, dtype=torch.float64)
        ref[0, 0] = 1.0
        for layer in layers:
            for q, (uw, ux, uy, uz) in enumerate(layer["sq"]):
                ext.quat_1q(ref, 24, q, 0, uw, ux, uy, uz, 0.0)
            for qa, qb in layer["edges"]:
                ext.quat_cphase(ref, 24, qa, qb, math.pi, True)
        max_err = float((ref - full24_dist).abs().max().item())
        report["cross_validation_n24_fp64"] = {
            "max_amp_err_vs_1gpu": max_err,
            "dist_norm_err": res24_dist["norm_err"],
            "dist_xeb": res24_dist["linear_xeb"],
            "dist_M2": res24_dist["porter_thomas_M2"],
        }
        print(f"  n=24 fp64 {world_size}-GPU vs 1-GPU max_amp_err = {max_err:.3e}", flush=True)
        assert max_err < 1e-12, f"Distributed parity mismatch: {max_err}"
        del ref, full24_dist
        torch.cuda.empty_cache()

    # 2. Strong scaling (1 -> 2 -> 4 -> 8 GPUs) at n=30 fp64 (16 GiB)
    strong_scaling = []
    if world_size >= 2:
        for p in [1, 2, 4, 8]:
            if p > world_size:
                break
            sub_ranks = list(range(p))
            sub_grp = dist.new_group(ranks=sub_ranks)
            if rank < p:
                if rank == 0:
                    print(f"[Q18-A2] Strong scaling n=30 fp64 (16 GiB) on P={p} A100(s)...", flush=True)
                r_p, _ = run_distributed_rcs(
                    ext, 30, depth=10, dtype=torch.float64, rank=rank, world_size=p, device=device, group=sub_grp
                )
                if rank == 0:
                    strong_scaling.append(r_p)
                    print(f"  P={p}: {r_p['wall_s']}s | {r_p['eff_aggregate_bw_tbs']} TB/s | XEB={r_p['linear_xeb']} | M2={r_p['porter_thomas_M2']}", flush=True)
            dist.barrier()
    report["strong_scaling_n30_fp64"] = strong_scaling

    # 3. Multi-GPU Frontier RCS XEB Scaling (pushing far past 40 GB single-A100 HBM limit!)
    frontier = []
    per_gpu_hbm_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    total_hbm_gib = world_size * per_gpu_hbm_gib
    configs: List[Tuple[int, int, torch.dtype]] = [
        (28, 12, torch.float64),
        (30, 12, torch.float64),
        (31, 12, torch.float64),
    ]
    if total_hbm_gib >= 70.0:
        configs.append((32, 10, torch.float64))  # 64 GiB fp64 (32 GiB/GPU on 2x A100-40GB, 16 GiB/GPU on 4x)!
        configs.append((33, 10, torch.float32))  # 64 GiB fp32 (8.59B amplitudes)!
    if total_hbm_gib >= 140.0:
        configs.append((34, 8, torch.float32))   # 128 GiB fp32 (17.18B amplitudes, 32 GiB/GPU on 4x A100-40GB)!
    if total_hbm_gib >= 280.0:
        configs.append((33, 10, torch.float64))  # 128 GiB fp64!
        configs.append((35, 6, torch.float32))   # 256 GiB fp32 (34.36B amplitudes)!

    for nq, dep, dt_type in configs:
        if rank == 0:
            print(f"[Q18-A3] Running frontier RCS n={nq} depth={dep} ({'fp64' if dt_type == torch.float64 else 'fp32'}) on {world_size}x A100...", flush=True)
        try:
            r_f, _ = run_distributed_rcs(
                ext, nq, depth=dep, dtype=dt_type, rank=rank, world_size=world_size, device=device, chunk_amps=1 << 25
            )
            if rank == 0:
                frontier.append(r_f)
                print(
                    f"  n={nq} ({r_f['dtype']}, {r_f['total_state_gib']} GiB): {r_f['wall_s']}s | "
                    f"norm_err={r_f['norm_err']:.2e} | M2={r_f['porter_thomas_M2']} | XEB={r_f['linear_xeb']} | "
                    f"{r_f['eff_aggregate_bw_tbs']} TB/s",
                    flush=True,
                )
        except Exception as e:
            if rank == 0:
                print(f"  n={nq} skipped ({type(e).__name__}: {e})", flush=True)
                frontier.append({"n_qubits": nq, "dtype": "fp64" if dt_type == torch.float64 else "fp32", "error": f"{type(e).__name__}: {e}"})
            torch.cuda.empty_cache()
        if is_ddp:
            dist.barrier()
    report["distributed_rcs_frontier"] = frontier

    # 4. Part B: A100 FP64 Tensor-Core Matchgate Lightcone up to n=8192 qubits (on rank 0)
    if rank == 0:
        print("\n[Q18-B] Running A100 FP64 Tensor-Core Cl(2N) Matchgate Lightcone (n=1024, 4096, 8192)...", flush=True)
        report["matchgate_a100_fp64"] = run_matchgate_a100_fp64([1024, 4096, 8192], depth=8, device=device)
        for mr in report["matchgate_a100_fp64"]:
            print(f"  n={mr['n_qubits']} (10^{mr['hilbert_dim_log10']}): {mr['wall_s']}s | orth_err={mr['orthogonality_fro_err']:.2e}", flush=True)

        print("\n[Q18-C1] Running A100-40GB 355M CUDA-Graph Decode Shootout (B=1 & B=32, T=1K..16K)...", flush=True)
        report["a100_355m_cuda_graph_decode"] = bench_a100_355m_decode(device=device)
        print(json.dumps(report["a100_355m_cuda_graph_decode"], indent=2), flush=True)
    if is_ddp:
        dist.barrier()

    # 5. Part C2: 8x A100 DDP 355M Fused Training Throughput
    if rank == 0:
        print(f"\n[Q18-C2] Benchmarking {world_size}x A100 DDP 355M fused training throughput (seq_len=2048)...", flush=True)
    report["a100_ddp_355m_training"] = bench_ddp_355m_scaling(rank, local_rank, world_size, device)
    if rank == 0:
        print(json.dumps(report["a100_ddp_355m_training"], indent=2), flush=True)
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[Q18] COMPLETE! Saved {out_p}", flush=True)

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
