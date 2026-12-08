"""Local RTX 4070 Ti SUPER (sm_89) Verification & Fusion Shootout for qcuda v2 + QuatSO4-v2.

Verifies:
  1. Bit/fp32-exact forward & analytical backward parity of ALL qcuda v2 fused kernels
     (`so4_zoh_step_fwd`, `cptp_zoh_step_fwd`, `causal_conv1d_step_fwd`, `_SO4ZOHFusedScanCUDAFn`,
      `quat_1q_dist_half`, `quat_diag_1q_phase`) against pure-PyTorch references.
  2. Exact Lean-4-certified Matchgate inference folding parity (`< 1e-5` fp32).
  3. Exact causality leak (`== 0.0`), CPTP Bloch invariant (`||r|| <= 1`, `scalar_leak == 0.0`),
     O(1) dynamic cache parity, and `QuatSO4GraphDecoder` CUDA-Graph parity.
  4. Fair Head-to-Head B=1 & B=16 & Long-Context (T=512..8192) Decode Speedup Shootout:
     Phase-V `QuatSO4-v1` vs Phase-VI `QuatSO4-v2-Hybrid` (eager & CUDA Graph) vs
     `QuatSO4-v2-Pure` (CUDA Graph) vs `RoPE-Transformer` (eager & CUDA Graph),
     at BOTH 125M (direct comparison to Phase V) and 355M flagship scale!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "gcp_train"))

import qcuda
from configuration_quat_so4 import QuatSO4Config
from configuration_quat_so4_v2 import QuatSO4v2Config
from modeling_quat_so4 import QuatSO4ForCausalLM
from modeling_quat_so4_v2 import (
    CausalDepthwiseConv1d,
    CPTPv2QuantumChannelLayer,
    QuatSO4GraphDecoder,
    QuatSO4v2ForCausalLM,
    QuatSO4v2ScanLayer,
    SwiGLUFFNv2,
    _SO4ZOHFusedScanCUDAFn,
    qexp_torch,
    so4_act,
    so4_scan_torch_parallel,
)
from muon_optim import build_muon_adamw


# Parameter-matched 355M (L=24, d=1024, H=16, K=256, Q=128) & 125M (L=12, d=768, H=12, K=192, Q=96) specs
SPECS_125M = {
    "hybrid": dict(hidden_size=768, intermediate_size=2240, num_hidden_layers=12, num_attention_heads=12, n_quat_channels=192, n_cptp_qubits=96, arch_mode="hybrid"),
    "pure_so4": dict(hidden_size=768, intermediate_size=2176, num_hidden_layers=12, num_attention_heads=12, n_quat_channels=192, n_cptp_qubits=96, arch_mode="pure_so4"),
    "rope_baseline": dict(hidden_size=768, intermediate_size=2560, num_hidden_layers=12, num_attention_heads=12, n_quat_channels=192, n_cptp_qubits=96, arch_mode="rope_baseline"),
}

SPECS_355M = {
    "hybrid": dict(hidden_size=1024, intermediate_size=3072, num_hidden_layers=24, num_attention_heads=16, n_quat_channels=256, n_cptp_qubits=128, arch_mode="hybrid"),
    "pure_so4": dict(hidden_size=1024, intermediate_size=2944, num_hidden_layers=24, num_attention_heads=16, n_quat_channels=256, n_cptp_qubits=128, arch_mode="pure_so4"),
    "rope_baseline": dict(hidden_size=1024, intermediate_size=3456, num_hidden_layers=24, num_attention_heads=16, n_quat_channels=256, n_cptp_qubits=128, arch_mode="rope_baseline"),
}


def find_matched_ffn_sizes(hidden_size: int, num_layers: int, n_heads: int, n_quat: int, n_cptp: int, vocab: int = 32768) -> Dict[str, Any]:
    """Find exact Tensor-Core-aligned (multiple of 32) intermediate_size matching hybrid/pure/rope within <0.15%."""
    base_cfg = QuatSO4v2Config(
        vocab_size=vocab, hidden_size=hidden_size, intermediate_size=2560 if hidden_size == 1024 else 2240,
        num_hidden_layers=num_layers, num_attention_heads=n_heads, n_quat_channels=n_quat, n_cptp_qubits=n_cptp,
        arch_mode="hybrid",
    )
    with torch.device("meta"):
        hybrid_p = sum(p.numel() for p in QuatSO4v2ForCausalLM(base_cfg).parameters())
    out = {"hybrid": {"intermediate_size": base_cfg.intermediate_size, "params": hybrid_p}}
    for mode in ("pure_so4", "rope_baseline"):
        best_dff, best_p, best_diff = 0, 0, 10**18
        for dff in range(hidden_size * 2, hidden_size * 4 + 128, 32):
            cfg = QuatSO4v2Config(
                vocab_size=vocab, hidden_size=hidden_size, intermediate_size=dff,
                num_hidden_layers=num_layers, num_attention_heads=n_heads, n_quat_channels=n_quat, n_cptp_qubits=n_cptp,
                arch_mode=mode,
            )
            with torch.device("meta"):
                p = sum(param.numel() for param in QuatSO4v2ForCausalLM(cfg).parameters())
            diff = abs(p - hybrid_p)
            if diff < best_diff:
                best_diff, best_dff, best_p = diff, dff, p
        out[mode] = {
            "intermediate_size": best_dff,
            "params": best_p,
            "rel_diff_pct": round(100.0 * abs(best_p - hybrid_p) / hybrid_p, 4),
        }
    return out


def verify_all_kernels(device: str = "cuda") -> Dict[str, Any]:
    ext = qcuda.load()
    torch.manual_seed(42)
    res: Dict[str, Any] = {}

    # 1. Fused SO(4) ZOH scan forward + exact analytical backward parity (fp32)
    B, T, K = 2, 129, 32
    proj_ref = torch.randn(B, T, K, 16, device=device, dtype=torch.float32, requires_grad=True)
    h0_ref = torch.randn(B, K, 4, device=device, dtype=torch.float32, requires_grad=True)
    proj_cu = proj_ref.detach().clone().requires_grad_(True)
    h0_cu = h0_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(B, T, K, 4, device=device, dtype=torch.float32)

    for zoh in (True, False):
        for use_wg in (True, False):
            proj_ref.grad = h0_ref.grad = proj_cu.grad = h0_cu.grad = None
            wL = proj_ref[..., 0:3]
            wR = proj_ref[..., 3:6]
            b = proj_ref[..., 6:10]
            lam = torch.sigmoid(proj_ref[..., 10])
            wg = torch.sigmoid(proj_ref[..., 11]) if use_wg else torch.ones_like(lam)
            gate = proj_ref[..., 12:16]
            if zoh:
                dt = (1.0 - lam).unsqueeze(-1)
                wL_e, wR_e = dt * wL, dt * wR
                sz = torch.sqrt(torch.clamp(1.0 - lam * lam, min=1e-6))
            else:
                wL_e, wR_e, sz = wL, wR, torch.ones_like(lam)
            b_eff = (wg * sz).unsqueeze(-1) * b
            h_ref = so4_scan_torch_parallel(qexp_torch(wL_e), qexp_torch(wR_e), lam, b_eff, h0_ref)
            y_ref = h_ref * F.silu(gate)
            y_ref.backward(grad_out)

            y_cu, h_last_cu = _SO4ZOHFusedScanCUDAFn.apply(proj_cu, h0_cu, zoh, use_wg)
            y_cu.backward(grad_out)

            tag = f"zoh{int(zoh)}_wg{int(use_wg)}"
            fwd_err = float((y_ref - y_cu).abs().max().item())
            hl_err = float((h_ref[:, -1] - h_last_cu).abs().max().item())
            dp_err = float((proj_ref.grad - proj_cu.grad).abs().max().item())
            dh0_err = float((h0_ref.grad - h0_cu.grad).abs().max().item())
            res[f"so4_zoh_scan_{tag}"] = {
                "fwd_max_err": fwd_err,
                "h_last_max_err": hl_err,
                "dproj_max_err": dp_err,
                "dh0_max_err": dh0_err,
            }
            assert fwd_err < 1e-5 and hl_err < 1e-5 and dp_err < 5e-5 and dh0_err < 5e-5, res[f"so4_zoh_scan_{tag}"]

    # 2. Single-launch T=1 so4_zoh_step_fwd parity vs pure-PyTorch reference
    with torch.no_grad():
        proj1 = torch.randn(4, 64, 16, device=device, dtype=torch.float32)
        h_init = torch.randn(4, 64, 4, device=device, dtype=torch.float32)
        h_cu = h_init.clone()
        y_cu = ext.so4_zoh_step_fwd(proj1, h_cu, True, True).view(4, 64, 4)
        lam = torch.sigmoid(proj1[..., 10])
        wg = torch.sigmoid(proj1[..., 11])
        dt = (1.0 - lam).unsqueeze(-1)
        qL = qexp_torch(dt * proj1[..., 0:3])
        qR = qexp_torch(dt * proj1[..., 3:6])
        b_eff = (wg * torch.sqrt(torch.clamp(1.0 - lam * lam, min=1e-6))).unsqueeze(-1) * proj1[..., 6:10]
        h_ref = lam.unsqueeze(-1) * so4_act(qL, h_init, qR) + b_eff
        y_ref = h_ref * F.silu(proj1[..., 12:16])
        res["so4_zoh_step_fwd"] = {
            "out_max_err": float((y_cu - y_ref).abs().max().item()),
            "state_max_err": float((h_cu - h_ref).abs().max().item()),
        }
        assert res["so4_zoh_step_fwd"]["out_max_err"] < 1e-5

    # 3. Single-launch T=1 cptp_zoh_step_fwd parity + physicality
    with torch.no_grad():
        cproj = torch.randn(4, 64, 11, device=device, dtype=torch.float32)
        r_init = torch.zeros(4, 64, 4, device=device, dtype=torch.float32)
        r_init[..., 3] = 1.0
        r_cu = r_init.clone()
        y_cu = ext.cptp_zoh_step_fwd(cproj, r_cu, True).view(4, 64, 3)

        p_coh = F.softmax(cproj[..., 3:7], dim=-1)[..., 0]
        gamma = torch.sigmoid(cproj[..., 7])
        lam = (1.0 - gamma) * p_coh
        q = qexp_torch((1.0 - lam).unsqueeze(-1) * cproj[..., 0:3])
        d_raw = cproj[..., 8:11]
        d_norm = torch.sqrt((d_raw * d_raw).sum(dim=-1, keepdim=True) + 1e-8)
        drift = gamma.unsqueeze(-1) * (d_raw / torch.clamp(d_norm, min=1.0))
        b = torch.cat([torch.zeros_like(drift[..., :1]), drift], dim=-1)
        r_ref = lam.unsqueeze(-1) * so4_act(q, r_init, q) + b
        res["cptp_zoh_step_fwd"] = {
            "out_max_err": float((y_cu - r_ref[..., 1:]).abs().max().item()),
            "max_bloch_norm": float(r_cu[..., 1:].norm(dim=-1).max().item()),
            "max_scalar_leak": float(r_cu[..., 0].abs().max().item()),
        }
        assert res["cptp_zoh_step_fwd"]["out_max_err"] < 1e-5
        assert res["cptp_zoh_step_fwd"]["max_bloch_norm"] <= 1.0 + 1e-6
        assert res["cptp_zoh_step_fwd"]["max_scalar_leak"] == 0.0

    # 4. CausalDepthwiseConv1d step parity vs full-sequence F.conv1d
    with torch.no_grad():
        conv = CausalDepthwiseConv1d(128, kernel_size=4, use_cuda=True).to(device).eval()
        x = torch.randn(3, 16, 128, device=device, dtype=torch.float32)
        y_full, st_full = conv(x, return_state=True)
        st = None
        ys = []
        for t in range(16):
            yt, st = conv(x[:, t : t + 1, :], prev_state=st, return_state=True)
            ys.append(yt)
        y_step = torch.cat(ys, dim=1)
        res["causal_conv1d_step_fwd"] = {
            "out_max_err": float((y_full - y_step).abs().max().item()),
            "state_max_err": float((st_full - st).abs().max().item()),
        }
        assert res["causal_conv1d_step_fwd"]["out_max_err"] < 1e-5

    # 5. Matchgate algebraic inference folding parity
    with torch.no_grad():
        ffn = SwiGLUFFNv2(256, 768, use_matchgate=True, n_givens=4).to(device).eval()
        x = torch.randn(4, 17, 256, device=device, dtype=torch.float32)
        y_unfolded = ffn(x)
        ffn.fold_matchgate()
        y_folded = ffn(x)
        fold_err = float((y_unfolded - y_folded).abs().max().item())
        res["matchgate_inference_folding_err"] = fold_err
        assert fold_err < 1e-5, fold_err

    # 6. Distributed multi-GPU quaternion statevector kernel parity (emulating 2 GPUs locally!)
    with torch.no_grad():
        n = 12
        psi_full = torch.randn(1 << n, 2, device=device, dtype=torch.float64)
        psi_full = psi_full / psi_full.norm()
        psi_ref = psi_full.clone()

        # Apply 1Q gate on qubit 0 (MSB / global bit!) + CZ(0, 5) + RZZ(0, 7, 0.73)
        q_raw = torch.randn(4, dtype=torch.float64)
        q_raw = q_raw / q_raw.norm()
        uw, ux, uy, uz = [float(v) for v in q_raw]
        ext.quat_1q(psi_ref, n, 0, 0, uw, ux, uy, uz, 0.31)
        ext.quat_cphase(psi_ref, n, 0, 5, math.pi, True)
        ext.quat_2q_rzz_fused(psi_ref, n, 0, 7, 1, 0, 0, 0, 1, 0, 0, 0, False, False, 0.73)

        # Emulate 2 shards: rank 0 = top half (bit0=0), rank 1 = bottom half (bit0=1)
        half = 1 << (n - 1)
        s0 = psi_full[:half].clone()
        s1 = psi_full[half:].clone()
        r0_from_1 = s1.clone()
        r1_from_0 = s0.clone()
        ext.quat_1q_dist_half(s0, r0_from_1, uw, ux, uy, uz, 0.31, False)
        ext.quat_1q_dist_half(s1, r1_from_0, uw, ux, uy, uz, 0.31, True)
        # Cross-GPU CZ(0, 5): local target = 5 - 1 = 4; only rank 1 (bit0=1) gets phase -1 on local bit 4 == 1!
        ext.quat_diag_1q_phase(s1, n - 1, 4, 1.0, 0.0, -1.0, 0.0)
        # Cross-GPU RZZ(0, 7, 0.73): local target = 7 - 1 = 6;
        # rank 0 (bit0=0): local 0 -> exp(-i t/2), local 1 -> exp(+i t/2)
        # rank 1 (bit0=1): local 0 -> exp(+i t/2), local 1 -> exp(-i t/2)
        ch, sh = math.cos(0.5 * 0.73), math.sin(0.5 * 0.73)
        ext.quat_diag_1q_phase(s0, n - 1, 6, ch, -sh, ch, sh)
        ext.quat_diag_1q_phase(s1, n - 1, 6, ch, sh, ch, -sh)

        psi_dist = torch.cat([s0, s1], dim=0)
        dist_err = float((psi_ref - psi_dist).abs().max().item())
        dist_norm_err = abs(float(psi_dist.norm().item()) ** 2 - 1.0)
        res["dist_qsv_kernels_fp64"] = {"max_amp_err": dist_err, "norm_err": dist_norm_err}
        assert dist_err < 1e-13 and dist_norm_err < 1e-13, res["dist_qsv_kernels_fp64"]

    # 7. Full QuatSO4v2ForCausalLM causality + dynamic cache + CUDA Graph Decoder parity
    cfg = QuatSO4v2Config(
        vocab_size=512, hidden_size=256, intermediate_size=768,
        num_hidden_layers=4, num_attention_heads=4, n_quat_channels=64,
        n_cptp_qubits=32, n_matchgate_givens=4, conv_kernel_size=4,
        use_write_gate=True, qk_norm=True, arch_mode="hybrid",
    )
    model = QuatSO4v2ForCausalLM(cfg).to(device).eval()
    with torch.no_grad():
        x1 = torch.randint(4, 512, (2, 32), device=device)
        x2 = x1.clone()
        x2[:, 16:] = torch.randint(4, 512, (2, 16), device=device)
        l1 = model(input_ids=x1, use_cache=False).logits
        l2 = model(input_ids=x2, use_cache=False).logits
        causal_leak = float((l1[:, :16] - l2[:, :16]).abs().max().item())

        # Dynamic cache vs full forward
        xp = torch.randint(4, 512, (1, 24), device=device)
        full_l = model(input_ids=xp, use_cache=False).logits
        pref = model(input_ids=xp[:, :16], use_cache=True)
        cache = pref.past_key_values
        dyn_steps = []
        for t in range(16, 24):
            o = model(input_ids=xp[:, t : t + 1], past_key_values=cache, use_cache=True)
            cache = o.past_key_values
            dyn_steps.append(o.logits)
        dyn_cat = torch.cat(dyn_steps, dim=1)
        dyn_err = float((full_l[:, 16:] - dyn_cat).abs().max().item())

        # Static CUDA-Graph Decoder parity (fp32 for strict precision test!)
        gdec = QuatSO4GraphDecoder(model, batch_size=1, max_cache_len=64, dtype=torch.float32)
        _ = gdec.prefill(xp[:, :16])
        g_steps = []
        for t in range(16, 24):
            g_steps.append(gdec.step(xp[:, t : t + 1]).unsqueeze(1).clone())
        g_cat = torch.cat(g_steps, dim=1)
        graph_err = float((full_l[:, 16:] - g_cat).abs().max().item())
        cptp_stats = model.get_cptp_stats()

    # MuonAdamW optimizer smoke test (outside torch.no_grad!)
    model.unfold_matchgate()
    model.train()
    opt = build_muon_adamw(model, adam_lr=1e-3, muon_lr_mult=5.0)
    loss0 = float(model(input_ids=xp, labels=xp, use_cache=False).loss.item())
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=xp, labels=xp, use_cache=False).loss
        loss.backward()
        opt.step()
    loss1 = float(model(input_ids=xp, labels=xp, use_cache=False).loss.item())

    res["full_model_v2_integrity"] = {
        "causal_leak": causal_leak,
        "dynamic_cache_max_err": dyn_err,
        "cuda_graph_decoder_max_err": graph_err,
        "cptp_stats": cptp_stats,
        "muon_smoke_loss_drop": round(loss0 - loss1, 4),
    }
    assert causal_leak == 0.0 and dyn_err < 1e-4 and graph_err < 1e-4 and loss1 < loss0, res["full_model_v2_integrity"]

    return res


@torch.no_grad()
def bench_eager_decode(model, prompt_len: int, gen_tokens: int, batch_size: int = 1, device: str = "cuda") -> Dict[str, Any]:
    model.eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    inp = torch.randint(4, 32000, (batch_size, prompt_len), device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=inp, use_cache=True)
        cache = out.past_key_values
        tok = out.logits[:, -1:, :].argmax(dim=-1)
        # Warmup 4 steps
        for _ in range(4):
            out = model(input_ids=tok, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            tok = out.logits[:, -1:, :].argmax(dim=-1)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(gen_tokens):
            out = model(input_ids=tok, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            tok = out.logits[:, -1:, :].argmax(dim=-1)
    torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    return {
        "decode_tok_s": round((batch_size * gen_tokens) / max(dt, 1e-6), 1),
        "ms_per_step": round(1000.0 * dt / gen_tokens, 3),
        "peak_vram_mb": round(peak_mb, 1),
    }


@torch.no_grad()
def bench_graph_decode(model: QuatSO4v2ForCausalLM, prompt_len: int, gen_tokens: int, batch_size: int = 1, device: str = "cuda") -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    max_len = prompt_len + gen_tokens + 16
    dec = QuatSO4GraphDecoder(model, batch_size=batch_size, max_cache_len=max_len, dtype=torch.bfloat16)
    inp = torch.randint(4, 32000, (batch_size, prompt_len), device=device)
    logits = dec.prefill(inp)
    tok = logits.argmax(dim=-1, keepdim=True)
    # Warmup 4 replays
    for _ in range(4):
        logits = dec.step(tok)
        tok = logits.argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(gen_tokens):
        logits = dec.step(tok)
        tok = logits.argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    return {
        "decode_tok_s": round((batch_size * gen_tokens) / max(dt, 1e-6), 1),
        "ms_per_step": round(1000.0 * dt / gen_tokens, 3),
        "peak_vram_mb": round(peak_mb, 1),
    }


def main() -> None:
    device = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}", flush=True)

    print("\n[1/3] Verifying exact matched parameter counts (125M & 355M)...", flush=True)
    match_125m = find_matched_ffn_sizes(768, 12, 12, 192, 96)
    match_355m = find_matched_ffn_sizes(1024, 24, 16, 256, 128)
    print("  125M matched:", json.dumps(match_125m), flush=True)
    print("  355M matched:", json.dumps(match_355m), flush=True)

    print("\n[2/3] Running exhaustive qcuda v2 fwd+bwd+graph+dist parity tests...", flush=True)
    parity = verify_all_kernels(device)
    print("  ALL KERNEL & MODEL PARITY TESTS PASSED!", flush=True)
    print(json.dumps(parity, indent=2), flush=True)

    print("\n[3/3] Running Head-to-Head Decode Speed Shootout on RTX 4070 Ti SUPER...", flush=True)
    shootout: Dict[str, Any] = {}

    # A. Direct Phase-V (125M) vs Phase-VI (125M) B=1 & B=16 & Long-Context Shootout
    m_v1 = QuatSO4ForCausalLM(QuatSO4Config(arch_mode="hybrid")).to(device=device, dtype=torch.bfloat16).eval()
    shootout["125M_v1_hybrid_eager_B1_T512"] = bench_eager_decode(m_v1, 512, 48, batch_size=1)
    shootout["125M_v1_hybrid_eager_B1_T4096"] = bench_eager_decode(m_v1, 4096, 48, batch_size=1)
    del m_v1
    torch.cuda.empty_cache()

    for mode in ("hybrid", "pure_so4", "rope_baseline"):
        dff = match_125m[mode]["intermediate_size"]
        cfg = QuatSO4v2Config(
            hidden_size=768, intermediate_size=dff, num_hidden_layers=12, num_attention_heads=12,
            n_quat_channels=192, n_cptp_qubits=96, arch_mode=mode,
        )
        m = QuatSO4v2ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
        m.fold_matchgate_for_inference()
        shootout[f"125M_v2_{mode}_eager_B1_T512"] = bench_eager_decode(m, 512, 48, batch_size=1)
        shootout[f"125M_v2_{mode}_graph_B1_T512"] = bench_graph_decode(m, 512, 64, batch_size=1)
        shootout[f"125M_v2_{mode}_graph_B1_T4096"] = bench_graph_decode(m, 4096, 64, batch_size=1)
        shootout[f"125M_v2_{mode}_graph_B16_T4096"] = bench_graph_decode(m, 4096, 32, batch_size=16)
        del m
        torch.cuda.empty_cache()

    # B. Flagship 355M (L=24, d=1024) B=1 & B=8 CUDA-Graph Decode Shootout (T=512, T=4096, T=8192)
    for mode in ("hybrid", "pure_so4", "rope_baseline"):
        dff = match_355m[mode]["intermediate_size"]
        cfg = QuatSO4v2Config(
            hidden_size=1024, intermediate_size=dff, num_hidden_layers=24, num_attention_heads=16,
            n_quat_channels=256, n_cptp_qubits=128, arch_mode=mode,
        )
        m = QuatSO4v2ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
        m.fold_matchgate_for_inference()
        shootout[f"355M_v2_{mode}_eager_B1_T512"] = bench_eager_decode(m, 512, 32, batch_size=1)
        shootout[f"355M_v2_{mode}_graph_B1_T512"] = bench_graph_decode(m, 512, 64, batch_size=1)
        shootout[f"355M_v2_{mode}_graph_B1_T4096"] = bench_graph_decode(m, 4096, 64, batch_size=1)
        shootout[f"355M_v2_{mode}_graph_B1_T8192"] = bench_graph_decode(m, 8192, 48, batch_size=1)
        shootout[f"355M_v2_{mode}_graph_B8_T4096"] = bench_graph_decode(m, 4096, 32, batch_size=8)
        del m
        torch.cuda.empty_cache()

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "pytorch": torch.__version__,
        "matched_params_125m": match_125m,
        "matched_params_355m": match_355m,
        "kernel_parity": parity,
        "decode_shootout": shootout,
    }
    out_path = ROOT / "results" / "q18_local_decode_fusion.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)
    for k, v in shootout.items():
        print(f"  {k:38s}: {v['decode_tok_s']:7.1f} tok/s | {v['ms_per_step']:6.3f} ms/step | {v['peak_vram_mb']:7.1f} MB", flush=True)


if __name__ == "__main__":
    main()
