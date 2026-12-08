"""Self-Contained Hugging Face Model Implementation for QuatSO4-v2 Phase-VI Models (350M+ Scale).

Native Lean-4-Certified Quantum-Coupled Neural Architecture solving all Phase-V limitations:
  1. QuatSO4v2ScanLayer:
     - Short causal depthwise Conv1d (k=4) + SiLU residual with O(1) shift-register state
     - Single Tensor-Core-aligned fused `in_proj` GEMM (16*K)
     - Gated-DeltaNet-2 inspired decoupled erase/write gate w_t in (0, 1) preserving ZOH energy bound
     - Fused qcuda v2 CUDA kernels: `so4_zoh_prep_fwd/bwd` + `so4_scan_fwd/bwd` + `gated_mul_fwd/bwd`
       for training/prefill, and single-launch `so4_zoh_step_fwd` for T=1 inference (zero alloc, bf16 I/O, fp32 S^3 math)
  2. MatchgateSwiGLUFFNv2:
     - Exact Cl(2d) Matchgate SO(d) brick-wall Givens mixers (M^T M = I) + fused w_gate_up
     - Zero-axiom Lean-4-certified algebraic Matchgate inference folding (`fold_matchgate_for_inference`)
       eliminating 100% of inference Matchgate kernel launches with exact mathematical parity
  3. CPTPv2QuantumChannelLayer:
     - Single fused `in_proj` GEMM (11*K) + single-launch fused `cptp_zoh_step_fwd` CUDA kernel
     - Guaranteed Completely Positive & Trace-Preserving (||r_t|| <= 1, scalar leak = 0)
  4. CausalRoPEAttentionV2:
     - Optional per-head QK-Norm + precomputed RoPE cos/sin tables + StaticCache CUDA-Graph support
  5. QuatSO4GraphDecoder:
     - Static CUDA-Graph single-token & batched decoder (1 `graph.replay()` per token across all layers)
  6. Subspace-Orthogonal Modular Q-EvoEngine v2:
     - Per-stage modular so(4) + output-tangent adapters with exact null-space projection
       P_perp = I - U_core U_core^T + verified replay + anchor-ceiling & execution-verifier gating.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

try:
    from .configuration_quat_so4_v2 import QuatSO4v2Config
except ImportError:
    from configuration_quat_so4_v2 import QuatSO4v2Config


# ---------------------------------------------------------------------------
# Optional fused sm_80/sm_89 CUDA acceleration (`qcuda` v3), with exact PyTorch fallback
# ---------------------------------------------------------------------------

_QCUDA_MOD = None
_QCUDA_CHECKED = False


def reset_qcuda_cache() -> None:
    global _QCUDA_MOD, _QCUDA_CHECKED
    _QCUDA_MOD = None
    _QCUDA_CHECKED = False


def _get_qcuda():
    global _QCUDA_MOD, _QCUDA_CHECKED
    if not _QCUDA_CHECKED:
        _QCUDA_CHECKED = True
        try:
            import qcuda  # type: ignore

            if hasattr(qcuda, "available") and qcuda.available():
                ext = qcuda.load()
                if hasattr(ext, "so4_zoh_step_fwd"):
                    _QCUDA_MOD = qcuda
        except Exception:
            _QCUDA_MOD = None
    return _QCUDA_MOD


def qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton quaternion product on last dimension (..., 4)."""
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
    """Quaternion conjugate (w, -x, -y, -z)."""
    aw, ax, ay, az = a.unbind(-1)
    return torch.stack([aw, -ax, -ay, -az], dim=-1)


def so4_act(qL: torch.Tensor, h: torch.Tensor, qR: torch.Tensor) -> torch.Tensor:
    """Two-sided SO(4) = (S^3 x S^3)/Z_2 action: qL * h * conj(qR)."""
    return qmul(qmul(qL, h), qconj(qR))


def qexp_torch(w: torch.Tensor) -> torch.Tensor:
    """Taylor-stabilized SU(2) Lie exponential R^3 -> S^3 in pure PyTorch."""
    n2 = (w * w).sum(dim=-1, keepdim=True)
    small = n2 < 1e-4
    n_safe = torch.sqrt(torch.where(small, torch.ones_like(n2), n2))
    cw = torch.where(small, 1.0 - 0.5 * n2 + (1.0 / 24.0) * n2 * n2, torch.cos(n_safe))
    s = torch.where(small, 1.0 - (1.0 / 6.0) * n2 + (1.0 / 120.0) * n2 * n2, torch.sin(n_safe) / n_safe)
    return torch.cat([cw, s * w], dim=-1)


def so4_scan_torch_parallel(
    qL: torch.Tensor,
    qR: torch.Tensor,
    lam: torch.Tensor,
    b: torch.Tensor,
    h0: torch.Tensor,
) -> torch.Tensor:
    """Exact O(log T) Hillis-Steele associative parallel scan in PyTorch."""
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


class _QExpCUDAFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w: torch.Tensor) -> torch.Tensor:
        ext = _get_qcuda().load()
        ctx.save_for_backward(w)
        return ext.qexp_fwd(w)

    @staticmethod
    def backward(ctx, gq: torch.Tensor) -> torch.Tensor:
        (w,) = ctx.saved_tensors
        ext = _get_qcuda().load()
        return ext.qexp_bwd(gq, w)


def qexp(w: torch.Tensor, use_cuda: bool = True) -> torch.Tensor:
    if use_cuda and w.is_cuda and w.dtype in (torch.float32, torch.float64) and _get_qcuda() is not None:
        return _QExpCUDAFn.apply(w.contiguous())
    return qexp_torch(w)


class _SO4ScanCUDAFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qL: torch.Tensor, qR: torch.Tensor, lam: torch.Tensor, b: torch.Tensor, h0: torch.Tensor):
        ext = _get_qcuda().load()
        h = ext.so4_scan_fwd(qL, qR, lam, b, h0)
        ctx.save_for_backward(qL, qR, lam, h, h0)
        return h

    @staticmethod
    def backward(ctx, gh: torch.Tensor):
        qL, qR, lam, h, h0 = ctx.saved_tensors
        ext = _get_qcuda().load()
        dqL, dqR, dlam, db, dh0 = ext.so4_scan_bwd(qL, qR, lam, h, h0, gh.contiguous())
        return dqL, dqR, dlam, db, dh0


def so4_scan(
    qL: torch.Tensor,
    qR: torch.Tensor,
    lam: torch.Tensor,
    b: torch.Tensor,
    h0: torch.Tensor,
    use_cuda: bool = True,
) -> torch.Tensor:
    if use_cuda and qL.is_cuda and qL.dtype in (torch.float32, torch.float64) and _get_qcuda() is not None:
        return _SO4ScanCUDAFn.apply(
            qL.contiguous(), qR.contiguous(), lam.contiguous(), b.contiguous(), h0.contiguous()
        )
    return so4_scan_torch_parallel(qL, qR, lam, b, h0)


class _SO4ZOHFusedScanCUDAFn(torch.autograd.Function):
    """Fused (ZOH + write-gate + qexp) -> SO(4) parallel scan -> gated SiLU multiply (exact fwd+bwd)."""

    @staticmethod
    def forward(
        ctx,
        proj: torch.Tensor,
        h0: torch.Tensor,
        zoh: bool,
        use_write_gate: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ext = _get_qcuda().load()
        proj_c = proj.contiguous()
        h0_c = h0.float().contiguous()
        qL, qR, lam, b_eff = ext.so4_zoh_prep_fwd(proj_c, zoh, use_write_gate)
        h = ext.so4_scan_fwd(qL, qR, lam, b_eff, h0_c)
        y = ext.gated_mul_fwd(h, proj_c)
        h_last = h[:, -1, :, :].detach()
        ctx.save_for_backward(proj_c, qL, qR, lam, h, h0_c)
        ctx.zoh = zoh
        ctx.use_write_gate = use_write_gate
        ctx.mark_non_differentiable(h_last)
        return y, h_last

    @staticmethod
    def backward(ctx, dy: torch.Tensor, _dh_last: Optional[torch.Tensor]):
        proj_c, qL, qR, lam, h, h0_c = ctx.saved_tensors
        ext = _get_qcuda().load()
        gh, dgate = ext.gated_mul_bwd(dy.contiguous(), h, proj_c)
        dqL, dqR, dlam, db_eff, dh0 = ext.so4_scan_bwd(qL, qR, lam, h, h0_c, gh)
        dproj = ext.so4_zoh_prep_bwd(
            dqL, dqR, dlam, db_eff, dgate, proj_c, ctx.zoh, ctx.use_write_gate
        )
        return dproj, dh0, None, None


# ---------------------------------------------------------------------------
# Dynamic & Static (CUDA-Graph) Hybrid O(1) Recurrent + Sparse-KV Caches
# ---------------------------------------------------------------------------

class QuatSO4v2Cache:
    """Dynamic cache holding O(1) SO(4), CPTP, Conv1d states and sparse KV pairs for HF generate()."""

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.so4_states: List[Optional[torch.Tensor]] = [None] * num_layers
        self.cptp_states: List[Optional[torch.Tensor]] = [None] * num_layers
        self.conv_states: List[Optional[torch.Tensor]] = [None] * num_layers
        self.kv_cache: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * num_layers
        self.seen_tokens: int = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.seen_tokens

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        for i in range(self.num_layers):
            if self.so4_states[i] is not None:
                self.so4_states[i] = self.so4_states[i].index_select(0, beam_idx.to(self.so4_states[i].device))
            if self.cptp_states[i] is not None:
                self.cptp_states[i] = self.cptp_states[i].index_select(0, beam_idx.to(self.cptp_states[i].device))
            if self.conv_states[i] is not None:
                self.conv_states[i] = self.conv_states[i].index_select(0, beam_idx.to(self.conv_states[i].device))
            if self.kv_cache[i] is not None:
                k, v = self.kv_cache[i]
                bi = beam_idx.to(k.device)
                self.kv_cache[i] = (k.index_select(0, bi), v.index_select(0, bi))

    def clone(self) -> "QuatSO4v2Cache":
        c = QuatSO4v2Cache(self.num_layers)
        c.seen_tokens = self.seen_tokens
        c.so4_states = [None if s is None else s.clone() for s in self.so4_states]
        c.cptp_states = [None if s is None else s.clone() for s in self.cptp_states]
        c.conv_states = [None if s is None else s.clone() for s in self.conv_states]
        c.kv_cache = [None if kv is None else (kv[0].clone(), kv[1].clone()) for kv in self.kv_cache]
        return c


class StaticQuatSO4v2Cache:
    """Fixed-address GPU cache enabling zero-allocation single-replay CUDA Graph decoding."""

    is_static_cache: bool = True

    def __init__(
        self,
        config: QuatSO4v2Config,
        batch_size: int,
        max_cache_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.num_layers = config.num_hidden_layers
        self.batch_size = batch_size
        self.max_cache_len = max_cache_len
        self.device = device
        self.dtype = dtype

        self.so4_states: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.cptp_states: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.conv_states: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.kv_cache: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * self.num_layers

        d_head = config.hidden_size // config.num_attention_heads
        for i in range(self.num_layers):
            if i in config.attn_layers:
                k_buf = torch.zeros((batch_size, config.num_attention_heads, max_cache_len, d_head), device=device, dtype=dtype)
                v_buf = torch.zeros((batch_size, config.num_attention_heads, max_cache_len, d_head), device=device, dtype=dtype)
                self.kv_cache[i] = (k_buf, v_buf)
            else:
                st = torch.zeros((batch_size, config.n_quat_channels, 4), device=device, dtype=torch.float32)
                st[..., 0] = 1.0
                self.so4_states[i] = st
                if config.conv_kernel_size > 1:
                    self.conv_states[i] = torch.zeros(
                        (batch_size, config.hidden_size, config.conv_kernel_size - 1), device=device, dtype=dtype
                    )
            if i in config.cptp_layers:
                rt = torch.zeros((batch_size, config.n_cptp_qubits, 4), device=device, dtype=torch.float32)
                rt[..., 3] = 1.0
                self.cptp_states[i] = rt

        self.cache_pos = torch.zeros((1,), device=device, dtype=torch.long)
        self.pos_arange = torch.arange(max_cache_len, device=device, dtype=torch.long)
        self.attn_mask = torch.zeros((1, 1, 1, max_cache_len), device=device, dtype=torch.bool)
        self.seen_tokens: int = 0

    def reset_from_dynamic(self, dyn: QuatSO4v2Cache, model: "QuatSO4v2ForCausalLM") -> None:
        """Populate static buffers cleanly from a prefill QuatSO4v2Cache."""
        pos = dyn.seen_tokens
        if pos >= self.max_cache_len:
            raise ValueError(f"Prefill length {pos} >= max_cache_len {self.max_cache_len}")
        for i in range(self.num_layers):
            if self.so4_states[i] is not None:
                if dyn.so4_states[i] is not None:
                    self.so4_states[i].copy_(dyn.so4_states[i].float())
                else:
                    self.so4_states[i].copy_(model.model.layers[i].mixer.h0.float().expand(self.batch_size, -1, -1))
            if self.conv_states[i] is not None:
                if dyn.conv_states[i] is not None:
                    self.conv_states[i].copy_(dyn.conv_states[i].to(self.dtype))
                else:
                    self.conv_states[i].zero_()
            if self.cptp_states[i] is not None:
                if dyn.cptp_states[i] is not None:
                    self.cptp_states[i].copy_(dyn.cptp_states[i].float())
                else:
                    self.cptp_states[i].zero_()
                    self.cptp_states[i][..., 3] = 1.0
            if self.kv_cache[i] is not None and dyn.kv_cache[i] is not None:
                k_buf, v_buf = self.kv_cache[i]
                k_buf.zero_()
                v_buf.zero_()
                kd, vd = dyn.kv_cache[i]
                k_buf[:, :, : kd.size(2), :].copy_(kd.to(self.dtype))
                v_buf[:, :, : vd.size(2), :].copy_(vd.to(self.dtype))
        self.cache_pos.fill_(pos)
        self.attn_mask.copy_((self.pos_arange <= pos).view(1, 1, 1, self.max_cache_len))
        self.seen_tokens = pos

    def snapshot(self) -> Dict[str, Any]:
        return {
            "so4": [None if s is None else s.clone() for s in self.so4_states],
            "cptp": [None if s is None else s.clone() for s in self.cptp_states],
            "conv": [None if s is None else s.clone() for s in self.conv_states],
            "kv": [None if kv is None else (kv[0].clone(), kv[1].clone()) for kv in self.kv_cache],
            "cache_pos": self.cache_pos.clone(),
            "attn_mask": self.attn_mask.clone(),
            "seen_tokens": self.seen_tokens,
        }

    def restore(self, snap: Dict[str, Any]) -> None:
        for i in range(self.num_layers):
            if self.so4_states[i] is not None and snap["so4"][i] is not None:
                self.so4_states[i].copy_(snap["so4"][i])
            if self.cptp_states[i] is not None and snap["cptp"][i] is not None:
                self.cptp_states[i].copy_(snap["cptp"][i])
            if self.conv_states[i] is not None and snap["conv"][i] is not None:
                self.conv_states[i].copy_(snap["conv"][i])
            if self.kv_cache[i] is not None and snap["kv"][i] is not None:
                self.kv_cache[i][0].copy_(snap["kv"][i][0])
                self.kv_cache[i][1].copy_(snap["kv"][i][1])
        self.cache_pos.copy_(snap["cache_pos"])
        self.attn_mask.copy_(snap["attn_mask"])
        self.seen_tokens = snap["seen_tokens"]


# ---------------------------------------------------------------------------
# Core Building Blocks
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        norm = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(x.dtype)


class CausalDepthwiseConv1d(nn.Module):
    """Short causal depthwise Conv1d + SiLU residual with O(1) shift-register state."""

    def __init__(self, d_model: int, kernel_size: int = 4, use_cuda: bool = True):
        super().__init__()
        self.d_model = d_model
        self.kernel_size = kernel_size
        self.use_cuda = use_cuda
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model, bias=True)
        nn.init.normal_(self.conv.weight, 0.0, 0.02)
        nn.init.zeros_(self.conv.bias)

    def forward(
        self,
        x: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
        return_state: bool = False,
        in_place_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, D = x.shape
        k_m1 = self.kernel_size - 1
        if T == 1:
            if prev_state is None:
                st = torch.zeros((B, D, k_m1), device=x.device, dtype=x.dtype)
            elif in_place_state:
                st = prev_state
            else:
                st = prev_state.to(x.dtype).contiguous().clone()

            if (
                self.use_cuda
                and x.is_cuda
                and not self.training
                and not torch.is_grad_enabled()
                and _get_qcuda() is not None
            ):
                ext = _get_qcuda().load()
                dt_c = st.dtype
                w2d = self.conv.weight.squeeze(1).to(dt_c)
                b1d = self.conv.bias.to(dt_c) if self.conv.bias is not None else torch.empty(0, device=x.device, dtype=dt_c)
                out = ext.causal_conv1d_step_fwd(x[:, 0, :].to(dt_c), st, w2d, b1d, True)
                return out.to(x.dtype).unsqueeze(1), (st if return_state else None)

            xt = x.transpose(1, 2).to(st.dtype)  # (B, D, 1)
            cat_x = torch.cat([st, xt], dim=-1)  # (B, D, k)
            next_st = cat_x[:, :, 1:].detach().contiguous() if return_state else None
            if in_place_state and prev_state is not None and next_st is not None:
                prev_state.copy_(next_st)
                next_st = prev_state
            w = self.conv.weight.squeeze(1).unsqueeze(0).to(st.dtype)
            y = (cat_x * w).sum(dim=-1)
            if self.conv.bias is not None:
                y = y + self.conv.bias.to(st.dtype)
            return x + F.silu(y).to(x.dtype).unsqueeze(1), next_st

        xt = x.transpose(1, 2)  # (B, D, T)
        if prev_state is None:
            xt_pad = F.pad(xt, (k_m1, 0))
        else:
            xt_pad = torch.cat([prev_state.to(x.dtype), xt], dim=-1)
        y = F.conv1d(xt_pad, self.conv.weight.to(x.dtype), self.conv.bias.to(x.dtype) if self.conv.bias is not None else None, groups=self.d_model)
        next_st = xt_pad[:, :, -k_m1:].detach().contiguous() if return_state else None
        return x + F.silu(y.transpose(1, 2)), next_st


class SubspaceOrthogonalLieAdapter(nn.Module):
    """Modular rank-r so(4) tangent-space adapter with optional exact core-subspace null projection P_perp."""

    def __init__(self, d_model: int, n_channels: int, rank: int = 8, stage_name: str = "stage"):
        super().__init__()
        self.d_model = d_model
        self.n_channels = n_channels
        self.rank = rank
        self.stage_name = stage_name
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up_L = nn.Linear(rank, n_channels * 3, bias=False)
        self.up_R = nn.Linear(rank, n_channels * 3, bias=False)
        self.up_b = nn.Linear(rank, n_channels * 4, bias=False)
        nn.init.normal_(self.down.weight, 0.0, 1.0 / math.sqrt(max(d_model, 1)))
        nn.init.zeros_(self.up_L.weight)
        nn.init.zeros_(self.up_R.weight)
        nn.init.zeros_(self.up_b.weight)
        # Orthonormal basis U_core (d_model, k_core) of protected prior activations:
        # P_perp(x) = x - (x @ U_core) @ U_core^T satisfies P_perp(u) = 0 for all u in span(U_core)!
        self.register_buffer("u_core", torch.empty(d_model, 0))

    def set_core_basis(self, u_core: torch.Tensor) -> None:
        self.u_core = u_core.to(device=self.down.weight.device, dtype=self.down.weight.dtype).contiguous()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.u_core.numel() > 0:
            u = self.u_core.to(x.dtype)
            x_orth = x - (x @ u) @ u.t()
        else:
            x_orth = x
        z = F.silu(self.down(x_orth))
        return self.up_L(z), self.up_R(z), self.up_b(z)


class SubspaceOrthogonalOutputAdapter(nn.Module):
    """Modular low-rank output-tangent adapter with exact core-subspace null projection P_perp."""

    def __init__(self, d_model: int, rank: int = 16, stage_name: str = "stage"):
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.stage_name = stage_name
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.down.weight, 0.0, 1.0 / math.sqrt(max(d_model, 1)))
        nn.init.zeros_(self.up.weight)
        self.register_buffer("u_core", torch.empty(d_model, 0))

    def set_core_basis(self, u_core: torch.Tensor) -> None:
        self.u_core = u_core.to(device=self.down.weight.device, dtype=self.down.weight.dtype).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.u_core.numel() > 0:
            u = self.u_core.to(x.dtype)
            x_orth = x - (x @ u) @ u.t()
        else:
            x_orth = x
        return self.up(F.silu(self.down(x_orth)))


class QuatSO4v2ScanLayer(nn.Module):
    """Fused QuatSO4-v2 layer: causal Conv1d + 1-GEMM in_proj + decoupled erase/write gate + fused CUDA SO(4) scan."""

    def __init__(
        self,
        d_model: int,
        n_channels: int = 256,
        conv_kernel_size: int = 4,
        use_write_gate: bool = True,
        use_cuda: bool = True,
        resid_scale: float = 1.0,
        zoh_discretize: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_channels = n_channels
        self.conv_kernel_size = int(conv_kernel_size)
        self.use_write_gate = bool(use_write_gate)
        self.use_cuda = bool(use_cuda)
        self.zoh_discretize = bool(zoh_discretize)

        if self.conv_kernel_size > 1:
            self.conv = CausalDepthwiseConv1d(d_model, kernel_size=self.conv_kernel_size, use_cuda=use_cuda)
        else:
            self.conv = None

        # Single fused Tensor-Core-aligned GEMM: (K, 16) = [wL(3), wR(3), b(4), lam(1), w_write(1), gate(4)]
        self.in_proj = nn.Linear(d_model, n_channels * 16)
        with torch.no_grad():
            w = self.in_proj.weight.view(n_channels, 16, d_model)
            b = self.in_proj.bias.view(n_channels, 16)
            b.zero_()
            w[:, 0:6, :].normal_(0.0, 0.5 / math.sqrt(max(d_model, 1)))
            w[:, 6:10, :].normal_(0.0, 1.0 / math.sqrt(max(d_model, 1)))
            w[:, 10:12, :].zero_()
            w[:, 12:16, :].normal_(0.0, 1.0 / math.sqrt(max(d_model, 1)))
            if self.zoh_discretize:
                b[:, 10].copy_(torch.linspace(0.0, 3.8, n_channels, device=b.device))
            else:
                b[:, 10].copy_(torch.linspace(1.5, 4.5, n_channels, device=b.device))
            # Decoupled write gate bias (+1.7 => sigmoid ~ 0.845 open at init)
            b[:, 11].fill_(1.7)

        self.out_proj = nn.Linear(n_channels * 4, d_model)
        nn.init.normal_(self.out_proj.weight, 0.0, 0.02 * resid_scale)
        nn.init.zeros_(self.out_proj.bias)

        h0_init = torch.zeros(1, n_channels, 4)
        h0_init[..., 0] = 1.0
        self.h0 = nn.Parameter(h0_init)

        # Modular per-stage Q-EvoEngine v2 Lie adapters
        self.lie_adapters = nn.ModuleList()

    def forward(
        self,
        x: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
        prev_conv: Optional[torch.Tensor] = None,
        return_state: bool = False,
        in_place_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        B, T, _ = x.shape
        K = self.n_channels

        if self.conv is not None:
            x, next_conv = self.conv(x, prev_state=prev_conv, return_state=return_state, in_place_state=in_place_state)
        else:
            next_conv = None

        proj = self.in_proj(x).view(B, T, K, 16)

        if len(self.lie_adapters) > 0:
            dwL_tot = None
            dwR_tot = None
            db_tot = None
            for adapter in self.lie_adapters:
                dwL, dwR, db = adapter(x)
                dwL_tot = dwL if dwL_tot is None else (dwL_tot + dwL)
                dwR_tot = dwR if dwR_tot is None else (dwR_tot + dwR)
                db_tot = db if db_tot is None else (db_tot + db)
            delta = torch.zeros_like(proj)
            delta[..., 0:3] = dwL_tot.view(B, T, K, 3)
            delta[..., 3:6] = dwR_tot.view(B, T, K, 3)
            delta[..., 6:10] = db_tot.view(B, T, K, 4)
            proj = proj + delta

        # Ultra-fast 1-launch fused CUDA decode kernel (zero alloc, CUDA-Graph safe!)
        if (
            T == 1
            and self.use_cuda
            and x.is_cuda
            and not self.training
            and not torch.is_grad_enabled()
            and _get_qcuda() is not None
        ):
            ext = _get_qcuda().load()
            if prev_state is None:
                h_st = self.h0.float().expand(B, -1, -1).contiguous().clone()
            elif in_place_state:
                h_st = prev_state
            else:
                h_st = prev_state.float().contiguous().clone()
            y_flat = ext.so4_zoh_step_fwd(proj[:, 0, :, :], h_st, self.zoh_discretize, self.use_write_gate)
            return self.out_proj(y_flat).unsqueeze(1), (h_st if return_state else None), next_conv

        # Fused CUDA training / prefill scan path
        if self.use_cuda and x.is_cuda and _get_qcuda() is not None:
            init = self.h0.float().expand(B, -1, -1) if prev_state is None else prev_state.float()
            y, h_last = _SO4ZOHFusedScanCUDAFn.apply(proj, init, self.zoh_discretize, self.use_write_gate)
            next_state = h_last if return_state else None
            if in_place_state and prev_state is not None and next_state is not None:
                prev_state.copy_(next_state)
                next_state = prev_state
            return self.out_proj(y.reshape(B, T, K * 4)), next_state, next_conv

        # Exact pure-PyTorch fallback (identical math in fp32)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            pf = proj.float()
            wL = pf[..., 0:3]
            wR = pf[..., 3:6]
            b = pf[..., 6:10]
            lam = torch.sigmoid(pf[..., 10])
            wg = torch.sigmoid(pf[..., 11]) if self.use_write_gate else torch.ones_like(lam)
            gate = pf[..., 12:16]

            if self.zoh_discretize:
                dt_step = (1.0 - lam).unsqueeze(-1)
                wL = dt_step * wL
                wR = dt_step * wR
                sz = torch.sqrt(torch.clamp(1.0 - lam * lam, min=1e-6))
            else:
                sz = torch.ones_like(lam)

            b_eff = (wg * sz).unsqueeze(-1) * b
            qL = qexp_torch(wL)
            qR = qexp_torch(wR)
            init = self.h0.float().expand(B, -1, -1) if prev_state is None else prev_state.float()

            if T == 1:
                h = lam.unsqueeze(-1) * so4_act(qL, init.unsqueeze(1), qR) + b_eff
            else:
                h = so4_scan_torch_parallel(qL, qR, lam, b_eff, init)

            next_state = h[:, -1, :, :].detach() if return_state else None
            if in_place_state and prev_state is not None and next_state is not None:
                prev_state.copy_(next_state)
                next_state = prev_state
            y = (h * F.silu(gate)).to(x.dtype)

        return self.out_proj(y.reshape(B, T, K * 4)), next_state, next_conv


class CPTPv2QuantumChannelLayer(nn.Module):
    """Fused physical single-qubit Bloch-vector Kraus channel guaranteed CPTP (||r_t|| <= 1, scalar=0)."""

    def __init__(
        self,
        d_model: int,
        n_qubits: int = 128,
        use_cuda: bool = True,
        resid_scale: float = 1.0,
        zoh_discretize: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_qubits = n_qubits
        self.use_cuda = bool(use_cuda)
        self.zoh_discretize = bool(zoh_discretize)

        # Single fused GEMM: (K, 11) = [omega(3), kraus(4), damp(1), drive(3)]
        self.in_proj = nn.Linear(d_model, n_qubits * 11)
        with torch.no_grad():
            w = self.in_proj.weight.view(n_qubits, 11, d_model)
            b = self.in_proj.bias.view(n_qubits, 11)
            b.zero_()
            w[:, 0:3, :].normal_(0.0, 0.5 / math.sqrt(max(d_model, 1)))
            w[:, 3:8, :].zero_()
            w[:, 8:11, :].normal_(0.0, 1.0 / math.sqrt(max(d_model, 1)))
            b[:, 3].fill_(2.5)   # coherent Kraus branch dominant at init
            b[:, 7].fill_(-2.5)  # low amplitude damping at init

        self.out_proj = nn.Linear(n_qubits * 3, d_model)
        nn.init.normal_(self.out_proj.weight, 0.0, 0.02 * resid_scale)
        nn.init.zeros_(self.out_proj.bias)

        self.last_stats: Dict[str, float] = {"max_bloch_norm": 0.0, "max_scalar_leak": 0.0}

    def forward(
        self,
        x: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
        return_state: bool = False,
        in_place_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, _ = x.shape
        K = self.n_qubits
        proj = self.in_proj(x).view(B, T, K, 11)

        # Ultra-fast 1-launch fused CUDA decode step (zero alloc, CUDA-Graph safe!)
        if (
            T == 1
            and self.use_cuda
            and x.is_cuda
            and not self.training
            and not torch.is_grad_enabled()
            and _get_qcuda() is not None
        ):
            ext = _get_qcuda().load()
            if prev_state is None:
                r_st = torch.zeros((B, K, 4), device=x.device, dtype=torch.float32)
                r_st[..., 3] = 1.0
            elif in_place_state:
                r_st = prev_state
            else:
                r_st = prev_state.float().contiguous().clone()
            y_flat = ext.cptp_zoh_step_fwd(proj[:, 0, :, :], r_st, self.zoh_discretize)
            if not in_place_state and not torch.cuda.is_current_stream_capturing():
                self.last_stats = {
                    "max_bloch_norm": float(r_st[..., 1:].norm(dim=-1).max().item()),
                    "max_scalar_leak": float(r_st[..., 0].abs().max().item()),
                }
            return self.out_proj(y_flat).unsqueeze(1), (r_st if return_state else None)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            pf = proj.float()
            omega_raw = pf[..., 0:3]
            kraus_raw = pf[..., 3:7]
            damp_raw = pf[..., 7]
            drive_raw = pf[..., 8:11]

            p = F.softmax(kraus_raw, dim=-1)
            p_coh = p[..., 0]
            gamma = torch.sigmoid(damp_raw)
            lam = (1.0 - gamma) * p_coh
            w_raw = (1.0 - lam).unsqueeze(-1) * omega_raw if self.zoh_discretize else omega_raw
            q = qexp(w_raw, use_cuda=self.use_cuda)

            d_norm = torch.sqrt((drive_raw * drive_raw).sum(dim=-1, keepdim=True) + 1e-8)
            n_unit = drive_raw / torch.clamp(d_norm, min=1.0)
            drift = gamma.unsqueeze(-1) * n_unit

            b = torch.cat([torch.zeros_like(drift[..., :1]), drift], dim=-1)
            if prev_state is None:
                h0 = torch.zeros((B, K, 4), device=x.device, dtype=torch.float32)
                h0[..., 3] = 1.0
            else:
                h0 = prev_state.float()

            if T == 1:
                h = lam.unsqueeze(-1) * so4_act(q, h0.unsqueeze(1), q) + b
            else:
                h = so4_scan(q, q, lam, b, h0, use_cuda=self.use_cuda)

            bloch = h[..., 1:]
            next_state = h[:, -1, :, :].detach() if return_state else None
            if in_place_state and prev_state is not None and next_state is not None:
                prev_state.copy_(next_state)
                next_state = prev_state
            if not self.training and not in_place_state and (not x.is_cuda or not torch.cuda.is_current_stream_capturing()):
                with torch.no_grad():
                    self.last_stats = {
                        "max_bloch_norm": float(bloch.norm(dim=-1).max().item()),
                        "max_scalar_leak": float(h[..., 0].abs().max().item()),
                    }

        return self.out_proj(bloch.to(x.dtype).reshape(B, T, K * 3)), next_state


class MatchgateOrthogonalMixer(nn.Module):
    """Exact Cl(2d) free-fermion brick-wall Givens SO(d) orthogonal channel mixer (M^T M = I)."""

    def __init__(self, d_model: int, n_layers: int = 4):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("MatchgateOrthogonalMixer requires even d_model")
        self.d_model = d_model
        self.n_layers = n_layers
        self.thetas = nn.ParameterList()
        for l in range(n_layers):
            n_pairs = d_model // 2 if (l % 2 == 0) else (d_model // 2 - 1)
            p = nn.Parameter(torch.empty(n_pairs))
            nn.init.uniform_(p, -0.25, 0.25)
            self.thetas.append(p)

    def _apply_givens(self, y: torch.Tensor) -> torch.Tensor:
        for l, theta in enumerate(self.thetas):
            c = torch.cos(theta).to(y.dtype)
            s = torch.sin(theta).to(y.dtype)
            if l % 2 == 0:
                a = y[..., 0::2]
                b = y[..., 1::2]
                y = torch.stack([c * a - s * b, s * a + c * b], dim=-1).flatten(-2)
            else:
                first = y[..., :1]
                last = y[..., -1:]
                mid = y[..., 1:-1]
                a = mid[..., 0::2]
                b = mid[..., 1::2]
                y = torch.cat([first, torch.stack([c * a - s * b, s * a + c * b], dim=-1).flatten(-2), last], dim=-1)
        return y

    def materialize_matrix(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Exact SO(d) matrix M such that forward(x) == x @ M == F.linear(x, M.t())."""
        eye = torch.eye(self.d_model, device=device, dtype=torch.float32)
        return self._apply_givens(eye).to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_rows = x.numel() // self.d_model
        if n_rows > self.d_model:
            eye = torch.eye(self.d_model, device=x.device, dtype=x.dtype)
            mat = self._apply_givens(eye)
            return F.linear(x, mat.t())
        return self._apply_givens(x)


class SwiGLUFFNv2(nn.Module):
    """Fused-w_gate_up SwiGLU FFN with Cl(2d) Matchgate mixers & exact zero-overhead inference folding."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        use_matchgate: bool = True,
        n_givens: int = 4,
        resid_scale: float = 1.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.use_matchgate = use_matchgate
        if use_matchgate and n_givens > 0:
            self.mg_in = MatchgateOrthogonalMixer(d_model, n_layers=n_givens)
            self.mg_out = MatchgateOrthogonalMixer(d_model, n_layers=n_givens)
        else:
            self.mg_in = None
            self.mg_out = None

        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        nn.init.normal_(self.w_down.weight, 0.0, 0.02 * resid_scale)

        self._is_folded: bool = False
        self._folded_w_gu: Optional[torch.Tensor] = None
        self._folded_w_down: Optional[torch.Tensor] = None

    @torch.no_grad()
    def fold_matchgate(self) -> None:
        """Exact Lean-4-certified algebraic folding: W_gu' = W_gu @ M_in^T, W_down' = M_out^T @ W_down."""
        device = self.w_gate_up.weight.device
        dtype = self.w_gate_up.weight.dtype
        w_gu = self.w_gate_up.weight.float()
        w_dn = self.w_down.weight.float()
        if self.mg_in is not None:
            m_in = self.mg_in.materialize_matrix(device, torch.float32)
            w_gu = w_gu @ m_in.t()
        if self.mg_out is not None:
            m_out = self.mg_out.materialize_matrix(device, torch.float32)
            w_dn = m_out.t() @ w_dn
        self._folded_w_gu = w_gu.to(dtype).contiguous()
        self._folded_w_down = w_dn.to(dtype).contiguous()
        self._is_folded = True

    def unfold_matchgate(self) -> None:
        self._folded_w_gu = None
        self._folded_w_down = None
        self._is_folded = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._is_folded and not self.training and self._folded_w_gu is not None and self._folded_w_down is not None:
            gu = F.linear(x, self._folded_w_gu.to(x.dtype))
            g, u = gu.chunk(2, dim=-1)
            return F.linear(F.silu(g) * u, self._folded_w_down.to(x.dtype))

        h = self.mg_in(x) if self.mg_in is not None else x
        g, u = self.w_gate_up(h).chunk(2, dim=-1)
        h = self.w_down(F.silu(g) * u)
        return self.mg_out(h) if self.mg_out is not None else h


class CausalRoPEAttentionV2(nn.Module):
    """Sparse Causal RoPE Multi-Head Attention with per-head QK-Norm, cached RoPE tables, and StaticCache."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 16,
        rope_theta: float = 50000.0,
        max_pos: int = 16384,
        qk_norm: bool = True,
        rms_norm_eps: float = 1e-6,
        resid_scale: float = 1.0,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.rope_theta = rope_theta
        self.use_qk_norm = bool(qk_norm)

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.out.weight, 0.0, 0.02 * resid_scale)

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.d_head, eps=rms_norm_eps)
            self.k_norm = RMSNorm(self.d_head, eps=rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        half = self.d_head // 2
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        if self.qkv.weight.device.type != "meta":
            self._build_rope_cache(max(max_pos, 2048), device=self.qkv.weight.device)

    def _build_rope_cache(self, seq_len: int, device: torch.device) -> None:
        half = self.d_head // 2
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        angles = torch.outer(pos, inv_freq)
        self.cos_cached = angles.cos()
        self.sin_cached = angles.sin()

    def _ensure_rope(self, needed: int, device: torch.device) -> None:
        if self.cos_cached.size(0) < needed or self.cos_cached.device != device:
            new_len = max(needed, max(self.cos_cached.size(0), 2048))
            self._build_rope_cache(new_len, device)

    def _rot(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = self.d_head // 2
        x1 = x[..., :half]
        x2 = x[..., half : 2 * half]
        out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        if 2 * half < self.d_head:
            out = torch.cat([out, x[..., 2 * half :]], dim=-1)
        return out

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        static_cache_pos: Optional[torch.Tensor] = None,
        static_attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, T, D_h)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # Static CUDA-Graph decode path (T == 1, zero CPU sync, zero dynamic allocation)
        if static_cache_pos is not None and past_kv is not None:
            k_buf, v_buf = past_kv
            buf_dt = k_buf.dtype
            self._ensure_rope(k_buf.size(2), x.device)
            cos = self.cos_cached.index_select(0, static_cache_pos).to(buf_dt).view(1, 1, 1, -1)
            sin = self.sin_cached.index_select(0, static_cache_pos).to(buf_dt).view(1, 1, 1, -1)
            q = self._rot(q.to(buf_dt), cos, sin)
            k = self._rot(k.to(buf_dt), cos, sin)
            v = v.to(buf_dt)
            k_buf.index_copy_(2, static_cache_pos, k)
            v_buf.index_copy_(2, static_cache_pos, v)
            y = F.scaled_dot_product_attention(q, k_buf, v_buf, attn_mask=static_attn_mask)
            return self.out(y.transpose(1, 2).contiguous().view(B, T, D)), past_kv

        offset = 0 if past_kv is None else past_kv[0].shape[2]
        self._ensure_rope(offset + T, x.device)
        cos = self.cos_cached[offset : offset + T].to(q.dtype).view(1, 1, T, -1)
        sin = self.sin_cached[offset : offset + T].to(q.dtype).view(1, 1, T, -1)
        q = self._rot(q, cos, sin)
        k = self._rot(k, cos, sin)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        next_kv = (k.detach(), v.detach()) if use_cache else None

        if offset == 0 and T > 1:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif T == 1:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            S = offset + T
            q_pos = torch.arange(offset, S, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, S, device=x.device).unsqueeze(0)
            mask = k_pos <= q_pos
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        return self.out(y.transpose(1, 2).contiguous().view(B, T, D)), next_kv


class QuatSO4v2Block(nn.Module):
    """Single QuatSO4-v2 block: (QuatSO4v2Scan OR CausalRoPEAttentionV2) + optional CPTPv2 + SwiGLUFFNv2."""

    def __init__(self, config: QuatSO4v2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_attn = layer_idx in config.attn_layers
        self.has_cptp = layer_idx in config.cptp_layers
        resid_scale = 1.0 / math.sqrt(2.0 * max(config.num_hidden_layers, 1))

        self.norm1 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if self.is_attn:
            self.mixer = CausalRoPEAttentionV2(
                d_model=config.hidden_size,
                n_heads=config.num_attention_heads,
                rope_theta=config.rope_theta,
                max_pos=config.max_position_embeddings,
                qk_norm=config.qk_norm,
                rms_norm_eps=config.rms_norm_eps,
                resid_scale=resid_scale,
            )
        else:
            self.mixer = QuatSO4v2ScanLayer(
                d_model=config.hidden_size,
                n_channels=config.n_quat_channels,
                conv_kernel_size=config.conv_kernel_size,
                use_write_gate=config.use_write_gate,
                use_cuda=config.use_cuda_scan,
                resid_scale=resid_scale,
                zoh_discretize=config.zoh_discretize,
            )

        if self.has_cptp:
            self.cptp_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.cptp = CPTPv2QuantumChannelLayer(
                d_model=config.hidden_size,
                n_qubits=config.n_cptp_qubits,
                use_cuda=config.use_cuda_scan,
                resid_scale=resid_scale,
                zoh_discretize=config.zoh_discretize,
            )
        else:
            self.cptp_norm = None
            self.cptp = None

        self.norm2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn = SwiGLUFFNv2(
            d_model=config.hidden_size,
            d_ff=config.intermediate_size,
            use_matchgate=(not self.is_attn) and (config.n_matchgate_givens > 0),
            n_givens=config.n_matchgate_givens,
            resid_scale=resid_scale,
        )

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[Union[QuatSO4v2Cache, StaticQuatSO4v2Cache]] = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        is_static = bool(getattr(cache, "is_static_cache", False))
        if self.is_attn:
            past_kv = None if cache is None else cache.kv_cache[self.layer_idx]
            h, next_kv = self.mixer(
                self.norm1(x),
                past_kv=past_kv,
                use_cache=use_cache,
                static_cache_pos=cache.cache_pos if is_static else None,
                static_attn_mask=cache.attn_mask if is_static else None,
            )
            if cache is not None and use_cache and not is_static:
                cache.kv_cache[self.layer_idx] = next_kv
            x = x + h
        else:
            prev_s = None if cache is None else cache.so4_states[self.layer_idx]
            prev_c = None if cache is None else cache.conv_states[self.layer_idx]
            h, next_s, next_c = self.mixer(
                self.norm1(x),
                prev_state=prev_s,
                prev_conv=prev_c,
                return_state=use_cache,
                in_place_state=is_static,
            )
            if cache is not None and use_cache and not is_static:
                cache.so4_states[self.layer_idx] = next_s
                cache.conv_states[self.layer_idx] = next_c
            x = x + h

        if self.cptp is not None and self.cptp_norm is not None:
            prev_cp = None if cache is None else cache.cptp_states[self.layer_idx]
            hc, next_cp = self.cptp(
                self.cptp_norm(x),
                prev_state=prev_cp,
                return_state=use_cache,
                in_place_state=is_static,
            )
            if cache is not None and use_cache and not is_static:
                cache.cptp_states[self.layer_idx] = next_cp
            x = x + hc

        x = x + self.ffn(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Hugging Face PreTrainedModel & CausalLM
# ---------------------------------------------------------------------------

class QuatSO4v2PreTrainedModel(PreTrainedModel):
    config_class = QuatSO4v2Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["QuatSO4v2Block"]

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


class QuatSO4v2Model(QuatSO4v2PreTrainedModel):
    def __init__(self, config: QuatSO4v2Config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=config.initializer_range)
        self.layers = nn.ModuleList([QuatSO4v2Block(config, i) for i in range(config.num_hidden_layers)])
        self.output_adapters = nn.ModuleList()
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.embed_tokens = value

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        past_key_values: Optional[Union[QuatSO4v2Cache, StaticQuatSO4v2Cache]] = None,
        use_cache: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        use_cache = self.config.use_cache if use_cache is None else use_cache
        return_dict = self.config.use_return_dict if return_dict is None else return_dict

        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Provide either input_ids or inputs_embeds.")
            x = self.embed_tokens(input_ids)
        else:
            x = inputs_embeds

        cache = past_key_values
        if use_cache and cache is None:
            cache = QuatSO4v2Cache(self.config.num_hidden_layers)

        for layer in self.layers:
            if self.gradient_checkpointing and self.training and not use_cache:
                x = grad_checkpoint(layer, x, None, False, use_reentrant=False)
            else:
                x = layer(x, cache=cache, use_cache=use_cache)

        if len(self.output_adapters) > 0:
            x_base = x
            for adapter in self.output_adapters:
                x = x + adapter(x_base)

        x = self.norm(x)
        if cache is not None and use_cache and not getattr(cache, "is_static_cache", False):
            cache.seen_tokens += x.shape[1]

        if not return_dict:
            return (x, cache if use_cache else None)
        return BaseModelOutputWithPast(last_hidden_state=x, past_key_values=cache if use_cache else None)


class QuatSO4v2ForCausalLM(QuatSO4v2PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: QuatSO4v2Config):
        super().__init__(config)
        self.model = QuatSO4v2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.lm_head = new_embeddings

    def _supports_default_dynamic_cache(self) -> bool:
        return False

    def _reorder_cache(self, past_key_values: QuatSO4v2Cache, beam_idx: torch.LongTensor) -> QuatSO4v2Cache:
        past_key_values.reorder_cache(beam_idx)
        return past_key_values

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Optional[QuatSO4v2Cache] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: bool = True,
        **kwargs,
    ) -> Dict[str, Any]:
        if past_key_values is not None and not getattr(past_key_values, "is_static_cache", False) and getattr(past_key_values, "seen_tokens", 0) > 0:
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": use_cache,
            "attention_mask": attention_mask,
        }

    def fold_matchgate_for_inference(self) -> int:
        """Algebraically fold all Cl(2d) Matchgate mixers into adjacent SwiGLU GEMMs (0 extra inference FLOPs)."""
        count = 0
        for layer in self.model.layers:
            if layer.ffn.mg_in is not None or layer.ffn.mg_out is not None:
                layer.ffn.fold_matchgate()
                count += 1
        return count

    def unfold_matchgate(self) -> None:
        for layer in self.model.layers:
            layer.ffn.unfold_matchgate()

    def create_graph_decoder(
        self,
        batch_size: int = 1,
        max_cache_len: int = 4096,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "QuatSO4GraphDecoder":
        """Create a CUDA-Graph decoder bound to this model's exact module namespace (trust_remote_code safe)."""
        return QuatSO4GraphDecoder(self, batch_size=batch_size, max_cache_len=max_cache_len, dtype=dtype)

    def forward_static_step(self, token_ids: torch.LongTensor, static_cache: StaticQuatSO4v2Cache) -> torch.Tensor:
        """CUDA-Graph-capturable single-token decode step updating StaticQuatSO4v2Cache in-place."""
        x = self.model.embed_tokens(token_ids).to(static_cache.dtype)
        for layer in self.model.layers:
            x = layer(x, cache=static_cache, use_cache=True)
        if len(self.model.output_adapters) > 0:
            x_base = x
            for adapter in self.model.output_adapters:
                x = x + adapter(x_base)
        x = self.model.norm(x)
        logits = self.lm_head(x[:, 0, :])
        # Advance position and mask purely on GPU (zero host sync!)
        static_cache.cache_pos.add_(1)
        static_cache.attn_mask.copy_((static_cache.pos_arange <= static_cache.cache_pos).view(1, 1, 1, static_cache.max_cache_len))
        return logits

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        past_key_values: Optional[Union[QuatSO4v2Cache, StaticQuatSO4v2Cache]] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        return_dict = self.config.use_return_dict if return_dict is None else return_dict
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
            use_cache=use_cache,
            return_dict=True,
        )
        hidden = outputs.last_hidden_state
        logits = self.lm_head(hidden)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        if not return_dict:
            out = (logits, outputs.past_key_values)
            return ((loss,) + out) if loss is not None else out

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
        )

    # -----------------------------------------------------------------------
    # Physicality diagnostics & Subspace-Orthogonal Modular Q-EvoEngine v2
    # -----------------------------------------------------------------------

    def get_cptp_stats(self) -> Dict[str, float]:
        max_bn = 0.0
        max_sl = 0.0
        n_active = 0
        for layer in self.model.layers:
            if layer.cptp is not None:
                n_active += 1
                max_bn = max(max_bn, layer.cptp.last_stats["max_bloch_norm"])
                max_sl = max(max_sl, layer.cptp.last_stats["max_scalar_leak"])
        return {"n_cptp_layers": n_active, "max_bloch_norm": max_bn, "max_scalar_leak": max_sl}

    @torch.no_grad()
    def collect_core_subspace(
        self,
        calibration_batches: List[Tuple[torch.Tensor, torch.Tensor]],
        variance_ratio: float = 0.90,
        max_rank: int = 192,
    ) -> Dict[str, torch.Tensor]:
        """Extract orthonormal SVD basis U_core of core/prior hidden activations per layer & output."""
        self.eval()
        layer_acts: Dict[str, List[torch.Tensor]] = {"output": []}
        for idx, layer in enumerate(self.model.layers):
            if isinstance(layer.mixer, QuatSO4v2ScanLayer):
                layer_acts[f"layer_{idx}"] = []

        hooks = []
        for idx, layer in enumerate(self.model.layers):
            if isinstance(layer.mixer, QuatSO4v2ScanLayer):
                key = f"layer_{idx}"

                def _make_hook(k):
                    def _hook(_mod, inp, _out):
                        h = inp[0].detach().float().reshape(-1, inp[0].size(-1))
                        if h.size(0) > 256:
                            h = h[:: max(1, h.size(0) // 256)]
                        layer_acts[k].append(h.cpu())
                    return _hook

                hooks.append(layer.mixer.register_forward_hook(_make_hook(key)))

        def _out_hook(_mod, inp, _out):
            h = inp[0].detach().float().reshape(-1, inp[0].size(-1))
            if h.size(0) > 256:
                h = h[:: max(1, h.size(0) // 256)]
            layer_acts["output"].append(h.cpu())

        hooks.append(self.model.norm.register_forward_hook(_out_hook))

        try:
            for ids, _lbls in calibration_batches:
                self(input_ids=ids, use_cache=False)
        finally:
            for hk in hooks:
                hk.remove()

        bases: Dict[str, torch.Tensor] = {}
        for key, chunks in layer_acts.items():
            if not chunks:
                continue
            mat = torch.cat(chunks, dim=0)  # (N, D)
            if mat.size(0) > 2048:
                mat = mat[:2048]
            # Exact SVD on covariance / activation matrix -> top-k right singular vectors V_k (D, k)
            _, S, Vh = torch.linalg.svd(mat, full_matrices=False)
            energy = (S * S)
            cum = torch.cumsum(energy, dim=0) / torch.clamp(energy.sum(), min=1e-12)
            k = int((cum < variance_ratio).sum().item()) + 1
            k = max(1, min(k, max_rank, Vh.size(0) - 1, mat.size(1) // 2))
            bases[key] = Vh[:k, :].t().contiguous()  # (D, k) orthonormal columns!
        return bases

    def attach_modular_stage_adapters(
        self,
        stage_name: str,
        lie_rank: int = 8,
        output_rank: int = 32,
        core_bases: Optional[Dict[str, torch.Tensor]] = None,
    ) -> List[nn.Parameter]:
        """Attach a fresh modular stage adapter (so(4) + output-tangent) with exact P_perp core projection."""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        new_params: List[nn.Parameter] = []

        for idx, layer in enumerate(self.model.layers):
            if isinstance(layer.mixer, QuatSO4v2ScanLayer):
                ad = SubspaceOrthogonalLieAdapter(
                    self.config.hidden_size, self.config.n_quat_channels, rank=lie_rank, stage_name=stage_name
                ).to(device=device, dtype=dtype)
                if core_bases and f"layer_{idx}" in core_bases:
                    ad.set_core_basis(core_bases[f"layer_{idx}"])
                layer.mixer.lie_adapters.append(ad)
                new_params.extend(list(ad.parameters()))

        out_ad = SubspaceOrthogonalOutputAdapter(
            self.config.hidden_size, rank=output_rank, stage_name=stage_name
        ).to(device=device, dtype=dtype)
        if core_bases and "output" in core_bases:
            out_ad.set_core_basis(core_bases["output"])
        self.model.output_adapters.append(out_ad)
        new_params.extend(list(out_ad.parameters()))
        return new_params

    def evolve_online_v2(
        self,
        stage_name: str,
        train_batches: List[Tuple[torch.Tensor, torch.Tensor]],
        target_eval_fn: Callable[["QuatSO4v2ForCausalLM"], float],
        anchor_eval_fn: Callable[["QuatSO4v2ForCausalLM"], float],
        calibration_batches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        anchor_reg_batches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        max_anchor_loss_increase: float = 0.05,
        lr: float = 3e-3,
        steps: int = 24,
        lie_rank: int = 8,
        output_rank: int = 32,
        subspace_variance_ratio: float = 0.88,
        anchor_reg_weight: float = 0.5,
        verifier_gated: bool = True,
        use_subspace_projection: bool = True,
        extra_verifier_fn: Optional[Callable[["QuatSO4v2ForCausalLM"], bool]] = None,
        anchor_ceiling_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Subspace-Orthogonal Modular Lie-Group + Output-Tangent Q-EvoEngine v2 with hard rollback."""
        self.unfold_matchgate()
        core_bases = None
        if use_subspace_projection and calibration_batches:
            core_bases = self.collect_core_subspace(
                calibration_batches, variance_ratio=subspace_variance_ratio
            )

        stage_params = self.attach_modular_stage_adapters(
            stage_name=stage_name,
            lie_rank=lie_rank,
            output_rank=output_rank,
            core_bases=core_bases,
        )

        prev_req = {n: p.requires_grad for n, p in self.named_parameters()}
        for p in self.parameters():
            p.requires_grad_(False)
        for p in stage_params:
            p.requires_grad_(True)

        self.eval()
        init_target = float(target_eval_fn(self))
        init_anchor = float(anchor_eval_fn(self))
        anchor_ceiling = (
            float(anchor_ceiling_override)
            if anchor_ceiling_override is not None
            else (init_anchor + max_anchor_loss_increase)
        )

        best_target = init_target
        cur_anchor = init_anchor
        accepted = 0
        rejected = 0
        violations = 0
        history = [{"step": 0, "target_loss": init_target, "anchor_loss": init_anchor, "accepted": True}]

        opt = torch.optim.AdamW(stage_params, lr=lr, weight_decay=1e-2)
        consec_reject = 0
        dev_type = next(self.parameters()).device.type
        try:
            for step_idx in range(1, steps + 1):
                snapshot = [p.detach().clone() for p in stage_params]
                self.train()
                opt.zero_grad(set_to_none=True)
                ids, lbls = train_batches[(step_idx - 1) % len(train_batches)]
                if dev_type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        total_loss = self(input_ids=ids, labels=lbls, use_cache=False).loss
                        if anchor_reg_batches and anchor_reg_weight > 0.0:
                            a_ids, a_lbls = anchor_reg_batches[(step_idx - 1) % len(anchor_reg_batches)]
                            total_loss = total_loss + anchor_reg_weight * self(input_ids=a_ids, labels=a_lbls, use_cache=False).loss
                else:
                    total_loss = self(input_ids=ids, labels=lbls, use_cache=False).loss
                    if anchor_reg_batches and anchor_reg_weight > 0.0:
                        a_ids, a_lbls = anchor_reg_batches[(step_idx - 1) % len(anchor_reg_batches)]
                        total_loss = total_loss + anchor_reg_weight * self(input_ids=a_ids, labels=a_lbls, use_cache=False).loss
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(stage_params, 1.0)
                opt.step()

                self.eval()
                cand_target = float(target_eval_fn(self))
                cand_anchor = float(anchor_eval_fn(self))

                if verifier_gated:
                    extra_ok = True if extra_verifier_fn is None else bool(extra_verifier_fn(self))
                    ok = (cand_target <= best_target + 1e-6) and (cand_anchor <= anchor_ceiling) and extra_ok
                    if ok:
                        best_target = min(best_target, cand_target)
                        cur_anchor = cand_anchor
                        accepted += 1
                        consec_reject = 0
                    else:
                        with torch.no_grad():
                            for p, s in zip(stage_params, snapshot):
                                p.copy_(s)
                                st = opt.state.get(p)
                                if st and "exp_avg" in st:
                                    st["exp_avg"].mul_(0.25)
                        rejected += 1
                        consec_reject += 1
                        if consec_reject >= 3:
                            for pg in opt.param_groups:
                                pg["lr"] *= 0.5
                            consec_reject = 0
                        cand_target = best_target
                        cand_anchor = cur_anchor
                else:
                    accepted += 1
                    best_target = cand_target
                    cur_anchor = cand_anchor
                    if cand_anchor > anchor_ceiling:
                        violations += 1

                history.append(
                    {
                        "step": step_idx,
                        "target_loss": cand_target,
                        "anchor_loss": cand_anchor,
                        "accepted": ok if verifier_gated else True,
                    }
                )
        finally:
            for n, p in self.named_parameters():
                p.requires_grad_(prev_req[n])
            self.eval()

        mean_core_rank = (
            round(sum(b.size(1) for b in core_bases.values()) / max(len(core_bases), 1), 1)
            if core_bases
            else 0.0
        )
        return {
            "stage_name": stage_name,
            "verifier_gated": verifier_gated,
            "use_subspace_projection": use_subspace_projection,
            "mean_core_subspace_rank": mean_core_rank,
            "added_stage_params": sum(p.numel() for p in stage_params),
            "init_target_loss": init_target,
            "final_target_loss": best_target,
            "init_anchor_loss": init_anchor,
            "final_anchor_loss": cur_anchor,
            "anchor_ceiling": anchor_ceiling,
            "accepted": accepted,
            "rejected": rejected,
            "anchor_violations": violations,
            "history": history,
        }


# ---------------------------------------------------------------------------
# Static CUDA-Graph Decoder (Eliminates Python & Kernel-Launch Overhead on B=1 & Batched Decode!)
# ---------------------------------------------------------------------------

class QuatSO4GraphDecoder:
    """Zero-allocation CUDA-Graph decoder for QuatSO4v2ForCausalLM (and matched RoPE baselines)."""

    def __init__(
        self,
        model: QuatSO4v2ForCausalLM,
        batch_size: int = 1,
        max_cache_len: int = 4096,
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.model = model
        self.model.eval()
        self.model.fold_matchgate_for_inference()
        self.batch_size = batch_size
        self.max_cache_len = max_cache_len
        self.device = next(model.parameters()).device
        self.dtype = dtype

        self.static_cache = StaticQuatSO4v2Cache(
            model.config, batch_size=batch_size, max_cache_len=max_cache_len, device=self.device, dtype=dtype
        )
        self.token_buf = torch.zeros((batch_size, 1), device=self.device, dtype=torch.long)
        self.logits_buf: Optional[torch.Tensor] = None
        self.graph: Optional[torch.cuda.CUDAGraph] = None
        self._captured = False

    @torch.no_grad()
    def capture(self) -> None:
        """Warm up and capture the entire single-token forward pass into one CUDA Graph."""
        if self._captured:
            return
        snap = self.static_cache.snapshot()
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            with torch.amp.autocast("cuda", dtype=self.dtype):
                for _ in range(3):
                    _ = self.model.forward_static_step(self.token_buf, self.static_cache)
        torch.cuda.current_stream(self.device).wait_stream(s)
        self.static_cache.restore(snap)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            with torch.amp.autocast("cuda", dtype=self.dtype):
                self.logits_buf = self.model.forward_static_step(self.token_buf, self.static_cache)

        self.static_cache.restore(snap)
        self._captured = True

    @torch.no_grad()
    def prefill(self, input_ids: torch.LongTensor) -> torch.Tensor:
        """Prefill prompt tokens and transfer recurrent + sparse KV states into the static graph cache."""
        if not self._captured:
            self.capture()
        assert input_ids.size(0) == self.batch_size
        with torch.amp.autocast("cuda", dtype=self.dtype):
            out = self.model(input_ids=input_ids, use_cache=True)
        self.static_cache.reset_from_dynamic(out.past_key_values, self.model)
        return out.logits[:, -1, :]

    @torch.no_grad()
    def step(self, next_token_ids: torch.LongTensor) -> torch.Tensor:
        """Replay the captured CUDA Graph for one autoregressive decode step (zero Python layer dispatch!)."""
        assert self._captured and self.graph is not None and self.logits_buf is not None
        self.token_buf.copy_(next_token_ids.view(self.batch_size, 1))
        self.graph.replay()
        self.static_cache.seen_tokens += 1
        return self.logits_buf

    @torch.no_grad()
    def generate_greedy(self, prompt_ids: torch.LongTensor, max_new_tokens: int = 64, eos_token_id: Optional[int] = None) -> torch.LongTensor:
        logits = self.prefill(prompt_ids)
        next_tok = logits.argmax(dim=-1, keepdim=True)
        generated = [next_tok.clone()]
        for _ in range(max_new_tokens - 1):
            if eos_token_id is not None and self.batch_size == 1 and int(next_tok.item()) == eos_token_id:
                break
            logits = self.step(next_tok)
            next_tok = logits.argmax(dim=-1, keepdim=True)
            generated.append(next_tok.clone())
        return torch.cat([prompt_ids] + generated, dim=1)
