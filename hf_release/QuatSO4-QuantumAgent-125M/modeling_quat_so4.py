"""Self-Contained Hugging Face Model Implementation for QuatSO4 Phase-V Models (125M+ Scale).

Native Quantum-Coupled Neural Architecture (NOT a LoRA wrapper over a standard Transformer):
  1. QuatSO4ScanLayer: Non-abelian SO(4) = (S^3 x S^3)/Z_2 paired unit-quaternion selective
     parallel-scan SSM (NC^1-complete). Dispatches to fused sm_80/sm_89 CUDA `so4_scan` when
     `qcuda` is installed, with an exact pure-PyTorch Blelloch parallel-scan fallback everywhere else.
     Runs quaternion arithmetic in exact float32 even under bf16 autocast to preserve ||q|| = 1.
  2. MatchgateSwiGLUFFN: Exact Cl(2d) Matchgate SO(d) brick-wall Givens orthogonal mixers
     (M^T M = I identically by construction) sandwiching a SwiGLU channel MLP.
  3. CPTPQuantumChannelLayer: Physical single-qubit density-matrix / Bloch-vector Kraus channel
     guaranteed Completely Positive & Trace-Preserving (||r_t|| <= 1, scalar leak = 0).
  4. CausalRoPEAttention: Optional sparse RoPE multi-head attention layers for hybrid retrieval.
  5. QuatSO4Cache: Exact O(1)-memory recurrent state cache (h_prev, r_prev) + sparse KV cache,
     fully compatible with Hugging Face `model.generate()` across transformers 4.x and 5.x.
  6. Online Lie-Group Q-EvoEngine Hooks: Optional rank-r tangent-space so(4) fast adapters
     for verifier-gated real-time continual self-evolution with absolute anchor-floor rollback.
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
    from .configuration_quat_so4 import QuatSO4Config
except ImportError:
    from configuration_quat_so4 import QuatSO4Config


# ---------------------------------------------------------------------------
# Optional fused sm_80/sm_89 CUDA acceleration (`qcuda`), with exact PyTorch fallback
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


def so4_scan_torch_parallel(
    qL: torch.Tensor,
    qR: torch.Tensor,
    lam: torch.Tensor,
    b: torch.Tensor,
    h0: torch.Tensor,
) -> torch.Tensor:
    """Exact O(log T) Blelloch/Hillis-Steele associative parallel scan in PyTorch."""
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


# ---------------------------------------------------------------------------
# Hybrid O(1) Recurrent + Sparse-KV Cache
# ---------------------------------------------------------------------------

class QuatSO4Cache:
    """Cache holding O(1) SO(4) & CPTP recurrent states and sparse KV pairs for attention layers."""

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.so4_states: List[Optional[torch.Tensor]] = [None] * num_layers
        self.cptp_states: List[Optional[torch.Tensor]] = [None] * num_layers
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
            if self.kv_cache[i] is not None:
                k, v = self.kv_cache[i]
                bi = beam_idx.to(k.device)
                self.kv_cache[i] = (k.index_select(0, bi), v.index_select(0, bi))

    def clone(self) -> "QuatSO4Cache":
        c = QuatSO4Cache(self.num_layers)
        c.seen_tokens = self.seen_tokens
        c.so4_states = [None if s is None else s.clone() for s in self.so4_states]
        c.cptp_states = [None if s is None else s.clone() for s in self.cptp_states]
        c.kv_cache = [None if kv is None else (kv[0].clone(), kv[1].clone()) for kv in self.kv_cache]
        return c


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


class LieGroupFastAdapter(nn.Module):
    """Low-rank tangent-space so(4) = su(2) + su(2) online evolution adapter (exact-zero init)."""

    def __init__(self, d_model: int, n_channels: int, rank: int = 8):
        super().__init__()
        self.rank = rank
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up_L = nn.Linear(rank, n_channels * 3, bias=False)
        self.up_R = nn.Linear(rank, n_channels * 3, bias=False)
        self.up_b = nn.Linear(rank, n_channels * 4, bias=False)
        nn.init.normal_(self.down.weight, 0.0, 1.0 / math.sqrt(max(d_model, 1)))
        nn.init.zeros_(self.up_L.weight)
        nn.init.zeros_(self.up_R.weight)
        nn.init.zeros_(self.up_b.weight)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = F.silu(self.down(x))
        return self.up_L(z), self.up_R(z), self.up_b(z)


class QuatSO4ScanLayer(nn.Module):
    """Non-abelian SO(4) = (S^3 x S^3)/Z_2 paired-quaternion selective associative scan."""

    def __init__(
        self,
        d_model: int,
        n_channels: int = 192,
        use_cuda: bool = True,
        resid_scale: float = 1.0,
        zoh_discretize: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_channels = n_channels
        self.use_cuda = use_cuda
        self.zoh_discretize = bool(zoh_discretize)

        self.omega_L = nn.Linear(d_model, n_channels * 3)
        self.omega_R = nn.Linear(d_model, n_channels * 3)
        nn.init.normal_(self.omega_L.weight, 0.0, 0.5 / math.sqrt(max(d_model, 1)))
        nn.init.zeros_(self.omega_L.bias)
        nn.init.normal_(self.omega_R.weight, 0.0, 0.5 / math.sqrt(max(d_model, 1)))
        nn.init.zeros_(self.omega_R.bias)

        self.lam_proj = nn.Linear(d_model, n_channels)
        nn.init.zeros_(self.lam_proj.weight)
        with torch.no_grad():
            if self.zoh_discretize:
                # Multi-timescale decay spectrum lambda in [0.50, 0.978] (fast local syntax -> long memory)
                self.lam_proj.bias.copy_(torch.linspace(0.0, 3.8, n_channels))
            else:
                self.lam_proj.bias.copy_(torch.linspace(1.5, 4.5, n_channels))

        self.b_proj = nn.Linear(d_model, n_channels * 4)
        self.out_gate = nn.Linear(d_model, n_channels * 4)
        self.out_proj = nn.Linear(n_channels * 4, d_model)
        nn.init.normal_(self.out_proj.weight, 0.0, 0.02 * resid_scale)
        nn.init.zeros_(self.out_proj.bias)

        h0_init = torch.zeros(1, n_channels, 4)
        h0_init[..., 0] = 1.0
        self.h0 = nn.Parameter(h0_init)

        self.lie_adapter: Optional[LieGroupFastAdapter] = None

    def forward(
        self,
        x: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
        return_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, _ = x.shape
        K = self.n_channels

        wL_lin = self.omega_L(x)
        wR_lin = self.omega_R(x)
        b_lin = self.b_proj(x)

        if self.lie_adapter is not None:
            dwL, dwR, db = self.lie_adapter(x)
            wL_lin = wL_lin + dwL
            wR_lin = wR_lin + dwR
            b_lin = b_lin + db

        lam_logits = self.lam_proj(x)
        gate = F.silu(self.out_gate(x)).view(B, T, K, 4)

        # Execute S^3 Lie exponential & SO(4) associative scan in exact fp32 even under bf16 autocast
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            lam = torch.sigmoid(lam_logits.float())
            wL = wL_lin.float().view(B, T, K, 3)
            wR = wR_lin.float().view(B, T, K, 3)
            b = b_lin.float().view(B, T, K, 4)
            if self.zoh_discretize:
                # Continuous-time Lie-algebra Zero-Order Hold step dt = 1 - lambda keeps
                # ||dL/domega|| = O(1) and stationary state variance E[||h_t||^2] = O(1) across all T!
                dt_step = (1.0 - lam).unsqueeze(-1)
                wL = dt_step * wL
                wR = dt_step * wR
                b = torch.sqrt(torch.clamp(1.0 - lam * lam, min=1e-6)).unsqueeze(-1) * b
            qL = qexp(wL, use_cuda=self.use_cuda)
            qR = qexp(wR, use_cuda=self.use_cuda)
            init = self.h0.float().expand(B, -1, -1) if prev_state is None else prev_state.float()

            if T == 1:
                h = lam.unsqueeze(-1) * so4_act(qL, init.unsqueeze(1), qR) + b
            else:
                h = so4_scan(qL, qR, lam, b, init, use_cuda=self.use_cuda)

            next_state = h[:, -1, :, :].detach() if return_state else None

        y = (h.to(x.dtype) * gate).reshape(B, T, K * 4)
        return self.out_proj(y), next_state


class CPTPQuantumChannelLayer(nn.Module):
    """Physical single-qubit Bloch-vector Kraus channel guaranteed CPTP (||r_t|| <= 1)."""

    def __init__(
        self,
        d_model: int,
        n_qubits: int = 96,
        use_cuda: bool = True,
        resid_scale: float = 1.0,
        zoh_discretize: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_qubits = n_qubits
        self.use_cuda = use_cuda
        self.zoh_discretize = bool(zoh_discretize)

        self.omega_proj = nn.Linear(d_model, n_qubits * 3)
        self.kraus_logits = nn.Linear(d_model, n_qubits * 4)
        nn.init.zeros_(self.kraus_logits.weight)
        with torch.no_grad():
            self.kraus_logits.bias.zero_()
            self.kraus_logits.bias[0::4] = 2.5

        self.amp_damp = nn.Linear(d_model, n_qubits)
        nn.init.zeros_(self.amp_damp.weight)
        nn.init.constant_(self.amp_damp.bias, -2.5)

        self.drive_dir = nn.Linear(d_model, n_qubits * 3)
        self.out_proj = nn.Linear(n_qubits * 3, d_model)
        nn.init.normal_(self.out_proj.weight, 0.0, 0.02 * resid_scale)
        nn.init.zeros_(self.out_proj.bias)

        self.last_stats: Dict[str, float] = {"max_bloch_norm": 0.0, "max_scalar_leak": 0.0}

    def forward(
        self,
        x: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
        return_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, _ = x.shape
        K = self.n_qubits

        omega_raw = self.omega_proj(x)
        kraus_raw = self.kraus_logits(x)
        damp_raw = self.amp_damp(x)
        drive_raw = self.drive_dir(x)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            p = F.softmax(kraus_raw.float().view(B, T, K, 4), dim=-1)
            p_coh = p[..., 0]
            gamma = torch.sigmoid(damp_raw.float())
            lam = (1.0 - gamma) * p_coh
            w_raw = omega_raw.float().view(B, T, K, 3)
            if self.zoh_discretize:
                w_raw = (1.0 - lam).unsqueeze(-1) * w_raw
            q = qexp(w_raw, use_cuda=self.use_cuda)

            d_raw = drive_raw.float().view(B, T, K, 3)
            d_norm = torch.sqrt((d_raw * d_raw).sum(dim=-1, keepdim=True) + 1e-8)
            n_unit = d_raw / torch.clamp(d_norm, min=1.0)
            drift = gamma.unsqueeze(-1) * n_unit

            b = torch.cat([torch.zeros_like(drift[..., :1]), drift], dim=-1)
            if prev_state is None:
                h0 = torch.zeros((B, K, 4), device=x.device, dtype=torch.float32)
                h0[..., 3] = 1.0  # |0><0| => Bloch vector (0, 0, +1)
            else:
                h0 = prev_state.float()

            if T == 1:
                h = lam.unsqueeze(-1) * so4_act(q, h0.unsqueeze(1), q) + b
            else:
                h = so4_scan(q, q, lam, b, h0, use_cuda=self.use_cuda)

            bloch = h[..., 1:]
            next_state = h[:, -1, :, :].detach() if return_state else None
            if not self.training:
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Exact linear SO(d) equivalence: for large token batches (B*T > d), materialize the
        # exact orthogonal matrix M = G_{L-1}...G_0 I_d once and apply via Tensor-Core GEMM!
        n_rows = x.numel() // self.d_model
        if n_rows > self.d_model:
            eye = torch.eye(self.d_model, device=x.device, dtype=x.dtype)
            mat = self._apply_givens(eye)  # row i = e_i M^T => x @ mat == _apply_givens(x)
            return F.linear(x, mat.t())
        return self._apply_givens(x)


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward network, optionally sandwiched by exact Cl(2d) Matchgate mixers."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        use_matchgate: bool = True,
        n_givens: int = 4,
        resid_scale: float = 1.0,
    ):
        super().__init__()
        self.use_matchgate = use_matchgate
        if use_matchgate and n_givens > 0:
            self.mg_in = MatchgateOrthogonalMixer(d_model, n_layers=n_givens)
            self.mg_out = MatchgateOrthogonalMixer(d_model, n_layers=n_givens)
        else:
            self.mg_in = None
            self.mg_out = None
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        nn.init.normal_(self.w_down.weight, 0.0, 0.02 * resid_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mg_in(x) if self.mg_in is not None else x
        h = F.silu(self.w_gate(h)) * self.w_up(h)
        h = self.w_down(h)
        return self.mg_out(h) if self.mg_out is not None else h


def _apply_rope_offset(x: torch.Tensor, offset: int = 0, theta: float = 10000.0) -> torch.Tensor:
    """Dynamic RoPE for (B, H, T, D_h) supporting arbitrary position offset & length extrapolation."""
    _, _, T, D = x.shape
    half = D // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    pos = torch.arange(offset, offset + T, device=x.device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    cos = angles.cos().to(x.dtype).view(1, 1, T, half)
    sin = angles.sin().to(x.dtype).view(1, 1, T, half)
    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if 2 * half < D:
        out = torch.cat([out, x[..., 2 * half :]], dim=-1)
    return out


class CausalRoPEAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int = 12,
        rope_theta: float = 10000.0,
        resid_scale: float = 1.0,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.rope_theta = rope_theta
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.out.weight, 0.0, 0.02 * resid_scale)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T, D = x.shape
        offset = 0 if past_kv is None else past_kv[0].shape[2]
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head)
        q = _apply_rope_offset(qkv[:, :, 0].transpose(1, 2), offset=offset, theta=self.rope_theta)
        k = _apply_rope_offset(qkv[:, :, 1].transpose(1, 2), offset=offset, theta=self.rope_theta)
        v = qkv[:, :, 2].transpose(1, 2)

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


class QuatSO4Block(nn.Module):
    """Single hybrid layer: (QuatSO4Scan OR CausalRoPEAttention) + optional CPTP + (Matchgate)SwiGLU."""

    def __init__(self, config: QuatSO4Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_attn = layer_idx in config.attn_layers
        self.has_cptp = layer_idx in config.cptp_layers
        resid_scale = 1.0 / math.sqrt(2.0 * max(config.num_hidden_layers, 1))

        self.norm1 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if self.is_attn:
            self.mixer = CausalRoPEAttention(
                d_model=config.hidden_size,
                n_heads=config.num_attention_heads,
                rope_theta=config.rope_theta,
                resid_scale=resid_scale,
            )
        else:
            self.mixer = QuatSO4ScanLayer(
                d_model=config.hidden_size,
                n_channels=config.n_quat_channels,
                use_cuda=config.use_cuda_scan,
                resid_scale=resid_scale,
                zoh_discretize=getattr(config, "zoh_discretize", True),
            )

        if self.has_cptp:
            self.cptp_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.cptp = CPTPQuantumChannelLayer(
                d_model=config.hidden_size,
                n_qubits=config.n_cptp_qubits,
                use_cuda=config.use_cuda_scan,
                resid_scale=resid_scale,
                zoh_discretize=getattr(config, "zoh_discretize", True),
            )
        else:
            self.cptp_norm = None
            self.cptp = None

        self.norm2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn = SwiGLUFFN(
            d_model=config.hidden_size,
            d_ff=config.intermediate_size,
            use_matchgate=(not self.is_attn) and (config.n_matchgate_givens > 0),
            n_givens=config.n_matchgate_givens,
            resid_scale=resid_scale,
        )

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[QuatSO4Cache] = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        if self.is_attn:
            past_kv = None if cache is None else cache.kv_cache[self.layer_idx]
            h, next_kv = self.mixer(self.norm1(x), past_kv=past_kv, use_cache=use_cache)
            if cache is not None and use_cache:
                cache.kv_cache[self.layer_idx] = next_kv
            x = x + h
        else:
            prev_s = None if cache is None else cache.so4_states[self.layer_idx]
            h, next_s = self.mixer(self.norm1(x), prev_state=prev_s, return_state=use_cache)
            if cache is not None and use_cache:
                cache.so4_states[self.layer_idx] = next_s
            x = x + h

        if self.cptp is not None and self.cptp_norm is not None:
            prev_c = None if cache is None else cache.cptp_states[self.layer_idx]
            hc, next_c = self.cptp(self.cptp_norm(x), prev_state=prev_c, return_state=use_cache)
            if cache is not None and use_cache:
                cache.cptp_states[self.layer_idx] = next_c
            x = x + hc

        x = x + self.ffn(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Hugging Face PreTrainedModel & CausalLM
# ---------------------------------------------------------------------------

class QuatSO4PreTrainedModel(PreTrainedModel):
    config_class = QuatSO4Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["QuatSO4Block"]

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


class QuatSO4Model(QuatSO4PreTrainedModel):
    def __init__(self, config: QuatSO4Config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=config.initializer_range)
        self.layers = nn.ModuleList([QuatSO4Block(config, i) for i in range(config.num_hidden_layers)])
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
        past_key_values: Optional[QuatSO4Cache] = None,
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
            cache = QuatSO4Cache(self.config.num_hidden_layers)

        for layer in self.layers:
            if self.gradient_checkpointing and self.training and not use_cache:
                x = grad_checkpoint(layer, x, None, False, use_reentrant=False)
            else:
                x = layer(x, cache=cache, use_cache=use_cache)

        x = self.norm(x)
        if cache is not None and use_cache:
            cache.seen_tokens += x.shape[1]

        if not return_dict:
            return (x, cache if use_cache else None)
        return BaseModelOutputWithPast(last_hidden_state=x, past_key_values=cache if use_cache else None)


class QuatSO4ForCausalLM(QuatSO4PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: QuatSO4Config):
        super().__init__(config)
        self.model = QuatSO4Model(config)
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

    def _reorder_cache(self, past_key_values: QuatSO4Cache, beam_idx: torch.LongTensor) -> QuatSO4Cache:
        past_key_values.reorder_cache(beam_idx)
        return past_key_values

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Optional[QuatSO4Cache] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: bool = True,
        **kwargs,
    ) -> Dict[str, Any]:
        if past_key_values is not None and isinstance(past_key_values, QuatSO4Cache) and past_key_values.seen_tokens > 0:
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": use_cache,
            "attention_mask": attention_mask,
        }

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        past_key_values: Optional[QuatSO4Cache] = None,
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
    # Physicality diagnostics & Online Lie-Group Q-EvoEngine Hooks
    # -----------------------------------------------------------------------

    def get_cptp_stats(self) -> Dict[str, float]:
        """Aggregate worst-case Bloch-ball norm and scalar-leak across all active CPTP layers."""
        max_bn = 0.0
        max_sl = 0.0
        n_active = 0
        for layer in self.model.layers:
            if layer.cptp is not None:
                n_active += 1
                max_bn = max(max_bn, layer.cptp.last_stats["max_bloch_norm"])
                max_sl = max(max_sl, layer.cptp.last_stats["max_scalar_leak"])
        return {"n_cptp_layers": n_active, "max_bloch_norm": max_bn, "max_scalar_leak": max_sl}

    def attach_lie_adapters(self, rank: int = 8) -> int:
        """Attach exact-zero-initialized so(4) tangent-space fast adapters to all QuatSO4 layers."""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        added_params = 0
        for layer in self.model.layers:
            if isinstance(layer.mixer, QuatSO4ScanLayer):
                if layer.mixer.lie_adapter is None:
                    adapter = LieGroupFastAdapter(
                        self.config.hidden_size, self.config.n_quat_channels, rank=rank
                    ).to(device=device, dtype=dtype)
                    layer.mixer.lie_adapter = adapter
                added_params += sum(p.numel() for p in layer.mixer.lie_adapter.parameters())
        return added_params

    def lie_adapter_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for layer in self.model.layers:
            if isinstance(layer.mixer, QuatSO4ScanLayer) and layer.mixer.lie_adapter is not None:
                params.extend(list(layer.mixer.lie_adapter.parameters()))
        return params

    def evolve_online(
        self,
        train_batches: List[Tuple[torch.Tensor, torch.Tensor]],
        target_eval_fn: Callable[["QuatSO4ForCausalLM"], float],
        anchor_eval_fn: Callable[["QuatSO4ForCausalLM"], float],
        max_anchor_loss_increase: float = 0.05,
        lr: float = 2e-3,
        steps: int = 12,
        rank: int = 8,
        verifier_gated: bool = True,
        anchor_reg_batches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        anchor_reg_weight: float = 0.0,
    ) -> Dict[str, Any]:
        """Real-time verifier-gated Lie-group online self-evolution with absolute anchor ceiling."""
        if not self.lie_adapter_parameters():
            self.attach_lie_adapters(rank=rank)

        adapter_params = self.lie_adapter_parameters()
        prev_req = {n: p.requires_grad for n, p in self.named_parameters()}
        for p in self.parameters():
            p.requires_grad_(False)
        for p in adapter_params:
            p.requires_grad_(True)

        self.eval()
        init_target = float(target_eval_fn(self))
        init_anchor = float(anchor_eval_fn(self))
        anchor_ceiling = init_anchor + max_anchor_loss_increase

        best_target = init_target
        cur_anchor = init_anchor
        accepted = 0
        rejected = 0
        violations = 0
        history = [{"step": 0, "target_loss": init_target, "anchor_loss": init_anchor, "accepted": True}]

        opt = torch.optim.AdamW(adapter_params, lr=lr, weight_decay=1e-2)
        try:
            for step_idx in range(1, steps + 1):
                snapshot = [p.detach().clone() for p in adapter_params]
                self.train()
                opt.zero_grad(set_to_none=True)
                ids, lbls = train_batches[(step_idx - 1) % len(train_batches)]
                total_loss = self(input_ids=ids, labels=lbls, use_cache=False).loss
                if anchor_reg_batches and anchor_reg_weight > 0.0:
                    a_ids, a_lbls = anchor_reg_batches[(step_idx - 1) % len(anchor_reg_batches)]
                    total_loss = total_loss + anchor_reg_weight * self(input_ids=a_ids, labels=a_lbls, use_cache=False).loss
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter_params, 1.0)
                opt.step()

                self.eval()
                cand_target = float(target_eval_fn(self))
                cand_anchor = float(anchor_eval_fn(self))

                if verifier_gated:
                    ok = (cand_target <= best_target + 1e-6) and (cand_anchor <= anchor_ceiling)
                    if ok:
                        best_target = min(best_target, cand_target)
                        cur_anchor = cand_anchor
                        accepted += 1
                    else:
                        with torch.no_grad():
                            for p, s in zip(adapter_params, snapshot):
                                p.copy_(s)
                        rejected += 1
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

        return {
            "verifier_gated": verifier_gated,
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
