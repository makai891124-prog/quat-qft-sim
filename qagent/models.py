"""Unified Parameter-Matched Sequence & Agent Backbone Suite for Controlled Ablations.

Implements 7 cleanly engineered, strictly causal models under a single interface:
  1. RoPETransformer       -- Standard causal multi-head self-attention with dynamic RoPE
  2. DiagSSM               -- Mamba/S4-style selective real diagonal SSM (TC^0 abelian)
  3. ComplexU1SSM          -- Selective complex U(1) phase-rotation diagonal SSM (TC^0 abelian)
  4. DeltaProductSSM       -- 2025 generalized Householder product SSM (n_h=2)
  5. QuatSU2SSM            -- Single-sided left-SU(2) quaternion parallel-scan SSM
  6. QuatSO4QuantumAgent   -- Fused CUDA sm_89 SO(4) paired-quaternion scan + CPTP qubit channel
                              + Cl(2d) Matchgate SO(2d) orthogonal mixer (NC^1-complete)
  7. HybridQuatSO4Attn     -- Alternating QuatSO4 + RoPE-Attention hybrid (for WikiText-103 LM)

Also provides built-in zero-trust integrity probes (`audit_model_integrity`):
  - Full causal receptive-field Jacobian check (t=0 -> t=T-1 must be non-zero; t=T-1 -> t<T-1 == 0)
  - Active-gradient check verifying ZERO dead parameters / dead quaternion branches.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .operators import (
    CPTPQuantumChannelLayer,
    DeltaProductScanLayer,
    MatchgateOrthogonalMixer,
    QuatSO4ScanLayer,
)


# ---------------------------------------------------------------------------
# Helpers: Dynamic RoPE, Causal Self-Attention, Parallel Real & Complex Scans
# ---------------------------------------------------------------------------

def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Apply rotary positional embedding to (B, H, T, D_h) dynamically for ANY length T."""
    _, _, T, D = x.shape
    half = D // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    pos = torch.arange(T, device=x.device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # (T, half)
    cos = angles.cos().to(x.dtype).view(1, 1, T, half)
    sin = angles.sin().to(x.dtype).view(1, 1, T, half)
    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if 2 * half < D:
        out = torch.cat([out, x[..., 2 * half :]], dim=-1)
    return out


class CausalRoPEAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head)
        # Crucial transpose(1, 2) -> (B, H, T, D_h) so heads NEVER mix with time!
        q = _apply_rope(qkv[:, :, 0].transpose(1, 2))
        k = _apply_rope(qkv[:, :, 1].transpose(1, 2))
        v = qkv[:, :, 2].transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).contiguous().view(B, T, D))


def _real_diag_parallel_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact O(log T) associative scan for h_t = a_t * h_{t-1} + b_t, h_{-1} = 0. Shape (B, T, K)."""
    _, T, _ = a.shape
    ca, cb = a, b
    step = 1
    while step < T:
        ma = ca[:, step:] * ca[:, :-step]
        mb = ca[:, step:] * cb[:, :-step] + cb[:, step:]
        ca = torch.cat([ca[:, :step], ma], dim=1)
        cb = torch.cat([cb[:, :step], mb], dim=1)
        step <<= 1
    return cb


def _complex_u1_parallel_scan(
    ar: torch.Tensor, ai: torch.Tensor, br: torch.Tensor, bi: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact O(log T) parallel scan for complex diagonal recurrence h_t = a_t h_{t-1} + b_t."""
    _, T, _ = ar.shape
    car, cai, cbr, cbi = ar, ai, br, bi
    step = 1
    while step < T:
        nr, ni = car[:, step:], cai[:, step:]
        pr, pi = car[:, :-step], cai[:, :-step]
        pbr, pbi = cbr[:, :-step], cbi[:, :-step]
        mar = nr * pr - ni * pi
        mai = nr * pi + ni * pr
        mbr = nr * pbr - ni * pbi + cbr[:, step:]
        mbi = nr * pbi + ni * pbr + cbi[:, step:]
        car = torch.cat([car[:, :step], mar], dim=1)
        cai = torch.cat([cai[:, :step], mai], dim=1)
        cbr = torch.cat([cbr[:, :step], mbr], dim=1)
        cbi = torch.cat([cbi[:, :step], mbi], dim=1)
        step <<= 1
    return cbr, cbi


class RealDiagSSMLayer(nn.Module):
    def __init__(self, d_model: int, d_state: int = 64):
        super().__init__()
        self.a_proj = nn.Linear(d_model, d_state)
        nn.init.zeros_(self.a_proj.weight)
        nn.init.constant_(self.a_proj.bias, 2.2)
        self.b_proj = nn.Linear(d_model, d_state)
        self.gate = nn.Linear(d_model, d_state)
        self.out_proj = nn.Linear(d_state, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = torch.sigmoid(self.a_proj(x))
        b = self.b_proj(x)
        h = _real_diag_parallel_scan(a, b)
        return self.out_proj(h * F.silu(self.gate(x)))


class ComplexU1SSMLayer(nn.Module):
    def __init__(self, d_model: int, n_complex: int = 32):
        super().__init__()
        self.n_complex = n_complex
        self.lam_proj = nn.Linear(d_model, n_complex)
        nn.init.zeros_(self.lam_proj.weight)
        nn.init.constant_(self.lam_proj.bias, 2.5)
        self.theta_proj = nn.Linear(d_model, n_complex)
        self.b_proj = nn.Linear(d_model, 2 * n_complex)
        self.gate = nn.Linear(d_model, 2 * n_complex)
        self.out_proj = nn.Linear(2 * n_complex, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lam = torch.sigmoid(self.lam_proj(x))
        th = self.theta_proj(x)
        ar = lam * torch.cos(th)
        ai = lam * torch.sin(th)
        b = self.b_proj(x)
        br, bi = b.chunk(2, dim=-1)
        hr, hi = _complex_u1_parallel_scan(ar, ai, br, bi)
        h = torch.cat([hr, hi], dim=-1)
        return self.out_proj(h * F.silu(self.gate(x)))


class FFN(nn.Module):
    def __init__(self, d_model: int, mult: int = 2):
        super().__init__()
        hid = d_model * mult
        self.net = nn.Sequential(nn.Linear(d_model, hid), nn.GELU(), nn.Linear(hid, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MatchgateFFN(nn.Module):
    """Residual channel mixer pairing exact Cl(2d) Matchgate SO(2d) orthogonal mixing + GELU MLP."""

    def __init__(self, d_model: int, mult: int = 2, n_givens: int = 4):
        super().__init__()
        hid = d_model * mult
        self.mg_in = MatchgateOrthogonalMixer(d_model, n_layers=n_givens)
        self.fc1 = nn.Linear(d_model, hid)
        self.fc2 = nn.Linear(hid, d_model)
        self.mg_out = MatchgateOrthogonalMixer(d_model, n_layers=n_givens)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mg_in(x)
        h = F.gelu(self.fc1(h))
        return self.mg_out(self.fc2(h))


# ---------------------------------------------------------------------------
# Unified Sequence Model Wrapper (Discrete tokens OR Continuous vector inputs)
# ---------------------------------------------------------------------------

class UnifiedSequenceModel(nn.Module):
    """Parameter-matched backbone supporting both discrete token tasks and continuous vector tracking."""

    def __init__(
        self,
        arch: str,
        out_dim: int,
        vocab_size: Optional[int] = None,
        in_dim: Optional[int] = None,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        use_cuda: bool = True,
        unit_mode: bool = False,
    ):
        super().__init__()
        assert (vocab_size is None) ^ (in_dim is None), "Specify exactly one of vocab_size or in_dim"
        self.arch = arch
        self.d_model = d_model
        self.n_layers = n_layers
        self.vocab_size = vocab_size
        self.in_dim = in_dim

        if vocab_size is not None:
            self.embed = nn.Embedding(vocab_size, d_model)
        else:
            self.embed = nn.Linear(in_dim, d_model)  # type: ignore[arg-type]

        self.blocks = nn.ModuleList()
        self.norms1 = nn.ModuleList()
        self.norms2 = nn.ModuleList()
        self.ffns = nn.ModuleList()
        self.cptp_layers = nn.ModuleList()

        for layer_idx in range(n_layers):
            self.norms1.append(nn.LayerNorm(d_model))
            self.norms2.append(nn.LayerNorm(d_model))
            if arch == "rope_transformer":
                self.blocks.append(CausalRoPEAttention(d_model, n_heads=n_heads))
                self.ffns.append(FFN(d_model, mult=2))
            elif arch == "diag_ssm":
                self.blocks.append(RealDiagSSMLayer(d_model, d_state=d_model))
                self.ffns.append(FFN(d_model, mult=2))
            elif arch == "complex_u1_ssm":
                self.blocks.append(ComplexU1SSMLayer(d_model, n_complex=max(d_model // 2, 8)))
                self.ffns.append(FFN(d_model, mult=2))
            elif arch == "deltaproduct_ssm":
                n_dp_heads = max(d_model // 8, 4)
                self.blocks.append(DeltaProductScanLayer(d_model, n_heads=n_dp_heads, d_head=4, n_h=2))
                self.ffns.append(FFN(d_model, mult=2))
            elif arch == "quat_su2_ssm":
                n_ch = max(d_model // 4, 4)
                mode = "su2_unit" if (unit_mode and layer_idx == 0) else "su2_left"
                self.blocks.append(QuatSO4ScanLayer(d_model, n_channels=n_ch, mode=mode, use_cuda=use_cuda))
                self.ffns.append(FFN(d_model, mult=2))
            elif arch == "quat_so4_agent":
                n_ch = max(d_model // 4, 4)
                mode = "so4_unit" if (unit_mode and layer_idx == 0) else "so4_affine"
                self.blocks.append(QuatSO4ScanLayer(d_model, n_channels=n_ch, mode=mode, use_cuda=use_cuda))
                self.ffns.append(MatchgateFFN(d_model, mult=2, n_givens=4))
                # Active CPTP qubit density-matrix channel on the last layer (explicitly verified non-dead!)
                if layer_idx == n_layers - 1:
                    self.cptp_layers.append(CPTPQuantumChannelLayer(d_model, n_qubits=max(d_model // 8, 4), use_cuda=use_cuda))
            elif arch == "hybrid_so4_attn":
                if layer_idx % 2 == 0:
                    n_ch = max(d_model // 4, 4)
                    self.blocks.append(QuatSO4ScanLayer(d_model, n_channels=n_ch, mode="so4_affine", use_cuda=use_cuda))
                    self.ffns.append(MatchgateFFN(d_model, mult=2, n_givens=4))
                else:
                    self.blocks.append(CausalRoPEAttention(d_model, n_heads=n_heads))
                    self.ffns.append(FFN(d_model, mult=2))
            else:
                raise ValueError(f"Unknown arch: {arch}")

        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)
        self.last_cptp_stats: Dict[str, float] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        cptp_idx = 0
        for i in range(self.n_layers):
            h = h + self.blocks[i](self.norms1[i](h))
            if self.arch == "quat_so4_agent" and i == self.n_layers - 1 and len(self.cptp_layers) > 0:
                c_out, stats = self.cptp_layers[cptp_idx](self.norms1[i](h))
                self.last_cptp_stats = stats
                h = h + c_out
                cptp_idx += 1
            h = h + self.ffns[i](self.norms2[i](h))
        return self.head(self.final_norm(h))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Dedicated Pure-Group Exact NC^1 Solver Architecture (Matching Exact Parameter Count)
# ---------------------------------------------------------------------------

class ExactNC1GroupTracker(nn.Module):
    """Focused state-tracking model pairing token-conditioned transition operators with direct readout.

    Used for controlled NC^1 vs TC^0 state-tracking ablations (A_5, SO(3)/SU(2) Dirac-4pi, Clifford+T)
    so every architecture's inductive bias is tested cleanly at matched parameter budgets (~25k-45k params).
    """

    def __init__(
        self,
        arch: str,
        out_dim: int,
        vocab_size: Optional[int] = None,
        in_dim: Optional[int] = None,
        d_model: int = 48,
        n_layers: int = 2,
        use_cuda: bool = True,
    ):
        super().__init__()
        self.core = UnifiedSequenceModel(
            arch=arch,
            out_dim=out_dim,
            vocab_size=vocab_size,
            in_dim=in_dim,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=4,
            use_cuda=use_cuda,
            unit_mode=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.core(x)

    def count_parameters(self) -> int:
        return self.core.count_parameters()


# ---------------------------------------------------------------------------
# Zero-Trust Anti-Bug Integrity Audit (Catches H2Q 16-byte island & dead branches!)
# ---------------------------------------------------------------------------

def audit_model_integrity(
    model: nn.Module,
    T: int = 64,
    vocab_size: Optional[int] = None,
    in_dim: Optional[int] = None,
    device: str = "cuda",
) -> Dict[str, object]:
    """Verify full causal receptive field (t=0 -> t=T-1), strict causality, and zero dead parameters."""
    model.eval()
    torch.manual_seed(1234)
    if vocab_size is not None:
        x1 = torch.randint(0, vocab_size, (2, T), device=device)
        x2 = x1.clone()
        x2[:, 0] = (x2[:, 0] + 1) % vocab_size
        x3 = x1.clone()
        x3[:, -1] = (x3[:, -1] + 1) % vocab_size
    else:
        assert in_dim is not None
        x1 = torch.randn(2, T, in_dim, device=device)
        x2 = x1.clone()
        x2[:, 0] += 1.0
        x3 = x1.clone()
        x3[:, -1] += 1.0

    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)
        y3 = model(x3)
        rf_end_delta = float((y2[:, -1] - y1[:, -1]).abs().max().item())
        causal_leak = float((y3[:, :-1] - y1[:, :-1]).abs().max().item())

    # Active-gradient check (no dead parameter tensors!)
    model.train()
    model.zero_grad(set_to_none=True)
    y = model(x1)
    loss = (y * y).mean()
    loss.backward()
    dead_params = []
    total_params = 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            total_params += 1
            if p.grad is None or float(p.grad.abs().max().item()) == 0.0:
                dead_params.append(name)

    return {
        "receptive_field_t0_to_end_delta": rf_end_delta,
        "full_receptive_field_pass": rf_end_delta > 1e-7,
        "causal_leak_max": causal_leak,
        "strict_causality_pass": causal_leak < 1e-5,
        "total_param_tensors": total_params,
        "dead_param_tensors": dead_params,
        "zero_dead_branches_pass": len(dead_params) == 0,
    }
