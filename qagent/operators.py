"""Core Quantum-Coupled Neural Compute Operators accelerated by fused CUDA sm_89 kernels.

Every operator is strictly differentiable, algebraically grounded, and verified against
exact sequential references and float64 finite-difference gradchecks:
  1. so4_scan / QuatSO4ScanLayer: Non-abelian SO(4) = (S^3 x S^3)/Z_2 paired unit-quaternion
     selective associative parallel scan (Icosian + HyperWorld synthesis, NC^1-complete).
  2. CPTPQuantumChannelLayer: Physical single-qubit density-matrix / Bloch-vector Kraus channel
     guaranteed completely positive & trace-preserving via Fujiwara-Algoet tetrahedral bounds.
  3. MatchgateOrthogonalMixer: Exact Cl(2d) brick-wall Givens-rotor SO(2d) orthogonal mixer
     (M^T M = I identically by construction, zero orthogonality-loss contradiction).
  4. DiffPauliPropLayer: PADO-Pauli-inspired GPU-compiled differentiable Pauli propagation
     computing batched expectation values <O(theta)> and exact autograd gradients.
  5. DeltaProductScanLayer: 2025 generalized Householder product SSM baseline (n_h=2).
  6. UTF8ByteCodec: 100% lossless UTF-8 byte codec (supports CJK, ASCII, symbols cleanly).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import qcuda


# ---------------------------------------------------------------------------
# Basic quaternion primitives & CUDA-dispatched autograd functions
# ---------------------------------------------------------------------------

def qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product on last dimension (..., 4)."""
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
    """Quaternion conjugate (w, -x, -y, -z) without host-device transfers."""
    aw, ax, ay, az = a.unbind(-1)
    return torch.stack([aw, -ax, -ay, -az], dim=-1)


def so4_act(qL: torch.Tensor, h: torch.Tensor, qR: torch.Tensor) -> torch.Tensor:
    """Two-sided SO(4) paired quaternion action: qL * h * conj(qR)."""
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
        ext = qcuda.load()
        ctx.save_for_backward(w)
        return ext.qexp_fwd(w)

    @staticmethod
    def backward(ctx, gq: torch.Tensor) -> torch.Tensor:
        (w,) = ctx.saved_tensors
        ext = qcuda.load()
        return ext.qexp_bwd(gq, w)


def qexp(w: torch.Tensor, use_cuda: bool = True) -> torch.Tensor:
    """Lie exponential R^3 -> S^3; uses fused sm_89 CUDA kernel when available."""
    if use_cuda and w.is_cuda and w.dtype in (torch.float32, torch.float64) and qcuda.available():
        return _QExpCUDAFn.apply(w)
    return qexp_torch(w)


def so4_scan_torch_parallel(
    qL: torch.Tensor,
    qR: torch.Tensor,
    lam: torch.Tensor,
    b: torch.Tensor,
    h0: torch.Tensor,
) -> torch.Tensor:
    """Exact O(log T) Blelloch/Hillis-Steele associative parallel scan in PyTorch."""
    B, T, K, _ = qL.shape
    # Pad leading step with h0 as affine element (qL=1, qR=1, lam=0, b=h0)
    cL = qL
    cR = qR
    cl = lam
    cb = b
    step = 1
    while step < T:
        pL = cL[:, :-step]
        pR = cR[:, :-step]
        pl = cl[:, :-step]
        pb = cb[:, :-step]

        nL = cL[:, step:]
        nR = cR[:, step:]
        nl = cl[:, step:]
        nb = cb[:, step:]

        mL = qmul(nL, pL)
        mR = qmul(nR, pR)
        ml = nl * pl
        mb = nl.unsqueeze(-1) * so4_act(nL, pb, nR) + nb

        cL = torch.cat([cL[:, :step], mL], dim=1)
        cR = torch.cat([cR[:, :step], mR], dim=1)
        cl = torch.cat([cl[:, :step], ml], dim=1)
        cb = torch.cat([cb[:, :step], mb], dim=1)
        step <<= 1

    # Apply accumulated prefix map (cL_t, cR_t, cl_t, cb_t) to initial state h0
    return cl.unsqueeze(-1) * so4_act(cL, h0.unsqueeze(1), cR) + cb


def so4_scan_torch_seq(
    qL: torch.Tensor,
    qR: torch.Tensor,
    lam: torch.Tensor,
    b: torch.Tensor,
    h0: torch.Tensor,
) -> torch.Tensor:
    """Reference sequential SO(4) affine recurrence (for exact verification)."""
    _, T, _, _ = qL.shape
    h = h0
    outs = []
    for t in range(T):
        h = lam[:, t, :, None] * so4_act(qL[:, t], h, qR[:, t]) + b[:, t]
        outs.append(h)
    return torch.stack(outs, dim=1)


class _SO4ScanCUDAFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qL: torch.Tensor, qR: torch.Tensor, lam: torch.Tensor, b: torch.Tensor, h0: torch.Tensor):
        ext = qcuda.load()
        h = ext.so4_scan_fwd(qL, qR, lam, b, h0)
        ctx.save_for_backward(qL, qR, lam, h, h0)
        return h

    @staticmethod
    def backward(ctx, gh: torch.Tensor):
        qL, qR, lam, h, h0 = ctx.saved_tensors
        ext = qcuda.load()
        dqL, dqR, dlam, db, dh0 = ext.so4_scan_bwd(qL, qR, lam, h, h0, gh)
        return dqL, dqR, dlam, db, dh0


def so4_scan(
    qL: torch.Tensor,
    qR: torch.Tensor,
    lam: torch.Tensor,
    b: torch.Tensor,
    h0: torch.Tensor,
    use_cuda: bool = True,
) -> torch.Tensor:
    """Fused sm_89 CUDA SO(4) paired-quaternion associative scan (PyTorch fallback on CPU)."""
    if use_cuda and qL.is_cuda and qL.dtype in (torch.float32, torch.float64) and qcuda.available():
        return _SO4ScanCUDAFn.apply(qL, qR, lam, b, h0)
    return so4_scan_torch_parallel(qL, qR, lam, b, h0)


# ---------------------------------------------------------------------------
# 1. QuatSO4ScanLayer (Icosian + HyperWorld non-abelian SO(4) SSM)
# ---------------------------------------------------------------------------

class QuatSO4ScanLayer(nn.Module):
    """Non-abelian SO(4) = (S^3 x S^3)/Z_2 selective parallel-scan state-space layer.

    Modes:
      - mode="so4_affine": h_t = lam_t * (qL_t h_{t-1} qR_t*) + b_t  (general LM / control)
      - mode="su2_left":   h_t = lam_t * (qL_t h_{t-1}) + b_t        (single-sided SU(2) ablation)
      - mode="so4_unit":   pure multiplicative group product on S^3 x S^3 with zero decay
                           (lam=1, b=0) + bilinear sign-invariant readout Q_L x Q_R (NC^1 exact)
      - mode="su2_unit":   pure left-SU(2) group product with quadratic readout q q^T
    """

    def __init__(
        self,
        d_model: int,
        n_channels: int = 16,
        mode: str = "so4_affine",
        use_cuda: bool = True,
        init_omega_scale: float = 0.5,
    ):
        super().__init__()
        if mode not in ("so4_affine", "su2_left", "so4_unit", "su2_unit"):
            raise ValueError(f"Unknown mode: {mode}")
        self.d_model = d_model
        self.n_channels = n_channels
        self.mode = mode
        self.use_cuda = use_cuda

        two_sided = mode in ("so4_affine", "so4_unit")
        self.two_sided = two_sided
        self.unit_only = mode in ("so4_unit", "su2_unit")

        self.omega_L = nn.Linear(d_model, n_channels * 3)
        nn.init.normal_(self.omega_L.weight, 0.0, init_omega_scale / math.sqrt(max(d_model, 1)))
        nn.init.zeros_(self.omega_L.bias)

        if two_sided:
            self.omega_R = nn.Linear(d_model, n_channels * 3)
            nn.init.normal_(self.omega_R.weight, 0.0, init_omega_scale / math.sqrt(max(d_model, 1)))
            nn.init.zeros_(self.omega_R.bias)
        else:
            self.omega_R = None

        if not self.unit_only:
            self.lam_proj = nn.Linear(d_model, n_channels)
            nn.init.zeros_(self.lam_proj.weight)
            # Multi-scale decay timescales (Mamba/HiPPO-style): sigmoid([1.5..4.2]) in [0.82, 0.985]
            with torch.no_grad():
                self.lam_proj.bias.copy_(torch.linspace(1.5, 4.2, n_channels))
            self.b_proj = nn.Linear(d_model, n_channels * 4)
            self.out_gate = nn.Linear(d_model, n_channels * 4)
            self.out_proj = nn.Linear(n_channels * 4, d_model)
            # Initial state h0 initialized to unit scalar quaternion (1, 0, 0, 0)
            h0_init = torch.zeros(1, n_channels, 4)
            h0_init[..., 0] = 1.0
            self.h0 = nn.Parameter(h0_init)
        else:
            # Quadratic/bilinear sign-invariant readout + raw spinor channels
            feat_per_ch = 16 if two_sided else 10
            self.out_proj = nn.Linear(n_channels * (feat_per_ch + 4), d_model)

    def forward(self, x: torch.Tensor, h0: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (B, T, d_model) -> (B, T, d_model)."""
        B, T, _ = x.shape
        K = self.n_channels
        wL = self.omega_L(x).view(B, T, K, 3)
        qL = qexp(wL, use_cuda=self.use_cuda)

        if self.two_sided:
            wR = self.omega_R(x).view(B, T, K, 3)
            qR = qexp(wR, use_cuda=self.use_cuda)
        else:
            qR = torch.zeros_like(qL)
            qR[..., 0] = 1.0

        if self.unit_only:
            # Pure group scan: track left product P_t = qL_t P_{t-1} and right product Q_t = qR_t Q_{t-1}
            ones = torch.ones((B, T, K), device=x.device, dtype=x.dtype)
            zeros_b = torch.zeros_like(qL)
            ident_q = torch.zeros_like(qL)
            ident_q[..., 0] = 1.0
            h_init = torch.zeros((B, K, 4), device=x.device, dtype=x.dtype)
            h_init[..., 0] = 1.0
            P = so4_scan(qL, ident_q, ones, zeros_b, h_init, use_cuda=self.use_cuda)
            if self.two_sided:
                Q = so4_scan(qR, ident_q, ones, zeros_b, h_init, use_cuda=self.use_cuda)
                # Bilinear P (x) Q is invariant under (P, Q) -> (-P, -Q) (exact SO(4) / SO(3) / A_5 quotient)
                # while raw spinor P preserves 4pi SU(2) Dirac-belt parity (strictly non-redundant with P (x) Q!)
                bilin = (P.unsqueeze(-1) * Q.unsqueeze(-2)).reshape(B, T, K, 16)
                feats = torch.cat([bilin, P], dim=-1).reshape(B, T, -1)
            else:
                # Upper triangle of P P^T (10 sign-invariant quadratic features) + raw spinor P
                idx_i = [0, 0, 0, 0, 1, 1, 1, 2, 2, 3]
                idx_j = [0, 1, 2, 3, 1, 2, 3, 2, 3, 3]
                quad = P[..., idx_i] * P[..., idx_j]
                feats = torch.cat([quad, P], dim=-1).reshape(B, T, -1)
            return self.out_proj(feats)

        lam = torch.sigmoid(self.lam_proj(x))  # (B, T, K) in (0, 1)
        b = self.b_proj(x).view(B, T, K, 4)
        init = self.h0.expand(B, -1, -1) if h0 is None else h0
        h = so4_scan(qL, qR, lam, b, init, use_cuda=self.use_cuda)
        gate = F.silu(self.out_gate(x)).view(B, T, K, 4)
        y = (h * gate).reshape(B, T, K * 4)
        return self.out_proj(y)


# ---------------------------------------------------------------------------
# 2. CPTPQuantumChannelLayer (2026 CPTP-SSM: Physical Qubit Kraus Channel)
# ---------------------------------------------------------------------------

class CPTPQuantumChannelLayer(nn.Module):
    """Completely Positive Trace-Preserving (CPTP) single-qubit Bloch-channel SSM.

    Each channel k maintains a valid qubit Bloch vector r_t in B^3 (||r_t|| <= 1),
    corresponding to density matrix rho_t = (I + r_t . sigma)/2 with Tr(rho_t) = 1 and rho_t >= 0.
    Transition:
      r_t = R(q_t) (s_t * r_{t-1}) + d_t,
    where R(q_t) in SO(3) is an exact unit-quaternion sandwich rotation (q * (0, r) * conj(q)),
    and (s_t, d_t) satisfy a sufficient Fujiwara-Algoet CPTP contraction condition:
      s_t in [0, 1]^3 inside the Pauli tetrahedron (parametrized as convex combination of
      identity + dephasing + depolarizing Kraus channels) and ||d_t|| <= 1 - max(s_t).
    """

    def __init__(self, d_model: int, n_qubits: int = 8, use_cuda: bool = True):
        super().__init__()
        self.d_model = d_model
        self.n_qubits = n_qubits
        self.use_cuda = use_cuda

        self.omega_proj = nn.Linear(d_model, n_qubits * 3)
        # Convex weights over 4 physical Kraus channels: (I, X, Y, Z) -> automatically Fujiwara-Algoet CPTP!
        self.kraus_logits = nn.Linear(d_model, n_qubits * 4)
        nn.init.zeros_(self.kraus_logits.weight)
        nn.init.tensor_ if False else None
        with torch.no_grad():
            self.kraus_logits.bias.zero_()
            self.kraus_logits.bias[0::4] = 2.5  # start near unitary coherent channel

        self.amp_damp = nn.Linear(d_model, n_qubits)
        nn.init.zeros_(self.amp_damp.weight)
        nn.init.constant_(self.amp_damp.bias, -3.0)

        self.drive_dir = nn.Linear(d_model, n_qubits * 3)
        self.out_proj = nn.Linear(n_qubits * 3, d_model)

    def _bloch_params(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        K = self.n_qubits
        q = qexp(self.omega_proj(x).view(B, T, K, 3), use_cuda=self.use_cuda)
        # Pauli channel probabilities p = (p0, px, py, pz) on simplex -> guaranteed CPTP!
        p = F.softmax(self.kraus_logits(x).view(B, T, K, 4), dim=-1)
        p0, px, py, pz = p.unbind(-1)
        # Pauli channel eigenvalues on Bloch axes (strictly inside Fujiwara-Algoet tetrahedron!)
        # For uniform contraction in fused SO(4) scan, use isotropic depolarizing factor s_iso
        # plus amplitude-damping gamma in [0, 1):
        #   lam_eff = (1 - gamma) * (1 - 4/3 * (1 - p0)) clipped to [0, 1 - gamma]
        # More generally, convex combination of unitary + depolarizing + reset-to-pure-state |psi(u)>:
        #   rho -> (1 - gamma) * [p_u U rho U^dag + (1 - p_u) I/2] + gamma * |psi><psi|
        # This is ALWAYS a valid CPTP channel (convex combination of unitary, depolarizing, replacement)!
        p_coh = p0  # coherent weight in (0, 1)
        gamma = torch.sigmoid(self.amp_damp(x))  # replacement weight in (0, 1)
        lam = (1.0 - gamma) * p_coh  # contraction in (0, 1)
        # Pure target Bloch vector n_t with ||n_t|| <= 1
        d_raw = self.drive_dir(x).view(B, T, K, 3)
        d_norm = torch.sqrt((d_raw * d_raw).sum(dim=-1, keepdim=True) + 1e-8)
        n_unit = d_raw / torch.clamp(d_norm, min=1.0)
        drift = gamma.unsqueeze(-1) * n_unit  # ||drift|| <= gamma <= 1 - lam!
        return q, lam, drift

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Returns (output (B, T, d_model), physicality_stats)."""
        B, T, _ = x.shape
        K = self.n_qubits
        q, lam, drift = self._bloch_params(x)
        # Embed pure Bloch vector r in imaginary quaternion (0, rx, ry, rz)
        # Sandwich action q * (0, r) * conj(q) keeps scalar part = 0 identically!
        b = torch.cat([torch.zeros_like(drift[..., :1]), drift], dim=-1)
        h0 = torch.zeros((B, K, 4), device=x.device, dtype=x.dtype)
        h0[..., 3] = 1.0  # start in |0><0| => Bloch vector (0, 0, +1)
        h = so4_scan(q, q, lam, b, h0, use_cuda=self.use_cuda)
        bloch = h[..., 1:]  # (B, T, K, 3)
        with torch.no_grad():
            max_norm = float(bloch.norm(dim=-1).max().item())
            max_scalar_leak = float(h[..., 0].abs().max().item())
        stats = {"max_bloch_norm": max_norm, "max_scalar_leak": max_scalar_leak}
        return self.out_proj(bloch.reshape(B, T, K * 3)), stats


# ---------------------------------------------------------------------------
# 3. MatchgateOrthogonalMixer (Cl(2d) Free-Fermion Brick-Wall Givens Mixer)
# ---------------------------------------------------------------------------

class MatchgateOrthogonalMixer(nn.Module):
    """Exact SO(d) orthogonal channel mixer via n_layers of brick-wall Givens 2x2 rotors.

    Exact orthogonality M^T M = I holds at EVERY step without any penalty loss,
    matching the Cl(2n) free-fermion matchgate SO(2n) circuit algebra.
    """

    def __init__(self, d_model: int, n_layers: int = 4):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("MatchgateOrthogonalMixer requires even d_model")
        self.d_model = d_model
        self.n_layers = n_layers
        # Even pairs: (0,1),(2,3),... (d/2 pairs); Odd pairs: (1,2),(3,4),... (d/2 - 1 pairs)
        self.thetas = nn.ParameterList()
        for l in range(n_layers):
            n_pairs = d_model // 2 if (l % 2 == 0) else (d_model // 2 - 1)
            p = nn.Parameter(torch.empty(n_pairs))
            nn.init.uniform_(p, -0.35, 0.35)
            self.thetas.append(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x
        for l, theta in enumerate(self.thetas):
            c = torch.cos(theta)
            s = torch.sin(theta)
            if l % 2 == 0:
                a = y[..., 0::2]
                b = y[..., 1::2]
                na = c * a - s * b
                nb = s * a + c * b
                y = torch.stack([na, nb], dim=-1).flatten(-2)
            else:
                first = y[..., :1]
                last = y[..., -1:]
                mid = y[..., 1:-1]
                a = mid[..., 0::2]
                b = mid[..., 1::2]
                na = c * a - s * b
                nb = s * a + c * b
                y = torch.cat([first, torch.stack([na, nb], dim=-1).flatten(-2), last], dim=-1)
        return y


# ---------------------------------------------------------------------------
# 4. DiffPauliPropLayer (PADO-Pauli-inspired GPU-compiled Differentiable Pauli Prop)
# ---------------------------------------------------------------------------

class DiffPauliPropLayer(nn.Module):
    """Compiled Differentiable GPU Pauli-Propagation Layer (PADO-Pauli style).

    Given a fixed circuit ansatz of alternating parameterized single-qubit rotations
    (Rx/Ry/Rz) and entangling Rzz(phi) gates on n_qubits plus target Pauli observables,
    this layer compiles the Heisenberg Pauli-branching DAG ONCE at init (up to max_weight)
    into compact GPU gather/scatter ops. Forward then evaluates exact/truncated expectation
    values <0| U^dag(theta) O U(theta) |0> across an entire batch (B, P) in parallel with
    full PyTorch autograd gradients d<O>/d(theta)!
    """

    def __init__(
        self,
        n_qubits: int,
        edges: Sequence[Tuple[int, int]],
        depth: int = 2,
        observables: Optional[Sequence[str]] = None,
        max_weight: int = 4,
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.edges = list(edges)
        self.depth = depth
        self.max_weight = max_weight
        if observables is None:
            observables = ["I" * q + "Z" + "I" * (n_qubits - 1 - q) for q in range(n_qubits)]
        self.observables = list(observables)

        # Build gate schedule: each layer has Rx on every qubit, Ry on every qubit, Rzz on every edge.
        # Each gate has (kind, qubits, param_idx)
        self.gates: List[Tuple[str, Tuple[int, ...], int]] = []
        p_idx = 0
        for _ in range(depth):
            for q in range(n_qubits):
                self.gates.append(("RX", (q,), p_idx))
                p_idx += 1
            for q in range(n_qubits):
                self.gates.append(("RY", (q,), p_idx))
                p_idx += 1
            for (u, v) in self.edges:
                self.gates.append(("RZZ", (u, v), p_idx))
                p_idx += 1
        self.n_params = p_idx

        # Compile Heisenberg backward propagation DAG for each observable
        # Each compiled stage maps active Pauli strings -> next set via exact trig rules:
        #   U_P^dag(th) Q U_P(th) = Q                       if [P, Q] = 0
        #                         = cos(th) Q + i sin(th) P Q  if {P, Q} = 0
        self._compile_dag()

    @staticmethod
    def _parse_pauli(s: str) -> Tuple[int, int]:
        xm = zm = 0
        for q, ch in enumerate(s):
            bit = 1 << q
            if ch in ("X", "Y"):
                xm |= bit
            if ch in ("Z", "Y"):
                zm |= bit
        return xm, zm

    @staticmethod
    def _weight(xm: int, zm: int) -> int:
        return (xm | zm).bit_count()

    @staticmethod
    def _anticommutes(px: int, pz: int, qx: int, qz: int) -> bool:
        return (((px & qz) ^ (pz & qx)).bit_count() & 1) == 1

    @staticmethod
    def _pauli_comm_sign(px: int, pz: int, qx: int, qz: int) -> Tuple[int, int, float]:
        """Compute i * P * Q when {P, Q} = 0. Returns (rx, rz, real_sign in {+1, -1}).

        Using per-qubit Pauli product:
          X*Y = iZ -> i*(X*Y) = -Z ; Y*X = -iZ -> i*(Y*X) = +Z
          Y*Z = iX -> i*(Y*Z) = -X ; Z*Y = -iX -> i*(Z*Y) = +X
          Z*X = iY -> i*(Z*X) = -Y ; X*Z = -iY -> i*(X*Z) = +Y
        """
        # Accumulate power of i for P * Q, then multiply by i (+1 power of i)
        # Map (px_b, pz_b) -> 0=I, 1=X, 2=Z, 3=Y
        i_pow = 1  # leading factor i in +i sin(th) P Q
        mask = (px | pz | qx | qz)
        while mask:
            lsb = mask & -mask
            mask ^= lsb
            a = (1 if (px & lsb) else 0) | (2 if (pz & lsb) else 0)
            b = (1 if (qx & lsb) else 0) | (2 if (qz & lsb) else 0)
            if a == 0 or b == 0 or a == b:
                continue
            # Cyclic: X(1)*Y(3)=+iZ, Y(3)*Z(2)=+iX, Z(2)*X(1)=+iY
            if (a, b) in ((1, 3), (3, 2), (2, 1)):
                i_pow += 1
            else:
                i_pow += 3
        i_pow &= 3
        assert i_pow in (0, 2), f"Expected real sign, got i^{i_pow}"
        sign = 1.0 if i_pow == 0 else -1.0
        return px ^ qx, pz ^ qz, sign

    def _compile_dag(self) -> None:
        # Union of observables: track a single shared active Pauli list across all observables
        # Initial coefficient matrix C0 has shape (n_obs, n_init)
        init_strings: List[Tuple[int, int]] = []
        idx_map: Dict[Tuple[int, int], int] = {}
        init_rows = []
        for obs in self.observables:
            key = self._parse_pauli(obs)
            if key not in idx_map:
                idx_map[key] = len(init_strings)
                init_strings.append(key)
            init_rows.append(idx_map[key])

        self._init_obs_idx = init_rows
        self._init_size = len(init_strings)

        active = list(init_strings)
        self.compiled_stages: List[dict] = []

        # Heisenberg evolution applies gates in REVERSE order: U^dag O U
        for kind, qubits, pidx in reversed(self.gates):
            if kind == "RX":
                px, pz = 1 << qubits[0], 0
            elif kind == "RY":
                b = 1 << qubits[0]
                px, pz = b, b
            elif kind == "RZZ":
                px, pz = 0, (1 << qubits[0]) | (1 << qubits[1])
            else:
                raise ValueError(kind)

            next_map: Dict[Tuple[int, int], int] = {}
            next_list: List[Tuple[int, int]] = []

            def get_id(k: Tuple[int, int]) -> int:
                if k not in next_map:
                    next_map[k] = len(next_list)
                    next_list.append(k)
                return next_map[k]

            comm_src, comm_dst = [], []
            anti_src, anti_cos_dst = [], []
            anti_sin_src, anti_sin_dst, anti_sin_sgn = [], [], []

            for i, (qx, qz) in enumerate(active):
                if not self._anticommutes(px, pz, qx, qz):
                    comm_src.append(i)
                    comm_dst.append(get_id((qx, qz)))
                else:
                    anti_src.append(i)
                    anti_cos_dst.append(get_id((qx, qz)))
                    rx, rz, sgn = self._pauli_comm_sign(px, pz, qx, qz)
                    if self._weight(rx, rz) <= self.max_weight:
                        anti_sin_src.append(i)
                        anti_sin_dst.append(get_id((rx, rz)))
                        anti_sin_sgn.append(sgn)

            self.compiled_stages.append(
                {
                    "param_idx": pidx,
                    "n_out": len(next_list),
                    "comm_src": torch.tensor(comm_src, dtype=torch.long),
                    "comm_dst": torch.tensor(comm_dst, dtype=torch.long),
                    "anti_src": torch.tensor(anti_src, dtype=torch.long),
                    "anti_cos_dst": torch.tensor(anti_cos_dst, dtype=torch.long),
                    "anti_sin_src": torch.tensor(anti_sin_src, dtype=torch.long),
                    "anti_sin_dst": torch.tensor(anti_sin_dst, dtype=torch.long),
                    "anti_sin_sgn": torch.tensor(anti_sin_sgn, dtype=torch.float32),
                }
            )
            active = next_list

        # Readout on |0...0>: only purely Z/I strings (xm == 0) survive with eigenvalue +1!
        z_only_idx = [i for i, (xm, _) in enumerate(active) if xm == 0]
        self.register_buffer("z_only_idx", torch.tensor(z_only_idx, dtype=torch.long))
        self.final_pauli_count = len(active)

        # Register stage index buffers so .to(device) moves them automatically
        for s_idx, st in enumerate(self.compiled_stages):
            for k in ("comm_src", "comm_dst", "anti_src", "anti_cos_dst", "anti_sin_src", "anti_sin_dst", "anti_sin_sgn"):
                self.register_buffer(f"st_{s_idx}_{k}", st[k])

    def forward(self, theta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """theta: (B, n_params) -> (expectations (B, n_obs), kept_L2 (B, n_obs))."""
        B = theta.shape[0]
        device, dtype = theta.device, theta.dtype
        n_obs = len(self.observables)

        # coeffs: (B, n_obs, n_active)
        coeffs = torch.zeros((B, n_obs, self._init_size), device=device, dtype=dtype)
        for o_i, p_i in enumerate(self._init_obs_idx):
            coeffs[:, o_i, p_i] = 1.0

        for s_idx, st in enumerate(self.compiled_stages):
            n_out = st["n_out"]
            pidx = st["param_idx"]
            th = theta[:, pidx].view(B, 1, 1)
            cs = torch.cos(th)
            sn = torch.sin(th)

            nxt = torch.zeros((B, n_obs, n_out), device=device, dtype=dtype)

            comm_src = getattr(self, f"st_{s_idx}_comm_src")
            if comm_src.numel() > 0:
                comm_dst = getattr(self, f"st_{s_idx}_comm_dst")
                nxt.index_add_(2, comm_dst, coeffs.index_select(2, comm_src))

            anti_src = getattr(self, f"st_{s_idx}_anti_src")
            if anti_src.numel() > 0:
                anti_cos_dst = getattr(self, f"st_{s_idx}_anti_cos_dst")
                nxt.index_add_(2, anti_cos_dst, cs * coeffs.index_select(2, anti_src))

            anti_sin_src = getattr(self, f"st_{s_idx}_anti_sin_src")
            if anti_sin_src.numel() > 0:
                anti_sin_dst = getattr(self, f"st_{s_idx}_anti_sin_dst")
                anti_sin_sgn = getattr(self, f"st_{s_idx}_anti_sin_sgn").to(dtype=dtype).view(1, 1, -1)
                nxt.index_add_(2, anti_sin_dst, (sn * anti_sin_sgn) * coeffs.index_select(2, anti_sin_src))

            coeffs = nxt

        kept_l2 = (coeffs * coeffs).sum(dim=-1)
        if self.z_only_idx.numel() == 0:
            exp_val = torch.zeros((B, n_obs), device=device, dtype=dtype)
        else:
            exp_val = coeffs.index_select(2, self.z_only_idx).sum(dim=-1)
        return exp_val, kept_l2


# ---------------------------------------------------------------------------
# 5. DeltaProductScanLayer (2025 Generalized Householder Product SSM Baseline)
# ---------------------------------------------------------------------------

class DeltaProductScanLayer(nn.Module):
    """2025 DeltaProduct baseline: state transitions as products of n_h generalized Householder ops.

    Per token t, applies n_h rank-1 Householder reflections:
      S_t = prod_{j=1}^{n_h} (I - beta_{t,j} k_{t,j} k_{t,j}^T) S_{t-1} + beta_{t,j} v_{t,j} k_{t,j}^T
    using head state dimension d_head (typically 4, matched to quaternion channel dim 4)
    so transition matrices live in O(d_head) / GL(d_head) with tunable expressivity n_h.
    """

    def __init__(self, d_model: int, n_heads: int = 8, d_head: int = 4, n_h: int = 2):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.n_h = n_h
        self.k_proj = nn.Linear(d_model, n_heads * n_h * d_head)
        self.v_proj = nn.Linear(d_model, n_heads * n_h * d_head)
        self.b_proj = nn.Linear(d_model, n_heads * n_h)
        # Standard DeltaNet/DeltaProduct negative bias so initial Householder step preserves long-range RF
        nn.init.constant_(self.b_proj.bias, -2.2)
        self.q_proj = nn.Linear(d_model, n_heads * d_head)
        self.out_proj = nn.Linear(n_heads * d_head, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, D, nh = self.n_heads, self.d_head, self.n_h
        k = F.normalize(self.k_proj(x).view(B, T, H, nh, D), dim=-1, eps=1e-6)
        v = self.v_proj(x).view(B, T, H, nh, D)
        beta = 2.0 * torch.sigmoid(self.b_proj(x).view(B, T, H, nh))  # in (0, 2) -> negative eigenvalues allowed!
        q = self.q_proj(x).view(B, T, H, D)

        # Build effective per-token transition A_t in R^{D x D} and injection B_t in R^{D x D}
        eye = torch.eye(D, device=x.device, dtype=x.dtype).view(1, 1, 1, D, D)
        A = eye.expand(B, T, H, D, D)
        U = torch.zeros((B, T, H, D, D), device=x.device, dtype=x.dtype)
        for j in range(nh):
            kj = k[:, :, :, j]  # (B, T, H, D)
            vj = v[:, :, :, j]
            bj = beta[:, :, :, j].unsqueeze(-1).unsqueeze(-1)
            Hj = eye - bj * torch.einsum("bthi,bthj->bthij", kj, kj)
            Uj = bj * torch.einsum("bthi,bthj->bthij", vj, kj)
            A = torch.matmul(Hj, A)
            U = torch.matmul(Hj, U) + Uj

        # Associative parallel scan over (A_t, U_t): (A2, U2) o (A1, U1) = (A2 A1, A2 U1 + U2)
        cA, cU = A, U
        step = 1
        while step < T:
            mA = torch.matmul(cA[:, step:], cA[:, :-step])
            mU = torch.matmul(cA[:, step:], cU[:, :-step]) + cU[:, step:]
            cA = torch.cat([cA[:, :step], mA], dim=1)
            cU = torch.cat([cU[:, :step], mU], dim=1)
            step <<= 1

        # State S_t = cU_t (starting from S_0 = 0, or cA_t I + cU_t); query readout y_t = S_t q_t
        S = cA + cU
        y = torch.einsum("bthij,bthj->bthi", S, q).reshape(B, T, H * D)
        return self.out_proj(y)


# ---------------------------------------------------------------------------
# 6. Lossless UTF-8 Byte Codec (Fixes H2Q-Transformer CJK destruction bug)
# ---------------------------------------------------------------------------

class UTF8ByteCodec:
    """100% lossless UTF-8 byte-level tokenizer (vocab_size = 256)."""

    vocab_size: int = 256

    @staticmethod
    def encode(text: str) -> List[int]:
        return list(text.encode("utf-8"))

    @staticmethod
    def decode(tokens: Sequence[int]) -> str:
        return bytes(int(t) & 0xFF for t in tokens).decode("utf-8", errors="replace")
