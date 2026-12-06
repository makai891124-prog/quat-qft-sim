"""Quaternion-encoded multi-qubit state-vector engine (pure floating-point, no injected noise).

Encoding (verified numerically against complex128 references in ``tests/test_qft.py`` and the ``exp_q*`` scripts)
--------------------------------------------------------
Every pair of amplitudes (a, b) that a single-qubit gate mixes is stored as ONE quaternion
    s = (w, x, y, z) = (Re a, -Im b, Re b, -Im a).
With the standard SU(2) <-> unit-quaternion dictionary
    U(u) = u_w I - i (u_x X + u_y Y + u_z Z)                      (SU(2))
the gate action is the Hamilton product      s' = u * s.
The complex scalar i acts by RIGHT multiplication with -k, so a relative phase e^{i phi}
is s' = s * (cos(phi) - sin(phi) k).  Controlled gates are the same two products restricted
to the control=1 subspace.  There is no complex dtype anywhere: the state is a real tensor
of shape (2,)*n + (2,) in torch.{float64,float32,float16,bfloat16}.

Precision knobs (the ONLY source of error in the study; nothing random is ever injected):
  * ``dtype``       - storage format of the amplitudes (arithmetic of one gate is done in fp64
                      and rounded once to ``dtype`` when written back)
  * ``gate_bits``   - rounding of the 4 gate-quaternion components to m explicit mantissa bits
  * ``renorm_gate`` - re-project the rounded gate quaternion onto the unit sphere S^3
"""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import numpy as np
import torch

try:
    import qcuda as _qcuda
except Exception:
    _qcuda = None

DTYPES: Dict[str, torch.dtype] = {
    "fp64": torch.float64,
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}
SQ2 = 1.0 / math.sqrt(2.0)


def cuda_sync() -> None:
    """Wait for queued GPU work (for wall-clock timing); no-op on CPU-only installs."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()

# (quaternion u, phase phi) with  gate = e^{i phi} U(u)
GATE_TABLE: Dict[str, Tuple[Tuple[float, float, float, float], float]] = {
    "I": ((1.0, 0.0, 0.0, 0.0), 0.0),
    "X": ((0.0, 1.0, 0.0, 0.0), math.pi / 2),
    "Y": ((0.0, 0.0, 1.0, 0.0), math.pi / 2),
    "Z": ((0.0, 0.0, 0.0, 1.0), math.pi / 2),
    "H": ((0.0, SQ2, 0.0, SQ2), math.pi / 2),
    "S": ((math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)), math.pi / 4),
    "Sdg": ((math.cos(math.pi / 4), 0.0, 0.0, -math.sin(math.pi / 4)), -math.pi / 4),
    "T": ((math.cos(math.pi / 8), 0.0, 0.0, math.sin(math.pi / 8)), math.pi / 8),
    "Tdg": ((math.cos(math.pi / 8), 0.0, 0.0, -math.sin(math.pi / 8)), -math.pi / 8),
}


def quantize_mantissa(x: torch.Tensor, m: int) -> torch.Tensor:
    """Round to m explicit mantissa bits (deterministic round-half-to-even)."""
    mant, exp = torch.frexp(x)
    scale = float(2 ** (m + 1))
    return torch.ldexp(torch.round(mant * scale) / scale, exp)


def axis_angle_quat(axis: Sequence[float], theta: float) -> Tuple[float, float, float, float]:
    n = np.asarray(axis, dtype=np.float64)
    n = n / np.linalg.norm(n)
    h = 0.5 * theta
    s = math.sin(h)
    return (math.cos(h), float(s * n[0]), float(s * n[1]), float(s * n[2]))


class QuatSV:
    """N-qubit state vector; qubit 0 is axis 0 (most significant bit of the basis index)."""

    def __init__(
        self,
        n: int,
        dtype: str = "fp64",
        device: str | None = None,
        gate_bits: int | None = None,
        renorm_gate: bool = False,
        track_phase: bool = True,
        use_cuda_ext: bool = True,
    ):
        self.n = n
        self.dtype_name = dtype
        self.dtype = DTYPES[dtype]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.gate_bits = gate_bits
        self.renorm_gate = renorm_gate
        self.track_phase = track_phase
        self.use_cuda_ext = use_cuda_ext
        self._ext = (
            _qcuda.load()
            if (use_cuda_ext and _qcuda is not None and self.device.type == "cuda"
                and self.dtype in (torch.float64, torch.float32) and _qcuda.available())
            else None
        )
        self.gate_count = 0
        shape = (2,) * n + (2,) if n <= 26 else (1 << n, 2)
        self.state = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.state.reshape(-1)[0] = 1.0

    # ------------------------------------------------------------------ utilities
    def clone(self) -> "QuatSV":
        out = QuatSV(self.n, self.dtype_name, str(self.device), self.gate_bits,
                     self.renorm_gate, self.track_phase, self.use_cuda_ext)
        out.state = self.state.clone()
        return out

    def set_basis(self, index: int) -> None:
        self.state.zero_()
        bits = tuple((index >> (self.n - 1 - k)) & 1 for k in range(self.n))
        self.state[bits + (0,)] = 1.0

    def set_amplitudes(self, psi: np.ndarray) -> None:
        arr = np.asarray(psi, dtype=np.complex128).reshape((2,) * self.n)
        t = torch.stack([torch.from_numpy(arr.real.copy()), torch.from_numpy(arr.imag.copy())], dim=-1)
        self.state = t.to(device=self.device, dtype=self.dtype)

    def amplitudes(self) -> np.ndarray:
        s = self.state.to(torch.float64).cpu().numpy()
        return (s[..., 0] + 1j * s[..., 1]).reshape(-1)

    def norm2(self) -> float:
        flat = self.state.reshape(-1)
        chunk = 1 << 25
        if flat.numel() <= chunk:
            s = flat.to(torch.float64)
            return float(torch.dot(s, s).item())
        acc = 0.0
        for start in range(0, flat.numel(), chunk):
            s = flat[start:start + chunk].to(torch.float64)
            acc += float(torch.dot(s, s).item())
        return acc

    def collision_prob(self) -> float:
        """Exact sum_x |psi_x|^4 accumulated in fp64 chunks (zero OOM up to n = 30)."""
        pairs = self.state.reshape(-1, 2)
        chunk = 1 << 24
        acc = 0.0
        for start in range(0, pairs.shape[0], chunk):
            blk = pairs[start:start + chunk].to(torch.float64)
            p = blk[:, 0] * blk[:, 0] + blk[:, 1] * blk[:, 1]
            acc += float(torch.dot(p, p).item())
        return acc

    def renormalize(self) -> float:
        nrm = math.sqrt(self.norm2())
        if nrm > 0:
            self.state = (self.state.to(torch.float64) / nrm).to(self.dtype)
        return nrm

    def probabilities(self) -> torch.Tensor:
        s = self.state.to(torch.float64)
        return (s[..., 0] ** 2 + s[..., 1] ** 2).reshape(-1)

    # ------------------------------------------------------------------ gate quaternion handling
    def _prep_gate(self, u: Sequence[float]) -> Tuple[float, float, float, float]:
        if self.gate_bits is None:
            return tuple(float(c) for c in u)  # type: ignore[return-value]
        t = quantize_mantissa(torch.tensor(u, dtype=torch.float64), self.gate_bits)
        if self.renorm_gate:
            t = t / torch.linalg.norm(t)
        return tuple(float(c) for c in t.tolist())  # type: ignore[return-value]

    # ------------------------------------------------------------------ the quaternion kernel
    @staticmethod
    def _hamilton_apply(V: torch.Tensor, p: int, u: Tuple[float, float, float, float], phase: float | None) -> None:
        """In place: for every amplitude pair along axis p do  s <- u * s * e^{i phase}."""
        if V.ndim == 2:
            V = V.view(1 << p, 2, -1, 2)
            p = 1
        a = V.select(p, 0)
        b = V.select(p, 1)
        dt = V.dtype
        s0 = a[..., 0].to(torch.float64)
        s1 = -b[..., 1].to(torch.float64)
        s2 = b[..., 0].to(torch.float64)
        s3 = -a[..., 1].to(torch.float64)
        uw, ux, uy, uz = u
        n0 = uw * s0 - ux * s1 - uy * s2 - uz * s3
        n1 = uw * s1 + ux * s0 + uy * s3 - uz * s2
        n2 = uw * s2 - ux * s3 + uy * s0 + uz * s1
        n3 = uw * s3 + ux * s2 - uy * s1 + uz * s0
        if phase is not None and phase != 0.0:
            c, e = math.cos(phase), -math.sin(phase)
            n0, n1, n2, n3 = n0 * c - n3 * e, n1 * c + n2 * e, n2 * c - n1 * e, n0 * e + n3 * c
        a[..., 0] = n0.to(dt)
        a[..., 1] = (-n3).to(dt)
        b[..., 0] = n2.to(dt)
        b[..., 1] = (-n1).to(dt)

    def _controlled_view(self, ctrls: Sequence[int], target: int) -> Tuple[torch.Tensor, int]:
        idx = [slice(None)] * self.n
        for c in ctrls:
            idx[c] = 1
        sub = self.state[tuple(idx)]
        shift = sum(1 for c in ctrls if c < target)
        return sub, target - shift

    # ------------------------------------------------------------------ public gate API
    def apply(self, q: int, u: Sequence[float], phase: float = 0.0, ctrls: Sequence[int] = ()) -> None:
        """Apply e^{i phase} U(u) to qubit q, optionally controlled on all ``ctrls`` being 1."""
        ut = self._prep_gate(u)
        if self._ext is not None and self.state.is_contiguous():
            cmask = 0
            for c in ctrls:
                cmask |= 1 << (self.n - 1 - c)
            eff_ph = float(phase) if (ctrls or self.track_phase) else 0.0
            self._ext.quat_1q(self.state, self.n, q, cmask, ut[0], ut[1], ut[2], ut[3], eff_ph)
        elif ctrls:
            V, p = self._controlled_view(ctrls, q)
            self._hamilton_apply(V, p, ut, phase)
        else:
            self._hamilton_apply(self.state, q, ut, phase if (self.track_phase and phase) else None)
        self.gate_count += 1

    def named(self, name: str, q: int, ctrls: Sequence[int] = ()) -> None:
        u, ph = GATE_TABLE[name]
        self.apply(q, u, ph, ctrls)

    def h(self, q): self.named("H", q)
    def x(self, q): self.named("X", q)
    def y(self, q): self.named("Y", q)
    def z(self, q): self.named("Z", q)
    def s(self, q): self.named("S", q)
    def sdg(self, q): self.named("Sdg", q)
    def t(self, q): self.named("T", q)
    def tdg(self, q): self.named("Tdg", q)
    def cx(self, c, t): self.named("X", t, (c,))
    def cz(self, a: int, b: int) -> None:
        if self._ext is not None and self.n >= 2 and a != b and self.state.is_contiguous():
            self._ext.quat_cphase(self.state, self.n, a, b, math.pi, True)
            self.gate_count += 1
        else:
            self.named("Z", b, (a,))

    def apply_2q_cz_fused(
        self,
        qa: int,
        qb: int,
        ua: Sequence[float] | None = None,
        ub: Sequence[float] | None = None,
        apply_cz: bool = True,
    ) -> None:
        """Apply U(ua) on qa, U(ub) on qb, then CZ(qa, qb) in one fused memory pass on CUDA."""
        has_a = ua is not None
        has_b = ub is not None
        uta = self._prep_gate(ua) if has_a else (1.0, 0.0, 0.0, 0.0)  # type: ignore[arg-type]
        utb = self._prep_gate(ub) if has_b else (1.0, 0.0, 0.0, 0.0)  # type: ignore[arg-type]
        if self._ext is not None and self.n >= 2 and qa != qb and self.state.is_contiguous():
            self._ext.quat_2q_cz_fused(
                self.state, self.n, qa, qb,
                uta[0], uta[1], uta[2], uta[3],
                utb[0], utb[1], utb[2], utb[3],
                has_a, has_b, apply_cz,
            )
            self.gate_count += int(has_a) + int(has_b) + int(apply_cz)
        else:
            if has_a:
                self.apply(qa, uta)
            if has_b:
                self.apply(qb, utb)
            if apply_cz:
                self.cz(qa, qb)
    def ccx(self, c1, c2, t): self.named("X", t, (c1, c2))

    def rot(self, q: int, axis: Sequence[float], theta: float, ctrls: Sequence[int] = ()) -> None:
        self.apply(q, axis_angle_quat(axis, theta), 0.0, ctrls)

    def rx(self, q, th): self.rot(q, (1, 0, 0), th)
    def ry(self, q, th): self.rot(q, (0, 1, 0), th)
    def rz(self, q, th): self.rot(q, (0, 0, 1), th)

    def cphase(self, a: int, b: int, phi: float) -> None:
        """Controlled phase diag(1,1,1,e^{i phi}) = right multiplication by e^{i phi} on |11>."""
        if self._ext is not None and self.n >= 2 and a != b and self.state.is_contiguous():
            self._ext.quat_cphase(self.state, self.n, a, b, float(phi), False)
            self.gate_count += 1
            return
        V, p = self._controlled_view((a,), b)
        one = V.select(p, 1)
        s0 = one[..., 0].to(torch.float64)
        s1 = one[..., 1].to(torch.float64)
        c, sn = math.cos(phi), math.sin(phi)
        r0 = (s0 * c - s1 * sn).to(self.dtype)
        r1 = (s0 * sn + s1 * c).to(self.dtype)
        one[..., 0] = r0
        one[..., 1] = r1
        self.gate_count += 1

    def swap(self, a: int, b: int) -> None:
        self.state = self.state.transpose(a, b).contiguous()
        self.gate_count += 1

    def permute_basis(self, perm: torch.Tensor) -> None:
        """Exact basis permutation: new[perm[i]] = old[i] (used for modular arithmetic oracles)."""
        flat = self.state.reshape(-1, 2)
        out = torch.empty_like(flat)
        out[perm] = flat
        self.state = out.reshape(self.state.shape)
        self.gate_count += 1

    def phase_oracle(self, sign_mask: torch.Tensor) -> None:
        """Multiply amplitudes with sign_mask (+-1, shape (2^n,)) - diagonal +-1 oracle, exact."""
        flat = self.state.reshape(-1, 2)
        flat *= sign_mask.to(self.state.dtype).unsqueeze(-1)
        self.gate_count += 1

    # ------------------------------------------------------------------ measurement (deterministic)
    def prob1(self, q: int) -> float:
        v = self.state.view(1 << q, 2, -1, 2) if self.state.ndim == 2 else self.state
        ax = 1 if self.state.ndim == 2 else q
        sel = v.select(ax, 1).reshape(-1)
        chunk = 1 << 24
        acc = 0.0
        for start in range(0, sel.numel(), chunk):
            s = sel[start:start + chunk].to(torch.float64)
            acc += float(torch.dot(s, s).item())
        return acc

    def project(self, q: int, outcome: int, renorm: bool = True) -> float:
        """Project qubit q onto |outcome>; returns the branch probability (before renormalisation)."""
        v = self.state.view(1 << q, 2, -1, 2) if self.state.ndim == 2 else self.state
        ax = 1 if self.state.ndim == 2 else q
        other = v.select(ax, 1 - outcome)
        other.zero_()
        p = self.norm2()
        if renorm and p > 0:
            self.state = (self.state.to(torch.float64) / math.sqrt(p)).to(self.dtype)
        return p

    def measure_argmax(self, q: int, renorm: bool = True) -> Tuple[int, float]:
        """Deterministic 'most probable branch' measurement (no random numbers)."""
        p1 = self.prob1(q)
        p_tot = self.norm2()
        out = 1 if p1 > 0.5 * p_tot else 0
        pb = self.project(q, out, renorm)
        return out, pb

    def reset_zero(self, q: int) -> Tuple[int, float]:
        out, pb = self.measure_argmax(q)
        if out == 1:
            self.x(q)
        return out, pb

    # ------------------------------------------------------------------ Pauli strings
    def apply_pauli(self, pauli: str) -> None:
        for k, ch in enumerate(pauli):
            if ch != "I":
                self.named(ch, k)

    def project_pauli(self, pauli: str, sign: int = 1, renorm: bool = False) -> float:
        """state <- (1 + sign*P)/2 state (unnormalised unless renorm); returns resulting norm^2."""
        tmp = self.clone()
        tmp.apply_pauli(pauli)
        a = self.state.to(torch.float64)
        b = tmp.state.to(torch.float64)
        self.state = (0.5 * (a + sign * b)).to(self.dtype)
        p = self.norm2()
        if renorm and p > 0:
            self.state = (self.state.to(torch.float64) / math.sqrt(p)).to(self.dtype)
        return p

    # ------------------------------------------------------------------ observables
    def expect_pauli(self, pauli: str) -> float:
        """Re <psi|P|psi> with P applied through the same quaternion kernel in fp64."""
        tmp = QuatSV(self.n, "fp64", str(self.device), None, False, True)
        tmp.state = self.state.to(torch.float64).clone()
        for k, ch in enumerate(pauli):
            if ch != "I":
                tmp.named(ch, k)
        a = self.state.to(torch.float64)
        return float(torch.sum(a * tmp.state).item())

    def marginal(self, qubits: Sequence[int]) -> torch.Tensor:
        p = self.probabilities().reshape((2,) * self.n)
        other = [k for k in range(self.n) if k not in qubits]
        return p.sum(dim=other) if other else p

    def fidelity_with(self, psi: np.ndarray) -> float:
        ref = torch.from_numpy(np.asarray(psi, dtype=np.complex128)).to(self.device)
        s = self.state.to(torch.float64).reshape(-1, 2)
        mine = torch.complex(s[:, 0], s[:, 1])
        ov = torch.vdot(ref, mine)
        return float((ov.real ** 2 + ov.imag ** 2).item())


# ---------------------------------------------------------------------------------------------
# Independent complex128 NumPy reference (used only to certify the quaternion engine)
# ---------------------------------------------------------------------------------------------
class RefSV:
    PAULI = {
        "I": np.eye(2, dtype=complex),
        "X": np.array([[0, 1], [1, 0]], dtype=complex),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
        "Z": np.array([[1, 0], [0, -1]], dtype=complex),
    }

    def __init__(self, n: int):
        self.n = n
        self.psi = np.zeros((2,) * n, dtype=np.complex128)
        self.psi[(0,) * n] = 1.0

    @staticmethod
    def su2(u: Sequence[float]) -> np.ndarray:
        w, x, y, z = u
        P = RefSV.PAULI
        return w * P["I"] - 1j * (x * P["X"] + y * P["Y"] + z * P["Z"])

    def apply1(self, q: int, U: np.ndarray, ctrls: Sequence[int] = ()) -> None:
        idx = [slice(None)] * self.n
        for c in ctrls:
            idx[c] = 1
        sub = self.psi[tuple(idx)]
        p = q - sum(1 for c in ctrls if c < q)
        moved = np.moveaxis(sub, p, 0)
        new = np.tensordot(U, moved, axes=([1], [0]))
        sub[...] = np.moveaxis(new, 0, p)

    def gate(self, name: str, q: int, ctrls: Sequence[int] = ()) -> None:
        u, ph = GATE_TABLE[name]
        self.apply1(q, np.exp(1j * ph) * self.su2(u), ctrls)

    def rot(self, q, axis, theta, ctrls=()):
        self.apply1(q, self.su2(axis_angle_quat(axis, theta)), ctrls)

    def cphase(self, a, b, phi):
        idx = [slice(None)] * self.n
        idx[a] = 1
        idx[b] = 1
        self.psi[tuple(idx)] *= np.exp(1j * phi)

    def flat(self) -> np.ndarray:
        return self.psi.reshape(-1)
