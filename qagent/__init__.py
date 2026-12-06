"""qagent: Local Quantum-Advantage Certification & Quantum-Coupled Self-Evolving AI Engine.

Integrates:
  - Fused CUDA sm_89 SO(4) paired unit-quaternion parallel scan (Icosian-class) & SU(2) Lie exp
  - Physical CPTP qubit-channel SSM (CPTP-SSM) & Cl(2d) Matchgate SO(2d) orthogonal mixers
  - Differentiable GPU-compiled Pauli propagation layer (PADO-Pauli style)
  - 5-substrate local quantum-advantage / doped-Clifford / [[5,1,3]] QEC certification engine
  - Verifier-gated real-time self-evolution engine (Lie-Group TTT + DGM/AlphaEvolve Archive)
"""

from .operators import (
    CPTPQuantumChannelLayer,
    DeltaProductScanLayer,
    DiffPauliPropLayer,
    MatchgateOrthogonalMixer,
    QuatSO4ScanLayer,
    UTF8ByteCodec,
    qconj,
    qexp,
    qmul,
    so4_scan,
)

__all__ = [
    "qmul",
    "qconj",
    "qexp",
    "so4_scan",
    "QuatSO4ScanLayer",
    "CPTPQuantumChannelLayer",
    "MatchgateOrthogonalMixer",
    "DiffPauliPropLayer",
    "DeltaProductScanLayer",
    "UTF8ByteCodec",
]
