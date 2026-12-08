"""Configuration class for QuatSO4-v2 Phase-VI Models (Hugging Face AutoConfig compatible).

Upgrades over Phase-V QuatSO4Config while preserving every Lean-4-certified physical invariant:
  - Fused 1-GEMM input projections (`16*K` SO(4), `11*K` CPTP) + single-launch fused CUDA kernels
  - Short causal depthwise Conv1d (`k=4`) + SiLU residual on SO(4) layers (O(1) decode state)
  - Gated-DeltaNet-2 inspired decoupled erase/write gate `w_t in (0, 1)` preserving ZOH energy bound
  - Per-head QK-Norm in sparse RoPE attention layers for stable 350M + Muon training & 16K extrapolation
  - Exact algebraic Cl(2d) Matchgate SO(d) inference folding (zero extra FLOPs/launches at inference)
  - Static CUDA-Graph B=1 & batched decoding + Subspace-Orthogonal Modular Q-EvoEngine v2
"""

from __future__ import annotations

from typing import List, Optional

from transformers import PretrainedConfig


class QuatSO4v2Config(PretrainedConfig):
    model_type = "quat_so4_v2"

    def __init__(
        self,
        vocab_size: int = 32768,
        hidden_size: int = 1024,
        intermediate_size: int = 2816,
        num_hidden_layers: int = 24,
        num_attention_heads: int = 16,
        n_quat_channels: int = 256,
        attn_layers: Optional[List[int]] = None,
        cptp_layers: Optional[List[int]] = None,
        n_cptp_qubits: int = 128,
        n_matchgate_givens: int = 4,
        conv_kernel_size: int = 4,
        use_write_gate: bool = True,
        qk_norm: bool = True,
        max_position_embeddings: int = 16384,
        rope_theta: float = 50000.0,
        rms_norm_eps: float = 1e-6,
        initializer_range: float = 0.02,
        tie_word_embeddings: bool = True,
        use_cache: bool = True,
        use_cuda_scan: bool = True,
        zoh_discretize: bool = True,
        arch_mode: str = "hybrid",
        bos_token_id: int = 0,
        eos_token_id: int = 0,
        pad_token_id: int = 1,
        **kwargs,
    ):
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.n_quat_channels = int(n_quat_channels)

        if attn_layers is None:
            if arch_mode == "pure_so4":
                attn_layers = []
            elif arch_mode == "rope_baseline":
                attn_layers = list(range(num_hidden_layers))
            else:
                # 75% QuatSO4-v2 + 25% sparse RoPE attention (every 4th layer)
                if num_hidden_layers >= 4:
                    attn_layers = [i for i in range(3, num_hidden_layers, 4)]
                    if (num_hidden_layers - 1) not in attn_layers:
                        attn_layers.append(num_hidden_layers - 1)
                else:
                    attn_layers = [num_hidden_layers - 1]
        self.attn_layers = list(attn_layers)

        if cptp_layers is None:
            if arch_mode == "rope_baseline":
                cptp_layers = []
            else:
                if num_hidden_layers >= 4:
                    cptp_layers = [i for i in range(2, num_hidden_layers, 4)]
                else:
                    cptp_layers = [num_hidden_layers - 1]
        self.cptp_layers = list(cptp_layers)

        self.n_cptp_qubits = int(n_cptp_qubits)
        self.n_matchgate_givens = int(n_matchgate_givens)
        self.conv_kernel_size = int(conv_kernel_size)
        self.use_write_gate = bool(use_write_gate)
        self.qk_norm = bool(qk_norm)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_theta = float(rope_theta)
        self.rms_norm_eps = float(rms_norm_eps)
        self.initializer_range = float(initializer_range)
        self.use_cache = bool(use_cache)
        self.use_cuda_scan = bool(use_cuda_scan)
        self.zoh_discretize = bool(zoh_discretize)
        self.arch_mode = str(arch_mode)

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.auto_map = {
            "AutoConfig": "configuration_quat_so4_v2.QuatSO4v2Config",
            "AutoModelForCausalLM": "modeling_quat_so4_v2.QuatSO4v2ForCausalLM",
        }
