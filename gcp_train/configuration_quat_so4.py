"""Configuration class for QuatSO4 Phase-V Models (Hugging Face AutoConfig compatible).

Architecture built natively on Lean-4-certified quantum-coupled neural operators:
  - Paired unit-quaternion SO(4) = (S^3 x S^3)/Z_2 associative parallel scan (NC^1-complete)
  - Exact Cl(2d) Matchgate SO(d) brick-wall Givens orthogonal channel mixers (M^T M = I)
  - Physical CPTP single-qubit density-matrix / Bloch-vector Kraus channel layers (||r|| <= 1)
  - Sparse Causal RoPE Multi-Head Attention layers (optional hybrid retrieval heads)
"""

from __future__ import annotations

from typing import List, Optional

from transformers import PretrainedConfig


class QuatSO4Config(PretrainedConfig):
    model_type = "quat_so4"

    def __init__(
        self,
        vocab_size: int = 32768,
        hidden_size: int = 768,
        intermediate_size: int = 2304,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        n_quat_channels: int = 192,
        attn_layers: Optional[List[int]] = None,
        cptp_layers: Optional[List[int]] = None,
        n_cptp_qubits: int = 96,
        n_matchgate_givens: int = 4,
        max_position_embeddings: int = 8192,
        rope_theta: float = 10000.0,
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
                # Default hybrid flagship: 75% QuatSO4 + 25% sparse RoPE attention
                if num_hidden_layers >= 12:
                    attn_layers = [3, 7, 11]
                elif num_hidden_layers >= 8:
                    attn_layers = [3, 7]
                else:
                    attn_layers = [num_hidden_layers - 1]
        self.attn_layers = list(attn_layers)

        if cptp_layers is None:
            if arch_mode == "rope_baseline":
                cptp_layers = []
            else:
                if num_hidden_layers >= 12:
                    cptp_layers = [2, 6, 10]
                elif num_hidden_layers >= 6:
                    cptp_layers = [2, 5]
                else:
                    cptp_layers = [num_hidden_layers - 1]
        self.cptp_layers = list(cptp_layers)

        self.n_cptp_qubits = int(n_cptp_qubits)
        self.n_matchgate_givens = int(n_matchgate_givens)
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
            "AutoConfig": "configuration_quat_so4.QuatSO4Config",
            "AutoModelForCausalLM": "modeling_quat_so4.QuatSO4ForCausalLM",
        }
