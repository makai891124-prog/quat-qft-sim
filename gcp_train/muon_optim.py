"""Muon + AdamW Hybrid Orthogonal-Momentum Optimizer for QuatSO4-v2 & Matched 350M Ablations.

Implements Newton-Schulz quintic polar orthogonalization (Keller Jordan 2024; Moonlight 2025
RMS-matched update scaling `0.2 * sqrt(max(M, N))`) for 2D hidden weight matrices, paired with
decoupled AdamW for embeddings, lm_head, norms, biases, Matchgate Givens angles (`thetas`),
and recurrent initial states (`h0`).

Both Muon and AdamW parameter groups live inside a single `torch.optim.Optimizer` subclass so
PyTorch DDP, cosine LR scheduling (`pg['lr'] = lr * pg['lr_scale']`), gradient clipping, and
Spot-VM checkpoint save/resume work seamlessly without extra plumbing.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from torch.optim import Optimizer


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz iteration approximating the polar orthogonal factor U V^T.

    Runs in bfloat16 on CUDA for Tensor-Core speed (fp32 on CPU) while preserving exact
    singular-value equalization near 1.0 (zero SVD latency).
    """
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    orig_dtype = G.dtype
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(dtype=work_dtype)
    transposed = False
    if X.size(0) > X.size(1):
        X = X.t()
        transposed = True
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.t()
    return X.to(dtype=orig_dtype)


class MuonAdamW(Optimizer):
    """Unified Muon (2D hidden matrices) + AdamW (1D/embeddings/geometric angles) optimizer."""

    def __init__(
        self,
        param_groups: List[Dict],
        lr: float = 6e-4,
        muon_lr: Optional[float] = None,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
    ):
        defaults = dict(
            lr=lr,
            muon_lr=muon_lr if muon_lr is not None else lr * 10.0,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            use_muon=False,
            lr_scale=1.0,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group.get("use_muon", False):
                mom = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    u = g.add(buf, alpha=mom) if nesterov else buf
                    if u.ndim == 2 and min(u.shape) >= 2:
                        u_orth = zeropower_via_newtonschulz5(u, steps=ns_steps)
                        # Moonlight (2025) RMS-matched scaling aligns Muon update RMS to AdamW
                        rms_scale = 0.2 * math.sqrt(max(u.size(0), u.size(1)))
                        if wd != 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(u_orth, alpha=-lr * rms_scale)
                    else:
                        if wd != 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(u, alpha=-lr)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    state["step"] += 1
                    t = state["step"]

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)

                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bc1 = 1.0 - beta1**t
                    bc2 = 1.0 - beta2**t
                    step_size = lr / bc1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def build_muon_adamw(
    model: torch.nn.Module,
    adam_lr: float = 6e-4,
    muon_lr_mult: float = 1.5,
    weight_decay: float = 0.1,
    muon_weight_decay: float = 0.05,
    betas: Tuple[float, float] = (0.9, 0.95),
    ns_steps: int = 5,
) -> MuonAdamW:
    """Partition model parameters cleanly into Muon (2D hidden weights) and AdamW (others).

    Each group carries `lr_scale` so external cosine schedulers can simply set:
        `pg["lr"] = base_lr * pg.get("lr_scale", 1.0)`
    """
    muon_params: List[torch.nn.Parameter] = []
    adam_decay: List[torch.nn.Parameter] = []
    adam_no_decay: List[torch.nn.Parameter] = []
    seen = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_emb_or_head = ("embed" in name) or ("lm_head" in name)
        is_geom_or_1d = (
            p.ndim != 2
            or "norm" in name
            or "bias" in name
            or "thetas" in name
            or "conv" in name
            or name.endswith(".h0")
            or min(p.shape) < 16
        )
        if is_emb_or_head:
            adam_no_decay.append(p)
        elif is_geom_or_1d:
            adam_no_decay.append(p)
        else:
            muon_params.append(p)

    groups = [
        {
            "params": muon_params,
            "use_muon": True,
            "lr": adam_lr * muon_lr_mult,
            "lr_scale": muon_lr_mult,
            "weight_decay": muon_weight_decay,
            "momentum": 0.95,
            "nesterov": True,
            "ns_steps": ns_steps,
        },
        {
            "params": adam_decay,
            "use_muon": False,
            "lr": adam_lr,
            "lr_scale": 1.0,
            "weight_decay": weight_decay,
            "betas": betas,
            "eps": 1e-8,
        },
        {
            "params": adam_no_decay,
            "use_muon": False,
            "lr": adam_lr,
            "lr_scale": 1.0,
            "weight_decay": 0.0,
            "betas": betas,
            "eps": 1e-8,
        },
    ]
    groups = [g for g in groups if len(g["params"]) > 0]
    return MuonAdamW(groups, lr=adam_lr, betas=betas, weight_decay=weight_decay)
