"""Multi-category class-relative objective (Eq. 1) and Lipschitz margin utilities."""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch.nn import functional as F


def spatial_pool_unit(tokens: torch.Tensor) -> torch.Tensor:
    """Spatially average patch tokens [N, D] (or [B, N, D]) and L2-normalize.

    Distributes gradients across spatial positions to preserve semantic signal
    under geometric cropping and resize-padding.
    """
    t = tokens.float()
    if t.ndim == 2:
        pooled = t.mean(dim=0)
        return F.normalize(pooled, p=2, dim=-1, eps=1e-8)
    if t.ndim == 3:
        pooled = t.mean(dim=1)
        return F.normalize(pooled, p=2, dim=-1, eps=1e-8)
    raise ValueError(f"Expected 2D [N, D] or 3D [B, N, D] token tensor, got shape {tuple(t.shape)}")


def score_prototypes(
    layer_tokens: Sequence[torch.Tensor],
    layer_prototypes: Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    """Compute class scores s_p(z, c) = mean_{u in U_{p,c}} phi_p(z)^T u for each layer p.

    Args:
        layer_tokens: Sequence over exposed layers p in P. Each item is either
            a 2D token matrix [N_p, D_p] (spatially pooled internally) or a 1D
            unit vector [D_p] (e.g., projected CLIP classification token).
        layer_prototypes: Sequence matching layer_tokens. Each item has shape
            [K, V, D_p] (V reference crops per class) or [K, D_p] (averaged
            prototypes u_bar_{p,c}) where each individual prototype u has unit L2 norm.

    Returns:
        List of 1D tensors [K] containing class scores s_p(z, c) per layer p.
    """
    if len(layer_tokens) != len(layer_prototypes) or len(layer_tokens) == 0:
        raise ValueError("layer_tokens and layer_prototypes must be non-empty and equal length")

    scores_per_layer: list[torch.Tensor] = []
    for tok, proto in zip(layer_tokens, layer_prototypes, strict=True):
        phi = spatial_pool_unit(tok) if tok.ndim >= 2 else F.normalize(tok.float(), p=2, dim=-1, eps=1e-8)
        proto_f = proto.float()
        if proto_f.ndim == 3:
            # Mean over V unit reference embeddings: [K, V, D] -> [K, D]
            u_bar = proto_f.mean(dim=1)
        elif proto_f.ndim == 2:
            u_bar = proto_f
        else:
            raise ValueError(f"Expected prototype shape [K, V, D] or [K, D], got {tuple(proto_f.shape)}")
        scores_per_layer.append(torch.mv(u_bar, phi))
    return scores_per_layer


def cqpo_list_loss(
    layer_tokens: Sequence[torch.Tensor],
    layer_prototypes: Sequence[torch.Tensor],
    target_idx: int,
    *,
    source_idx: int | None = None,
    mode: str = "list",
    temperature: float = 0.1,
) -> torch.Tensor:
    """Compute the multi-category class-relative cross-entropy objective (Eq. 1).

    Args:
        layer_tokens: Exposed visual feature tensors across p in P.
        layer_prototypes: Reference prototype bank per layer p ([K, V, D] or [K, D]).
        target_idx: Index of target class c* in [0, K).
        source_idx: Required only when mode == 'binary' (2-class target-vs-source ablation).
        mode: One of:
            - 'list': full K-category relative contrast (CQPO-List, Eq. 1).
            - 'binary': 2-category target-vs-source contrast ablation.
            - 'cosine': single-target cosine alignment ablation (-mean_p s_p(z, c*)).
        temperature: Softmax temperature tau > 0 (default 0.1).
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scores = score_prototypes(layer_tokens, layer_prototypes)
    if mode == "cosine":
        return -torch.stack([s[target_idx] for s in scores]).mean()

    if mode == "binary":
        if source_idx is None or source_idx == target_idx:
            raise ValueError("mode='binary' requires a distinct source_idx")
        target_t = torch.zeros(1, dtype=torch.long, device=scores[0].device)
        losses = [
            F.cross_entropy((s[[target_idx, source_idx]] / temperature).unsqueeze(0), target_t)
            for s in scores
        ]
        return torch.stack(losses).mean()

    if mode == "list":
        target_t = torch.tensor([target_idx], dtype=torch.long, device=scores[0].device)
        losses = [
            F.cross_entropy((s / temperature).unsqueeze(0), target_t)
            for s in scores
        ]
        return torch.stack(losses).mean()

    raise ValueError(f"Unknown objective mode: {mode!r}")


@torch.no_grad()
def feature_margin_stats(
    layer_tokens: Sequence[torch.Tensor],
    layer_prototypes: Sequence[torch.Tensor],
    target_idx: int,
    temperature: float = 0.1,
) -> dict[str, float | bool | list[float]]:
    """Compute Proposition 1 feature-level target margins and certified drift radii.

    For each layer p:
        m_p = s_p(z, c*) - max_{c != c*} s_p(z, c)
        L_p = max_c ||u_bar_{p,c}||_2 <= 1
        certified_radius_p = max(0, m_p / (2 * L_p))
        loss_lower_bound_m_p = -tau * log(exp(ell_p) - 1) if ell_p < log(2) else 0.0
    """
    scores = score_prototypes(layer_tokens, layer_prototypes)
    margins: list[float] = []
    radii: list[float] = []
    top1_flags: list[bool] = []
    loss_bounds: list[float] = []

    for s, proto in zip(scores, layer_prototypes, strict=True):
        proto_f = proto.float()
        u_bar = proto_f.mean(dim=1) if proto_f.ndim == 3 else proto_f
        lipschitz = float(u_bar.norm(p=2, dim=-1).max().item())
        target_s = float(s[target_idx].item())
        rival_mask = torch.ones_like(s, dtype=torch.bool)
        rival_mask[target_idx] = False
        max_rival = float(s[rival_mask].max().item())
        m_p = target_s - max_rival
        ell_p = float(
            F.cross_entropy(
                (s / temperature).unsqueeze(0),
                torch.tensor([target_idx], dtype=torch.long, device=s.device),
            ).item()
        )
        m_cert = -temperature * math.log(math.exp(ell_p) - 1.0) if ell_p < math.log(2.0) else 0.0
        margins.append(m_p)
        radii.append(max(0.0, m_p / (2.0 * max(lipschitz, 1e-8))))
        top1_flags.append(m_p > 0.0)
        loss_bounds.append(m_cert)

    return {
        "layer_margins": margins,
        "mean_margin": sum(margins) / len(margins),
        "certified_drift_radii": radii,
        "loss_certified_margins": loss_bounds,
        "unanimous_top1": all(top1_flags),
    }
