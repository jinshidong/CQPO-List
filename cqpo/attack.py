"""Gray-box CQPO-List optimization loop (Sections 3.2-3.3 and Appendix A)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from PIL import Image
import torch

from cqpo.adapters import VisionAdapter, pil_to_tensor, tensor_to_bounded_pil
from cqpo.objective import cqpo_list_loss, feature_margin_stats, spatial_pool_unit
from cqpo.transforms import attack_view_bpda, four_view_schedule


@dataclass
class AttackConfig:
    epsilon_255: int = 8
    steps: int = 300
    step_size_255: float = 1.0
    temperature: float = 0.1
    mode: str = "list"  # "list" | "binary" | "cosine"
    reference_scales: tuple[float, ...] = (1.0, 0.85, 0.7)
    seed: int = 20261030
    use_eot: bool = True


def _center_crop_scale(image: Image.Image, scale: float) -> Image.Image:
    rgb = image.convert("RGB")
    if scale >= 0.999:
        return rgb
    w, h = rgb.size
    cw = max(1, int(round(w * scale)))
    ch = max(1, int(round(h * scale)))
    left = (w - cw) // 2
    top = (h - ch) // 2
    return rgb.crop((left, top, left + cw, top + ch)).resize((w, h), Image.Resampling.BICUBIC)


@torch.no_grad()
def build_reference_prototypes(
    adapter: VisionAdapter,
    class_images: Mapping[str, Image.Image],
    categories: Sequence[str],
    scales: Sequence[float] = (1.0, 0.85, 0.7),
) -> list[torch.Tensor]:
    """Encode multi-crop reference images into unit prototype tensors [K, V, D_p] per layer p."""
    per_class_layers: list[list[list[torch.Tensor]]] = []
    for cat in categories:
        if cat not in class_images:
            raise KeyError(f"Missing reference image for category {cat!r}")
        img = class_images[cat]
        crop_layers: list[list[torch.Tensor]] = []
        for s in scales:
            crop = _center_crop_scale(img, s)
            t = pil_to_tensor(crop, device=adapter.device)
            feats = adapter.extract_layers(t)
            units = [spatial_pool_unit(f).detach() for f in feats]
            crop_layers.append(units)
        per_class_layers.append(crop_layers)

    n_layers = len(per_class_layers[0][0])
    prototypes: list[torch.Tensor] = []
    for p in range(n_layers):
        # Stack to [K, V, D_p]
        mat = torch.stack(
            [torch.stack([per_class_layers[k][v][p] for v in range(len(scales))], dim=0) for k in range(len(categories))],
            dim=0,
        )
        prototypes.append(mat)
    return prototypes


def optimize_cqpo_list(
    adapter: VisionAdapter,
    source_image: Image.Image,
    prototypes: Sequence[torch.Tensor],
    target_idx: int,
    *,
    source_idx: int | None = None,
    config: AttackConfig | None = None,
) -> dict[str, object]:
    """Run gray-box CQPO-List multi-view projected-Adam optimization on one source image.

    Returns:
        Dictionary containing the exported 8-bit PNG PIL image (`image`), verified
        integer L_inf bound (`linf_u8`), loss history (`losses`), and final
        Proposition 1 margin statistics (`margin_stats`).
    """
    cfg = config or AttackConfig()
    torch.manual_seed(cfg.seed)

    clean = pil_to_tensor(source_image, device=adapter.device)
    eps = cfg.epsilon_255 / 255.0
    lo = (clean - eps).clamp(0.0, 1.0)
    hi = (clean + eps).clamp(0.0, 1.0)

    z = clean.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=cfg.step_size_255 / 255.0, betas=(0.9, 0.999), eps=1e-8)

    losses: list[float] = []
    for step in range(1, cfg.steps + 1):
        opt.zero_grad(set_to_none=True)
        specs = four_view_schedule(step) if cfg.use_eot else [{"type": "identity"}]
        grad_accum = torch.zeros_like(z)
        step_loss = 0.0

        for slot, spec in enumerate(specs):
            view_seed = cfg.seed + step * 131 + slot * 17
            view_tensor, _ = attack_view_bpda(z, spec, seed=view_seed)
            layers = adapter.extract_layers(view_tensor)
            loss = cqpo_list_loss(
                layers,
                prototypes,
                target_idx=target_idx,
                source_idx=source_idx,
                mode=cfg.mode,
                temperature=cfg.temperature,
            )
            g = torch.autograd.grad(loss, z)[0]
            if not torch.isfinite(g).all() or not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite gradient/loss at step {step}, slot {slot}")
            grad_accum.add_(g / len(specs))
            step_loss += float(loss.detach().item()) / len(specs)

        z.grad = grad_accum
        opt.step()
        with torch.no_grad():
            z.copy_(torch.maximum(torch.minimum(z, hi), lo))
        losses.append(step_loss)

    out_img, linf_u8 = tensor_to_bounded_pil(z, clean, cfg.epsilon_255)
    assert linf_u8 <= cfg.epsilon_255, f"Integer L_inf violation: {linf_u8} > {cfg.epsilon_255}"

    with torch.no_grad():
        reloaded = pil_to_tensor(out_img, device=adapter.device)
        final_layers = adapter.extract_layers(reloaded)
        margins = feature_margin_stats(final_layers, prototypes, target_idx=target_idx, temperature=cfg.temperature)

    return {
        "image": out_img,
        "linf_u8": linf_u8,
        "losses": losses,
        "margin_stats": margins,
    }
