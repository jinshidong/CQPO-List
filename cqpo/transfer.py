"""Auxiliary black-box transfer CQPO-List via external CLIP encoders (Appendix D)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from cqpo.adapters import ExternalCLIPEnsemble, pil_to_tensor, tensor_to_bounded_pil
from cqpo.objective import cqpo_list_loss
from cqpo.transforms import attack_view_bpda, four_view_schedule


@dataclass
class TransferConfig:
    epsilon_255: int = 8
    steps: int = 300
    step_size_255: float = 1.0
    temperature: float = 0.1
    crop_area_min: float = 0.5
    crop_area_max: float = 0.9
    aspect_min: float = 0.75
    aspect_max: float = 4.0 / 3.0
    seed: int = 20261030


def _sample_local_crop_box(
    height: int,
    width: int,
    rng: np.random.Generator,
    area_min: float = 0.5,
    area_max: float = 0.9,
    aspect_min: float = 0.75,
    aspect_max: float = 4.0 / 3.0,
) -> tuple[int, int, int, int]:
    area = height * width
    for _ in range(10):
        target_area = float(rng.uniform(area_min, area_max)) * area
        ratio = math.exp(float(rng.uniform(math.log(aspect_min), math.log(aspect_max))))
        cw = int(round(math.sqrt(target_area * ratio)))
        ch = int(round(math.sqrt(target_area / ratio)))
        if 1 <= cw <= width and 1 <= ch <= height:
            top = int(rng.integers(0, height - ch + 1))
            left = int(rng.integers(0, width - cw + 1))
            return top, left, ch, cw
    # Fallback centered crop
    side = min(height, width)
    return (height - side) // 2, (width - side) // 2, side, side


def _crop_and_resize_224(x_chw: torch.Tensor, box: tuple[int, int, int, int]) -> torch.Tensor:
    top, left, ch, cw = box
    crop = x_chw[:, top : top + ch, left : left + cw]
    return F.interpolate(crop.unsqueeze(0), size=(224, 224), mode="bicubic", align_corners=False, antialias=True).squeeze(0)


def optimize_transfer_cqpo_list(
    ensemble: ExternalCLIPEnsemble,
    source_image: Image.Image,
    class_images: Mapping[str, Image.Image],
    categories: Sequence[str],
    target_idx: int,
    *,
    config: TransferConfig | None = None,
) -> dict[str, object]:
    """Run black-box transfer CQPO-List with random local crops and signed updates (Appendix D)."""
    cfg = config or TransferConfig()
    rng = np.random.Generator(np.random.PCG64(cfg.seed))

    clean = pil_to_tensor(source_image, device=ensemble.device)
    ref_tensors = [pil_to_tensor(class_images[c], device=ensemble.device) for c in categories]

    eps = cfg.epsilon_255 / 255.0
    alpha = cfg.step_size_255 / 255.0
    lo = (clean - eps).clamp(0.0, 1.0)
    hi = (clean + eps).clamp(0.0, 1.0)
    z = clean.clone().detach().requires_grad_(True)

    losses: list[float] = []
    for step in range(1, cfg.steps + 1):
        # Sample one shared crop box across all K centered references at each step
        ref_h, ref_w = ref_tensors[0].shape[-2:]
        ref_box = _sample_local_crop_box(
            ref_h, ref_w, rng, cfg.crop_area_min, cfg.crop_area_max, cfg.aspect_min, cfg.aspect_max
        )
        with torch.no_grad():
            per_cat = [ensemble.extract_layers(_crop_and_resize_224(rt, ref_box)) for rt in ref_tensors]
            n_enc = len(per_cat[0])
            prototypes = [
                torch.stack([per_cat[k][e] for k in range(len(categories))], dim=0)
                for e in range(n_enc)
            ]

        specs = four_view_schedule(step)
        grad_accum = torch.zeros_like(z)
        step_loss = 0.0
        for slot, spec in enumerate(specs):
            view_seed = cfg.seed + step * 131 + slot * 17
            view_t, _ = attack_view_bpda(z, spec, seed=view_seed)
            src_box = _sample_local_crop_box(
                view_t.shape[-2], view_t.shape[-1], rng, cfg.crop_area_min, cfg.crop_area_max, cfg.aspect_min, cfg.aspect_max
            )
            layers = ensemble.extract_layers(_crop_and_resize_224(view_t, src_box))
            loss = cqpo_list_loss(layers, prototypes, target_idx=target_idx, mode="list", temperature=cfg.temperature)
            g = torch.autograd.grad(loss, z)[0]
            grad_accum.add_(g / len(specs))
            step_loss += float(loss.detach().item()) / len(specs)

        with torch.no_grad():
            z.sub_(alpha * grad_accum.sign())
            z.copy_(torch.maximum(torch.minimum(z, hi), lo))
        losses.append(step_loss)

    out_img, linf_u8 = tensor_to_bounded_pil(z, clean, cfg.epsilon_255)
    assert linf_u8 <= cfg.epsilon_255
    return {"image": out_img, "linf_u8": linf_u8, "losses": losses}
