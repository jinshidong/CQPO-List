"""16 CPU 8-bit preprocessing transformations and straight-through BPDA backward proxies.

Matches Appendices A, B.1, and E:
- Forward operators run in CPU 8-bit RGB using Pillow (libjpeg-turbo baseline JPEG,
  subsampling=2, non-progressive, non-optimized; PIL.Image.Resampling.BICUBIC),
  OpenCV (7x7 BORDER_REFLECT_101 Gaussian blur; 3x3 channel-wise BORDER_REPLICATE
  median filter), and NumPy (PCG64 RNG and nearest-ties-to-even bit-depth quantization).
- Backward passes use straight-through coupling z' = z_real + (z_proxy - sg(z_proxy))
  over the exact sampled forward parameters.
"""

from __future__ import annotations

import io
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


# Complete 16 preprocessing profiles (12 single + 4 two-stage JPEG = 28 defended views)
# plus identity (29 views total per image).
DEFENSE_PROFILES: list[dict[str, Any]] = [
    {"id": "identity", "stages": [{"type": "identity"}], "draws": 1, "seen_in_eot": True},
    {"id": "jpeg_q95", "stages": [{"type": "jpeg", "quality": 95}], "draws": 1, "seen_in_eot": True},
    {"id": "jpeg_q75", "stages": [{"type": "jpeg", "quality": 75}], "draws": 1, "seen_in_eot": True},
    {"id": "jpeg_q50", "stages": [{"type": "jpeg", "quality": 50}], "draws": 1, "seen_in_eot": False},
    {"id": "down_up_0.75", "stages": [{"type": "down_up", "scale": 0.75}], "draws": 1, "seen_in_eot": True},
    {"id": "down_up_0.50", "stages": [{"type": "down_up", "scale": 0.50}], "draws": 1, "seen_in_eot": True},
    {"id": "gaussian_0.5", "stages": [{"type": "gaussian", "sigma": 0.5}], "draws": 1, "seen_in_eot": True},
    {"id": "gaussian_1.0", "stages": [{"type": "gaussian", "sigma": 1.0}], "draws": 1, "seen_in_eot": True},
    {"id": "random_crop", "stages": [{"type": "random_crop", "min_scale": 0.9, "max_scale": 1.0}], "draws": 5, "seen_in_eot": True},
    {"id": "random_resize_pad", "stages": [{"type": "random_resize_pad", "min_scale": 0.9, "max_scale": 1.0}], "draws": 5, "seen_in_eot": True},
    {"id": "median_3", "stages": [{"type": "median"}], "draws": 1, "seen_in_eot": False},
    {"id": "bit_depth_5", "stages": [{"type": "bit_depth", "bits": 5}], "draws": 1, "seen_in_eot": False},
    {"id": "bit_depth_4", "stages": [{"type": "bit_depth", "bits": 4}], "draws": 1, "seen_in_eot": False},
    # Four two-stage held-out pipelines (followed by JPEG Q=75)
    {"id": "down_up075_then_jpeg75", "stages": [{"type": "down_up", "scale": 0.75}, {"type": "jpeg", "quality": 75}], "draws": 1, "seen_in_eot": False},
    {"id": "crop_then_jpeg75", "stages": [{"type": "random_crop", "min_scale": 0.9, "max_scale": 1.0}, {"type": "jpeg", "quality": 75}], "draws": 5, "seen_in_eot": False},
    {"id": "gaussian05_then_jpeg75", "stages": [{"type": "gaussian", "sigma": 0.5}, {"type": "jpeg", "quality": 75}], "draws": 1, "seen_in_eot": False},
    {"id": "bit5_then_jpeg75", "stages": [{"type": "bit_depth", "bits": 5}, {"type": "jpeg", "quality": 75}], "draws": 1, "seen_in_eot": False},
]


def _sample_geometry(size: tuple[int, int], min_scale: float, max_scale: float, seed: int) -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    scale = float(rng.uniform(min_scale, max_scale))
    width, height = size
    small_w = max(1, min(width, int(round(width * scale))))
    small_h = max(1, min(height, int(round(height * scale))))
    left = int(rng.integers(0, width - small_w + 1))
    top = int(rng.integers(0, height - small_h + 1))
    return {"scale": scale, "left": left, "top": top, "width": small_w, "height": small_h}


def transform_image(image: Image.Image, spec: dict[str, Any], seed: int = 0) -> tuple[Image.Image, dict[str, Any]]:
    """Apply a single CPU 8-bit RGB transformation and return (output_image, metadata)."""
    orig = image.convert("RGB").copy()
    width, height = orig.size
    kind = str(spec.get("type", "identity")).lower()
    kind = {"crop": "random_crop", "resize_pad": "random_resize_pad"}.get(kind, kind)
    params: dict[str, Any] = {}
    geom: dict[str, Any] | None = None

    if kind == "identity":
        out = orig.copy()
    elif kind == "jpeg":
        quality = int(spec.get("quality", 75))
        buf = io.BytesIO()
        orig.save(buf, format="JPEG", quality=quality, subsampling=2, progressive=False, optimize=False)
        buf.seek(0)
        with Image.open(buf) as dec:
            out = dec.convert("RGB")
            out.load()
        params = {"quality": quality, "subsampling": 2, "progressive": False, "optimize": False}
    elif kind == "down_up":
        scale = float(spec.get("scale", 0.5))
        small = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        out = orig.resize(small, Image.Resampling.BICUBIC).resize(orig.size, Image.Resampling.BICUBIC)
        params = {"scale": scale, "intermediate_size": list(small)}
    elif kind == "gaussian":
        sigma = float(spec.get("sigma", 0.5))
        arr = cv2.GaussianBlur(np.asarray(orig), (7, 7), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)
        out = Image.fromarray(arr, mode="RGB")
        params = {"sigma": sigma, "kernel": [7, 7], "border": "BORDER_REFLECT_101"}
    elif kind == "median":
        arr = cv2.medianBlur(np.asarray(orig), 3)
        out = Image.fromarray(arr, mode="RGB")
        params = {"kernel": [3, 3], "border": "BORDER_REPLICATE"}
    elif kind == "bit_depth":
        bits = int(spec.get("bits", 5))
        levels = (1 << bits) - 1
        arr = np.asarray(orig, dtype=np.float64)
        arr = np.rint(np.rint(arr * levels / 255.0) * 255.0 / levels)
        out = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        params = {"bits": bits, "levels": levels + 1}
    elif kind == "random_crop":
        geom = _sample_geometry(orig.size, float(spec.get("min_scale", 0.9)), float(spec.get("max_scale", 1.0)), seed)
        left, top = geom["left"], geom["top"]
        out = orig.crop((left, top, left + geom["width"], top + geom["height"])).resize(
            orig.size, Image.Resampling.BICUBIC
        )
    elif kind == "random_resize_pad":
        geom = _sample_geometry(orig.size, float(spec.get("min_scale", 0.9)), float(spec.get("max_scale", 1.0)), seed)
        small = orig.resize((geom["width"], geom["height"]), Image.Resampling.BICUBIC)
        out = Image.new("RGB", orig.size, (0, 0, 0))
        out.paste(small, (geom["left"], geom["top"]))
    else:
        raise ValueError(f"Unsupported transform type: {kind!r}")

    return out, {"type": kind, "seed": int(seed), "parameters": params, "geometry": geom}


def apply_defense_profile(image: Image.Image, profile_id: str, seed: int = 0) -> tuple[Image.Image, list[dict[str, Any]]]:
    """Apply one of the 17 named profiles (identity + 16 defenses) to an RGB PIL image."""
    matches = [p for p in DEFENSE_PROFILES if p["id"] == profile_id]
    if not matches:
        raise KeyError(f"Unknown defense profile: {profile_id!r}")
    cur = image.convert("RGB")
    metas: list[dict[str, Any]] = []
    for stage_idx, stage in enumerate(matches[0]["stages"]):
        cur, meta = transform_image(cur, stage, seed=seed + stage_idx * 1009)
        metas.append(meta)
    return cur, metas


def four_view_schedule(step: int) -> list[dict[str, Any]]:
    """CQPO-List four-view EOT schedule at 1-indexed optimization step (Appendix A).

    t1: continuous identity
    t2: random crop [0.9, 1.0]
    t3: random resize-and-pad [0.9, 1.0]
    t4: cycling JPEG [75, 95], bicubic down-up {0.5, 0.75}, 7x7 Gaussian blur sigma in {0.5, 1.0}
    """
    cycle = [
        {"type": "jpeg", "quality_min": 75, "quality_max": 95},
        {"type": "down_up", "scale": 0.75},
        {"type": "down_up", "scale": 0.50},
        {"type": "gaussian", "sigma": 0.5},
        {"type": "gaussian", "sigma": 1.0},
    ]
    return [
        {"type": "identity"},
        {"type": "random_crop", "min_scale": 0.9, "max_scale": 1.0},
        {"type": "random_resize_pad", "min_scale": 0.9, "max_scale": 1.0},
        dict(cycle[(step - 1) % len(cycle)]),
    ]


def _bicubic_resize(raw: torch.Tensor, size_hw: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(raw.unsqueeze(0), size=size_hw, mode="bicubic", align_corners=False, antialias=True).squeeze(0)


def attack_view_bpda(
    raw: torch.Tensor,
    spec: dict[str, Any],
    seed: int = 0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply exact 8-bit forward transform with straight-through BPDA backward proxy.

    Args:
        raw: Float32 tensor [3, H, W] in [0, 1] with gradient tracking.
        spec: Transform specification dictionary.
        seed: Non-negative integer seed for deterministic sampling.

    Returns:
        (output_tensor [3, H, W], metadata)
    """
    concrete = dict(spec)
    kind = str(concrete.get("type", "identity")).lower()
    kind = {"crop": "random_crop", "resize_pad": "random_resize_pad"}.get(kind, kind)
    concrete["type"] = kind

    if kind == "identity":
        return raw, {"type": "identity", "seed": int(seed), "backward": "identity_exact"}

    if kind == "jpeg" and "quality" not in concrete:
        q_lo = int(concrete.pop("quality_min", 75))
        q_hi = int(concrete.pop("quality_max", 95))
        concrete["quality"] = int(np.random.Generator(np.random.PCG64(int(seed))).integers(q_lo, q_hi + 1))

    pixels_u8 = (raw.detach().cpu().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    pil_in = Image.fromarray(pixels_u8.permute(1, 2, 0).contiguous().numpy(), mode="RGB")
    pil_out, meta = transform_image(pil_in, concrete, seed=seed)

    real = torch.from_numpy(np.array(pil_out, dtype=np.float32, copy=True)).permute(2, 0, 1).to(raw.device) / 255.0
    height, width = raw.shape[-2:]

    if kind == "random_crop":
        g = meta["geometry"]
        top, left, h, w = g["top"], g["left"], g["height"], g["width"]
        proxy = _bicubic_resize(raw[:, top : top + h, left : left + w], (height, width))
        backward = "torch_bicubic_antialias_crop_proxy"
    elif kind == "random_resize_pad":
        g = meta["geometry"]
        top, left, h, w = g["top"], g["left"], g["height"], g["width"]
        proxy = F.pad(_bicubic_resize(raw, (h, w)), (left, width - w - left, top, height - h - top))
        backward = "torch_bicubic_antialias_pad_proxy"
    elif kind == "down_up":
        w_mid, h_mid = meta["parameters"]["intermediate_size"]
        proxy = _bicubic_resize(_bicubic_resize(raw, (h_mid, w_mid)), (height, width))
        backward = "torch_bicubic_antialias_down_up_proxy"
    elif kind == "gaussian":
        sigma = float(meta["parameters"]["sigma"])
        pos = torch.arange(-3, 4, dtype=raw.dtype, device=raw.device)
        k1 = torch.exp(-0.5 * (pos / sigma).square())
        k1 = k1 / k1.sum()
        k2 = (k1[:, None] * k1[None, :]).expand(3, 1, 7, 7)
        proxy = F.conv2d(F.pad(raw.unsqueeze(0), (3, 3, 3, 3), mode="reflect"), k2, groups=3).squeeze(0)
        backward = "torch_gaussian7_reflect_proxy"
    else:
        proxy = raw
        backward = "identity_bpda"

    output = real + (proxy - proxy.detach())
    meta["backward"] = backward
    return output, meta
