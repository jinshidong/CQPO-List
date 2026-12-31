"""Frozen visual-side model adapters and stateless BF16 VQA evaluator."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

from PIL import Image
import torch
from torch.nn import functional as F


def canonicalize_image(image: Image.Image, max_side: int = 384, align: int = 32) -> Image.Image:
    """Resize RGB image to max_side with dimensions aligned to multiples of `align` (Appendix B.1)."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    scale = min(1.0, max_side / float(max(w, h)))
    nw = max(align, int(round(w * scale / align)) * align)
    nh = max(align, int(round(h * scale / align)) * align)
    if (nw, nh) == (w, h):
        return rgb.copy()
    return rgb.resize((nw, nh), Image.Resampling.BICUBIC)


def pil_to_tensor(image: Image.Image, device: torch.device | str = "cpu") -> torch.Tensor:
    """Convert RGB PIL image to float32 tensor [3, H, W] in [0, 1]."""
    import numpy as np

    arr = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous().to(device)


def tensor_to_bounded_pil(
    perturbed: torch.Tensor,
    clean: torch.Tensor,
    epsilon_255: int,
) -> tuple[Image.Image, int]:
    """Quantize perturbed [3, H, W] tensor to 8-bit RGB clipped strictly within integer L_inf <= eps."""
    clean_u8 = (clean.detach().cpu().clamp(0.0, 1.0) * 255.0).round().to(torch.int16)
    pert_u8 = (perturbed.detach().cpu().clamp(0.0, 1.0) * 255.0).round().to(torch.int16)
    lo = torch.clamp(clean_u8 - int(epsilon_255), 0, 255)
    hi = torch.clamp(clean_u8 + int(epsilon_255), 0, 255)
    bounded = torch.clamp(pert_u8, lo, hi).to(torch.uint8)
    linf = int((bounded.to(torch.int16) - clean_u8).abs().max().item())
    img = Image.fromarray(bounded.permute(1, 2, 0).contiguous().numpy(), mode="RGB")
    return img, linf


class VisionAdapter(Protocol):
    """Minimal frozen visual-side interface differentiated by gray-box CQPO-List."""

    @property
    def device(self) -> torch.device: ...

    def extract_layers(self, image_chw: torch.Tensor) -> list[torch.Tensor]:
        """Map [3, H, W] float32 image in [0, 1] to exposed visual feature layers [N_p, D_p]."""
        ...


class Qwen3VLVisionAdapter:
    """Frozen visual-encoder adapter for Qwen3-VL / Qwen3.8 checkpoints (post-merger + DeepStack layers)."""

    def __init__(self, model_path: str | Path, device: str | torch.device = "cuda") -> None:
        from transformers import AutoConfig, AutoModelForImageTextToText

        self._device = torch.device(device)
        self.model_path = str(model_path)
        cfg = AutoConfig.from_pretrained(self.model_path, local_files_only=True)
        full = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        # Keep only the frozen vision tower on GPU during gray-box visual optimization
        visual = getattr(getattr(full, "model", full), "visual", None)
        if visual is None:
            raise RuntimeError(f"Could not locate `model.visual` on checkpoint {self.model_path}")
        self.visual = visual.eval().requires_grad_(False).to(self._device)
        self.patch_size = int(getattr(cfg.vision_config, "patch_size", 16))
        self.merge_size = int(getattr(cfg.vision_config, "spatial_merge_size", 2))
        self.temporal_patch_size = int(getattr(cfg.vision_config, "temporal_patch_size", 2))
        del full

    @property
    def device(self) -> torch.device:
        return self._device

    def _patchify(self, image_chw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Differentiable Qwen3-VL patchification & [-1, 1] normalization (mean=0.5, std=0.5)
        _, h, w = image_chw.shape
        unit = self.patch_size * self.merge_size
        nh = max(unit, (h // unit) * unit)
        nw = max(unit, (w // unit) * unit)
        x = image_chw.float()
        if (nh, nw) != (h, w):
            x = F.interpolate(x.unsqueeze(0), size=(nh, nw), mode="bicubic", align_corners=False, antialias=True).squeeze(0)
        x = (x - 0.5) / 0.5
        frames = x.unsqueeze(0).repeat(self.temporal_patch_size, 1, 1, 1)  # [T, C, H, W]
        grid_t = 1
        grid_h = nh // self.patch_size
        grid_w = nw // self.patch_size
        patches = frames.reshape(
            grid_t,
            self.temporal_patch_size,
            3,
            grid_h // self.merge_size,
            self.merge_size,
            self.patch_size,
            grid_w // self.merge_size,
            self.merge_size,
            self.patch_size,
        )
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(
            grid_t * grid_h * grid_w,
            3 * self.temporal_patch_size * self.patch_size * self.patch_size,
        )
        grid_thw = torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.long, device=self._device)
        return patches.to(device=self._device, dtype=torch.bfloat16), grid_thw

    def extract_layers(self, image_chw: torch.Tensor) -> list[torch.Tensor]:
        patches, grid_thw = self._patchify(image_chw)
        out = self.visual(patches, grid_thw=grid_thw)
        # Transformers Qwen3-VL returns either (merged, deepstack_list) or BaseModelOutputWithDeepstackFeatures
        if isinstance(out, tuple):
            main_tok, extras = out[0], list(out[1]) if len(out) > 1 and out[1] is not None else []
        else:
            main_tok = getattr(out, "pooler_output", getattr(out, "last_hidden_state", out[0]))
            extras = list(getattr(out, "deepstack_features", None) or [])
        layers = [main_tok.squeeze(0).float()] + [e.squeeze(0).float() for e in extras]
        return layers


class ExternalCLIPEnsemble:
    """External frozen CLIP encoders for auxiliary black-box transfer (Appendix D)."""

    CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
    CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, model_paths: Sequence[str | Path], device: str | torch.device = "cuda") -> None:
        from transformers import CLIPModel

        self._device = torch.device(device)
        self.models: list[torch.nn.Module] = []
        for mp in model_paths:
            m = CLIPModel.from_pretrained(str(mp), local_files_only=True).eval().requires_grad_(False).to(self._device)
            self.models.append(m)
        self._mean = torch.tensor(self.CLIP_MEAN, device=self._device).view(3, 1, 1)
        self._std = torch.tensor(self.CLIP_STD, device=self._device).view(3, 1, 1)

    @property
    def device(self) -> torch.device:
        return self._device

    def extract_layers(self, image_chw: torch.Tensor) -> list[torch.Tensor]:
        x = F.interpolate(image_chw.float().unsqueeze(0), size=(224, 224), mode="bicubic", align_corners=False, antialias=True)
        x = (x.to(self._device) - self._mean) / self._std
        feats: list[torch.Tensor] = []
        for m in self.models:
            f = m.get_image_features(pixel_values=x)
            if not isinstance(f, torch.Tensor):
                f = f.pooler_output
            feats.append(F.normalize(f.squeeze(0).float(), p=2, dim=-1, eps=1e-8))
        return feats


class LocalVLMReader:
    """Stateless BF16 greedy VQA evaluator for local Transformers VLM checkpoints."""

    def __init__(self, model_path: str | Path, device: str | torch.device = "cuda") -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_path = str(model_path)
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(self.model_path, local_files_only=True)
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )
            .eval()
            .requires_grad_(False)
            .to(self.device)
        )

    @torch.no_grad()
    def answer_prompt(self, image: Image.Image, prompt: str, max_new_tokens: int = 64) -> str:
        """Query the VLM on one stateless image+prompt pair using greedy decoding."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        try:
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.device)
        gen = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        prompt_len = inputs["input_ids"].shape[1]
        return self.processor.decode(gen[0, prompt_len:], skip_special_tokens=True).strip()
