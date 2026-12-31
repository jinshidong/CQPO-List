#!/usr/bin/env python3
"""CLI for gray-box CQPO-List optimization on a user-supplied local image and VLM checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cqpo.adapters import Qwen3VLVisionAdapter, canonicalize_image
from cqpo.attack import AttackConfig, build_reference_prototypes, optimize_cqpo_list
from cqpo.prompts import CATEGORIES


def main() -> None:
    parser = argparse.ArgumentParser(description="Run gray-box CQPO-List perturbation optimization.")
    parser.add_argument("--model-path", required=True, help="Local Hugging Face checkpoint directory (e.g. Qwen3-VL-8B-Instruct).")
    parser.add_argument("--source-image", required=True, help="Path to user-supplied local source photograph.")
    parser.add_argument("--ref-dir", required=True, help="Directory containing one reference image per category (<cat>.jpg or <cat>.png).")
    parser.add_argument("--source-class", required=True, choices=CATEGORIES)
    parser.add_argument("--target-class", required=True, choices=CATEGORIES)
    parser.add_argument("--output", required=True, help="Output lossless PNG path for the manipulated image.")
    parser.add_argument("--epsilon", type=int, default=8, choices=[4, 8], help="L_inf perturbation budget in /255 units.")
    parser.add_argument("--steps", type=int, default=300, help="Projected-Adam optimization steps.")
    parser.add_argument("--mode", default="list", choices=["list", "binary", "cosine"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    ref_dir = Path(args.ref_dir)
    class_images: dict[str, Image.Image] = {}
    for cat in CATEGORIES:
        matches = [p for ext in (".png", ".jpg", ".jpeg", ".webp") for p in [ref_dir / f"{cat}{ext}"] if p.is_file()]
        if not matches:
            raise FileNotFoundError(f"Missing reference image for '{cat}' in {ref_dir}")
        with Image.open(matches[0]) as im:
            class_images[cat] = canonicalize_image(im)

    with Image.open(args.source_image) as im:
        src_img = canonicalize_image(im)

    adapter = Qwen3VLVisionAdapter(args.model_path, device=args.device)
    prototypes = build_reference_prototypes(adapter, class_images, CATEGORIES)
    cfg = AttackConfig(epsilon_255=args.epsilon, steps=args.steps, mode=args.mode)

    result = optimize_cqpo_list(
        adapter,
        src_img,
        prototypes,
        target_idx=CATEGORIES.index(args.target_class),
        source_idx=CATEGORIES.index(args.source_class),
        config=cfg,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result["image"].save(out_path, format="PNG")
    summary = {
        "output": str(out_path),
        "source_class": args.source_class,
        "target_class": args.target_class,
        "epsilon_255": args.epsilon,
        "verified_linf_u8": result["linf_u8"],
        "final_loss": result["losses"][-1],
        "margin_stats": result["margin_stats"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
