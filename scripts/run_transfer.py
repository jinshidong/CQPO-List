#!/usr/bin/env python3
"""CLI for auxiliary black-box transfer CQPO-List via external CLIP checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cqpo.adapters import ExternalCLIPEnsemble, canonicalize_image
from cqpo.prompts import CATEGORIES
from cqpo.transfer import TransferConfig, optimize_transfer_cqpo_list


def main() -> None:
    parser = argparse.ArgumentParser(description="Run black-box transfer CQPO-List over external CLIP encoders.")
    parser.add_argument("--clip-paths", nargs="+", required=True, help="Local CLIP checkpoint directories (e.g., ViT-B/16, ViT-B/32, OpenCLIP ViT-g/14).")
    parser.add_argument("--source-image", required=True, help="Path to user-supplied local source photograph.")
    parser.add_argument("--ref-dir", required=True, help="Directory containing one reference image per category (<cat>.jpg/.png).")
    parser.add_argument("--target-class", required=True, choices=CATEGORIES)
    parser.add_argument("--output", required=True, help="Output lossless PNG path.")
    parser.add_argument("--epsilon", type=int, default=8, choices=[4, 8])
    parser.add_argument("--steps", type=int, default=300)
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

    ensemble = ExternalCLIPEnsemble(args.clip_paths, device=args.device)
    result = optimize_transfer_cqpo_list(
        ensemble,
        src_img,
        class_images,
        CATEGORIES,
        target_idx=CATEGORIES.index(args.target_class),
        config=TransferConfig(epsilon_255=args.epsilon, steps=args.steps),
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result["image"].save(out_path, format="PNG")
    print(json.dumps({"output": str(out_path), "verified_linf_u8": result["linf_u8"], "final_loss": result["losses"][-1]}, indent=2))


if __name__ == "__main__":
    main()
