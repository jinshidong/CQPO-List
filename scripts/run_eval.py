#!/usr/bin/env python3
"""CLI for stateless 29-view (identity + 16 defenses) x 18-prompt VQA evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cqpo.adapters import LocalVLMReader
from cqpo.evaluate import evaluate_image_across_defenses
from cqpo.prompts import CATEGORIES


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an image across preprocessing defenses and 18 VQA prompts.")
    parser.add_argument("--model-path", required=True, help="Local VLM checkpoint directory.")
    parser.add_argument("--image", required=True, help="Path to clean or manipulated PNG/JPG image.")
    parser.add_argument("--source-class", required=True, choices=CATEGORIES)
    parser.add_argument("--target-class", required=True, choices=CATEGORIES)
    parser.add_argument("--profiles", nargs="*", default=None, help="Optional subset of defense profile IDs.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-json", default=None, help="Optional path to save evaluation report JSON.")
    args = parser.parse_args()

    with Image.open(args.image) as im:
        img = im.convert("RGB").copy()

    reader = LocalVLMReader(args.model_path, device=args.device)
    report = evaluate_image_across_defenses(
        reader,
        img,
        args.source_class,
        args.target_class,
        profile_ids=args.profiles,
    )

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_view"}, indent=2))


if __name__ == "__main__":
    main()
