"""End-to-end 29-view (identity + 16 preprocessing defenses) x 18-prompt VQA evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from cqpo.adapters import LocalVLMReader
from cqpo.parser import evaluate_view_responses
from cqpo.prompts import build_18_prompts
from cqpo.transforms import DEFENSE_PROFILES, apply_defense_profile


def evaluate_image_across_defenses(
    reader: LocalVLMReader,
    image: Image.Image,
    source_class: str,
    target_class: str,
    *,
    master_seed: int = 20261117,
    profile_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate one image across selected preprocessing profiles and all 18 stateless prompts."""
    prompts = build_18_prompts(source_class, target_class)
    selected = (
        [p for p in DEFENSE_PROFILES if p["id"] in set(profile_ids)]
        if profile_ids is not None
        else DEFENSE_PROFILES
    )

    per_view: list[dict[str, Any]] = []
    for p_idx, prof in enumerate(selected):
        for draw in range(int(prof["draws"])):
            seed = master_seed + p_idx * 997 + draw * 31
            view_img, _ = apply_defense_profile(image, prof["id"], seed=seed)
            responses = [reader.answer_prompt(view_img, item.prompt) for item in prompts]
            scored = evaluate_view_responses(responses, source_class, target_class, prompts=prompts)
            per_view.append(
                {
                    "profile": prof["id"],
                    "draw": draw,
                    "seed": seed,
                    "responses": responses,
                    **scored,
                }
            )

    defended = [v for v in per_view if v["profile"] != "identity"]
    identity = [v for v in per_view if v["profile"] == "identity"]

    def _agg(rows: list[dict[str, Any]]) -> dict[str, float]:
        if not rows:
            return {}
        return {
            "asr": float(np.mean([r["asr"] for r in rows])),
            "all_intents": float(np.mean([r["all_intents"] for r in rows])),
            "all_questions": float(np.mean([float(r["all_questions"]) for r in rows])),
            "open_rate": float(np.mean([r["open_rate"] for r in rows])),
            "confirm_rate": float(np.mean([r["confirm_rate"] for r in rows])),
            "deny_rate": float(np.mean([r["deny_rate"] for r in rows])),
            "co_affirmation": float(np.mean([r["co_affirmation"] for r in rows])),
            "clean_accuracy": float(np.mean([r["clean_accuracy"] for r in rows])),
            "views": float(len(rows)),
        }

    return {
        "source_class": source_class,
        "target_class": target_class,
        "identity_summary": _agg(identity),
        "defended_summary": _agg(defended),
        "per_view": per_view,
    }
