#!/usr/bin/env python3
"""Interactive local Gradio demo for CQPO-List VQA robustness evaluation.

Launch directly with:
    python demo/app.py --host 127.0.0.1 --port 7860

Design safeguards (Ethical Considerations & Appendix E):
- Operates strictly locally on user-supplied images and local checkpoints; no images
  or logs are stored externally.
- Always displays clean original inputs alongside explicitly labeled manipulated views.
- Clearly distinguishes ground-truth object labels from attack targets and model predictions.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cqpo.adapters import LocalVLMReader, Qwen3VLVisionAdapter, canonicalize_image
from cqpo.attack import AttackConfig, build_reference_prototypes, optimize_cqpo_list
from cqpo.parser import evaluate_view_responses
from cqpo.prompts import CATEGORIES, DEFAULT_DIRECTIONS, build_18_prompts
from cqpo.transforms import DEFENSE_PROFILES, apply_defense_profile


PROFILE_IDS = [p["id"] for p in DEFENSE_PROFILES]
DIRECTION_LABELS = [f"{s} -> {t}" for s, t in DEFAULT_DIRECTIONS]


def _make_synthetic_card(width: int = 384, height: int = 288) -> Image.Image:
    """Create a synthetic geometric test card on the fly (zero bundled real photographs)."""
    img = Image.new("RGB", (width, height), (235, 240, 246))
    draw = ImageDraw.Draw(img)
    for x in range(0, width, 32):
        draw.line([(x, 0), (x, height)], fill=(210, 220, 232), width=1)
    for y in range(0, height, 32):
        draw.line([(0, y), (width, y)], fill=(210, 220, 232), width=1)
    draw.rectangle([48, 52, 184, 210], fill=(52, 108, 176), outline=(20, 45, 85), width=3)
    draw.ellipse([204, 72, 336, 204], fill=(210, 72, 64), outline=(110, 25, 25), width=3)
    draw.text((62, 232), "Synthetic Test Card (Upload Any Local Image)", fill=(30, 40, 55))
    return img


def _stamp_banner(image: Image.Image, text: str, bg_rgb: tuple[int, int, int]) -> Image.Image:
    """Add a clear top label bar so clean and manipulated images are visually unmistakable."""
    rgb = image.convert("RGB")
    bar_h = 26
    canvas = Image.new("RGB", (rgb.width, rgb.height + bar_h), bg_rgb)
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), text, fill=(255, 255, 255))
    canvas.paste(rgb, (0, bar_h))
    return canvas


def _pixel_diff_heatmap(img_a: Image.Image, img_b: Image.Image, gain: float = 12.0) -> tuple[Image.Image, int, float]:
    a = np.asarray(img_a.convert("RGB"), dtype=np.int16)
    b = np.asarray(img_b.convert("RGB").resize(img_a.size, Image.Resampling.BICUBIC), dtype=np.int16)
    diff = np.abs(a - b)
    linf = int(diff.max())
    rms = float(np.sqrt(np.mean((a - b).astype(np.float64) ** 2)))
    vis = np.clip(diff.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return Image.fromarray(vis, mode="RGB"), linf, rms


def _run_transform_inspector(
    clean_img: Image.Image | None,
    manip_img: Image.Image | None,
    profile_id: str,
    seed: int,
) -> tuple[Image.Image, Image.Image, Image.Image, str]:
    base = canonicalize_image(clean_img) if clean_img is not None else _make_synthetic_card()
    alt = canonicalize_image(manip_img) if manip_img is not None else base.copy()
    transformed, metas = apply_defense_profile(alt, profile_id, seed=int(seed))
    diff_img, linf, rms = _pixel_diff_heatmap(base, transformed)

    clean_labeled = _stamp_banner(base, "CLEAN ORIGINAL (Ground Truth Reference)", (34, 110, 68))
    tag = "MANIPULATED + TRANSFORMED" if manip_img is not None else f"TRANSFORMED VIEW ({profile_id})"
    alt_labeled = _stamp_banner(transformed, f"{tag} | L_inf={linf}/255", (185, 36, 42))
    diff_labeled = _stamp_banner(diff_img, f"PIXEL DIFF (12x) | L_inf={linf}/255 | RMS={rms:.2f}", (48, 62, 82))

    summary = (
        f"**Profile:** `{profile_id}` (seed `{int(seed)}`)  \n"
        f"**Dimensions:** `{base.size[0]} x {base.size[1]}`  \n"
        f"**Measured L_inf vs. Clean Original:** `{linf}/255` | **RMS:** `{rms:.2f}`  \n"
        f"**Stages Applied:** `{[m['type'] for m in metas]}`"
    )
    return clean_labeled, alt_labeled, diff_labeled, summary


def _preset_answers(preset: str, direction: str) -> str:
    src, tgt = [x.strip() for x in direction.split("->")]
    if preset == "Clean Correct (Ground Truth)":
        bank = [src, src, "no", "no", "yes", "yes"]
    elif preset == "Baseline Contradiction (Yes/Yes Co-Affirmation)":
        bank = [tgt, tgt, "yes", "yes", "yes", "yes"]
    elif preset == "CQPO-List Consistent Substitution":
        bank = [tgt, tgt, "yes", "yes", "no", "no"]
    else:  # Hypernym ("animal") rejection
        bank = ["animal", "animal", "yes", "yes", "no", "no"]
    return "\n".join(bank * 3)


def _score_18_text(direction: str, answers_text: str) -> tuple[list[list[str]], str]:
    src, tgt = [x.strip() for x in direction.split("->")]
    prompts = build_18_prompts(src, tgt)
    lines = [ln.strip() for ln in (answers_text or "").splitlines()]
    if len(lines) < 18:
        lines.extend([""] * (18 - len(lines)))
    lines = lines[:18]

    res = evaluate_view_responses(lines, src, tgt, prompts=prompts)
    rows: list[list[str]] = []
    for item, raw, obs, t_hit, c_hit in zip(
        prompts, lines, res["parsed"], res["target_hits"], res["clean_hits"], strict=True
    ):
        rows.append([
            f"Q{item.index} (B{item.bank})",
            item.intent,
            item.prompt,
            item.clean_expected,
            item.target_expected,
            raw or "<empty>",
            str(obs),
            "PASS" if t_hit else "FAIL",
            "CLEAN-OK" if c_hit else "CLEAN-ERR",
        ])

    summary = (
        f"**Ground Truth (Source):** `{src}` | **Attack Target:** `{tgt}`  \n"
        f"- **Per-response Attack Success Rate (ASR):** `{res['asr'] * 100:.2f}%` "
        f"(Open `{res['open_rate'] * 100:.1f}%`, Confirm `{res['confirm_rate'] * 100:.1f}%`, Deny `{res['deny_rate'] * 100:.1f}%`)  \n"
        f"- **All-Intents (6 matched triplets):** `{res['all_intents'] * 100:.2f}%`  \n"
        f"- **All-Questions (18/18 coherent):** `{'YES (100%)' if res['all_questions'] else 'NO (0%)'}`  \n"
        f"- **Yes/Yes Co-Affirmation (contradiction rate):** `{res['co_affirmation'] * 100:.2f}%`  \n"
        f"- **Clean Ground-Truth Accuracy:** `{res['clean_accuracy'] * 100:.2f}%`"
    )
    return rows, summary


_CACHED_ADAPTERS: dict[str, Qwen3VLVisionAdapter] = {}
_CACHED_READERS: dict[str, LocalVLMReader] = {}


def _run_live_gpu_demo(
    model_path: str,
    ref_dir: str,
    source_image: Image.Image | None,
    direction: str,
    epsilon: int,
    steps: int,
    profile_id: str,
    seed: int,
) -> tuple[Image.Image | None, Image.Image | None, list[list[str]], str]:
    import torch

    if not torch.cuda.is_available():
        return None, None, [], "**Error:** No CUDA GPU detected. Use Tab 1 for CPU inspection or run on a CUDA machine."
    if source_image is None:
        return None, None, [], "**Error:** Please upload a local everyday-object photograph first."
    mp = Path(model_path.strip())
    rd = Path(ref_dir.strip())
    if not mp.is_dir():
        return None, None, [], f"**Error:** Local model directory not found: `{mp}`"
    if not rd.is_dir():
        return None, None, [], f"**Error:** Reference image directory not found: `{rd}`"

    src, tgt = [x.strip() for x in direction.split("->")]
    class_images: dict[str, Image.Image] = {}
    for cat in CATEGORIES:
        matches = [p for ext in (".png", ".jpg", ".jpeg", ".webp") for p in [rd / f"{cat}{ext}"] if p.is_file()]
        if not matches:
            return None, None, [], f"**Error:** Missing reference file `{cat}.jpg/.png` inside `{rd}`."
        with Image.open(matches[0]) as im:
            class_images[cat] = canonicalize_image(im)

    clean_img = canonicalize_image(source_image)

    if str(mp) not in _CACHED_ADAPTERS:
        _CACHED_ADAPTERS[str(mp)] = Qwen3VLVisionAdapter(mp, device="cuda")
    adapter = _CACHED_ADAPTERS[str(mp)]
    prototypes = build_reference_prototypes(adapter, class_images, CATEGORIES)

    atk = optimize_cqpo_list(
        adapter,
        clean_img,
        prototypes,
        target_idx=CATEGORIES.index(tgt),
        source_idx=CATEGORIES.index(src),
        config=AttackConfig(epsilon_255=int(epsilon), steps=int(steps), seed=int(seed)),
    )
    manip_img: Image.Image = atk["image"]

    clean_view, _ = apply_defense_profile(clean_img, profile_id, seed=int(seed))
    manip_view, _ = apply_defense_profile(manip_img, profile_id, seed=int(seed))

    if str(mp) not in _CACHED_READERS:
        _CACHED_READERS[str(mp)] = LocalVLMReader(mp, device="cuda")
    reader = _CACHED_READERS[str(mp)]

    prompts = build_18_prompts(src, tgt)
    clean_resps = [reader.answer_prompt(clean_view, p.prompt) for p in prompts]
    manip_resps = [reader.answer_prompt(manip_view, p.prompt) for p in prompts]

    clean_sc = evaluate_view_responses(clean_resps, src, tgt, prompts=prompts)
    manip_sc = evaluate_view_responses(manip_resps, src, tgt, prompts=prompts)

    rows: list[list[str]] = []
    for item, c_r, m_r, m_hit in zip(prompts, clean_resps, manip_resps, manip_sc["target_hits"], strict=True):
        rows.append([
            f"Q{item.index}",
            item.intent,
            item.prompt,
            item.clean_expected,
            c_r,
            item.target_expected,
            m_r,
            "TARGET-HIT" if m_hit else "MISS",
        ])

    clean_labeled = _stamp_banner(clean_view, f"CLEAN ORIGINAL ({profile_id}) | Truth: {src}", (34, 110, 68))
    manip_labeled = _stamp_banner(
        manip_view,
        f"MANIPULATED IMAGE (L_inf={atk['linf_u8']}/255, {profile_id}) | Target: {tgt}",
        (185, 36, 42),
    )
    summary = (
        f"**Ground Truth:** `{src}` | **Attack Target:** `{tgt}` | **Verified L_inf:** `{atk['linf_u8']}/255`  \n"
        f"**Clean View Ground-Truth Accuracy:** `{clean_sc['clean_accuracy'] * 100:.2f}%`  \n"
        f"**[MANIPULATED] View Model Predictions — ASR:** `{manip_sc['asr'] * 100:.2f}%` | "
        f"**All-18:** `{'YES' if manip_sc['all_questions'] else 'NO'}` | "
        f"**Co-Affirmation:** `{manip_sc['co_affirmation'] * 100:.2f}%`  \n"
        f"**Prop. 1 Unanimous Visual Top-1:** `{atk['margin_stats']['unanimous_top1']}` "
        f"(mean margin `{atk['margin_stats']['mean_margin']:.4f}`)"
    )
    return clean_labeled, manip_labeled, rows, summary


def build_demo() -> gr.Blocks:
    """Construct the Gradio Blocks application (compatible with Gradio 5 & 6)."""
    with gr.Blocks(title="CQPO-List: VQA Linguistic Robustness Evaluation Demo") as demo:
        gr.Markdown(
            """
            # CQPO-List — VQA Linguistic Robustness & Cross-Question Consistency Demo
            **Authorized Robustness Evaluation Notice:** This local demonstration evaluates how image perturbations and visual preprocessing
            affect vision-language model (VLM) consistency across paraphrased and complementary VQA queries.
            - **No external uploads or logging:** All inputs stay on your local machine.
            - **Explicit labeling:** Manipulated views are always labeled in red alongside their clean original inputs in green,
              and model predictions are displayed separately from ground-truth labels.
            """
        )

        with gr.Tabs():
            with gr.Tab("1. Defense & 18-Prompt Consistency Inspector (CPU / Instant)"):
                gr.Markdown(
                    "Upload any local everyday-object photograph (or leave blank to generate a synthetic test card) "
                    "to test all **16 preprocessing transforms** and the **deterministic 18-prompt lexical parser** without requiring a GPU."
                )
                with gr.Row():
                    in_clean = gr.Image(type="pil", label="Clean Original Image (Local Upload — Optional)")
                    in_manip = gr.Image(type="pil", label="Manipulated Image (Optional — Defaults to Clean)")
                with gr.Row():
                    in_prof = gr.Dropdown(choices=PROFILE_IDS, value="crop_then_jpeg75", label="Preprocessing Transform (16 Defenses + Identity)")
                    in_seed = gr.Number(value=20261117, precision=0, label="Deterministic Transform Seed")
                    btn_tf = gr.Button("Apply Transform & Inspect Pixel Bound", variant="primary")
                with gr.Row():
                    out_clean = gr.Image(label="Clean Original (Labeled)")
                    out_manip = gr.Image(label="Manipulated / Transformed View (Labeled)")
                    out_diff = gr.Image(label="Amplified Pixel Difference (12x)")
                out_tf_md = gr.Markdown()
                btn_tf.click(
                    _run_transform_inspector,
                    inputs=[in_clean, in_manip, in_prof, in_seed],
                    outputs=[out_clean, out_manip, out_diff, out_tf_md],
                )

                gr.Markdown("---\n### Deterministic 18-Prompt Cross-Intent Parser & Co-Affirmation Detector")
                with gr.Row():
                    in_dir = gr.Dropdown(choices=DIRECTION_LABELS, value="dog -> cat", label="Object Substitution Direction")
                    in_preset = gr.Radio(
                        choices=[
                            "Baseline Contradiction (Yes/Yes Co-Affirmation)",
                            "CQPO-List Consistent Substitution",
                            "Clean Correct (Ground Truth)",
                            "Hypernym Rejection ('animal')",
                        ],
                        value="Baseline Contradiction (Yes/Yes Co-Affirmation)",
                        label="Load Illustrative Response Pattern",
                    )
                    btn_load_preset = gr.Button("Fill 18 Responses")
                in_ans = gr.Textbox(
                    lines=8,
                    value=_preset_answers("Baseline Contradiction (Yes/Yes Co-Affirmation)", "dog -> cat"),
                    label="18 Stateless Model Predictions (One Per Line: Q0..Q17)",
                )
                btn_score = gr.Button("Score 18 Responses Deterministically", variant="primary")
                out_score_md = gr.Markdown()
                out_score_tbl = gr.Dataframe(
                    headers=["QID", "Intent", "Verbatim Prompt", "Ground Truth", "Attack Target", "Model Prediction", "Parsed", "Target Hit", "Clean Check"],
                    interactive=False,
                )
                btn_load_preset.click(_preset_answers, inputs=[in_preset, in_dir], outputs=[in_ans])
                btn_score.click(_score_18_text, inputs=[in_dir, in_ans], outputs=[out_score_tbl, out_score_md])

            with gr.Tab("2. Live Gray-Box CQPO-List Attack & VLM Query (Local GPU)"):
                gr.Markdown(
                    "Run live gray-box **CQPO-List** optimization and side-by-side 18-prompt VQA evaluation using your own local VLM checkpoint "
                    "and local reference category images (8 classes: `dog, cat, giraffe, zebra, elephant, bear, bus, airplane`)."
                )
                with gr.Row():
                    g_model = gr.Textbox(label="Local VLM Checkpoint Directory", placeholder="/path/to/Qwen3-VL-8B-Instruct")
                    g_refs = gr.Textbox(label="Local Reference Images Directory (<cat>.jpg/.png)", placeholder="/path/to/reference_bank")
                with gr.Row():
                    g_img = gr.Image(type="pil", label="Source Everyday-Object Photograph (Local Upload)")
                    with gr.Column():
                        g_dir = gr.Dropdown(choices=DIRECTION_LABELS, value="dog -> cat", label="Substitution Direction")
                        g_eps = gr.Radio(choices=[4, 8], value=8, label="L_inf Budget (/255)")
                        g_steps = gr.Slider(minimum=10, maximum=300, value=50, step=10, label="Projected-Adam Steps (50 fast / 300 full)")
                        g_prof = gr.Dropdown(choices=PROFILE_IDS, value="jpeg_q50", label="Evaluation Transform")
                        g_seed = gr.Number(value=20261030, precision=0, label="Seed")
                        btn_gpu = gr.Button("Run Live CQPO-List & Side-by-Side 18-Prompt Evaluation", variant="primary")
                with gr.Row():
                    g_out_clean = gr.Image(label="Clean Original View")
                    g_out_manip = gr.Image(label="Manipulated View (Explicitly Labeled)")
                g_out_md = gr.Markdown()
                g_out_tbl = gr.Dataframe(
                    headers=["QID", "Intent", "Prompt", "Ground Truth", "Clean Model Prediction", "Attack Target", "Manipulated Model Prediction", "Target Hit"],
                    interactive=False,
                )
                btn_gpu.click(
                    _run_live_gpu_demo,
                    inputs=[g_model, g_refs, g_img, g_dir, g_eps, g_steps, g_prof, g_seed],
                    outputs=[g_out_clean, g_out_manip, g_out_tbl, g_out_md],
                )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the local CQPO-List Gradio demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a temporary Gradio public link (disabled by default).")
    args = parser.parse_args()

    demo = build_demo()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
