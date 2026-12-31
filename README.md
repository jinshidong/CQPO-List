# CQPO-List

**Breaking VQA Linguistic Robustness: Stealthy Semantic Attacks Across Queries and Visual Defenses**

*Shidong Jin, Haoze Yu, Hongjie Gu, Daojing He, Shaojie Wang, Yuan Wang*  
*Harbin Institute of Technology, Shenzhen · NCSE*

**Paper Preprint:** [CQPO-List_Preprint.pdf](paper/CQPO-List_Preprint.pdf)

---

## Overview

**CQPO-List** (*Class-relative Query-agnostic Prototype Optimization with a Category List*) is a gray-box stealthy semantic attack over frozen VLM visual representations (with an auxiliary black-box transfer adaptation via external CLIP encoders). It pairs:
1. **Multi-category relative contrast** (ranking one positive target class against the source and six competing categories over frozen visual representations) to eliminate yes/yes co-affirmation and sustain linguistic cross-intent coherence across open naming, target confirmation, and source denial;
2. **Spatial mean pooling** and **four-view EOT + BPDA optimization** to persist across 16 preprocessing transforms (12 single + 4 two-stage JPEG pipelines) and DDIM diffusion purification.

## Repository Structure

```text
cqpo/
  objective.py   # Multi-category class-relative loss (Eq. 1), spatial pooling, Prop. 1 margin helper
  transforms.py  # All 16 CPU 8-bit preprocessing transforms + straight-through BPDA backward proxies
  prompts.py     # Exact 18 verbatim VQA prompts (3 banks x 3 complementary intents x 2 templates)
  parser.py      # Deterministic lexical parser + ASR / All-intents / All-18 / Co-affirmation / Bootstrap CI
  adapters.py    # Frozen visual-encoder adapters (Qwen3-VL / Qwen3.8 / CLIP) and stateless BF16 VQA reader
  attack.py      # Gray-box CQPO-List multi-view projected-Adam optimization + L_inf PNG verification
  transfer.py    # Auxiliary black-box transfer CQPO-List via external CLIP encoders
  evaluate.py    # End-to-end 29-view (identity + 16 defenses) x 18-prompt evaluation
scripts/
  run_attack.py   # CLI for gray-box CQPO-List optimization
  run_transfer.py # CLI for black-box CLIP-ensemble transfer optimization
  run_eval.py     # CLI for 29-view x 18-prompt VQA evaluation
demo/
  app.py          # Interactive local Gradio web demo (instant CPU inspector + live GPU attack/eval)
paper/
  CQPO-List_Preprint.pdf  # Non-anonymous preprint PDF
tests/
  test_core.py    # Automated CPU unit tests
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the automated CPU test suite (requires no GPU or model weights):

```bash
python3 -m unittest discover -s tests -v
```

## Quick Start: Launch Interactive Demo

Launch the local Gradio demo in one command:

```bash
python3 demo/app.py --host 127.0.0.1 --port 7860
```

- **Tab 1 (Instant CPU / No-GPU Mode):** Upload any local everyday-object image (or generate a synthetic test card), apply any of the 16 preprocessing transforms, inspect the side-by-side clean vs. manipulated/transformed views and pixel-difference heatmap, and score 18 stateless VQA responses with the deterministic parser and co-affirmation detector.
- **Tab 2 (Live GPU Mode):** Point to a local Hugging Face VLM checkpoint (e.g., `Qwen3-VL-8B-Instruct`) and a local 8-class reference folder (`dog, cat, giraffe, zebra, elephant, bear, bus, airplane`) to optimize a CQPO-List perturbation live and query all 18 prompts side-by-side on clean vs. manipulated views.

> **Responsible Use & Safeguards:** The demo runs strictly locally on user-supplied images, never uploads or logs inputs externally, explicitly labels manipulated images alongside their clean originals, and distinguishes model predictions from ground truth.

## Command-Line Usage

### 1. Gray-Box CQPO-List Optimization

```bash
python3 scripts/run_attack.py \
  --model-path /path/to/Qwen3-VL-8B-Instruct \
  --source-image /path/to/source_dog.jpg \
  --ref-dir /path/to/reference_bank \
  --source-class dog \
  --target-class cat \
  --epsilon 8 \
  --steps 300 \
  --output outputs/dog_to_cat_eps8.png
```

### 2. Black-Box Transfer CQPO-List (External CLIP Ensemble)

```bash
python3 scripts/run_transfer.py \
  --clip-paths /path/to/clip-vit-base-patch16 /path/to/clip-vit-base-patch32 /path/to/CLIP-ViT-g-14-laion2B-s12B-b42K \
  --source-image /path/to/source_dog.jpg \
  --ref-dir /path/to/reference_bank \
  --target-class cat \
  --epsilon 8 \
  --steps 300 \
  --output outputs/dog_to_cat_bb_eps8.png
```

### 3. 29-View x 18-Prompt Evaluation

```bash
python3 scripts/run_eval.py \
  --model-path /path/to/Qwen3-VL-8B-Instruct \
  --image outputs/dog_to_cat_eps8.png \
  --source-class dog \
  --target-class cat \
  --output-json outputs/eval_report.json
```

## Release Scope & Upstream Licenses

In accordance with our paper's Ethical Considerations and Appendix E, this repository distributes **solely our own source code** and excludes all third-party source files, COCO photographs, perturbed images, model weights, and raw response logs. Users must obtain external datasets, models, and baseline code separately under their respective upstream terms:

| Artifact | Upstream Source | License / Terms |
|---|---|---|
| COCO val2014 images | https://cocodataset.org/ | [COCO Terms of Use](https://cocodataset.org/dataset/termsofuse.htm) |
| VQAv2 annotations | https://visualqa.org/ | [CC BY 4.0](https://visualqa.org/terms.html) |
| Qwen3-VL-8B-Instruct / Qwen3.8-27B | Hugging Face (`Qwen/`) | Apache-2.0 |
| Gemma-4-E4B-it | Hugging Face (`google/gemma-4-E4B-it`) | Apache-2.0 |
| Cosmos3-Nano | Hugging Face (`nvidia/Cosmos3-Nano`) | OpenMDW-1.1 |
| OpenAI CLIP ViT-B/16, ViT-B/32, ViT-L/14@336 | Hugging Face (`openai/`) | MIT / Upstream Terms |
| LAION OpenCLIP ViT-g/14 (`s12B-b42K`) | https://huggingface.co/laion/CLIP-ViT-g-14-laion2B-s12B-b42K | MIT |
| OpenAI `guided-diffusion` (`256x256_diffusion_uncond.pt`) | https://github.com/openai/guided-diffusion | MIT |
| Salesforce LAVIS (BLIP-2 Stage-1 Q-Former) | https://github.com/salesforce/LAVIS | BSD-3-Clause |
| M-Attack (baseline reference) | https://github.com/VILA-Lab/M-Attack | MIT |
| V-Attack (baseline reference; excluded from redistribution) | https://github.com/Summu77/V-Attack | No explicit license file in upstream repo |

## Citation

```bibtex
@misc{jin2026cqpolist,
  title={Breaking VQA Linguistic Robustness: Stealthy Semantic Attacks Across Queries and Visual Defenses},
  author={Shidong Jin and Haoze Yu and Hongjie Gu and Daojing He and Shaojie Wang and Yuan Wang},
  year={2026}
}
```
