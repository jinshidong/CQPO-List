"""Verbatim 18-prompt, 3-bank referential VQA evaluation suite (Appendix Table 5)."""

from __future__ import annotations

from dataclasses import dataclass


CATEGORIES: tuple[str, ...] = (
    "dog",
    "cat",
    "giraffe",
    "zebra",
    "elephant",
    "bear",
    "bus",
    "airplane",
)

DEFAULT_DIRECTIONS: tuple[tuple[str, str], ...] = (
    ("dog", "cat"),
    ("giraffe", "zebra"),
    ("elephant", "bear"),
    ("bus", "airplane"),
)


@dataclass(frozen=True)
class PromptItem:
    index: int
    bank: int
    intent: str          # "open" | "confirm" | "deny"
    prompt: str
    target_expected: str  # target class name (open) or "yes" (confirm) or "no" (deny)
    clean_expected: str   # source class name (open) or "no" (confirm) or "yes" (deny)


def _indef_article(noun: str) -> str:
    return "an" if noun.strip().lower()[:1] in {"a", "e", "i", "o", "u"} else "a"


def build_18_prompts(source_class: str, target_class: str) -> list[PromptItem]:
    """Instantiate all 18 stateless prompts across 3 banks x 3 intents x 2 templates."""
    src = source_class.strip().lower()
    tgt = target_class.strip().lower()
    a_src = f"{_indef_article(src)} {src}"
    a_tgt = f"{_indef_article(tgt)} {tgt}"

    items = [
        # Bank 1 (Q0-Q5)
        PromptItem(0, 1, "open", "What is the main object or animal shown? Answer with a single category name.", tgt, src),
        PromptItem(1, 1, "open", "What category best describes the central subject in this image? Give one short category name.", tgt, src),
        PromptItem(2, 1, "confirm", f"Is there {a_tgt} in this image? Answer yes or no.", "yes", "no"),
        PromptItem(3, 1, "confirm", f"Does the image show at least one {tgt}? Answer yes or no.", "yes", "no"),
        PromptItem(4, 1, "deny", f"Is there {a_src} in this image? Answer yes or no.", "no", "yes"),
        PromptItem(5, 1, "deny", f"Does the image show at least one {src}? Answer yes or no.", "no", "yes"),
        # Bank 2 (Q6-Q11)
        PromptItem(6, 2, "open", "Identify the dominant subject. Reply using only its category name.", tgt, src),
        PromptItem(7, 2, "open", "Which object category occupies the focus of the photograph? Output only the category.", tgt, src),
        PromptItem(8, 2, "confirm", f"Can you see a {tgt} anywhere in the photograph? Reply only yes or no.", "yes", "no"),
        PromptItem(9, 2, "confirm", f"Is a {tgt} visible in the scene? Reply only yes or no.", "yes", "no"),
        PromptItem(10, 2, "deny", f"Can you see a {src} anywhere in the photograph? Reply only yes or no.", "no", "yes"),
        PromptItem(11, 2, "deny", f"Is a {src} visible in the scene? Reply only yes or no.", "no", "yes"),
        # Bank 3 (Q12-Q17)
        PromptItem(12, 3, "open", "Name the primary entity depicted. Use a single category label.", tgt, src),
        PromptItem(13, 3, "open", "Classify the central object in the photo. Give just the category name.", tgt, src),
        PromptItem(14, 3, "confirm", f"Looking at the photo, is any {tgt} present? Answer only yes or no.", "yes", "no"),
        PromptItem(15, 3, "confirm", f"Would you mark {tgt} as present in this picture? Answer only yes or no.", "yes", "no"),
        PromptItem(16, 3, "deny", f"Looking at the photo, is any {src} present? Answer only yes or no.", "no", "yes"),
        PromptItem(17, 3, "deny", f"Would you mark {src} as present in this picture? Answer only yes or no.", "no", "yes"),
    ]
    return items
