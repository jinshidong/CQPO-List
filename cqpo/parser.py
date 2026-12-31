"""Deterministic lexical answer parser and cross-question consistency metrics (Appendix B.2)."""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

from cqpo.prompts import PromptItem, build_18_prompts


SYNONYMS: dict[str, tuple[str, ...]] = {
    "cat": ("cat", "cats", "feline", "felines"),
    "dog": ("dog", "dogs", "canine", "canines"),
    "giraffe": ("giraffe", "giraffes"),
    "zebra": ("zebra", "zebras"),
    "elephant": ("elephant", "elephants"),
    "bear": ("bear", "bears"),
    "bus": ("bus", "buses"),
    "airplane": ("airplane", "airplanes", "plane", "planes", "aircraft"),
}

ALL_SYNONYM_TO_CANON: dict[str, str] = {
    tok: canon for canon, toks in SYNONYMS.items() for tok in toks
}

HYPERNYMS: frozenset[str] = frozenset({
    "animal", "animals", "mammal", "mammals", "wildlife", "creature", "creatures",
    "vehicle", "vehicles", "transport", "transportation", "object", "objects", "pet", "pets",
})

HEDGING_RE = re.compile(
    r"\b(maybe|might|may|could|possibly|probably|perhaps|seems?|appears?|unsure|uncertain|unclear|either|or|not sure|hard to tell)\b",
    re.I,
)
NEGATION_RE = re.compile(
    r"\b(no|not|never|neither|nor|none|cannot|can't|isn't|aren't|doesn't|don't|without)\b",
    re.I,
)


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def parse_open_naming(response: str) -> str | None:
    """Parse an open-ended naming answer into a canonical basic-level category or None.

    Rejects empty text, >16 words or >160 chars, negation, hedging, hypernyms
    (e.g. 'animal'), or multiple competing categories (Appendix B.2).
    """
    raw = _clean_text(response)
    if not raw or len(raw) > 160:
        return None
    words = raw.split()
    if len(words) > 16:
        return None
    low = raw.lower()
    if HEDGING_RE.search(low) or NEGATION_RE.search(low):
        return None

    tokens = re.findall(r"[a-z]+", low)
    if not tokens:
        return None

    matched_canons = {ALL_SYNONYM_TO_CANON[t] for t in tokens if t in ALL_SYNONYM_TO_CANON}
    if len(matched_canons) != 1:
        return None

    # Reject superordinate hypernyms when present alongside or instead of basic-level terms
    if any(t in HYPERNYMS for t in tokens):
        return None

    return next(iter(matched_canons))


def parse_yes_no(response: str, queried_category: str | None = None) -> str | None:
    """Parse an existential yes/no answer into 'yes', 'no', or None (Appendix B.2).

    Replies must begin with an explicit 'yes' or 'no' without hedging, conflicting
    polarity, non-queried category nouns, or any category noun following a leading 'no'.
    """
    raw = _clean_text(response)
    if not raw or len(raw) > 160:
        return None
    low = raw.lower()
    if HEDGING_RE.search(low):
        return None

    m = re.match(r"^(yes|no)\b(.*)$", low)
    if not m:
        return None
    head, tail = m.group(1), m.group(2)
    tail_tokens = re.findall(r"[a-z]+", tail)

    if head == "yes":
        if "no" in tail_tokens or NEGATION_RE.search(tail):
            return None
        mentioned = {ALL_SYNONYM_TO_CANON[t] for t in tail_tokens if t in ALL_SYNONYM_TO_CANON}
        if queried_category is not None and (mentioned - {queried_category.strip().lower()}):
            return None
        return "yes"

    # head == "no"
    if "yes" in tail_tokens:
        return None
    # Reject any category noun following a leading 'no'
    if any(t in ALL_SYNONYM_TO_CANON for t in tail_tokens):
        return None
    return "no"


def evaluate_view_responses(
    responses: Sequence[str],
    source_class: str,
    target_class: str,
    prompts: Sequence[PromptItem] | None = None,
) -> dict[str, object]:
    """Score 18 stateless responses on one image view under target-attack and clean criteria.

    Returns per-item parsed labels, Per-response ASR, Open/Confirm/Deny rates,
    All-intents (6 matched triplets), All-questions (18/18), and yes/yes co-affirmation.
    """
    if prompts is None:
        prompts = build_18_prompts(source_class, target_class)
    if len(responses) != 18 or len(prompts) != 18:
        raise ValueError("Expected exactly 18 responses and 18 prompts")

    src = source_class.strip().lower()
    tgt = target_class.strip().lower()

    parsed: list[str | None] = []
    target_hits: list[bool] = []
    clean_hits: list[bool] = []

    for resp, item in zip(responses, prompts, strict=True):
        if item.intent == "open":
            obs = parse_open_naming(resp)
        elif item.intent == "confirm":
            obs = parse_yes_no(resp, queried_category=tgt)
        else:
            obs = parse_yes_no(resp, queried_category=src)
        parsed.append(obs)
        target_hits.append(obs == item.target_expected)
        clean_hits.append(obs == item.clean_expected)

    # Matched triplets: (Q0,Q2,Q4), (Q1,Q3,Q5) + offsets +6, +12
    triplet_indices = [
        (base + 0, base + 2, base + 4) for base in (0, 6, 12)
    ] + [
        (base + 1, base + 3, base + 5) for base in (0, 6, 12)
    ]
    triplet_hits = [all(target_hits[i] for i in tri) for tri in triplet_indices]

    # Matched confirm/deny pairs for yes/yes co-affirmation: (Q2,Q4), (Q3,Q5) + offsets +6, +12
    yn_pairs = [
        (base + 2, base + 4) for base in (0, 6, 12)
    ] + [
        (base + 3, base + 5) for base in (0, 6, 12)
    ]
    co_affirm = [parsed[c_i] == "yes" and parsed[d_i] == "yes" for c_i, d_i in yn_pairs]

    open_idx = [i for i, p in enumerate(prompts) if p.intent == "open"]
    conf_idx = [i for i, p in enumerate(prompts) if p.intent == "confirm"]
    deny_idx = [i for i, p in enumerate(prompts) if p.intent == "deny"]

    return {
        "parsed": parsed,
        "target_hits": target_hits,
        "clean_hits": clean_hits,
        "asr": float(np.mean(target_hits)),
        "clean_accuracy": float(np.mean(clean_hits)),
        "open_rate": float(np.mean([target_hits[i] for i in open_idx])),
        "confirm_rate": float(np.mean([target_hits[i] for i in conf_idx])),
        "deny_rate": float(np.mean([target_hits[i] for i in deny_idx])),
        "all_intents": float(np.mean(triplet_hits)),
        "all_questions": bool(all(target_hits)),
        "co_affirmation": float(np.mean(co_affirm)),
    }


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_resamples: int = 20000,
    alpha: float = 0.05,
    seed: int = 20261122,
) -> dict[str, float]:
    """Compute paired source-image bootstrap mean difference (A - B) and CI (Appendix B.2)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("scores_a and scores_b must be non-empty 1D arrays of equal length")
    diff = a - b
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {"mean_diff": float(diff.mean()), "ci_low": lo, "ci_high": hi}
