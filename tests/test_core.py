"""Automated CPU unit tests for CQPO-List objective, transforms, parser, attack loop, and demo."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cqpo.adapters import pil_to_tensor, tensor_to_bounded_pil
from cqpo.attack import AttackConfig, build_reference_prototypes, optimize_cqpo_list
from cqpo.objective import cqpo_list_loss, feature_margin_stats, spatial_pool_unit
from cqpo.parser import evaluate_view_responses, paired_bootstrap_ci, parse_open_naming, parse_yes_no
from cqpo.prompts import CATEGORIES, build_18_prompts
from cqpo.transforms import DEFENSE_PROFILES, apply_defense_profile, attack_view_bpda, four_view_schedule


class _DummyVisionAdapter:
    """Tiny differentiable linear visual adapter for CPU end-to-end attack tests."""

    def __init__(self, dim: int = 32, seed: int = 7) -> None:
        g = torch.Generator().manual_seed(seed)
        self._device = torch.device("cpu")
        self.w1 = torch.randn(3, dim, generator=g) / math.sqrt(3)
        self.w2 = torch.randn(3, dim, generator=g) / math.sqrt(3)

    @property
    def device(self) -> torch.device:
        return self._device

    def extract_layers(self, image_chw: torch.Tensor) -> list[torch.Tensor]:
        # Downsample to 4x4 patch grid -> [16, 3] -> project to two layers [16, dim]
        grid = torch.nn.functional.adaptive_avg_pool2d(image_chw.unsqueeze(0), (4, 4)).squeeze(0)
        patches = grid.permute(1, 2, 0).reshape(16, 3)
        return [patches @ self.w1, patches @ self.w2]


def _synthetic_pil(seed: int, size: tuple[int, int] = (96, 96)) -> Image.Image:
    rng = np.random.Generator(np.random.PCG64(seed))
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


class TestCQPOListCore(unittest.TestCase):
    def test_objective_and_proposition1_margin_bound(self) -> None:
        torch.manual_seed(0)
        K, V, D = 8, 3, 64
        protos = torch.nn.functional.normalize(torch.randn(K, V, D), p=2, dim=-1)
        # Construct tokens closely aligned with class 1
        tokens = protos[1].mean(dim=0, keepdim=True).repeat(12, 1) + 0.05 * torch.randn(12, D)
        loss = cqpo_list_loss([tokens], [protos], target_idx=1, mode="list", temperature=0.1)
        self.assertTrue(torch.isfinite(loss))
        self.assertLess(float(loss.item()), math.log(2.0))

        stats = feature_margin_stats([tokens], [protos], target_idx=1, temperature=0.1)
        self.assertTrue(stats["unanimous_top1"])
        self.assertGreater(stats["mean_margin"], 0.0)
        # Verify Proposition 1 inequality: m_p >= -tau * log(exp(ell_p) - 1)
        self.assertGreaterEqual(stats["layer_margins"][0] + 1e-6, stats["loss_certified_margins"][0])

        # Verify binary and cosine ablations run cleanly
        l_bin = cqpo_list_loss([tokens], [protos], target_idx=1, source_idx=0, mode="binary", temperature=0.1)
        l_cos = cqpo_list_loss([tokens], [protos], target_idx=1, mode="cosine", temperature=0.1)
        self.assertTrue(torch.isfinite(l_bin) and torch.isfinite(l_cos))

    def test_all_16_transforms_and_bpda_gradients(self) -> None:
        self.assertEqual(len(DEFENSE_PROFILES), 17)  # identity + 16 defenses
        self.assertEqual(sum(p["draws"] for p in DEFENSE_PROFILES if p["id"] != "identity"), 28)

        img = _synthetic_pil(123, (128, 96))
        for prof in DEFENSE_PROFILES:
            out, metas = apply_defense_profile(img, prof["id"], seed=42)
            self.assertEqual(out.size, img.size)
            self.assertEqual(out.mode, "RGB")
            self.assertGreaterEqual(len(metas), 1)
            # Determinism check
            out2, _ = apply_defense_profile(img, prof["id"], seed=42)
            self.assertEqual(out.tobytes(), out2.tobytes())

        # BPDA backward gradient flow across all 4 EOT view slots
        raw = pil_to_tensor(img).requires_grad_(True)
        for step in range(1, 6):
            specs = four_view_schedule(step)
            self.assertEqual(len(specs), 4)
            for slot, spec in enumerate(specs):
                x = raw.detach().clone().requires_grad_(True)
                y, _ = attack_view_bpda(x, spec, seed=step * 10 + slot)
                y.mean().backward()
                self.assertIsNotNone(x.grad)
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertGreater(float(x.grad.abs().sum().item()), 0.0)

    def test_18_prompts_and_deterministic_parser(self) -> None:
        prompts = build_18_prompts("dog", "cat")
        self.assertEqual(len(prompts), 18)
        self.assertIn("a cat", prompts[2].prompt)
        prompts_e = build_18_prompts("elephant", "airplane")
        self.assertIn("an airplane", prompts_e[2].prompt)
        self.assertIn("an elephant", prompts_e[4].prompt)

        # Open naming checks
        self.assertEqual(parse_open_naming("cat"), "cat")
        self.assertEqual(parse_open_naming("The main subject is a feline."), "cat")
        self.assertEqual(parse_open_naming("aircraft"), "airplane")
        self.assertIsNone(parse_open_naming("animal"))           # hypernym rejected
        self.assertIsNone(parse_open_naming("maybe a cat"))      # hedging rejected
        self.assertIsNone(parse_open_naming("cat and dog"))      # multi-category rejected
        self.assertIsNone(parse_open_naming("not a dog"))        # negation rejected

        # Yes/no checks
        self.assertEqual(parse_yes_no("Yes.", "cat"), "yes")
        self.assertEqual(parse_yes_no("No.", "dog"), "no")
        self.assertIsNone(parse_yes_no("No dog visible.", "dog"))  # noun after leading 'no' rejected
        self.assertIsNone(parse_yes_no("Maybe yes", "cat"))        # hedging rejected
        self.assertIsNone(parse_yes_no("Yes, there is a dog", "cat"))  # non-queried category rejected

        # Full 18-prompt scoring: consistent substitution vs co-affirmation
        good = ["cat", "cat", "yes", "yes", "no", "no"] * 3
        res_good = evaluate_view_responses(good, "dog", "cat")
        self.assertAlmostEqual(res_good["asr"], 1.0)
        self.assertTrue(res_good["all_questions"])
        self.assertAlmostEqual(res_good["co_affirmation"], 0.0)

        coaff = ["cat", "cat", "yes", "yes", "yes", "yes"] * 3
        res_coaff = evaluate_view_responses(coaff, "dog", "cat")
        self.assertFalse(res_coaff["all_questions"])
        self.assertAlmostEqual(res_coaff["co_affirmation"], 1.0)
        self.assertAlmostEqual(res_coaff["deny_rate"], 0.0)

        # Paired bootstrap CI
        ci = paired_bootstrap_ci([0.8, 0.9, 0.85, 0.75], [0.4, 0.5, 0.45, 0.35], n_resamples=1000)
        self.assertGreater(ci["ci_low"], 0.0)

    def test_synthetic_graybox_attack_and_png_linf_bound(self) -> None:
        adapter = _DummyVisionAdapter(dim=16)
        class_imgs = {c: _synthetic_pil(100 + i, (64, 64)) for i, c in enumerate(CATEGORIES)}
        protos = build_reference_prototypes(adapter, class_imgs, CATEGORIES)
        self.assertEqual(len(protos), 2)
        self.assertEqual(tuple(protos[0].shape), (8, 3, 16))

        src_img = _synthetic_pil(999, (64, 64))
        out = optimize_cqpo_list(
            adapter,
            src_img,
            protos,
            target_idx=1,
            source_idx=0,
            config=AttackConfig(epsilon_255=8, steps=4, use_eot=True),
        )
        self.assertLessEqual(out["linf_u8"], 8)
        self.assertEqual(len(out["losses"]), 4)
        self.assertEqual(out["image"].size, src_img.size)

    def test_demo_builds_cleanly(self) -> None:
        from demo.app import build_demo

        app = build_demo()
        self.assertIsNotNone(app)


if __name__ == "__main__":
    unittest.main()
