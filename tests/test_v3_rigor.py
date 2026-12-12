"""Unit tests for v3.0 methodological rigor: grouped split, decoupled phys_aug, OOF corruptions, and Holm stats."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from src.stress_test import ALL_STRESS_CONDITIONS, OOF_CORRUPTIONS, generate_stress_variant
from src.train_models_v2 import apply_photometric_domain_rand
from src.uncertainty import holm_bonferroni_correct, paired_bootstrap_diff_ci


class TestV3Rigor(unittest.TestCase):
    def test_grouped_split_zero_session_leakage(self) -> None:
        sp = json.loads(Path("data/splits/splits_v3_grouped.json").read_text(encoding="utf-8"))
        sg = json.loads(Path("data/splits/session_groups.json").read_text(encoding="utf-8"))["groups"]

        train_ids = {r["id"] for r in sp["splits"]["train"]}
        val_ids = {r["id"] for r in sp["splits"]["val"]}
        test_ids = {r["id"] for r in sp["splits"]["test"]}

        self.assertEqual(len(train_ids) + len(val_ids) + len(test_ids), 440)
        self.assertEqual(len(train_ids & val_ids), 0)
        self.assertEqual(len(train_ids & test_ids), 0)
        self.assertEqual(len(val_ids & test_ids), 0)

        g_tr = {sg[i] for i in train_ids}
        g_va = {sg[i] for i in val_ids}
        g_te = {sg[i] for i in test_ids}
        self.assertEqual(len(g_tr & g_va), 0)
        self.assertEqual(len(g_tr & g_te), 0)
        self.assertEqual(len(g_va & g_te), 0)

    def test_oof_corruptions_deterministic_and_distinct(self) -> None:
        rng = np.random.default_rng(7)
        bgr = rng.integers(40, 210, size=(128, 128, 3), dtype=np.uint8)
        self.assertEqual(len(OOF_CORRUPTIONS), 5)
        self.assertEqual(len(ALL_STRESS_CONDITIONS), 10)
        for cond in OOF_CORRUPTIONS:
            out1 = generate_stress_variant(bgr, cond, "sample_01")
            out2 = generate_stress_variant(bgr, cond, "sample_01")
            self.assertEqual(out1.shape, bgr.shape)
            self.assertEqual(out1.dtype, np.uint8)
            np.testing.assert_array_equal(out1, out2)
            self.assertGreater(float(np.mean(np.abs(out1.astype(np.float32) - bgr.astype(np.float32)))), 0.5)

    def test_photometric_domain_rand_shared_helper(self) -> None:
        rgb = np.full((128, 128, 3), 120, dtype=np.uint8)
        out = apply_photometric_domain_rand(rgb, np.random.default_rng(123))
        self.assertEqual(out.shape, rgb.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertGreater(float(np.std(out.astype(np.float32))), 1.0)

    def test_paired_bootstrap_diff_ci_and_holm_bonferroni(self) -> None:
        rng = np.random.default_rng(42)
        b = rng.uniform(0.5, 0.8, size=60)
        a = b + 0.05 + rng.normal(0.0, 0.01, size=60)
        ci = paired_bootstrap_diff_ci(a, b, n_resamples=1000, seed=42)
        self.assertTrue(ci["excludes_zero"])
        self.assertGreater(ci["ci_low"], 0.03)
        self.assertGreater(ci["prob_a_gt_b"], 0.99)

        holm = holm_bonferroni_correct({"c1": 0.005, "c2": 0.02, "c3": 0.04, "c4": 0.20}, alpha=0.05)
        self.assertAlmostEqual(holm["c1"]["p_holm"], 0.020, places=6)
        self.assertAlmostEqual(holm["c2"]["p_holm"], 0.060, places=6)
        self.assertAlmostEqual(holm["c3"]["p_holm"], 0.080, places=6)
        self.assertAlmostEqual(holm["c4"]["p_holm"], 0.200, places=6)
        self.assertTrue(holm["c1"]["significant_holm"])
        self.assertFalse(holm["c2"]["significant_holm"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
