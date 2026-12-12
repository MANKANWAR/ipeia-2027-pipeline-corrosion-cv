"""Comprehensive unit tests for src/uncertainty.py."""

from __future__ import annotations

import time
import unittest
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml

from src.uncertainty import (
    AdaptiveHybridPipeline,
    MANUAL_REVIEW_LABEL,
    apply_gamma_correction,
    apply_temperature_scaling,
    blend_probabilities_confidence_weighted,
    bootstrap_metric_ci,
    calibrate_adaptive_gate_on_val,
    compute_adaptive_route,
    compute_ece,
    compute_lighting_diagnostics,
    compute_risk_coverage_curve,
    fit_temperature_scaling,
    make_hybrid_input_builder,
    paired_wilcoxon_test,
    predict_with_tta_uncertainty,
)


def _load_default_cfg() -> dict[str, Any]:
    cfg_path = Path("configs/default.yaml")
    if cfg_path.exists():
        return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return {
        "image_size": 512,
        "preprocessing": {
            "glare": {"v_min": 235, "s_max": 35, "inpaint_radius": 3, "max_region_fraction": 0.12},
            "clahe": {"clip_limit": 2.0, "tile_grid_size": [8, 8]},
            "bilateral": {"d": 5, "sigma_color": 35, "sigma_space": 35},
        },
    }


def _make_clean_bgr(h: int = 128, w: int = 128, val: int = 128) -> np.ndarray:
    return np.full((h, w, 3), val, dtype=np.uint8)


def _make_glare_bgr(h: int = 128, w: int = 128, spot_size: int = 16) -> np.ndarray:
    img = _make_clean_bgr(h, w, val=128)
    y0 = (h - spot_size) // 2
    x0 = (w - spot_size) // 2
    img[y0 : y0 + spot_size, x0 : x0 + spot_size] = 255
    return img


def _make_shadow_bgr(h: int = 128, w: int = 128, shadow_fraction: float = 0.40) -> np.ndarray:
    img = _make_clean_bgr(h, w, val=140)
    rows = int(round(h * shadow_fraction))
    if rows > 0:
        img[:rows, :, :] = 15
    return img


class _MockPipeline:
    """Instrumented duck-typed pipeline matching DLOnlyPipeline / HybridCorrosionPipeline."""

    def __init__(self, probs: np.ndarray, three_tuple: bool = False) -> None:
        self.probs = probs.astype(np.float32)
        self.mask = np.argmax(self.probs, axis=0).astype(np.uint8)
        self.three_tuple = three_tuple
        self.calls = 0

    def predict(self, image_bgr: np.ndarray, apply_postprocess: bool = True) -> tuple[Any, ...]:
        self.calls += 1
        if self.three_tuple:
            return self.mask.copy(), self.probs.copy(), image_bgr.copy()
        return self.mask.copy(), self.probs.copy()


class _IdentityChannelModel(nn.Module):
    """Stateless 3-channel model returning input tensor directly as logits for flip alignment tests."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :3, :, :]


class _ConstantLogitModel(nn.Module):
    """Stateless model emitting fixed logits everywhere."""

    def __init__(self, logit_vec: list[float]) -> None:
        super().__init__()
        self.register_buffer("vec", torch.tensor(logit_vec, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        return self.vec.expand(b, 3, h, w).clone()


class _PatchEntropyModel(nn.Module):
    """Image-conditioned model emitting controlled logits where input intensity exceeds a threshold."""

    def __init__(self, bg_logits: list[float], patch_logits: list[float], threshold: float = 1.0) -> None:
        super().__init__()
        self.bg = torch.tensor(bg_logits, dtype=torch.float32).view(1, 3, 1, 1)
        self.patch = torch.tensor(patch_logits, dtype=torch.float32).view(1, 3, 1, 1)
        self.threshold = float(threshold)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        out = self.bg.to(x.device).expand(b, 3, h, w).clone()
        mask = (x[:, 0:1, :, :] > self.threshold).expand(b, 3, h, w)
        patch_exp = self.patch.to(x.device).expand(b, 3, h, w)
        out[mask] = patch_exp[mask]
        return out


class _DirectionalDisagreementModel(nn.Module):
    """Directional model whose horizontal-edge logits flip sign under H-flip, producing high epistemic MI."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=(1, 3), padding=(0, 1), bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            # Horizontal Sobel-like derivative: positive on left->right rise, negative on H-flip!
            self.conv.weight[0, 0, 0, :] = torch.tensor([-4.0, 0.0, 4.0])
            self.conv.weight[2, 0, 0, :] = torch.tensor([4.0, 0.0, -4.0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class TestCalibrationAndTemperatureScaling(unittest.TestCase):
    """Tests for fit_temperature_scaling, apply_temperature_scaling, and compute_ece."""

    def test_recovers_overconfident_temperature_and_reduces_ece(self) -> None:
        rng = np.random.default_rng(123)
        h, w = 64, 64
        true_logits_list = []
        over_logits_list = []
        targets_list = []
        true_temp = 2.5

        for _ in range(4):
            z = rng.normal(loc=0.0, scale=1.4, size=(3, h, w)).astype(np.float64)
            # Sample ground truth from true calibrated distribution.
            e = np.exp(z - np.max(z, axis=0, keepdims=True))
            p = e / np.sum(e, axis=0, keepdims=True)
            cdf = np.cumsum(p, axis=0)
            u = rng.random((h, w))
            y = (u > cdf[0]).astype(np.uint8) + (u > cdf[1]).astype(np.uint8)
            true_logits_list.append(z)
            over_logits_list.append(z * true_temp)
            targets_list.append(y)

        fitted_t = fit_temperature_scaling(over_logits_list, targets_list, max_pixels=200_000, seed=42)
        self.assertGreater(fitted_t, 2.0)
        self.assertLess(fitted_t, 3.0)

        probs_before = [apply_temperature_scaling(z, 1.0) for z in over_logits_list]
        probs_after = [apply_temperature_scaling(z, fitted_t) for z in over_logits_list]
        ece_before = compute_ece(probs_before, targets_list, n_bins=15)["ece"]
        ece_after = compute_ece(probs_after, targets_list, n_bins=15)["ece"]
        self.assertLess(ece_after, ece_before * 0.25)
        self.assertLess(ece_after, 0.03)

    def test_recovers_underconfident_temperature(self) -> None:
        rng = np.random.default_rng(77)
        z = rng.normal(loc=0.0, scale=1.6, size=(3, 80, 80))
        e = np.exp(z - np.max(z, axis=0, keepdims=True))
        p = e / np.sum(e, axis=0, keepdims=True)
        cdf = np.cumsum(p, axis=0)
        u = rng.random((80, 80))
        y = (u > cdf[0]).astype(np.uint8) + (u > cdf[1]).astype(np.uint8)

        under_z = z * 0.4
        fitted_t = fit_temperature_scaling([torch.from_numpy(under_z.astype(np.float32))], [torch.from_numpy(y)])
        self.assertGreater(fitted_t, 0.25)
        self.assertLess(fitted_t, 0.60)

    def test_stratified_subsampling_determinism_and_speed(self) -> None:
        rng = np.random.default_rng(7)
        # 12 images of 256x256 = 786,432 pixels > 200,000 -> exercises stratified subsampling path.
        logits_list = []
        targets_list = []
        for _ in range(12):
            z = rng.normal(0.0, 1.2, size=(3, 256, 256)).astype(np.float32)
            # Bias class 0 so classes are realistic/imbalanced.
            z[0] += 1.5
            e = np.exp(z - np.max(z, axis=0, keepdims=True))
            p = e / np.sum(e, axis=0, keepdims=True)
            cdf = np.cumsum(p, axis=0)
            u = rng.random((256, 256))
            y = ((u > cdf[0]).astype(np.uint8) + (u > cdf[1]).astype(np.uint8)).astype(np.uint8)
            logits_list.append(z * 1.8)
            targets_list.append(y)

        t0 = time.perf_counter()
        t_run1 = fit_temperature_scaling(logits_list, targets_list, max_pixels=200_000, seed=42)
        elapsed = time.perf_counter() - t0
        t_run2 = fit_temperature_scaling(logits_list, targets_list, max_pixels=200_000, seed=42)

        self.assertEqual(t_run1, t_run2)
        self.assertLess(elapsed, 2.0)
        self.assertGreater(t_run1, 1.4)
        self.assertLess(t_run1, 2.2)

    def test_degenerate_constant_logits_returns_one(self) -> None:
        zeros = np.zeros((3, 16, 16), dtype=np.float32)
        targets = np.zeros((16, 16), dtype=np.uint8)
        self.assertAlmostEqual(fit_temperature_scaling([zeros], [targets]), 1.0, places=6)

    def test_compute_ece_perfect_empirical_and_worst_cases(self) -> None:
        # Case 1: Perfectly confident and accurate -> ECE = 0, MCE = 0.
        probs = np.zeros((3, 10, 10), dtype=np.float32)
        targets = np.zeros((10, 10), dtype=np.uint8)
        targets[:, 5:] = 2
        probs[0, :, :5] = 1.0
        probs[2, :, 5:] = 1.0

        res_perfect = compute_ece([probs], [targets], n_bins=15)
        self.assertAlmostEqual(res_perfect["ece"], 0.0, places=7)
        self.assertAlmostEqual(res_perfect["mce"], 0.0, places=7)
        self.assertEqual(res_perfect["total_pixels"], 100)
        self.assertEqual(res_perfect["bin_conf"].shape, (15,))
        self.assertEqual(res_perfect["bin_acc"].shape, (15,))
        self.assertEqual(res_perfect["bin_count"].shape, (15,))
        self.assertEqual(int(res_perfect["bin_count"].sum()), 100)
        self.assertTrue(np.all(np.isfinite(res_perfect["bin_conf"])))
        self.assertTrue(np.all(np.isfinite(res_perfect["bin_acc"])))

        # Case 2: Empirically calibrated (conf=0.80 with 80% accuracy; conf=0.60 with 60% accuracy).
        p_emp = np.zeros((100, 3), dtype=np.float64)
        t_emp = np.zeros(100, dtype=np.int64)
        p_emp[:50] = [0.80, 0.10, 0.10]
        t_emp[:40] = 0
        t_emp[40:50] = 1
        p_emp[50:] = [0.20, 0.60, 0.20]
        t_emp[50:80] = 1
        t_emp[80:] = 2
        res_emp = compute_ece([p_emp], [t_emp], n_bins=10)
        self.assertAlmostEqual(res_emp["ece"], 0.0, places=7)
        self.assertAlmostEqual(res_emp["mce"], 0.0, places=7)

        # Case 3: Overconfident wrong everywhere (conf = 0.95, acc = 0.0).
        p_bad = np.tile(np.array([0.95, 0.03, 0.02], dtype=np.float64), (50, 1))
        t_bad = np.ones(50, dtype=np.int64)
        res_bad = compute_ece([p_bad], [t_bad], n_bins=15)
        self.assertAlmostEqual(res_bad["ece"], 0.95, places=6)
        self.assertAlmostEqual(res_bad["mce"], 0.95, places=6)
        self.assertLessEqual(res_bad["ece"], res_bad["mce"])

    def test_4d_batch_and_channel_last_layouts(self) -> None:
        rng = np.random.default_rng(55)
        logits_bchw = rng.normal(0.0, 1.5, size=(2, 3, 24, 24)).astype(np.float32)
        targets_bhw = rng.integers(0, 3, size=(2, 24, 24), dtype=np.int64)
        logits_list = [logits_bchw[0], logits_bchw[1]]
        targets_list = [targets_bhw[0], targets_bhw[1]]

        t_batched = fit_temperature_scaling([logits_bchw], [targets_bhw])
        t_single = fit_temperature_scaling(logits_list, targets_list)
        self.assertAlmostEqual(t_batched, t_single, places=6)

        probs_chw = [apply_temperature_scaling(z, t_single, class_axis=0) for z in logits_list]
        probs_hwc = [np.transpose(p, (1, 2, 0)) for p in probs_chw]
        ece_chw = compute_ece(probs_chw, targets_list, n_bins=15)
        ece_hwc = compute_ece(probs_hwc, targets_list, n_bins=15)
        self.assertAlmostEqual(ece_chw["ece"], ece_hwc["ece"], places=7)
        self.assertAlmostEqual(ece_chw["mce"], ece_hwc["mce"], places=7)


class TestFourViewTTAUncertainty(unittest.TestCase):
    """Tests for 4-view TTA epistemic uncertainty across 3-channel and 6-channel models."""

    def test_3ch_default_3ch_hybrid_and_6ch_physics_fusion_models(self) -> None:
        torch.manual_seed(0)
        cfg = _load_default_cfg()
        rng = np.random.default_rng(11)
        img_bgr = rng.integers(20, 230, size=(32, 32, 3), dtype=np.uint8)

        # 3-channel raw RGB model
        model_3ch = nn.Conv2d(3, 3, kernel_size=3, padding=1)
        out_3ch = predict_with_tta_uncertainty(model_3ch, img_bgr, temperature=1.4)

        self.assertEqual(out_3ch["mean_probs"].shape, (3, 32, 32))
        self.assertEqual(out_3ch["pred_mask"].shape, (32, 32))
        self.assertEqual(out_3ch["pred_mask"].dtype, np.uint8)
        self.assertEqual(out_3ch["predictive_entropy"].shape, (32, 32))
        self.assertEqual(out_3ch["epistemic_mi"].shape, (32, 32))
        np.testing.assert_allclose(np.sum(out_3ch["mean_probs"], axis=0), 1.0, atol=1e-5)
        self.assertTrue(np.all((out_3ch["predictive_entropy"] >= 0.0) & (out_3ch["predictive_entropy"] <= 1.0)))
        self.assertTrue(np.all((out_3ch["epistemic_mi"] >= 0.0) & (out_3ch["epistemic_mi"] <= 1.0)))
        self.assertGreaterEqual(out_3ch["mean_entropy"], out_3ch["mean_epistemic_mi"] - 1e-6)
        self.assertTrue(0.0 <= out_3ch["corrosion_boundary_uncertainty"] <= 1.0)

        # Determinism check
        out_3ch_repeat = predict_with_tta_uncertainty(model_3ch, img_bgr, temperature=1.4)
        np.testing.assert_array_equal(out_3ch["mean_probs"], out_3ch_repeat["mean_probs"])
        np.testing.assert_array_equal(out_3ch["epistemic_mi"], out_3ch_repeat["epistemic_mi"])

        # 3-channel hybrid preprocessed builder integration with src.preprocess.preprocess_image
        hybrid_builder = make_hybrid_input_builder(cfg)
        out_hy = predict_with_tta_uncertainty(model_3ch, img_bgr, temperature=1.2, input_builder=hybrid_builder)
        self.assertEqual(out_hy["mean_probs"].shape, (3, 32, 32))

        # 6-channel physics-fusion model via custom input_builder (RGB + CIELAB)
        model_6ch = nn.Conv2d(6, 3, kernel_size=3, padding=1)
        model_6ch.train()  # Verify train mode is preserved after inference!

        def physics_6ch_builder(view_bgr: np.ndarray) -> torch.Tensor:
            rgb = cv2.cvtColor(view_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            lab = cv2.cvtColor(view_bgr, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
            stacked = np.concatenate([rgb, lab], axis=2)  # (H, W, 6)
            return torch.from_numpy(np.transpose(stacked, (2, 0, 1)))

        out_6ch = predict_with_tta_uncertainty(
            model_6ch, img_bgr, temperature=1.1, input_builder=physics_6ch_builder
        )
        self.assertTrue(model_6ch.training)
        self.assertEqual(out_6ch["mean_probs"].shape, (3, 32, 32))
        np.testing.assert_allclose(np.sum(out_6ch["mean_probs"], axis=0), 1.0, atol=1e-5)

    def test_flip_unflip_exact_alignment_and_gamma_view_effect(self) -> None:
        h, w = 24, 32
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        img = np.stack(
            [
                (xx * 6 + 30).astype(np.uint8),
                (yy * 8 + 20).astype(np.uint8),
                (((xx + yy) * 3) + 40).astype(np.uint8),
            ],
            axis=2,
        )
        model = _IdentityChannelModel()

        # With gamma=1.0, all 4 views after un-flipping must align pixel-for-pixel.
        out_id = predict_with_tta_uncertainty(model, img, temperature=1.0, gamma=1.0, return_view_probs=True)
        vp = out_id["view_probs"]  # (4, 3, H, W)
        np.testing.assert_allclose(vp[0], vp[1], atol=1e-5)
        np.testing.assert_allclose(vp[0], vp[2], atol=1e-5)
        np.testing.assert_allclose(vp[0], vp[3], atol=1e-5)
        self.assertLess(out_id["mean_epistemic_mi"], 1e-5)

        # With gamma=0.90, flips still align exactly with identity, while view 4 differs!
        out_gam = predict_with_tta_uncertainty(model, img, temperature=1.0, gamma=0.90, return_view_probs=True)
        vp_g = out_gam["view_probs"]
        np.testing.assert_allclose(vp_g[0], vp_g[1], atol=1e-5)
        np.testing.assert_allclose(vp_g[0], vp_g[2], atol=1e-5)
        self.assertGreater(float(np.max(np.abs(vp_g[3] - vp_g[0]))), 1e-3)
        self.assertGreater(out_gam["mean_epistemic_mi"], 0.0)

    def test_aleatoric_vs_epistemic_and_temperature_monotonicity(self) -> None:
        img = _make_clean_bgr(20, 20, val=120)

        # Uniform logits -> maximal aleatoric entropy (~1.0), zero epistemic MI (0.0).
        uni_model = _ConstantLogitModel([0.0, 0.0, 0.0])
        out_uni = predict_with_tta_uncertainty(uni_model, img, temperature=1.0)
        self.assertGreater(out_uni["mean_entropy"], 0.99)
        self.assertGreater(float(np.mean(out_uni["aleatoric_entropy"])), 0.99)
        self.assertLess(out_uni["mean_epistemic_mi"], 1e-5)

        # Higher temperature increases predictive entropy on peaked logits.
        peaked_model = _ConstantLogitModel([3.0, 0.5, -1.0])
        out_cold = predict_with_tta_uncertainty(peaked_model, img, temperature=0.5)
        out_hot = predict_with_tta_uncertainty(peaked_model, img, temperature=3.0)
        self.assertGreater(out_hot["mean_entropy"], out_cold["mean_entropy"])

        # Directional model disagrees strongly across H-flip at step edge -> high epistemic MI.
        step_img = np.zeros((24, 24, 3), dtype=np.uint8)
        step_img[:, 12:, :] = 240
        dir_model = _DirectionalDisagreementModel()
        out_dir = predict_with_tta_uncertainty(dir_model, step_img, temperature=1.0)
        edge_mi = float(np.max(out_dir["epistemic_mi"][:, 11:13]))
        self.assertGreater(edge_mi, 0.15)
        self.assertTrue(np.all(out_dir["predictive_entropy"] >= out_dir["epistemic_mi"] - 1e-5))

    def test_corrosion_boundary_uncertainty_corroded_and_intact_fallback(self) -> None:
        # Build image with a bright marker region (top 10% for corroded test, top 5% for intact test).
        img_10 = np.full((40, 40, 3), 80, dtype=np.uint8)
        img_10[:4, :, :] = 240  # 10% bright patch -> normalized R > 1.0

        # Corroded patch with high entropy vs confident intact background.
        model_corr = _PatchEntropyModel(bg_logits=[6.0, -2.0, -2.0], patch_logits=[0.0, 0.0, 0.3], threshold=1.0)
        out_corr = predict_with_tta_uncertainty(model_corr, img_10, temperature=1.0)
        self.assertTrue(np.any(out_corr["pred_mask"] > 0))
        self.assertGreater(out_corr["corrosion_boundary_uncertainty"], out_corr["mean_entropy"] * 2.0)

        # 100% intact prediction with 5% uncertain patch -> triggers top-5% fallback!
        img_05 = np.full((40, 40, 3), 80, dtype=np.uint8)
        img_05[:2, :, :] = 240  # exactly 5% bright patch
        model_intact = _PatchEntropyModel(bg_logits=[6.0, -2.0, -2.0], patch_logits=[0.2, 0.0, 0.0], threshold=1.0)
        out_intact = predict_with_tta_uncertainty(model_intact, img_05, temperature=1.0)
        self.assertEqual(int(np.sum(out_intact["pred_mask"] > 0)), 0)
        self.assertGreater(out_intact["corrosion_boundary_uncertainty"], 0.95)
        self.assertLess(out_intact["mean_entropy"], 0.10)


class TestRiskCoverageAnalysis(unittest.TestCase):
    """Tests for compute_risk_coverage_curve."""

    def test_deferring_high_uncertainty_eliminates_undercall_risk(self) -> None:
        # 20 frames: 16 accurate low-uncertainty frames + 4 dangerous high-uncertainty undercalls.
        uncertainties = [0.05 + 0.01 * i for i in range(16)] + [0.80, 0.85, 0.90, 0.95]
        gt_flags = ["LOW"] * 6 + ["MODERATE"] * 6 + ["HIGH"] * 4 + ["HIGH", "HIGH", "MODERATE", "HIGH"]
        pred_flags = ["LOW"] * 6 + ["MODERATE"] * 6 + ["HIGH"] * 4 + ["LOW", "MODERATE", "LOW", "LOW"]
        mious = [0.85] * 16 + [0.35, 0.40, 0.30, 0.25]

        res = compute_risk_coverage_curve(uncertainties, gt_flags, pred_flags, mious)
        self.assertEqual(res["num_images"], 20)
        self.assertEqual(res["deferred_action"], MANUAL_REVIEW_LABEL)
        self.assertEqual(len(res["points"]), 7)

        # 0% abstention -> 100% coverage, 4/20 = 20% undercall risk, 80% safety rate.
        p0 = res["points"][0]
        self.assertAlmostEqual(p0["coverage_pct"], 100.0, places=4)
        self.assertEqual(p0["retained_count"], 20)
        self.assertAlmostEqual(p0["retained_undercall_risk_pct"], 20.0, places=4)
        self.assertAlmostEqual(p0["retained_non_undercall_safety_pct"], 80.0, places=4)

        # 20% abstention -> 80% coverage (16 retained), 0% undercall risk, 100% safety & exact match!
        p20 = res["points"][4]
        self.assertAlmostEqual(p20["coverage_pct"], 80.0, places=4)
        self.assertEqual(p20["retained_count"], 16)
        self.assertEqual(p20["deferred_count"], 4)
        self.assertAlmostEqual(p20["retained_undercall_risk_pct"], 0.0, places=4)
        self.assertAlmostEqual(p20["retained_non_undercall_safety_pct"], 100.0, places=4)
        self.assertAlmostEqual(p20["retained_exact_ut_agreement_pct"], 100.0, places=4)
        self.assertAlmostEqual(p20["retained_mean_miou"], 0.85, places=6)

        # Safety + Undercall == 100% at every point; mIoU monotonically non-decreasing.
        prev_miou = 0.0
        for pt in res["points"]:
            self.assertAlmostEqual(
                pt["retained_non_undercall_safety_pct"] + pt["retained_undercall_risk_pct"],
                100.0,
                places=3,
            )
            self.assertLessEqual(pt["retained_exact_ut_agreement_pct"], pt["retained_non_undercall_safety_pct"] + 1e-6)
            self.assertGreaterEqual(pt["retained_mean_miou"], prev_miou - 1e-9)
            prev_miou = pt["retained_mean_miou"]

        # Tuple-sequence and dict-sequence calling styles match parallel-sequence output.
        tuple_records = list(zip(uncertainties, gt_flags, pred_flags, mious))
        dict_records = [
            {
                "uncertainty_score": u,
                "gt_ut_flag": g,
                "pred_ut_flag": p,
                "per_image_miou": m,
            }
            for u, g, p, m in tuple_records
        ]
        res_tuple = compute_risk_coverage_curve(tuple_records)
        res_dict = compute_risk_coverage_curve(dict_records)
        self.assertEqual(res["points"], res_tuple["points"])
        self.assertEqual(res["points"], res_dict["points"])

    def test_conservative_overcall_is_safe_not_undercall(self) -> None:
        res = compute_risk_coverage_curve(
            [0.1, 0.2, 0.3],
            ["LOW", "LOW", "MODERATE"],
            ["HIGH", "MODERATE", "HIGH"],
            [0.7, 0.75, 0.8],
            abstention_rates=[0.0],
        )
        p0 = res["points"][0]
        self.assertAlmostEqual(p0["retained_exact_ut_agreement_pct"], 0.0, places=4)
        self.assertAlmostEqual(p0["retained_non_undercall_safety_pct"], 100.0, places=4)
        self.assertAlmostEqual(p0["retained_undercall_risk_pct"], 0.0, places=4)

    def test_risk_coverage_66_images_informative_vs_inverted_uncertainty(self) -> None:
        # Match held-out test size n=66: 6 undercalls should yield much lower AURC when ranked uncertain.
        n = 66
        gt = ["LOW"] * 22 + ["MODERATE"] * 22 + ["HIGH"] * 22
        pred = list(gt)
        for idx in range(60, 66):
            pred[idx] = "LOW"  # 6 dangerous undercalls
        mious = [0.80] * 60 + [0.40] * 6
        good_u = [0.05 + 0.005 * i for i in range(60)] + [0.70 + 0.04 * j for j in range(6)]
        bad_u = list(reversed(good_u))

        rc_good = compute_risk_coverage_curve(good_u, gt, pred, mious)
        rc_bad = compute_risk_coverage_curve(bad_u, gt, pred, mious)
        self.assertLess(rc_good["aurc_undercall_pct"], rc_bad["aurc_undercall_pct"])
        self.assertAlmostEqual(rc_good["points"][-1]["retained_undercall_risk_pct"], 0.0, places=4)


class TestAdaptiveHybridPipeline(unittest.TestCase):
    """Tests for lighting diagnostics, AdaptiveHybridPipeline, and calibrate_adaptive_gate_on_val."""

    def test_lighting_diagnostics_clean_glare_shadow_and_white_wall(self) -> None:
        clean = _make_clean_bgr(128, 128, val=128)
        d_clean = compute_lighting_diagnostics(clean)
        self.assertAlmostEqual(d_clean["glare_fraction"], 0.0, places=6)
        self.assertAlmostEqual(d_clean["shadow_fraction"], 0.0, places=6)
        self.assertGreater(d_clean["mean_lightness"], 120.0)

        glare = _make_glare_bgr(128, 128, spot_size=16)  # 256 / 16384 = 0.015625
        d_glare = compute_lighting_diagnostics(glare)
        self.assertAlmostEqual(d_glare["glare_fraction"], 256.0 / (128.0 * 128.0), places=5)
        self.assertAlmostEqual(d_glare["shadow_fraction"], 0.0, places=6)

        # Full white wall (> 12% max region fraction) must NOT be misclassified as localized glare.
        white_wall = _make_clean_bgr(128, 128, val=255)
        d_wall = compute_lighting_diagnostics(white_wall)
        self.assertAlmostEqual(d_wall["glare_fraction"], 0.0, places=6)

        shadow = _make_shadow_bgr(128, 128, shadow_fraction=0.50)
        d_shadow = compute_lighting_diagnostics(shadow)
        self.assertAlmostEqual(d_shadow["shadow_fraction"], 0.50, places=4)
        self.assertLess(d_shadow["mean_lightness"], 100.0)

    def test_routing_and_border_zone_confidence_weighted_blending(self) -> None:
        h, w = 100, 100  # 100x100 makes 20% shadow rows exact (20 rows -> shadow_fraction == 0.20)
        # DL-only is uncertain on left half, confident class 0 on right half.
        probs_dl = np.zeros((3, h, w), dtype=np.float32)
        probs_dl[:, :, : w // 2] = np.array([0.36, 0.32, 0.32], dtype=np.float32)[:, None, None]
        probs_dl[:, :, w // 2 :] = np.array([0.96, 0.02, 0.02], dtype=np.float32)[:, None, None]

        # Hybrid is confident class 2 on left half, uncertain on right half.
        probs_hy = np.zeros((3, h, w), dtype=np.float32)
        probs_hy[:, :, : w // 2] = np.array([0.02, 0.02, 0.96], dtype=np.float32)[:, None, None]
        probs_hy[:, :, w // 2 :] = np.array([0.32, 0.36, 0.32], dtype=np.float32)[:, None, None]

        dl_mock = _MockPipeline(probs_dl, three_tuple=False)
        hy_mock = _MockPipeline(probs_hy, three_tuple=True)

        pipe = AdaptiveHybridPipeline(
            dl_pipeline=dl_mock,
            hybrid_pipeline=hy_mock,
            glare_thresh=0.01,
            shadow_thresh=0.20,
            border_margin=0.20,
        )

        # Clean -> strictly dl_only (hybrid not invoked).
        res_clean = pipe.predict(_make_clean_bgr(h, w, val=140))
        self.assertEqual(res_clean["route"], "dl_only")
        self.assertAlmostEqual(res_clean["hybrid_weight"], 0.0, places=6)
        self.assertEqual(dl_mock.calls, 1)
        self.assertEqual(hy_mock.calls, 0)

        # Glare-heavy (16x16 = 256/10000 = 0.0256 > 0.01 * 1.2) -> strictly hybrid (dl_only not invoked).
        res_glare = pipe.predict(_make_glare_bgr(h, w, spot_size=16))
        self.assertEqual(res_glare["route"], "hybrid")
        self.assertAlmostEqual(res_glare["hybrid_weight"], 1.0, places=6)
        self.assertEqual(dl_mock.calls, 1)
        self.assertEqual(hy_mock.calls, 1)

        # Border zone: shadow_fraction = 0.20 == shadow_thresh -> lighting_weight == 0.50 -> confidence blend!
        res_border = pipe.predict(_make_shadow_bgr(h, w, shadow_fraction=0.20), apply_postprocess=False)
        self.assertEqual(res_border["route"], "blend")
        self.assertAlmostEqual(res_border["lighting_weight"], 0.50, places=5)
        self.assertEqual(dl_mock.calls, 2)
        self.assertEqual(hy_mock.calls, 2)
        np.testing.assert_allclose(np.sum(res_border["probs"], axis=0), 1.0, atol=1e-5)
        # Left half: hybrid is confident class 2 -> blended predicts class 2.
        self.assertEqual(int(res_border["mask"][10, 10]), 2)
        # Right half: dl_only is confident class 0 -> blended predicts class 0.
        self.assertEqual(int(res_border["mask"][10, w - 10]), 0)

        # Hard routing check (border_margin=0.0 never blends).
        hard_route_low, w_low, _ = compute_adaptive_route(
            {"glare_fraction": 0.0, "shadow_fraction": 0.19}, glare_thresh=0.01, shadow_thresh=0.20, border_margin=0.0
        )
        hard_route_hi, w_hi, _ = compute_adaptive_route(
            {"glare_fraction": 0.0, "shadow_fraction": 0.20}, glare_thresh=0.01, shadow_thresh=0.20, border_margin=0.0
        )
        self.assertEqual((hard_route_low, w_low), ("dl_only", 0.0))
        self.assertEqual((hard_route_hi, w_hi), ("hybrid", 1.0))

        # Continuity check at border boundaries.
        p0, a0 = blend_probabilities_confidence_weighted(probs_dl, probs_hy, lighting_weight=0.0)
        p1, a1 = blend_probabilities_confidence_weighted(probs_dl, probs_hy, lighting_weight=1.0)
        np.testing.assert_allclose(p0, probs_dl, atol=1e-5)
        np.testing.assert_allclose(p1, probs_hy, atol=1e-5)
        self.assertAlmostEqual(float(np.mean(a0)), 0.0, places=6)
        self.assertAlmostEqual(float(np.mean(a1)), 1.0, places=6)

    def test_calibrate_adaptive_gate_on_val_beats_both_single_branches(self) -> None:
        h, w = 64, 64
        # Ground-truth mask containing all 3 classes.
        gt = np.zeros((h, w), dtype=np.uint8)
        gt[16:40, 16:40] = 1
        gt[40:56, 32:56] = 2

        def _probs_from_mask(mask: np.ndarray, high_conf: float = 0.92) -> np.ndarray:
            p = np.full((3, h, w), (1.0 - high_conf) / 2.0, dtype=np.float32)
            for c in range(3):
                p[c, mask == c] = high_conf
            return p

        good_probs = _probs_from_mask(gt, high_conf=0.94)
        # Poor prediction misses active corrosion & confuses degradation.
        poor_mask = np.zeros((h, w), dtype=np.uint8)
        poor_mask[16:28, 16:28] = 1
        poor_probs = _probs_from_mask(poor_mask, high_conf=0.80)

        val_images = (
            [_make_clean_bgr(h, w, val=140) for _ in range(4)]
            + [_make_glare_bgr(h, w, spot_size=12) for _ in range(3)]  # glare ~ 144/4096 = 0.035
            + [_make_shadow_bgr(h, w, shadow_fraction=0.40) for _ in range(3)]
        )
        # Clean images: DL-only excels, Hybrid is weaker. Glare/Shadow: Hybrid excels, DL-only misses defects.
        dl_probs_list = [good_probs] * 4 + [poor_probs] * 6
        hy_probs_list = [poor_probs] * 4 + [good_probs] * 6
        targets_list = [gt] * 10

        cal = calibrate_adaptive_gate_on_val(
            val_diagnostics=val_images,
            dl_probs_list=dl_probs_list,
            hybrid_probs_list=hy_probs_list,
            val_targets_list=targets_list,
            border_margin=0.10,
            recall_weight=0.25,
        )

        self.assertGreater(cal["best_val_miou"], cal["dl_only_val_miou"] + 0.15)
        self.assertGreater(cal["best_val_miou"], cal["hybrid_val_miou"] + 0.15)
        self.assertAlmostEqual(cal["best_val_miou"], 1.0, places=5)
        self.assertEqual(cal["route_counts"]["dl_only"], 4)
        self.assertEqual(cal["route_counts"]["hybrid"], 6)

        # Verify calibrated thresholds route cleanly via compute_adaptive_route.
        for idx, img in enumerate(val_images):
            diag = compute_lighting_diagnostics(img)
            route, _, _ = compute_adaptive_route(
                diag,
                glare_thresh=cal["glare_thresh"],
                shadow_thresh=cal["shadow_thresh"],
                border_margin=cal["border_margin"],
            )
            expected = "dl_only" if idx < 4 else "hybrid"
            self.assertEqual(route, expected)


class TestStatisticalRigorEngine(unittest.TestCase):
    """Tests for bootstrap_metric_ci and paired_wilcoxon_test."""

    def test_bootstrap_metric_ci_accuracy_width_and_edge_cases(self) -> None:
        rng = np.random.default_rng(2027)
        vals = rng.normal(loc=0.72, scale=0.08, size=66)

        ci95_a = bootstrap_metric_ci(vals, n_resamples=1000, ci=0.95, seed=42)
        ci95_b = bootstrap_metric_ci(vals, n_resamples=1000, ci=0.95, seed=42)
        ci99 = bootstrap_metric_ci(vals, n_resamples=1000, ci=0.99, seed=42)
        ci90 = bootstrap_metric_ci(vals, n_resamples=1000, ci=0.90, seed=42)

        self.assertEqual(ci95_a, ci95_b)
        self.assertAlmostEqual(ci95_a["mean"], float(np.mean(vals)), places=10)
        self.assertGreater(ci95_a["std"], 0.0)
        self.assertLess(ci95_a["ci_low"], ci95_a["mean"])
        self.assertGreater(ci95_a["ci_high"], ci95_a["mean"])
        self.assertGreater(ci99["ci_high"] - ci99["ci_low"], ci95_a["ci_high"] - ci95_a["ci_low"])
        self.assertGreater(ci95_a["ci_high"] - ci95_a["ci_low"], ci90["ci_high"] - ci90["ci_low"])

        # Constant array & single-element array edge cases.
        const_res = bootstrap_metric_ci([0.65, 0.65, 0.65, 0.65], n_resamples=500)
        self.assertEqual(const_res["mean"], 0.65)
        self.assertEqual(const_res["std"], 0.0)
        self.assertEqual(const_res["ci_low"], 0.65)
        self.assertEqual(const_res["ci_high"], 0.65)

        single_res = bootstrap_metric_ci([0.81], n_resamples=500)
        self.assertEqual(single_res["mean"], 0.81)
        self.assertEqual(single_res["ci_low"], 0.81)
        self.assertEqual(single_res["ci_high"], 0.81)

        with self.assertRaises(ValueError):
            bootstrap_metric_ci([])
        with self.assertRaises(ValueError):
            bootstrap_metric_ci([0.5, 0.6], ci=1.0)

    def test_paired_wilcoxon_test_significant_nonsignificant_and_identical(self) -> None:
        rng = np.random.default_rng(99)
        base = rng.uniform(0.55, 0.80, size=25)
        improved = base + rng.uniform(0.03, 0.09, size=25)

        res_sig = paired_wilcoxon_test(improved, base)
        self.assertGreater(res_sig["mean_diff"], 0.03)
        self.assertLess(res_sig["p_value"], 0.001)
        self.assertIs(res_sig["significant_05"], True)

        # Identical arrays must NOT crash and must return p=1.0, significant_05=False.
        res_ident = paired_wilcoxon_test(base, base.copy())
        self.assertEqual(res_ident["statistic"], 0.0)
        self.assertEqual(res_ident["p_value"], 1.0)
        self.assertEqual(res_ident["mean_diff"], 0.0)
        self.assertIs(res_ident["significant_05"], False)

        # Balanced zero-mean tiny perturbations -> non-significant.
        sym_delta = np.array([0.01, -0.01] * 10, dtype=np.float64)
        res_ns = paired_wilcoxon_test(base[:20] + sym_delta, base[:20])
        self.assertGreater(res_ns["p_value"], 0.05)
        self.assertIs(res_ns["significant_05"], False)

        # Partial zeros and ties handled cleanly.
        res_ties = paired_wilcoxon_test(
            [0.80, 0.80, 0.85, 0.85, 0.90, 0.90, 0.95, 0.95],
            [0.80, 0.75, 0.80, 0.80, 0.85, 0.85, 0.90, 0.90],
        )
        self.assertEqual(res_ties["n_nonzero_diffs"], 7)
        self.assertLess(res_ties["p_value"], 0.05)
        self.assertIs(res_ties["significant_05"], True)

        with self.assertRaises(ValueError):
            paired_wilcoxon_test([0.1, 0.2], [0.1])


class TestHelperValidation(unittest.TestCase):
    """Input validation and gamma helper checks."""

    def test_apply_gamma_correction_properties(self) -> None:
        img = np.array([[[0, 128, 255]]], dtype=np.uint8)
        g_id = apply_gamma_correction(img, gamma=1.0)
        np.testing.assert_array_equal(g_id, img)
        g_bright = apply_gamma_correction(img, gamma=0.90)
        self.assertEqual(int(g_bright[0, 0, 0]), 0)
        self.assertGreater(int(g_bright[0, 0, 1]), 128)
        self.assertEqual(int(g_bright[0, 0, 2]), 255)

        with self.assertRaises(ValueError):
            apply_gamma_correction(img, gamma=0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
