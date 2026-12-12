"""Unit tests for v2.0 spatial quantification (`src/quantify.py`) and API 570 inspection sheet (`src/inspection_report.py`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image
import yaml

from src.inspection_report import generate_api570_inspection_sheet
from src.quantify import (
    analyze_lta_interactions,
    detect_aruco_scale,
    estimate_metallic_roi_mask,
    quantify_corrosion_mask,
    stamp_synthetic_aruco_marker,
)


ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs" / "default.yaml"

V1_TOP_LEVEL_KEYS = {
    "reference_pipe_spec",
    "pipe_od_mm",
    "mm_per_px",
    "cylindrical_curved_factor",
    "pct_intact",
    "pct_coating_degradation",
    "pct_active_corrosion",
    "pct_total_corroded",
    "total_corroded_area_mm2",
    "total_corroded_area_curved_mm2",
    "active_corrosion_area_mm2",
    "num_corrosion_zones",
    "num_active_zones",
    "largest_defect_px",
    "largest_defect_mm2",
    "largest_defect_curved_mm2",
    "largest_defect_bbox_px",
    "largest_defect_dims_mm",
    "largest_active_defect_mm2",
    "min_cluster_spacing_mm",
    "sspc_vis2_grade",
    "sspc_vis2_rating",
    "sspc_vis2_area_band",
    "ut_priority_flag",
    "ut_recommended_action",
    "clusters",
}

V1_CLUSTER_KEYS = {
    "cluster_id",
    "area_px",
    "area_mm2",
    "area_curved_mm2",
    "active_px",
    "degradation_px",
    "dominant_class",
    "dominant_label",
    "bbox_px",
    "width_mm",
    "height_mm",
    "centroid_px",
}


def _make_textured_steel_bgr(h: int = 512, w: int = 512, seed: int = 42) -> np.ndarray:
    """Create a realistic mid-gray textured metallic background in BGR."""
    rng = np.random.default_rng(seed)
    base = np.full((h, w, 3), [118, 122, 126], dtype=np.int16)
    noise = rng.integers(-18, 19, size=(h, w, 3), dtype=np.int16)
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    # Subtle horizontal brushed-pipe shading
    y_grad = np.sin(np.linspace(0.0, math.pi, h))[:, None, None]
    shaded = np.clip(img.astype(np.float32) * (0.78 + 0.30 * y_grad), 0, 255).astype(np.uint8)
    return shaded


class TestQuantifyV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))

    def test_v1_backward_compatibility_and_json_serializable(self) -> None:
        """All v1 top-level and per-cluster keys remain present, accurate, and JSON-serializable."""
        mask = np.zeros((512, 512), dtype=np.uint8)
        mask[80:160, 80:180] = 2     # 8,000 px active corrosion
        mask[250:300, 300:360] = 1   # 3,000 px coating degradation

        report = quantify_corrosion_mask(mask, self.cfg)

        self.assertTrue(V1_TOP_LEVEL_KEYS.issubset(report.keys()))
        self.assertEqual(report["calibration_source"], "reference_pipe_od")
        self.assertEqual(report["mm_per_px"], 0.3867)
        self.assertEqual(report["num_corrosion_zones"], 2)
        self.assertEqual(report["num_active_zones"], 1)
        self.assertEqual(report["largest_defect_px"], 8000)
        self.assertFalse(report["roi_estimated"])
        self.assertEqual(report["roi_coverage_fraction"], 1.0)
        self.assertEqual(report["pct_total_corroded_roi_adjusted"], report["pct_total_corroded"])

        self.assertEqual(len(report["clusters"]), 2)
        for cl in report["clusters"]:
            self.assertTrue(V1_CLUSTER_KEYS.issubset(cl.keys()))

        # Legacy 3-positional call: quantify_corrosion_mask(mask, cfg, min_cluster_px)
        report_legacy = quantify_corrosion_mask(mask, self.cfg, 5000)
        self.assertEqual(report_legacy["num_corrosion_zones"], 1)

        # Must be 100% JSON serializable (as used in notebooks/end_to_end_demo.ipynb)
        serialized = json.dumps(report)
        self.assertIsInstance(serialized, str)

        # Intact (empty) mask edge case
        empty_report = quantify_corrosion_mask(np.zeros((512, 512), dtype=np.uint8), self.cfg)
        self.assertTrue(V1_TOP_LEVEL_KEYS.issubset(empty_report.keys()))
        self.assertEqual(empty_report["num_corrosion_zones"], 0)
        self.assertIsNone(empty_report["min_edge_spacing_mm"])
        self.assertEqual(empty_report["num_lta_groups"], 0)
        self.assertEqual(empty_report["largest_lta_envelope_mm"]["num_members"], 0)
        json.dumps(empty_report)

    def test_aruco_scale_accuracy_across_marker_sizes(self) -> None:
        """Synthetic ArUco marker calibration achieves < 1.0% scale error at 48, 64, and 96 px."""
        base_img = _make_textured_steel_bgr(512, 512, seed=101)
        mask = np.zeros((512, 512), dtype=np.uint8)
        mask[60:140, 60:140] = 2
        marker_size_mm = 25.0

        for marker_px, marker_id in [(48, 0), (64, 5), (96, 12)]:
            stamped = stamp_synthetic_aruco_marker(
                base_img, marker_px=marker_px, marker_id=marker_id
            )
            cal = detect_aruco_scale(stamped, marker_size_mm=marker_size_mm)
            self.assertTrue(cal["detected"], f"Failed to detect {marker_px}px ArUco ID {marker_id}")
            self.assertEqual(cal["calibration_source"], "aruco_fiducial")
            self.assertEqual(cal["marker_id"], marker_id)

            true_mm_per_px = marker_size_mm / float(marker_px)
            rel_err_pct = 100.0 * abs(cal["mm_per_px"] - true_mm_per_px) / true_mm_per_px
            self.assertLess(
                rel_err_pct,
                1.0,
                f"Scale error {rel_err_pct:.3f}% >= 1.0% for marker_px={marker_px}",
            )

            # End-to-end integration via quantify_corrosion_mask
            rep = quantify_corrosion_mask(
                mask, self.cfg, image_bgr=stamped, marker_size_mm=marker_size_mm
            )
            self.assertEqual(rep["calibration_source"], "aruco_fiducial")
            self.assertEqual(rep["aruco_calibration"]["marker_id"], marker_id)
            rep_err_pct = 100.0 * abs(rep["mm_per_px"] - true_mm_per_px) / true_mm_per_px
            self.assertLess(rep_err_pct, 1.0)
            expected_area = (80 * 80) * (true_mm_per_px ** 2)
            area_err_pct = 100.0 * abs(rep["largest_defect_mm2"] - expected_area) / expected_area
            self.assertLess(area_err_pct, 2.0)

        # Seamless fallback when no ArUco marker is present
        rep_no_aruco = quantify_corrosion_mask(mask, self.cfg, image_bgr=base_img, marker_size_mm=25.0)
        self.assertEqual(rep_no_aruco["calibration_source"], "reference_pipe_od")
        self.assertFalse(rep_no_aruco["aruco_calibration"]["detected"])
        self.assertEqual(rep_no_aruco["mm_per_px"], 0.3867)

        # Stress test: high-frequency random noise background + thin quiet zone near border
        noisy_bg = np.random.default_rng(42).integers(80, 150, size=(512, 512, 3), dtype=np.uint8)
        for marker_px in (48, 64, 96):
            st_noisy = stamp_synthetic_aruco_marker(
                noisy_bg, marker_px=marker_px, marker_id=0, quiet_zone_px=6
            )
            cal_n = detect_aruco_scale(st_noisy, marker_size_mm=marker_size_mm)
            self.assertTrue(cal_n["detected"], f"Failed stress test at {marker_px}px thin qz")
            true_s = marker_size_mm / float(marker_px)
            self.assertLess(100.0 * abs(cal_n["mm_per_px"] - true_s) / true_s, 1.0)

    def test_aruco_mild_perspective_and_res_scaling(self) -> None:
        """ArUco calibration handles mild perspective distortion and high-res input cleanly (<1% err)."""
        img = _make_textured_steel_bgr(512, 512, seed=7)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        sz, pad = 64, 10
        m = cv2.aruco.generateImageMarker(dictionary, 3, sz)
        tag = np.full((sz + 2 * pad, sz + 2 * pad), 255, dtype=np.uint8)
        tag[pad : pad + sz, pad : pad + sz] = m

        src = np.float32([[pad, pad], [pad + sz, pad], [pad + sz, pad + sz], [pad, pad + sz]])
        dst = np.float32([[120, 120], [186, 124], [182, 186], [118, 182]])
        H = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(tag, H, (512, 512))
        wmask = cv2.warpPerspective(np.full_like(tag, 255), H, (512, 512), flags=cv2.INTER_NEAREST)
        img[wmask > 0] = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)[wmask > 0]

        true_mean_side = float(np.mean([np.linalg.norm(dst[(k + 1) % 4] - dst[k]) for k in range(4)]))
        true_mm_per_px = 25.0 / true_mean_side

        cal = detect_aruco_scale(img, marker_size_mm=25.0)
        self.assertTrue(cal["detected"])
        self.assertEqual(cal["marker_id"], 3)
        rel_err = 100.0 * abs(cal["mm_per_px"] - true_mm_per_px) / true_mm_per_px
        self.assertLess(rel_err, 1.0)

        # High-resolution image (1024x1024, 128px marker) mapped to 512x512 mask -> 64px equivalent
        hires = stamp_synthetic_aruco_marker(_make_textured_steel_bgr(1024, 1024, seed=9), marker_px=128, marker_id=2)
        mask_512 = np.zeros((512, 512), dtype=np.uint8)
        mask_512[50:100, 50:100] = 2
        rep_hires = quantify_corrosion_mask(mask_512, self.cfg, image_bgr=hires, marker_size_mm=25.0)
        self.assertEqual(rep_hires["calibration_source"], "aruco_fiducial")
        expected_512_scale = 25.0 / 64.0
        self.assertLess(abs(rep_hires["mm_per_px"] - expected_512_scale) / expected_512_scale, 0.01)

    def test_true_edge_spacing_and_lta_interaction_grouping(self) -> None:
        """Exact contour edge-to-edge Euclidean distance & Union-Find Combined LTA Envelopes."""
        mask = np.zeros((512, 512), dtype=np.uint8)
        # Rect A: x in [50..99] (w=50), y in [100..139] (h=40) -> 2000 px
        mask[100:140, 50:100] = 2
        # Rect B: x in [115..164] (w=50), y in [100..139] (h=40) -> 2000 px
        # Exact boundary pixel distance from x=99 to x=115 is 16.0 px (~6.19 mm <= 25.4 mm -> INTERACTING)
        mask[100:140, 115:165] = 2
        # Rect C: x in [360..409] (w=50), y in [350..389] (h=40) -> 2000 px (far isolated -> NON-INTERACTING)
        mask[350:390, 360:410] = 1

        report = quantify_corrosion_mask(mask, self.cfg)
        mm_per_px = float(self.cfg["quantification"]["pipe_od_mm"]) / (
            float(self.cfg["quantification"]["assumed_pipe_span_fraction"]) * 512.0
        )

        expected_edge_mm = round(16.0 * mm_per_px, 2)
        self.assertAlmostEqual(report["min_edge_spacing_mm"], expected_edge_mm, places=2)
        # True edge spacing (16 px) must be strictly smaller than centroid spacing (65 px)
        self.assertLess(report["min_edge_spacing_mm"], report["min_cluster_spacing_mm"])

        self.assertEqual(report["num_interacting_pairs"], 1)
        self.assertEqual(report["num_lta_groups"], 2)
        self.assertEqual(report["lta_interaction"]["num_merged_lta_groups"], 1)

        env = report["largest_lta_envelope_mm"]
        self.assertTrue(env["is_merged"])
        self.assertEqual(env["num_members"], 2)
        self.assertEqual(env["bbox_px"], [50, 100, 115, 40])
        self.assertAlmostEqual(env["combined_s_mm"], round(115 * mm_per_px, 2), places=2)
        self.assertAlmostEqual(env["combined_c_mm"], round(40 * mm_per_px, 2), places=2)
        self.assertAlmostEqual(env["combined_area_mm2"], round(4000 * (mm_per_px ** 2), 2), places=1)

        # Diagonal separation exactness + transitive Union-Find chaining (A-B-C)
        chain_mask = np.zeros((512, 512), dtype=np.uint8)
        chain_mask[50:80, 50:80] = 2      # x: 50..79, y: 50..79
        # Diagonal offset dx = 88 - 79 = 9 px, dy = 91 - 79 = 12 px -> exact hypot(9, 12) = 15.0 px!
        chain_mask[91:121, 88:118] = 2    # x: 88..117, y: 91..120
        # Third rect 50 px to the right of Rect 2 (x: 167..196 -> edge dist = 50 px = 19.34 mm <= 25.4 mm)
        # Distance from Rect 1 to Rect 3 is ~88 px = 34.0 mm (> 25.4 mm and > 0.5*L), so ONLY transitive via Rect 2!
        chain_mask[91:121, 167:197] = 2

        chain_rep = quantify_corrosion_mask(chain_mask, self.cfg)
        self.assertAlmostEqual(chain_rep["min_edge_spacing_mm"], round(15.0 * mm_per_px, 2), places=2)
        self.assertEqual(chain_rep["num_interacting_pairs"], 2)
        self.assertEqual(chain_rep["num_lta_groups"], 1)
        self.assertEqual(chain_rep["largest_lta_envelope_mm"]["num_members"], 3)
        self.assertEqual(chain_rep["largest_lta_envelope_mm"]["bbox_px"], [50, 50, 147, 71])

    def test_metallic_roi_sensitivity_adjustment(self) -> None:
        """Sky / overexposed upper background is excluded from ROI while 100% of corrosion is retained."""
        img = _make_textured_steel_bgr(512, 512, seed=21)
        # Top 40% clear blue sky (B=235, G=165, R=80 -> smooth, bright blue, top-border connected)
        img[:205, :] = [235, 165, 80]

        mask = np.zeros((512, 512), dtype=np.uint8)
        # Active corrosion in steel region (~12% of full frame, ~20% of steel ROI)
        mask[260:420, 120:316] = 2
        # Also add a small predicted corrosion patch inside the top region to verify 100% retention
        mask[30:50, 30:50] = 1

        roi = estimate_metallic_roi_mask(img, pred_mask=mask)
        self.assertTrue(np.all(roi[mask > 0]), "ROI must retain 100% of predicted corrosion pixels!")

        rep = quantify_corrosion_mask(mask, self.cfg, image_bgr=img)
        self.assertTrue(rep["roi_estimated"])
        self.assertGreater(rep["roi_coverage_fraction"], 0.55)
        self.assertLess(rep["roi_coverage_fraction"], 0.65)
        self.assertGreater(rep["pct_total_corroded_roi_adjusted"], rep["pct_total_corroded"])
        self.assertLessEqual(rep["sspc_vis2_grade_roi_adjusted"], rep["sspc_vis2_grade"])

    def test_end_to_end_inspection_sheet_rendering(self) -> None:
        """Render crisp 300 DPI API 570 / API 579-1 screening sheet to /tmp/test_sheet.png."""
        img = _make_textured_steel_bgr(512, 512, seed=55)
        # Add realistic upper sky band + rust-colored defect patches
        img[:90, :] = [230, 175, 95]
        mask = np.zeros((512, 512), dtype=np.uint8)
        mask[160:260, 70:180] = 2
        mask[180:250, 196:275] = 2   # Interacting with first cluster (16 px edge gap)
        mask[250:290, 90:240] = 1    # Surrounding coating degradation
        mask[330:380, 70:140] = 1    # Secondary zone

        # Tint corroded pixels realistically in input image
        img[mask == 2] = [38, 62, 138]
        img[mask == 1] = [60, 125, 165]

        # Stamp synthetic ArUco marker for live fiducial calibration
        img_cal = stamp_synthetic_aruco_marker(img, marker_px=64, marker_id=7)
        quant_rep = quantify_corrosion_mask(mask, self.cfg, image_bgr=img_cal, marker_size_mm=25.0)

        # Synthetic pixel-wise epistemic uncertainty elevated along defect boundaries
        edges = cv2.Canny((mask > 0).astype(np.uint8) * 255, 50, 150)
        unc_map = cv2.GaussianBlur(edges.astype(np.float32) / 255.0, (15, 15), 4.0)
        unc_map = np.clip(unc_map * 1.4 + 0.03, 0.0, 1.0)

        lighting_diag = {
            "status": "PASS",
            "mean_luminance": 132.4,
            "glare_pct": 1.1,
            "asme_compliant": True,
        }

        out_png = Path("/tmp/test_sheet.png")
        saved = generate_api570_inspection_sheet(
            image_bgr=img_cal,
            pred_mask=mask,
            quant_report=quant_rep,
            uncertainty_map=unc_map,
            lighting_diag=lighting_diag,
            out_path=out_png,
            sample_id="PIPE-NPS6-DEMO-01",
            model_name="CorrFusion-Net",
        )

        self.assertEqual(saved, out_png)
        self.assertTrue(out_png.exists())
        self.assertGreater(out_png.stat().st_size, 100_000)

        with Image.open(out_png) as pil_im:
            w, h = pil_im.size
            self.assertGreaterEqual(w, 4000)  # 14.4 in * 300 DPI = 4320 px
            self.assertGreaterEqual(h, 2500)  # 9.4 in * 300 DPI = 2820 px

        # Verify graceful handling with None uncertainty/lighting, zero-defect pipe, and
        # numeric-only lighting_diag schema (matching src.uncertainty.compute_lighting_diagnostics)
        with tempfile.TemporaryDirectory() as tmpdir:
            intact_mask = np.zeros((512, 512), dtype=np.uint8)
            intact_rep = quantify_corrosion_mask(intact_mask, self.cfg)
            fallback_path = Path(tmpdir) / "intact_sheet.png"
            generate_api570_inspection_sheet(
                image_bgr=_make_textured_steel_bgr(512, 512, seed=99),
                pred_mask=intact_mask,
                quant_report=intact_rep,
                uncertainty_map=None,
                lighting_diag=None,
                out_path=fallback_path,
                sample_id="PIPE-INTACT-00",
                model_name="CorrFusion-Net",
            )
            self.assertTrue(fallback_path.exists())
            self.assertGreater(fallback_path.stat().st_size, 50_000)

            numeric_diag_path = Path(tmpdir) / "numeric_diag_sheet.png"
            generate_api570_inspection_sheet(
                image_bgr=img_cal,
                pred_mask=mask,
                quant_report=quant_rep,
                uncertainty_map=unc_map,
                lighting_diag={
                    "glare_fraction": 0.08,
                    "shadow_fraction": 0.30,
                    "mean_lightness": 92.5,
                    "std_lightness": 38.0,
                },
                out_path=numeric_diag_path,
                sample_id="PIPE-CAUTION-02",
                model_name="CorrFusion-Net",
            )
            self.assertTrue(numeric_diag_path.exists())
            self.assertGreater(numeric_diag_path.stat().st_size, 100_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
