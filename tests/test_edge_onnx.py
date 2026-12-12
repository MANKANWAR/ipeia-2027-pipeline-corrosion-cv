"""Unit tests for offline edge ONNX export, quantization, parity, and CPU benchmarking.

Tests strictly on CPU using `/tmp/test_onnx` for all temporary artifacts and cleans up
completely upon completion. Covers:
  - 3-channel CNN (`mobilenetv2_unet`)
  - 3-channel Vision Transformer (`mit_b1_segformer`)
  - 6-channel Physics-Informed Transformer (`corrfusion_former`)
  - FP32 single-file export, FP16 weight compression, dynamic INT8 quantization
  - Numerical logit parity (< 1e-3), dynamic batch shape, CSV/JSON/300 DPI Figure 9 output
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import unittest

import cv2
import numpy as np
from PIL import Image
import torch
import yaml

from src.export_edge_onnx import (
    MODEL_SPEC_MAP,
    build_input_tensor_from_bgr,
    compute_onnx_size_mb,
    create_ort_cpu_session,
    export_model_to_onnx,
    load_checkpoint_model,
    run_edge_benchmark,
    verify_logit_parity,
)
from src.train_models_v2 import build_physics_6ch_tensor
from src.train_segmentation import normalize_rgb


ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs" / "default.yaml"
TEST_ONNX_DIR = Path("/tmp/test_onnx")
EXPECTED_MODELS = {
    "mobilenetv2_unet",
    "mit_b1_segformer",
    "resnet34_deeplabv3plus",
    "dl_only",
    "corrfusion_net",
    "corrfusion_former",
}


class TestEdgeOnnxExport(unittest.TestCase):
    cfg: dict
    sample_bgrs: list[np.ndarray]

    @classmethod
    def setUpClass(cls) -> None:
        if TEST_ONNX_DIR.exists():
            shutil.rmtree(TEST_ONNX_DIR)
        TEST_ONNX_DIR.mkdir(parents=True, exist_ok=True)

        cls.cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
        splits = json.loads((ROOT / cls.cfg["dataset"]["splits_path"]).read_text(encoding="utf-8"))
        test_records = splits["splits"]["test"][:2]

        cls.sample_bgrs = []
        for rec in test_records:
            img_path = ROOT / rec["image"]
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Failed to read test image: {img_path}")
            cls.sample_bgrs.append(bgr)

    @classmethod
    def tearDownClass(cls) -> None:
        if TEST_ONNX_DIR.exists():
            shutil.rmtree(TEST_ONNX_DIR)

    def test_01_registry_and_input_tensor_parity(self) -> None:
        """All 6 target architectures are registered and 3-ch / 6-ch input extraction matches train_models_v2."""
        self.assertEqual(set(MODEL_SPEC_MAP.keys()), EXPECTED_MODELS)
        self.assertEqual(MODEL_SPEC_MAP["dl_only"].checkpoint_relpath, "outputs/checkpoints/unet_resnet34_dl_only.pt")
        self.assertEqual(MODEL_SPEC_MAP["corrfusion_net"].in_channels, 6)
        self.assertEqual(MODEL_SPEC_MAP["corrfusion_former"].in_channels, 6)

        bgr = self.sample_bgrs[0]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        t3 = build_input_tensor_from_bgr(bgr, self.cfg, use_physics_6ch=False)
        t3_ref = normalize_rgb(rgb)
        self.assertEqual(tuple(t3.shape), (3, 512, 512))
        self.assertEqual(t3.dtype, torch.float32)
        self.assertAlmostEqual(float(torch.max(torch.abs(t3 - t3_ref)).item()), 0.0, places=7)

        t6 = build_input_tensor_from_bgr(bgr, self.cfg, use_physics_6ch=True)
        t6_ref = build_physics_6ch_tensor(rgb, cfg=self.cfg)
        self.assertEqual(tuple(t6.shape), (6, 512, 512))
        self.assertEqual(t6.dtype, torch.float32)
        self.assertAlmostEqual(float(torch.max(torch.abs(t6 - t6_ref)).item()), 0.0, places=7)

    def _assert_model_export_and_parity(self, key: str, expected_channels: int) -> None:
        out_dir = TEST_ONNX_DIR / key
        ckpt_path = ROOT / MODEL_SPEC_MAP[key].checkpoint_relpath
        self.assertTrue(ckpt_path.exists(), f"Expected trained checkpoint at {ckpt_path}")

        export_info = export_model_to_onnx(
            key=key,
            checkpoint_path=ckpt_path,
            output_dir=out_dir,
            image_size=int(self.cfg["image_size"]),
            opset_version=18,
            export_fp16=True,
            export_int8=True,
            num_threads=4,
        )

        self.assertEqual(export_info["in_channels"], expected_channels)
        self.assertEqual(export_info["fp32"]["status"], "ok")
        self.assertEqual(export_info["fp16"]["status"], "ok")
        self.assertEqual(export_info["int8"]["status"], "ok")

        fp32_path = Path(export_info["fp32"]["path"])
        fp16_path = Path(export_info["fp16"]["path"])
        int8_path = Path(export_info["int8"]["path"])
        self.assertTrue(fp32_path.exists())
        self.assertTrue(fp16_path.exists())
        self.assertTrue(int8_path.exists())

        # Verify self-contained single-file FP32 export and expected compact compression ratios
        self.assertEqual(list(out_dir.glob("*.data*")), [])
        fp32_mb = compute_onnx_size_mb(fp32_path)
        fp16_mb = compute_onnx_size_mb(fp16_path)
        int8_mb = compute_onnx_size_mb(int8_path)
        self.assertGreater(fp32_mb, 10.0)
        self.assertLess(fp16_mb, fp32_mb * 0.60)
        self.assertLess(int8_mb, fp32_mb * 0.45)

        # Verify numerical logit parity (< 1e-3) on real held-out corrosion images
        model, _, _, use_physics_6ch = load_checkpoint_model(key, checkpoint_path=ckpt_path)
        sample_tensors = [
            build_input_tensor_from_bgr(bgr, self.cfg, use_physics_6ch=use_physics_6ch).unsqueeze(0)
            for bgr in self.sample_bgrs
        ]

        fp32_sess = create_ort_cpu_session(fp32_path, num_threads=4)
        self.assertEqual(fp32_sess.get_providers()[0], "CPUExecutionProvider")
        parity = verify_logit_parity(model, fp32_sess, sample_tensors, num_threads=4)
        self.assertLess(parity["max_abs_logit_diff"], 1e-3)
        self.assertLess(parity["mean_abs_logit_diff"], 1e-4)
        self.assertGreaterEqual(parity["mask_agreement_pct"], 99.9)

        # Verify dynamic batch axis (B=2) runs cleanly on CPU
        batch2 = np.concatenate([t.numpy() for t in sample_tensors], axis=0)
        out_b2 = fp32_sess.run(["logits"], {"input": np.ascontiguousarray(batch2, dtype=np.float32)})[0]
        self.assertEqual(tuple(out_b2.shape), (2, 3, 512, 512))
        self.assertTrue(np.all(np.isfinite(out_b2)))

        # Verify compact FP16 & INT8 sessions execute cleanly in ONNX Runtime CPU
        x1_np = np.ascontiguousarray(sample_tensors[0].numpy(), dtype=np.float32)
        for compact_path in (fp16_path, int8_path):
            sess = create_ort_cpu_session(compact_path, num_threads=4)
            y = np.asarray(sess.run(["logits"], {"input": x1_np})[0])
            self.assertEqual(tuple(y.shape), (1, 3, 512, 512))
            self.assertTrue(np.all(np.isfinite(y)))

    def test_02_mobilenetv2_unet_3ch_export_and_parity(self) -> None:
        """3-channel CNN (`mobilenetv2_unet`) exports cleanly and passes < 1e-3 CPU logit parity."""
        self._assert_model_export_and_parity("mobilenetv2_unet", expected_channels=3)

    def test_03_mit_b1_segformer_transformer_export_and_parity(self) -> None:
        """Vision Transformer (`mit_b1_segformer`) exports cleanly (LayerNorm/Attention) with < 1e-3 parity."""
        self._assert_model_export_and_parity("mit_b1_segformer", expected_channels=3)

    def test_04_corrfusion_former_6ch_export_and_parity(self) -> None:
        """6-channel Physics-Informed Transformer (`corrfusion_former`) exports cleanly with < 1e-3 parity."""
        self._assert_model_export_and_parity("corrfusion_former", expected_channels=6)

    def test_05_end_to_end_benchmark_outputs_and_fig9(self) -> None:
        """End-to-end CPU benchmark emits valid JSON, CSV, and 300 DPI Figure 9 inside `/tmp/test_onnx`."""
        bench_dir = TEST_ONNX_DIR / "bench_e2e"
        csv_path = TEST_ONNX_DIR / "edge_deployment_benchmark.csv"
        fig_path = TEST_ONNX_DIR / "fig9_edge_onnx_deployment.png"

        payload = run_edge_benchmark(
            cfg=self.cfg,
            model_keys=["mobilenetv2_unet", "mit_b1_segformer"],
            output_dir=bench_dir,
            csv_path=csv_path,
            fig_path=fig_path,
            opset_version=18,
            latency_samples=2,
            warmup_runs=1,
            num_threads=4,
            export_fp16=True,
            export_int8=True,
            max_eval_images=2,
        )

        json_path = bench_dir / "edge_benchmark.json"
        self.assertTrue(json_path.exists())
        self.assertTrue(csv_path.exists())
        self.assertTrue(fig_path.exists())

        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["summary"]["num_models_benchmarked"], 2)
        self.assertTrue(loaded["summary"]["all_fp32_miou_parity_pass_lt_1e3"])
        self.assertEqual(set(loaded["models"].keys()), {"mobilenetv2_unet", "mit_b1_segformer"})

        for key in ("mobilenetv2_unet", "mit_b1_segformer"):
            m = loaded["models"][key]
            self.assertLess(m["accuracy_and_parity"]["onnx_fp32"]["max_abs_logit_diff"], 1e-3)
            self.assertLess(m["accuracy_and_parity"]["onnx_fp32"]["miou_abs_diff_vs_torch"], 0.001)
            self.assertGreater(m["latency"]["pytorch_cpu"]["mean_ms"], 0.0)
            self.assertGreater(m["latency"]["onnx_fp32_cpu"]["mean_ms"], 0.0)
            self.assertGreater(m["latency"]["onnx_fp32_cpu"]["fps"], 0.0)

        # Verify CSV schema and row count
        with csv_path.open("r", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(len(rows), 3)  # header + 2 models
        self.assertIn("ONNX_FP32_CPU_ms", rows[0])
        self.assertIn("Speedup_FP32_vs_PT", rows[0])
        self.assertIn("FP32_mIoU_Abs_Diff", rows[0])

        # Verify 300 DPI PNG renders cleanly with expected publication resolution
        with Image.open(fig_path) as img:
            w, h = img.size
            self.assertGreaterEqual(w, 4000)
            self.assertGreaterEqual(h, 1500)

        self.assertEqual(payload["metadata"]["ort_execution_provider"], "CPUExecutionProvider")


if __name__ == "__main__":
    unittest.main(verbosity=2)
