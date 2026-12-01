"""End-to-end Hybrid Pipeline (OpenCV preprocessing + ResNet34 U-Net + morphology) and DL-Only wrapper."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_fill_holes
import yaml

from src.preprocess import compute_confusion_matrix, metrics_from_confusion_matrix, preprocess_image
from src.train_segmentation import build_model, normalize_rgb, select_device


def morphological_postprocess(
    mask: np.ndarray,
    min_area_px: int = 16,
    close_kernel_size: int = 3,
) -> np.ndarray:
    """Clean small false-positive specks and close tiny gaps while preserving Active > Degradation priority."""
    out = np.zeros_like(mask, dtype=np.uint8)

    for cls_id in (1, 2):
        bin_cls = (mask == cls_id).astype(np.uint8)
        if close_kernel_size > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel_size, close_kernel_size))
            bin_cls = cv2.morphologyEx(bin_cls, cv2.MORPH_CLOSE, kernel)

        # Fill isolated interior pinholes only within closed regions
        bin_cls = binary_fill_holes(bin_cls > 0).astype(np.uint8)

        if min_area_px > 0:
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_cls, connectivity=8)
            cleaned = np.zeros_like(bin_cls)
            for lbl in range(1, num_labels):
                if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area_px:
                    cleaned[labels == lbl] = 1
            bin_cls = cleaned

        out[bin_cls > 0] = cls_id

    return out


class DLOnlyPipeline:
    """Deep Learning Only inference pipeline (raw RGB -> ResNet34 U-Net)."""

    def __init__(
        self,
        checkpoint_path: Path,
        cfg: dict[str, Any],
        device: torch.device | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = device or select_device()
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.model = build_model(cfg, encoder_weights=None)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.image_size = int(cfg["image_size"])

    @torch.no_grad()
    def predict(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (3-class mask, class probabilities (3, H, W))."""
        h, w = image_bgr.shape[:2]
        if (h, w) != (self.image_size, self.image_size):
            img_resized = cv2.resize(image_bgr, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        else:
            img_resized = image_bgr

        rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        tensor = normalize_rgb(rgb).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = torch.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()
        mask = np.argmax(probs, axis=0).astype(np.uint8)
        return mask, probs


class HybridCorrosionPipeline:
    """End-to-end Hybrid Pipeline: OpenCV Glare+CLAHE -> ResNet34 U-Net -> Morphology."""

    def __init__(
        self,
        checkpoint_path: Path,
        cfg: dict[str, Any],
        min_area_px: int = 16,
        close_kernel_size: int = 3,
        device: torch.device | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = device or select_device()
        self.min_area_px = int(min_area_px)
        self.close_kernel_size = int(close_kernel_size)
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.model = build_model(cfg, encoder_weights=None)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.image_size = int(cfg["image_size"])

    @torch.no_grad()
    def predict(
        self,
        image_bgr: np.ndarray,
        apply_postprocess: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (final mask, class probabilities (3, H, W), preprocessed BGR image)."""
        h, w = image_bgr.shape[:2]
        if (h, w) != (self.image_size, self.image_size):
            img_resized = cv2.resize(image_bgr, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        else:
            img_resized = image_bgr

        pre_bgr = preprocess_image(img_resized, self.cfg)
        pre_rgb = cv2.cvtColor(pre_bgr, cv2.COLOR_BGR2RGB)
        tensor = normalize_rgb(pre_rgb).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = torch.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()
        raw_mask = np.argmax(probs, axis=0).astype(np.uint8)

        if apply_postprocess:
            final_mask = morphological_postprocess(
                raw_mask,
                min_area_px=self.min_area_px,
                close_kernel_size=self.close_kernel_size,
            )
        else:
            final_mask = raw_mask
        return final_mask, probs, pre_bgr


def tune_postprocessing_on_val(
    checkpoint_path: Path,
    cfg: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    """Select morphological post-processing parameters strictly on validation split."""
    splits = json.loads(Path(cfg["dataset"]["splits_path"]).read_text(encoding="utf-8"))
    val_records = splits["splits"]["val"]
    class_names = [cfg["classes"][i]["name"] for i in range(3)]

    pipeline = HybridCorrosionPipeline(checkpoint_path, cfg, min_area_px=0, close_kernel_size=0)
    raw_preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    # Use precomputed preprocessed images for fast exact validation sweep
    for rec in val_records:
        pre_bgr = cv2.imread(rec["preprocessed"], cv2.IMREAD_COLOR)
        pre_rgb = cv2.cvtColor(pre_bgr, cv2.COLOR_BGR2RGB)
        tensor = normalize_rgb(pre_rgb).unsqueeze(0).to(pipeline.device)
        with torch.no_grad():
            logits = pipeline.model(tensor)
            raw_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        raw_preds.append(raw_mask)
        targets.append(np.array(Image.open(rec["mask"]), dtype=np.uint8))

    best_miou = -1.0
    best_params: dict[str, int] = {"min_area_px": 0, "close_kernel_size": 0}
    grid_results: list[dict[str, Any]] = []

    for min_area in (0, 16, 32, 64):
        for k_size in (0, 3, 5):
            if min_area == 0 and k_size == 0:
                pp_preds = raw_preds
            else:
                pp_preds = [
                    morphological_postprocess(p, min_area_px=min_area, close_kernel_size=k_size)
                    for p in raw_preds
                ]
            cm = compute_confusion_matrix(pp_preds, targets, num_classes=3)
            m = metrics_from_confusion_matrix(cm, class_names)
            miou = float(m["miou"])
            grid_results.append(
                {
                    "min_area_px": min_area,
                    "close_kernel_size": k_size,
                    "val_miou": round(miou, 6),
                    "val_macro_dice": round(float(m["macro_dice"]), 6),
                }
            )
            if miou > best_miou:
                best_miou = miou
                best_params = {"min_area_px": min_area, "close_kernel_size": k_size}

    payload = {
        "tuned_on": "val_split_only",
        "num_val_images": len(val_records),
        "best_params": best_params,
        "best_val_miou": round(best_miou, 6),
        "grid_results": grid_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[postproc-val] Best params: {best_params} (val mIoU={best_miou:.4f}) -> {out_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune Hybrid Pipeline post-processing on validation split.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--tune-val", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.tune_val:
        tune_postprocessing_on_val(
            Path("outputs/checkpoints/unet_resnet34_hybrid.pt"),
            cfg,
            Path("outputs/checkpoints/hybrid_postproc_params.json"),
        )


if __name__ == "__main__":
    main()
