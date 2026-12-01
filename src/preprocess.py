"""Classical OpenCV preprocessing, dataset preparation, and HSV/CIELAB baseline.

Implements:
1. Specular glare detection and Telea FMM inpainting.
2. Luminance-only CLAHE in CIELAB space + bilateral denoising.
3. Exact RGB-to-3-class mask remapping (0=Intact, 1=Coating Degradation, 2=Active Corrosion).
4. Deterministic 70/15/15 stratified train/val/test splitting.
5. Train-only grid calibration and test evaluation of the Classical CV Baseline.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import yaml
from PIL import Image
from sklearn.model_selection import train_test_split


# Verified mapping from 512x512 RGB mask tuples to 3-class engineering taxonomy:
#   (0, 0, 0)     -> 0: Intact Coating / Background
#   (128, 0, 0)   -> 1: Coating Degradation (2_Fair_Steel_Corrosion)
#   (0, 128, 0)   -> 2: Active Surface Corrosion (3_Poor_Steel_Corrosion)
#   (128, 128, 0) -> 2: Active Surface Corrosion (4_Severe_Steel_Corrosion)
RGB_TO_ORIG_CLASS = {
    (0, 0, 0): 0,
    (128, 0, 0): 1,
    (0, 128, 0): 2,
    (128, 128, 0): 3,
}
ORIG_TO_3CLASS = {0: 0, 1: 1, 2: 2, 3: 2}


def suppress_specular_glare(
    image_bgr: np.ndarray,
    v_min: int = 235,
    s_max: int = 35,
    inpaint_radius: int = 3,
    max_region_fraction: float = 0.12,
) -> np.ndarray:
    """Detect localized specular highlights in HSV space and inpaint via Telea FMM."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    raw_mask = ((hsv[:, :, 2] >= v_min) & (hsv[:, :, 1] <= s_max)).astype(np.uint8)
    if raw_mask.sum() == 0:
        return image_bgr.copy()

    h, w = raw_mask.shape
    max_area = int(max_region_fraction * h * w)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask, connectivity=8)

    filtered_mask = np.zeros_like(raw_mask)
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if 4 <= area <= max_area:
            filtered_mask[labels == lbl] = 255

    if filtered_mask.sum() == 0:
        return image_bgr.copy()

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    filtered_mask = cv2.dilate(filtered_mask, kernel, iterations=1)
    return cv2.inpaint(image_bgr, filtered_mask, float(inpaint_radius), cv2.INPAINT_TELEA)


def apply_clahe_lab(
    image_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    bilateral_d: int = 5,
    sigma_color: float = 35.0,
    sigma_space: float = 35.0,
) -> np.ndarray:
    """Normalize local illumination via CLAHE strictly on CIELAB L* channel."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid_size))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge([l_eq, a_ch, b_ch])
    bgr_eq = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    if bilateral_d > 0:
        bgr_eq = cv2.bilateralFilter(bgr_eq, d=int(bilateral_d), sigmaColor=float(sigma_color), sigmaSpace=float(sigma_space))
    return bgr_eq


def preprocess_image(image_bgr: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Run full classical OpenCV preprocessing (glare suppression + L*-CLAHE)."""
    glare_cfg = cfg["preprocessing"]["glare"]
    clahe_cfg = cfg["preprocessing"]["clahe"]
    bilat_cfg = cfg["preprocessing"]["bilateral"]

    deglared = suppress_specular_glare(
        image_bgr,
        v_min=int(glare_cfg["v_min"]),
        s_max=int(glare_cfg["s_max"]),
        inpaint_radius=int(glare_cfg["inpaint_radius"]),
        max_region_fraction=float(glare_cfg.get("max_region_fraction", 0.12)),
    )
    normalized = apply_clahe_lab(
        deglared,
        clip_limit=float(clahe_cfg["clip_limit"]),
        tile_grid_size=tuple(int(x) for x in clahe_cfg["tile_grid_size"]),
        bilateral_d=int(bilat_cfg["d"]),
        sigma_color=float(bilat_cfg["sigma_color"]),
        sigma_space=float(bilat_cfg["sigma_space"]),
    )
    return normalized


def threshold_hsv_lab(
    hsv: np.ndarray,
    lab: np.ndarray,
    params: dict[str, int],
    morph_kernel_size: int = 5,
) -> np.ndarray:
    """Classify pixels into 3 classes from precomputed HSV and CIELAB arrays."""
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    a_ch, b_ch = lab[:, :, 1], lab[:, :, 2]

    hue_max = int(params["hue_max"])
    hsv_s_min = int(params["hsv_s_min"])
    active_a_min = int(params["active_a_min"])
    active_v_max = int(params["active_v_max"])
    degrad_a_min = int(params["degrad_a_min"])
    degrad_b_min = int(params["degrad_b_min"])

    rust_hue_active = (h_ch <= hue_max) | (h_ch >= 168)
    rust_hue_degrad = (h_ch <= hue_max + 4) | (h_ch >= 165)

    active_raw = (
        (a_ch >= active_a_min)
        & (b_ch >= max(124, degrad_b_min - 4))
        & (s_ch >= hsv_s_min)
        & (v_ch <= active_v_max)
        & rust_hue_active
    ).astype(np.uint8)

    degrad_raw = (
        (a_ch >= degrad_a_min)
        & (b_ch >= degrad_b_min)
        & (s_ch >= max(20, hsv_s_min - 15))
        & rust_hue_degrad
    ).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size))
    active_clean = cv2.morphologyEx(active_raw, cv2.MORPH_OPEN, kernel)
    active_clean = cv2.morphologyEx(active_clean, cv2.MORPH_CLOSE, kernel)

    degrad_clean = cv2.morphologyEx(degrad_raw, cv2.MORPH_OPEN, kernel)
    degrad_clean = cv2.morphologyEx(degrad_clean, cv2.MORPH_CLOSE, kernel)

    pred = np.zeros(h_ch.shape, dtype=np.uint8)
    pred[degrad_clean > 0] = 1
    pred[active_clean > 0] = 2
    return pred


def classical_cv_predict(
    image_bgr: np.ndarray,
    params: dict[str, int],
    cfg: dict[str, Any] | None = None,
    apply_preprocessing: bool = True,
    morph_kernel_size: int = 5,
) -> np.ndarray:
    """Predict 3-class segmentation mask using Classical CV (HSV/CIELAB thresholding)."""
    img = preprocess_image(image_bgr, cfg) if (apply_preprocessing and cfg is not None) else image_bgr
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    return threshold_hsv_lab(hsv, lab, params, morph_kernel_size=morph_kernel_size)


def decode_raw_mask_to_3class(rgb_mask: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    """Decode raw Virginia Tech RGB mask to {0, 1, 2} and count original 4 classes."""
    if rgb_mask.ndim != 3 or rgb_mask.shape[2] != 3:
        raise ValueError(f"Expected RGB mask shape (H, W, 3), got {rgb_mask.shape}")

    r = rgb_mask[:, :, 0]
    g = rgb_mask[:, :, 1]
    b = rgb_mask[:, :, 2]

    orig_mask = np.full(rgb_mask.shape[:2], 255, dtype=np.uint8)
    orig_mask[(r == 0) & (g == 0) & (b == 0)] = 0
    orig_mask[(r == 128) & (g == 0) & (b == 0)] = 1
    orig_mask[(r == 0) & (g == 128) & (b == 0)] = 2
    orig_mask[(r == 128) & (g == 128) & (b == 0)] = 3

    if np.any(orig_mask == 255):
        unknown = np.unique(rgb_mask[orig_mask == 255].reshape(-1, 3), axis=0)
        raise ValueError(f"Unexpected RGB values in mask: {unknown.tolist()}")

    orig_counts = {c: int(np.sum(orig_mask == c)) for c in range(4)}

    mask_3c = np.zeros_like(orig_mask, dtype=np.uint8)
    mask_3c[orig_mask == 1] = 1
    mask_3c[(orig_mask == 2) | (orig_mask == 3)] = 2
    return mask_3c, orig_counts


def compute_confusion_matrix(
    preds: list[np.ndarray], targets: list[np.ndarray], num_classes: int = 3
) -> np.ndarray:
    """Accumulate pixel-level confusion matrix (rows=target, cols=pred)."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for pred, tgt in zip(preds, targets):
        p = pred.ravel()
        t = tgt.ravel()
        idx = t * num_classes + p
        cm += np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    return cm


def metrics_from_confusion_matrix(cm: np.ndarray, class_names: list[str]) -> dict[str, Any]:
    """Compute mIoU, Dice/F1, precision, recall, pixel accuracy, and binary screening metrics."""
    num_classes = cm.shape[0]
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    total = float(cm.sum())

    iou = np.divide(tp, tp + fp + fn, out=np.zeros_like(tp), where=(tp + fp + fn) > 0)
    dice = np.divide(2.0 * tp, 2.0 * tp + fp + fn, out=np.zeros_like(tp), where=(2.0 * tp + fp + fn) > 0)
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)

    per_class = {}
    for i in range(num_classes):
        per_class[class_names[i]] = {
            "iou": float(iou[i]),
            "dice": float(dice[i]),
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "support_pixels": int(cm[i, :].sum()),
        }

    # Binary Any-Corrosion (classes 1+2 vs class 0)
    bin_tp = float(cm[1:, 1:].sum())
    bin_fp = float(cm[0, 1:].sum())
    bin_fn = float(cm[1:, 0].sum())
    bin_iou = bin_tp / (bin_tp + bin_fp + bin_fn) if (bin_tp + bin_fp + bin_fn) > 0 else 0.0
    bin_dice = (2.0 * bin_tp) / (2.0 * bin_tp + bin_fp + bin_fn) if (2.0 * bin_tp + bin_fp + bin_fn) > 0 else 0.0
    bin_prec = bin_tp / (bin_tp + bin_fp) if (bin_tp + bin_fp) > 0 else 0.0
    bin_rec = bin_tp / (bin_tp + bin_fn) if (bin_tp + bin_fn) > 0 else 0.0

    return {
        "miou": float(np.mean(iou)),
        "macro_dice": float(np.mean(dice)),
        "macro_precision": float(np.mean(prec)),
        "macro_recall": float(np.mean(rec)),
        "pixel_accuracy": float(tp.sum() / total) if total > 0 else 0.0,
        "binary_corrosion": {
            "iou": float(bin_iou),
            "dice": float(bin_dice),
            "precision": float(bin_prec),
            "recall": float(bin_rec),
        },
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def build_processed_dataset_and_splits(cfg: dict[str, Any]) -> dict[str, Any]:
    """Process all 440 images/masks and build deterministic 70/15/15 stratified splits."""
    raw_base = Path(cfg["dataset"]["raw_dir"]) / "extracted" / "Corrosion Condition State Classification" / "512x512"
    if not raw_base.exists():
        raise FileNotFoundError(f"Expected extracted 512x512 dataset at {raw_base}")

    proc_dir = Path(cfg["dataset"]["processed_dir"])
    img_out_dir = proc_dir / "images"
    pre_out_dir = proc_dir / "preprocessed"
    msk_out_dir = proc_dir / "masks"
    for d in (img_out_dir, pre_out_dir, msk_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    target_size = int(cfg["image_size"])
    seed = int(cfg["seed"])

    records: list[dict[str, Any]] = []
    orig_class_totals = {0: 0, 1: 0, 2: 0, 3: 0}
    remap_class_totals = {0: 0, 1: 0, 2: 0}

    for source_split in ["Train", "Test"]:
        img_dir = raw_base / source_split / "images_512"
        msk_dir = raw_base / source_split / "mask_512"
        img_files = sorted(
            [p for p in img_dir.iterdir() if p.is_file() and not p.name.startswith(".")],
            key=lambda p: (int(p.stem) if p.stem.isdigit() else p.stem),
        )
        for img_path in img_files:
            msk_path = msk_dir / f"{img_path.stem}.png"
            if not msk_path.exists():
                raise FileNotFoundError(f"Missing mask for {img_path}")

            prefix = "vt_train" if source_split == "Train" else "vt_test"
            stem_id = f"{int(img_path.stem):03d}" if img_path.stem.isdigit() else img_path.stem
            sample_id = f"{prefix}_{stem_id}"

            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed to read image: {img_path}")
            if bgr.shape[:2] != (target_size, target_size):
                bgr = cv2.resize(bgr, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

            with Image.open(msk_path) as m_pil:
                rgb_mask = np.array(m_pil.convert("RGB"))
            if rgb_mask.shape[:2] != (target_size, target_size):
                rgb_mask = cv2.resize(rgb_mask, (target_size, target_size), interpolation=cv2.INTER_NEAREST)

            mask_3c, orig_counts = decode_raw_mask_to_3class(rgb_mask)
            for k, v in orig_counts.items():
                orig_class_totals[k] += v
            for c in range(3):
                remap_class_totals[c] += int(np.sum(mask_3c == c))

            pre_bgr = preprocess_image(bgr, cfg)

            out_img = img_out_dir / f"{sample_id}.png"
            out_pre = pre_out_dir / f"{sample_id}.png"
            out_msk = msk_out_dir / f"{sample_id}.png"

            cv2.imwrite(str(out_img), bgr)
            cv2.imwrite(str(out_pre), pre_bgr)
            Image.fromarray(mask_3c, mode="L").save(out_msk)

            total_px = float(mask_3c.size)
            pct_degrad = 100.0 * float(np.sum(mask_3c == 1)) / total_px
            pct_active = 100.0 * float(np.sum(mask_3c == 2)) / total_px

            if pct_active >= 0.5:
                strat_label = "2_active"
            elif pct_degrad >= 0.5:
                strat_label = "1_degrad"
            else:
                strat_label = "0_intact"

            records.append(
                {
                    "id": sample_id,
                    "source_split": source_split,
                    "image": str(out_img),
                    "preprocessed": str(out_pre),
                    "mask": str(out_msk),
                    "strat_label": strat_label,
                    "pct_degradation": round(pct_degrad, 4),
                    "pct_active": round(pct_active, 4),
                }
            )

    strat_labels = [r["strat_label"] for r in records]
    train_ratio = float(cfg["splits"]["train"])
    val_ratio = float(cfg["splits"]["val"])
    test_ratio = float(cfg["splits"]["test"])
    val_test_fraction = val_ratio + test_ratio

    train_recs, temp_recs = train_test_split(
        records,
        test_size=val_test_fraction,
        random_state=seed,
        stratify=strat_labels,
    )
    temp_strat = [r["strat_label"] for r in temp_recs]
    test_prop_of_temp = test_ratio / val_test_fraction
    val_recs, test_recs = train_test_split(
        temp_recs,
        test_size=test_prop_of_temp,
        random_state=seed,
        stratify=temp_strat,
    )

    train_ids = {r["id"] for r in train_recs}
    val_ids = {r["id"] for r in val_recs}
    test_ids = {r["id"] for r in test_recs}
    assert len(train_ids & val_ids) == 0
    assert len(train_ids & test_ids) == 0
    assert len(val_ids & test_ids) == 0
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(records)

    total_orig_px = sum(orig_class_totals.values())
    total_remap_px = sum(remap_class_totals.values())

    splits_payload = {
        "seed": seed,
        "image_size": target_size,
        "total_images": len(records),
        "split_counts": {
            "train": len(train_recs),
            "val": len(val_recs),
            "test": len(test_recs),
        },
        "orig_pixel_percentages": {
            "0_good_background": round(100.0 * orig_class_totals[0] / total_orig_px, 4),
            "1_fair": round(100.0 * orig_class_totals[1] / total_orig_px, 4),
            "2_poor": round(100.0 * orig_class_totals[2] / total_orig_px, 4),
            "3_severe": round(100.0 * orig_class_totals[3] / total_orig_px, 4),
        },
        "remapped_pixel_percentages": {
            "0_intact_coating": round(100.0 * remap_class_totals[0] / total_remap_px, 4),
            "1_coating_degradation": round(100.0 * remap_class_totals[1] / total_remap_px, 4),
            "2_active_corrosion": round(100.0 * remap_class_totals[2] / total_remap_px, 4),
        },
        "splits": {
            "train": sorted(train_recs, key=lambda r: r["id"]),
            "val": sorted(val_recs, key=lambda r: r["id"]),
            "test": sorted(test_recs, key=lambda r: r["id"]),
        },
    }

    splits_path = Path(cfg["dataset"]["splits_path"])
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    splits_path.write_text(json.dumps(splits_payload, indent=2), encoding="utf-8")
    print(f"[saved] Processed {len(records)} images -> {splits_path} ({len(train_recs)}/{len(val_recs)}/{len(test_recs)})")
    return splits_payload


def calibrate_classical_thresholds(
    train_records: list[dict[str, Any]], cfg: dict[str, Any]
) -> dict[str, Any]:
    """Grid-search HSV/CIELAB thresholds strictly on the train split (256x256 proxy for speed)."""
    grid = cfg["classical_cv"]["search_grid"]
    morph_k = int(cfg["classical_cv"]["morph_kernel_size"])

    hsv_list = []
    lab_list = []
    msk_list = []
    for rec in train_records:
        img = cv2.imread(rec["preprocessed"], cv2.IMREAD_COLOR)
        msk = np.array(Image.open(rec["mask"]))
        img_small = cv2.resize(img, (128, 128), interpolation=cv2.INTER_LINEAR)
        msk_small = cv2.resize(msk, (128, 128), interpolation=cv2.INTER_NEAREST)
        hsv_list.append(cv2.cvtColor(img_small, cv2.COLOR_BGR2HSV))
        lab_list.append(cv2.cvtColor(img_small, cv2.COLOR_BGR2LAB))
        msk_list.append(msk_small)

    keys = ["active_a_min", "active_v_max", "degrad_a_min", "degrad_b_min", "hsv_s_min", "hue_max"]
    combos = list(itertools.product(*(grid[k] for k in keys)))
    valid_combos = [
        dict(zip(keys, vals))
        for vals in combos
        if dict(zip(keys, vals))["active_a_min"] > dict(zip(keys, vals))["degrad_a_min"]
    ]
    print(f"[calibrate] Evaluating {len(valid_combos)} threshold combos on {len(train_records)} train images...")

    best_score = -1.0
    best_params: dict[str, int] | None = None
    best_metrics: dict[str, Any] | None = None
    class_names = [cfg["classes"][i]["name"] for i in range(3)]

    for params in valid_combos:
        preds = [threshold_hsv_lab(h, l, params, morph_kernel_size=3) for h, l in zip(hsv_list, lab_list)]
        cm = compute_confusion_matrix(preds, msk_list, num_classes=3)
        m = metrics_from_confusion_matrix(cm, class_names)
        score = 0.6 * m["miou"] + 0.4 * m["binary_corrosion"]["iou"]
        if score > best_score:
            best_score = score
            best_params = {k: int(v) for k, v in params.items()}
            best_metrics = m

    assert best_params is not None and best_metrics is not None
    payload = {
        "calibrated_on": "train_split_only",
        "num_train_images": len(train_records),
        "morph_kernel_size": morph_k,
        "best_params": best_params,
        "train_calibration_score": round(best_score, 6),
        "train_calibration_miou_256": round(best_metrics["miou"], 6),
    }

    out_path = Path(cfg["classical_cv"]["thresholds_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[calibrated] Best Classical CV params: {best_params} (train mIoU@256={best_metrics['miou']:.4f})")
    return payload


def evaluate_classical_baseline(
    test_records: list[dict[str, Any]],
    params: dict[str, int],
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], np.ndarray, np.ndarray]]]:
    """Evaluate Classical CV Baseline on held-out test images (full 512x512 + runtime)."""
    morph_k = int(cfg["classical_cv"]["morph_kernel_size"])
    class_names = [cfg["classes"][i]["name"] for i in range(3)]

    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    times_ms: list[float] = []
    cached_examples: list[tuple[dict[str, Any], np.ndarray, np.ndarray]] = []

    for rec in test_records:
        raw_bgr = cv2.imread(rec["image"], cv2.IMREAD_COLOR)
        gt_mask = np.array(Image.open(rec["mask"]))

        t0 = time.perf_counter()
        pred = classical_cv_predict(
            raw_bgr,
            params=params,
            cfg=cfg,
            apply_preprocessing=True,
            morph_kernel_size=morph_k,
        )
        t1 = time.perf_counter()

        preds.append(pred)
        targets.append(gt_mask)
        times_ms.append((t1 - t0) * 1000.0)
        cached_examples.append((rec, gt_mask, pred))

    cm = compute_confusion_matrix(preds, targets, num_classes=3)
    metrics = metrics_from_confusion_matrix(cm, class_names)
    metrics["inference_time_ms_per_image"] = float(np.mean(times_ms))
    metrics["inference_time_std_ms"] = float(np.std(times_ms))
    metrics["num_test_images"] = len(test_records)

    out_path = Path("outputs/tables/classical_baseline_checkpoint1.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"[baseline-test] mIoU={metrics['miou']:.4f}, MacroDice={metrics['macro_dice']:.4f}, "
        f"BinIoU={metrics['binary_corrosion']['iou']:.4f}, PixAcc={metrics['pixel_accuracy']:.4f}, "
        f"Time={metrics['inference_time_ms_per_image']:.2f} ms/img"
    )
    return metrics, cached_examples


def overlay_mask_rgb(image_rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.48) -> np.ndarray:
    """Create readable color overlay: Green=Intact(subtle), Yellow=Degradation, Red=Active."""
    out = image_rgb.astype(np.float32).copy()
    # Subtle green tint on intact/background, strong yellow/red on defects
    colors = {
        0: np.array([46, 204, 113], dtype=np.float32),
        1: np.array([241, 196, 15], dtype=np.float32),
        2: np.array([231, 76, 60], dtype=np.float32),
    }
    alphas = {0: 0.12, 1: alpha, 2: min(0.62, alpha + 0.10)}
    for cls_id, col in colors.items():
        m = mask == cls_id
        if np.any(m):
            a = alphas[cls_id]
            out[m] = (1.0 - a) * out[m] + a * col
    return np.clip(out, 0, 255).astype(np.uint8)


def save_checkpoint1_preview(
    cached_examples: list[tuple[dict[str, Any], np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    """Save 3x4 preview figure: Original | Preprocessed | Ground Truth | Classical Baseline."""
    # Pick 3 representative test samples spanning low/moderate/high corrosion
    sorted_ex = sorted(
        cached_examples,
        key=lambda item: float(np.mean(item[1] > 0)),
    )
    n = len(sorted_ex)
    picks = [sorted_ex[max(0, n // 4)], sorted_ex[n // 2], sorted_ex[min(n - 1, (3 * n) // 4)]]

    fig, axes = plt.subplots(3, 4, figsize=(16, 11.5), dpi=300)
    col_titles = [
        "Original Image",
        "Preprocessed (Glare + L*-CLAHE)",
        "Ground Truth (3-Class)",
        "Classical CV Baseline (HSV+LAB)",
    ]

    for r_idx, (rec, gt, pred) in enumerate(picks):
        orig_rgb = cv2.cvtColor(cv2.imread(rec["image"]), cv2.COLOR_BGR2RGB)
        pre_rgb = cv2.cvtColor(cv2.imread(rec["preprocessed"]), cv2.COLOR_BGR2RGB)
        gt_vis = overlay_mask_rgb(orig_rgb, gt)
        pred_vis = overlay_mask_rgb(orig_rgb, pred)

        gt_pct = 100.0 * float(np.mean(gt > 0))
        pred_pct = 100.0 * float(np.mean(pred > 0))

        panels = [orig_rgb, pre_rgb, gt_vis, pred_vis]
        subtitles = [
            f"{rec['id']}",
            "Telea Inpaint + CLAHE",
            f"GT Corroded: {gt_pct:.1f}%",
            f"Pred Corroded: {pred_pct:.1f}%",
        ]

        for c_idx in range(4):
            ax = axes[r_idx, c_idx]
            ax.imshow(panels[c_idx])
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(f"{col_titles[c_idx]}\n{subtitles[c_idx]}", fontsize=11, fontweight="bold")
            else:
                ax.set_title(subtitles[c_idx], fontsize=10)

    legend_handles = [
        mpatches.Patch(color="#2ecc71", label="Class 0: Intact Coating / Background"),
        mpatches.Patch(color="#f1c40f", label="Class 1: Coating Degradation (Fair)"),
        mpatches.Patch(color="#e74c3c", label="Class 2: Active Surface Corrosion (Poor/Severe)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        fontsize=10.5,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "Checkpoint 1: Dataset Preprocessing & Classical CV Baseline on Held-Out Test Samples",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.045, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[saved] Preview figure -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess dataset, create splits, and run Classical CV baseline.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--skip-prep", action="store_true", help="Reuse existing data/splits/splits.json")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    splits_path = Path(cfg["dataset"]["splits_path"])
    if args.skip_prep and splits_path.exists():
        splits_payload = json.loads(splits_path.read_text(encoding="utf-8"))
    else:
        splits_payload = build_processed_dataset_and_splits(cfg)
    calib_payload = calibrate_classical_thresholds(splits_payload["splits"]["train"], cfg)
    _, cached = evaluate_classical_baseline(
        splits_payload["splits"]["test"],
        params=calib_payload["best_params"],
        cfg=cfg,
    )
    save_checkpoint1_preview(
        cached,
        Path("outputs/figures/checkpoint1_data_and_baseline_preview.png"),
    )


if __name__ == "__main__":
    main()
