"""Benchmark Classical CV vs. DL-Only vs. Hybrid Pipeline and generate 300 DPI figures."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
import torch
import yaml

from src.hybrid_pipeline import DLOnlyPipeline, HybridCorrosionPipeline
from src.preprocess import (
    classical_cv_predict,
    compute_confusion_matrix,
    metrics_from_confusion_matrix,
    overlay_mask_rgb,
)
from src.quantify import quantify_corrosion_mask


def per_image_scores(
    preds: list[np.ndarray], targets: list[np.ndarray], num_classes: int = 3
) -> dict[str, float]:
    """Compute per-image mean and std of mIoU (over present classes) and binary corrosion Dice."""
    mious: list[float] = []
    bin_dices: list[float] = []
    for p, t in zip(preds, targets):
        cls_ious = []
        for c in range(num_classes):
            tp = int(np.sum((p == c) & (t == c)))
            fp = int(np.sum((p == c) & (t != c)))
            fn = int(np.sum((p != c) & (t == c)))
            denom = tp + fp + fn
            if denom > 0:
                cls_ious.append(tp / denom)
        mious.append(float(np.mean(cls_ious)) if cls_ious else 1.0)

        pb = p > 0
        tb = t > 0
        btp = int(np.sum(pb & tb))
        bfp = int(np.sum(pb & ~tb))
        bfn = int(np.sum(~pb & tb))
        bdenom = 2 * btp + bfp + bfn
        bin_dices.append((2.0 * btp / bdenom) if bdenom > 0 else 1.0)

    return {
        "per_image_miou_mean": float(np.mean(mious)),
        "per_image_miou_std": float(np.std(mious)),
        "per_image_binary_dice_mean": float(np.mean(bin_dices)),
        "per_image_binary_dice_std": float(np.std(bin_dices)),
    }


def compute_area_agreement(
    preds: list[np.ndarray], targets: list[np.ndarray]
) -> dict[str, float]:
    """Compute R^2, MAE (%), and RMSE (%) between predicted and ground-truth corroded % area."""
    gt_pct = np.array([100.0 * float(np.mean(t > 0)) for t in targets], dtype=np.float64)
    pr_pct = np.array([100.0 * float(np.mean(p > 0)) for p in preds], dtype=np.float64)

    gt_act = np.array([100.0 * float(np.mean(t == 2)) for t in targets], dtype=np.float64)
    pr_act = np.array([100.0 * float(np.mean(p == 2)) for p in preds], dtype=np.float64)

    return {
        "total_corroded_r2": float(r2_score(gt_pct, pr_pct)),
        "total_corroded_mae_pct": float(mean_absolute_error(gt_pct, pr_pct)),
        "total_corroded_rmse_pct": float(root_mean_squared_error(gt_pct, pr_pct)),
        "active_corroded_r2": float(r2_score(gt_act, pr_act)),
        "active_corroded_mae_pct": float(mean_absolute_error(gt_act, pr_act)),
        "active_corroded_rmse_pct": float(root_mean_squared_error(gt_act, pr_act)),
    }


def sync_device(device: torch.device) -> None:
    """Synchronize accelerator before reading timer."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def plot_fig1_pipeline_architecture(out_path: Path, cfg: dict[str, Any]) -> None:
    """Fig 1: Clean 300 DPI end-to-end engineering pipeline block diagram."""
    fig, ax = plt.subplots(figsize=(15.5, 5.2), dpi=300)
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(
        7.75,
        4.82,
        "End-to-End Hybrid Pipeline for Automated External Corrosion Detection & API 570 Screening",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#1a252f",
    )

    stages = [
        {
            "x": 0.35,
            "w": 2.45,
            "color": "#eef4fa",
            "edge": "#2c5e8a",
            "title": "Input Inspection\nImage",
            "body": "Field RGB Image\n(512 x 512 px)\n\nCoated Steel / Pipe\nSurface Under Variable\nField Lighting",
        },
        {
            "x": 3.30,
            "w": 2.75,
            "color": "#fef6e7",
            "edge": "#c97a16",
            "title": "Stage 1: Classical CV\nPreprocessing (OpenCV)",
            "body": "• Specular Glare Mask\n  (HSV V>=235, S<=35)\n• Telea FMM Inpainting\n• CIELAB L*-Channel\n  CLAHE (clip=2.0)\n• Bilateral Denoising",
        },
        {
            "x": 6.55,
            "w": 2.75,
            "color": "#edf7f1",
            "edge": "#1e8449",
            "title": "Stage 2: Deep Learning\nSemantic Segmentation",
            "body": "• U-Net + ResNet34\n  (ImageNet Pretrained)\n• 3-Class Softmax:\n  0: Intact Coating\n  1: Coating Degradation\n  2: Active Corrosion",
        },
        {
            "x": 9.80,
            "w": 2.50,
            "color": "#f6eefb",
            "edge": "#7d3c98",
            "title": "Stage 3: Morphological\nPost-Processing",
            "body": "• Elliptical Closing\n• Interior Hole Fill\n• Connected-Component\n  Speck Removal\n• Severity Hierarchy\n  (Active > Degrad.)",
        },
        {
            "x": 12.80,
            "w": 2.40,
            "color": "#fdecea",
            "edge": "#c0392b",
            "title": "Stage 4: Spatial\nQuantification & NDE",
            "body": "• % Area Corroded\n• Defect Clusters & mm2\n• Cylindrical Arc Corr.\n• ASTM D610 / VIS 2\n• API 570 UT Priority\n  (Low / Mod / High)",
        },
    ]

    box_y, box_h = 0.65, 3.65
    for idx, st in enumerate(stages):
        rect = FancyBboxPatch(
            (st["x"], box_y),
            st["w"],
            box_h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            linewidth=2.0,
            edgecolor=st["edge"],
            facecolor=st["color"],
        )
        ax.add_patch(rect)

        # Header band
        hdr = FancyBboxPatch(
            (st["x"], box_y + box_h - 0.85),
            st["w"],
            0.85,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            linewidth=1.5,
            edgecolor=st["edge"],
            facecolor=st["edge"],
        )
        ax.add_patch(hdr)
        ax.text(
            st["x"] + st["w"] / 2,
            box_y + box_h - 0.425,
            st["title"],
            ha="center",
            va="center",
            fontsize=9.8,
            fontweight="bold",
            color="white",
        )
        ax.text(
            st["x"] + 0.14,
            box_y + box_h - 1.12,
            st["body"],
            ha="left",
            va="top",
            fontsize=8.9,
            color="#1f2d3d",
            linespacing=1.35,
        )

        if idx < len(stages) - 1:
            x_start = st["x"] + st["w"] + 0.08
            x_end = stages[idx + 1]["x"] - 0.08
            y_mid = box_y + box_h / 2
            ax.annotate(
                "",
                xy=(x_end, y_mid),
                xytext=(x_start, y_mid),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.45", lw=2.2, color="#34495e"),
            )

    ax.text(
        7.75,
        0.22,
        f"Reference Calibration: {cfg['quantification']['reference_pipe_spec']} "
        f"(OD = {cfg['quantification']['pipe_od_mm']} mm) | "
        f"Standards Alignment: API 570, API 579-1 / ASME FFS-1, ASTM D610 / SSPC-VIS 2",
        ha="center",
        va="center",
        fontsize=9.2,
        style="italic",
        color="#4a5568",
    )

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_qualitative_grid(
    test_items: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Fig 2: 3-panel visual comparison for 3 representative test images."""
    # Choose representative Low, Moderate, and High severity images based on GT
    by_ut = {"LOW": [], "MODERATE": [], "HIGH": []}
    for it in test_items:
        by_ut[it["gt_quant"]["ut_priority_flag"]].append(it)

    picks = []
    for flag in ("LOW", "MODERATE", "HIGH"):
        cands = sorted(by_ut[flag], key=lambda x: x["hybrid_miou"], reverse=True)
        if cands:
            # Pick a strong representative (upper quartile)
            picks.append(cands[min(len(cands) - 1, max(0, len(cands) // 4))])

    # Ensure 3 images even if a bucket is sparse
    if len(picks) < 3:
        sorted_all = sorted(test_items, key=lambda x: x["gt_quant"]["pct_total_corroded"])
        picks = [sorted_all[len(sorted_all) // 6], sorted_all[len(sorted_all) // 2], sorted_all[(5 * len(sorted_all)) // 6]]

    fig, axes = plt.subplots(3, 3, figsize=(13.2, 12.2), dpi=300)
    col_headers = [
        "Original Inspection Image",
        "Ground Truth Mask",
        "Hybrid Prediction & Screening",
    ]

    for r_idx, item in enumerate(picks):
        orig_rgb = cv2.cvtColor(cv2.imread(item["record"]["image"]), cv2.COLOR_BGR2RGB)
        gt_vis = overlay_mask_rgb(orig_rgb, item["gt_mask"])
        hy_vis = overlay_mask_rgb(orig_rgb, item["hybrid_mask"])

        gt_q = item["gt_quant"]
        hy_q = item["hybrid_quant"]

        panels = [orig_rgb, gt_vis, hy_vis]
        subtitles = [
            f"{item['record']['id']}",
            f"GT Area: {gt_q['pct_total_corroded']:.1f}% | Grade {gt_q['sspc_vis2_rating']} | {gt_q['ut_priority_flag']}",
            f"Pred Area: {hy_q['pct_total_corroded']:.1f}% | Grade {hy_q['sspc_vis2_rating']} | UT: {hy_q['ut_priority_flag']}",
        ]

        for c_idx in range(3):
            ax = axes[r_idx, c_idx]
            ax.imshow(panels[c_idx])
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(f"{col_headers[c_idx]}\n{subtitles[c_idx]}", fontsize=10.8, fontweight="bold")
            else:
                ax.set_title(subtitles[c_idx], fontsize=9.8, fontweight="bold" if c_idx == 2 else "normal")

            if c_idx == 2:
                flag = hy_q["ut_priority_flag"]
                badge_col = {"HIGH": "#c0392b", "MODERATE": "#d68910", "LOW": "#1e8449"}[flag]
                ax.text(
                    0.03,
                    0.04,
                    f"Active: {hy_q['pct_active_corrosion']:.1f}% | Zones: {hy_q['num_corrosion_zones']}\n"
                    f"Max Defect: {hy_q['largest_defect_mm2']:.0f} mm² | UT: {flag}",
                    transform=ax.transAxes,
                    fontsize=8.2,
                    color="white",
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor=badge_col, alpha=0.88, edgecolor="white", lw=0.8),
                )

    legend_handles = [
        mpatches.Patch(color="#2ecc71", label="Intact Coating / Background"),
        mpatches.Patch(color="#f1c40f", label="Coating Degradation (Fair)"),
        mpatches.Patch(color="#e74c3c", label="Active Surface Corrosion (Poor/Severe)"),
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
        "Qualitative Segmentation & Automated Engineering Screening on Held-Out Test Samples",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.045, 1, 0.955])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig3_performance_comparison(metrics_all: dict[str, Any], out_path: Path) -> None:
    """Fig 3: Two-panel grouped bar comparison of Classical CV vs DL-Only vs Hybrid."""
    methods = [
        ("classical_cv", "Classical CV\n(HSV + CIELAB)", "#7f8c8d"),
        ("dl_only", "DL Only\n(ResNet34 U-Net)", "#2980b9"),
        ("hybrid", "Hybrid Pipeline\n(Preproc + U-Net + Morph)", "#c0392b"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel (a): Overall metrics
    metric_keys = [
        ("3-Class\nmIoU", lambda m: m["miou"]),
        ("Macro\nDice / F1", lambda m: m["macro_dice"]),
        ("Macro\nPrecision", lambda m: m["macro_precision"]),
        ("Macro\nRecall", lambda m: m["macro_recall"]),
        ("Pixel\nAccuracy", lambda m: m["pixel_accuracy"]),
        ("Binary Corr.\nDice", lambda m: m["binary_corrosion"]["dice"]),
    ]

    x = np.arange(len(metric_keys))
    width = 0.25
    for idx, (key, label, col) in enumerate(methods):
        vals = [fn(metrics_all["methods"][key]) * 100.0 for _, fn in metric_keys]
        bars = ax1.bar(x + (idx - 1) * width, vals, width, label=label.replace("\n", " "), color=col, edgecolor="#1c2833", linewidth=0.6)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([k for k, _ in metric_keys], fontsize=9.5)
    ax1.set_ylabel("Score (%)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 105)
    ax1.set_title("(a) Overall Test-Set Segmentation Performance (n = 66)", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.8, frameon=True)

    # Panel (b): Per-class IoU
    cls_names = ["Intact Coating", "Coating Degradation", "Active Surface Corrosion"]
    cls_labels = ["Intact\nCoating", "Coating\nDegradation", "Active Surface\nCorrosion"]
    x2 = np.arange(len(cls_names))
    for idx, (key, label, col) in enumerate(methods):
        vals = [metrics_all["methods"][key]["per_class"][cn]["iou"] * 100.0 for cn in cls_names]
        bars = ax2.bar(x2 + (idx - 1) * width, vals, width, label=label.replace("\n", " "), color=col, edgecolor="#1c2833", linewidth=0.6)
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cls_labels, fontsize=9.5)
    ax2.set_ylabel("Class IoU (%)", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, 105)
    ax2.set_title("(b) Per-Class Intersection-over-Union (IoU)", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Quantitative Benchmark: Classical CV Baseline vs. Deep Learning vs. Hybrid Pipeline",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig4_spatial_quantification(
    test_items: list[dict[str, Any]],
    hybrid_area_metrics: dict[str, float],
    out_path: Path,
) -> None:
    """Fig 4: Defect cluster map + area distribution + GT vs Predicted % area scatter."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=300)

    # Panel (a): Representative image with multi-cluster defect bounding boxes
    cands = [
        it for it in test_items
        if 3 <= it["hybrid_quant"]["num_corrosion_zones"] <= 18
        and it["hybrid_quant"]["pct_total_corroded"] >= 4.0
    ]
    rep = sorted(cands or test_items, key=lambda x: x["hybrid_miou"], reverse=True)[0]
    orig_rgb = cv2.cvtColor(cv2.imread(rep["record"]["image"]), cv2.COLOR_BGR2RGB)
    vis = overlay_mask_rgb(orig_rgb, rep["hybrid_mask"], alpha=0.45)
    ax1.imshow(vis)

    placed_boxes: list[tuple[int, int, int, int]] = []
    for cl in rep["hybrid_quant"]["clusters"][:4]:
        bx, by, bw, bh = cl["bbox_px"]
        edge_col = "#ff3b30" if cl["dominant_class"] == 2 else "#ffcc00"
        rect = mpatches.Rectangle((bx, by), bw, bh, fill=False, edgecolor=edge_col, linewidth=2.0)
        ax1.add_patch(rect)

        tx = max(6, min(bx, 310))
        ty = by - 6 if by > 28 else min(492, by + bh + 18)
        for px0, py0, px1, py1 in placed_boxes:
            if not (tx + 185 < px0 or tx > px1) and abs(ty - py0) < 22:
                ty = min(494, py1 + 22)
        placed_boxes.append((tx, ty, tx + 185, ty + 20))

        ax1.text(
            tx,
            ty,
            f"#{cl['cluster_id']}: {cl['area_mm2']:.0f} mm² ({cl['width_mm']:.0f}×{cl['height_mm']:.0f} mm)",
            fontsize=7.1,
            color="white",
            fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.18", facecolor="#1c2833", alpha=0.86, edgecolor=edge_col, lw=0.7),
        )
    ax1.set_xticks([])
    ax1.set_yticks([])
    hq = rep["hybrid_quant"]
    ax1.set_title(
        f"(a) Defect Cluster Map ({rep['record']['id']})\n"
        f"Zones={hq['num_corrosion_zones']} | Corroded={hq['pct_total_corroded']:.1f}% | UT={hq['ut_priority_flag']}",
        fontsize=10.3,
        fontweight="bold",
    )

    # Panel (b): Defect cluster area distribution across all test images (mm^2, log-spaced bins)
    all_areas = [
        cl["area_mm2"]
        for it in test_items
        for cl in it["hybrid_quant"]["clusters"]
        if cl["area_mm2"] > 0
    ]
    if all_areas:
        bins = np.logspace(np.log10(max(1.0, min(all_areas))), np.log10(max(all_areas) * 1.1), 18)
        ax2.hist(all_areas, bins=bins, color="#3498db", edgecolor="#1b4f72", alpha=0.85)
        ax2.set_xscale("log")
        med_area = float(np.median(all_areas))
        ax2.axvline(med_area, color="#c0392b", linestyle="--", linewidth=1.8, label=f"Median = {med_area:.1f} mm²")
        ax2.legend(fontsize=9.0, frameon=True)
    ax2.set_xlabel("Defect Cluster Area (mm², log scale)", fontsize=10.0, fontweight="bold")
    ax2.set_ylabel("Cluster Count (n = 66 test images)", fontsize=10.0, fontweight="bold")
    ax2.set_title(f"(b) Defect Area Distribution (Total Clusters = {len(all_areas)})", fontsize=10.3, fontweight="bold")
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)

    # Panel (c): Predicted vs GT % Corroded Area scatter
    flag_colors = {"LOW": "#27ae60", "MODERATE": "#f39c12", "HIGH": "#c0392b"}
    for flag in ("LOW", "MODERATE", "HIGH"):
        sub = [it for it in test_items if it["hybrid_quant"]["ut_priority_flag"] == flag]
        if not sub:
            continue
        gx = [it["gt_quant"]["pct_total_corroded"] for it in sub]
        py = [it["hybrid_quant"]["pct_total_corroded"] for it in sub]
        ax3.scatter(gx, py, c=flag_colors[flag], label=f"UT {flag} (n={len(sub)})", s=46, alpha=0.88, edgecolors="#1c2833", linewidths=0.6)

    max_lim = max(
        max(it["gt_quant"]["pct_total_corroded"] for it in test_items),
        max(it["hybrid_quant"]["pct_total_corroded"] for it in test_items),
    ) * 1.08
    ax3.plot([0, max_lim], [0, max_lim], "k--", linewidth=1.4, label="Ideal (y = x)")
    ax3.set_xlim(0, max_lim)
    ax3.set_ylim(0, max_lim)
    ax3.set_xlabel("Ground Truth Corroded Area (%)", fontsize=10.0, fontweight="bold")
    ax3.set_ylabel("Hybrid Predicted Corroded Area (%)", fontsize=10.0, fontweight="bold")
    ax3.set_title(
        f"(c) Area Agreement & UT Priority (R²={hybrid_area_metrics['total_corroded_r2']:.3f}, "
        f"MAE={hybrid_area_metrics['total_corroded_mae_pct']:.2f}%)",
        fontsize=10.3,
        fontweight="bold",
    )
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(loc="upper left", fontsize=8.4, frameon=True)

    fig.suptitle(
        "Calibrated Spatial Quantification & API 570 UT Inspection Prioritization (NPS 6 Sch 40 Reference)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark all 3 pipelines on test split and generate figures.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    class_names = [cfg["classes"][i]["name"] for i in range(3)]
    splits = json.loads(Path(cfg["dataset"]["splits_path"]).read_text(encoding="utf-8"))
    test_records = splits["splits"]["test"]

    thresh_payload = json.loads(Path(cfg["classical_cv"]["thresholds_path"]).read_text(encoding="utf-8"))
    classical_params = thresh_payload["best_params"]
    morph_k = int(cfg["classical_cv"]["morph_kernel_size"])

    postproc_payload = json.loads(Path("outputs/checkpoints/hybrid_postproc_params.json").read_text(encoding="utf-8"))
    pp_params = postproc_payload["best_params"]

    dl_pipe = DLOnlyPipeline(Path("outputs/checkpoints/unet_resnet34_dl_only.pt"), cfg)
    hy_pipe = HybridCorrosionPipeline(
        Path("outputs/checkpoints/unet_resnet34_hybrid.pt"),
        cfg,
        min_area_px=int(pp_params["min_area_px"]),
        close_kernel_size=int(pp_params["close_kernel_size"]),
    )

    # Warm-up accelerator
    dummy_bgr = cv2.imread(test_records[0]["image"], cv2.IMREAD_COLOR)
    for _ in range(3):
        dl_pipe.predict(dummy_bgr)
        hy_pipe.predict(dummy_bgr)
    sync_device(dl_pipe.device)

    gt_masks: list[np.ndarray] = []
    cl_preds: list[np.ndarray] = []
    dl_preds: list[np.ndarray] = []
    hy_preds: list[np.ndarray] = []

    cl_times: list[float] = []
    dl_times: list[float] = []
    hy_times: list[float] = []

    test_items: list[dict[str, Any]] = []

    for rec in test_records:
        raw_bgr = cv2.imread(rec["image"], cv2.IMREAD_COLOR)
        gt_mask = np.array(Image.open(rec["mask"]), dtype=np.uint8)
        gt_masks.append(gt_mask)

        t0 = time.perf_counter()
        cl_mask = classical_cv_predict(raw_bgr, classical_params, cfg=cfg, apply_preprocessing=True, morph_kernel_size=morph_k)
        t1 = time.perf_counter()
        cl_times.append((t1 - t0) * 1000.0)
        cl_preds.append(cl_mask)

        sync_device(dl_pipe.device)
        t0 = time.perf_counter()
        dl_mask, _ = dl_pipe.predict(raw_bgr)
        sync_device(dl_pipe.device)
        t1 = time.perf_counter()
        dl_times.append((t1 - t0) * 1000.0)
        dl_preds.append(dl_mask)

        sync_device(hy_pipe.device)
        t0 = time.perf_counter()
        hy_mask, _, _ = hy_pipe.predict(raw_bgr, apply_postprocess=True)
        sync_device(hy_pipe.device)
        t1 = time.perf_counter()
        hy_times.append((t1 - t0) * 1000.0)
        hy_preds.append(hy_mask)

        # Save prediction mask for reproducibility
        pred_out = Path("outputs/predictions") / f"{rec['id']}_hybrid.png"
        pred_out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(hy_mask, mode="L").save(pred_out)

        gt_quant = quantify_corrosion_mask(gt_mask, cfg)
        hy_quant = quantify_corrosion_mask(hy_mask, cfg)
        img_stats = per_image_scores([hy_mask], [gt_mask])

        test_items.append(
            {
                "record": rec,
                "gt_mask": gt_mask,
                "hybrid_mask": hy_mask,
                "gt_quant": gt_quant,
                "hybrid_quant": hy_quant,
                "hybrid_miou": img_stats["per_image_miou_mean"],
            }
        )

    methods_out: dict[str, Any] = {}
    for key, label, preds, times in [
        ("classical_cv", "Classical CV Baseline", cl_preds, cl_times),
        ("dl_only", "Deep Learning Only (ResNet34 U-Net)", dl_preds, dl_times),
        ("hybrid", "Hybrid Pipeline (Preproc + U-Net + Morph)", hy_preds, hy_times),
    ]:
        cm = compute_confusion_matrix(preds, gt_masks, num_classes=3)
        m = metrics_from_confusion_matrix(cm, class_names)
        m.update(per_image_scores(preds, gt_masks, num_classes=3))
        m["area_quantification_agreement"] = compute_area_agreement(preds, gt_masks)
        m["inference_time_ms_per_image"] = float(np.mean(times))
        m["inference_time_std_ms"] = float(np.std(times))
        m["label"] = label
        methods_out[key] = m

    # UT Priority screening distribution and agreement for Hybrid vs GT
    ut_counts = {f: sum(1 for it in test_items if it["hybrid_quant"]["ut_priority_flag"] == f) for f in ("LOW", "MODERATE", "HIGH")}
    ut_exact = sum(1 for it in test_items if it["hybrid_quant"]["ut_priority_flag"] == it["gt_quant"]["ut_priority_flag"])
    flag_order = {"LOW": 0, "MODERATE": 1, "HIGH": 2}
    ut_non_under = sum(
        1 for it in test_items
        if flag_order[it["hybrid_quant"]["ut_priority_flag"]] >= flag_order[it["gt_quant"]["ut_priority_flag"]]
    )

    metrics_payload = {
        "dataset_doi": cfg["dataset"]["doi"],
        "num_test_images": len(test_records),
        "device": str(hy_pipe.device),
        "postprocessing_params": pp_params,
        "methods": methods_out,
        "screening_summary": {
            "hybrid_ut_flag_counts": ut_counts,
            "ut_exact_agreement_count": ut_exact,
            "ut_exact_agreement_pct": round(100.0 * ut_exact / len(test_items), 2),
            "ut_non_undercall_pct": round(100.0 * ut_non_under / len(test_items), 2),
        },
    }

    Path("outputs/metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Save CSV benchmark table
    csv_path = Path("outputs/tables/benchmark_results.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "Method",
            "mIoU",
            "Macro_Dice_F1",
            "Macro_Precision",
            "Macro_Recall",
            "Pixel_Accuracy",
            "Binary_Corrosion_IoU",
            "Binary_Corrosion_Dice",
            "Intact_IoU",
            "Degradation_IoU",
            "Active_Corrosion_IoU",
            "Area_R2",
            "Area_MAE_pct",
            "Inference_Time_ms",
        ])
        for key in ("classical_cv", "dl_only", "hybrid"):
            m = methods_out[key]
            pc = m["per_class"]
            aa = m["area_quantification_agreement"]
            writer.writerow([
                m["label"],
                f"{m['miou']:.4f}",
                f"{m['macro_dice']:.4f}",
                f"{m['macro_precision']:.4f}",
                f"{m['macro_recall']:.4f}",
                f"{m['pixel_accuracy']:.4f}",
                f"{m['binary_corrosion']['iou']:.4f}",
                f"{m['binary_corrosion']['dice']:.4f}",
                f"{pc['Intact Coating']['iou']:.4f}",
                f"{pc['Coating Degradation']['iou']:.4f}",
                f"{pc['Active Surface Corrosion']['iou']:.4f}",
                f"{aa['total_corroded_r2']:.4f}",
                f"{aa['total_corroded_mae_pct']:.3f}",
                f"{m['inference_time_ms_per_image']:.2f}",
            ])

    # Save per-image spatial quantification CSV
    qcsv_path = Path("outputs/tables/test_quantification_report.csv")
    with qcsv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "image_id",
            "gt_pct_corroded",
            "pred_pct_corroded",
            "pred_pct_degradation",
            "pred_pct_active",
            "num_corrosion_zones",
            "largest_defect_mm2",
            "largest_width_mm",
            "largest_height_mm",
            "sspc_vis2_rating",
            "gt_ut_priority",
            "pred_ut_priority",
        ])
        for it in test_items:
            gq = it["gt_quant"]
            hq = it["hybrid_quant"]
            writer.writerow([
                it["record"]["id"],
                f"{gq['pct_total_corroded']:.3f}",
                f"{hq['pct_total_corroded']:.3f}",
                f"{hq['pct_coating_degradation']:.3f}",
                f"{hq['pct_active_corrosion']:.3f}",
                hq["num_corrosion_zones"],
                f"{hq['largest_defect_mm2']:.2f}",
                f"{hq['largest_defect_dims_mm'][0]:.2f}",
                f"{hq['largest_defect_dims_mm'][1]:.2f}",
                hq["sspc_vis2_rating"],
                gq["ut_priority_flag"],
                hq["ut_priority_flag"],
            ])

    # Generate 4 x 300 DPI publication figures
    plot_fig1_pipeline_architecture(Path("outputs/figures/fig1_pipeline_architecture.png"), cfg)
    plot_fig2_qualitative_grid(test_items, Path("outputs/figures/fig2_qualitative_grid.png"))
    plot_fig3_performance_comparison(metrics_payload, Path("outputs/figures/fig3_performance_comparison.png"))
    plot_fig4_spatial_quantification(
        test_items,
        methods_out["hybrid"]["area_quantification_agreement"],
        Path("outputs/figures/fig4_spatial_quantification.png"),
    )

    print("\n=== BENCHMARK SUMMARY (n = 66 test images) ===")
    for key in ("classical_cv", "dl_only", "hybrid"):
        m = methods_out[key]
        print(
            f"  {m['label']:42s} | mIoU={m['miou']:.4f} | Dice={m['macro_dice']:.4f} | "
            f"BinIoU={m['binary_corrosion']['iou']:.4f} | PixAcc={m['pixel_accuracy']:.4f} | "
            f"R2={m['area_quantification_agreement']['total_corroded_r2']:.4f} | "
            f"{m['inference_time_ms_per_image']:.2f} ms/img"
        )
    print(f"[saved] metrics -> outputs/metrics.json & {csv_path}")
    print("[saved] 4 publication figures (300 DPI) -> outputs/figures/fig1..fig4.png")


if __name__ == "__main__":
    main()
