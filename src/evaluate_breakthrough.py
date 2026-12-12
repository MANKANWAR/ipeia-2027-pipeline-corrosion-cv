"""Breakthrough Evaluation Suite for IPEIA 2027 (STPT-1076).

Evaluates 8 pipelines across:
  1. In-domain held-out test set (n=66) with 1,000-sample Bootstrap 95% CIs & Paired Wilcoxon tests
  2. ASME BPVC Sec. V Art. 9 Controlled Field Lighting Stress-Test Suite (5 conditions x 66 images)
  3. Zero-Shot Cross-Domain Industrial Validation on Ostrava Industrial Complexes (Zenodo 11235637, n=105)
  4. Temperature Scaling Calibration (ECE) + 4-View TTA Epistemic Uncertainty + Risk-Coverage Selective NDE
  5. API 579-1 Edge-to-Edge LTA Interactions, Metallic ROI Sensitivity & ArUco Auto-Calibration

Generates 4 new 300 DPI publication figures (fig5..fig8) and CSV/JSON tables.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
import torch
import yaml

from src.hybrid_pipeline import DLOnlyPipeline, HybridCorrosionPipeline
from src.inspection_report import generate_api570_inspection_sheet
from src.preprocess import (
    classical_cv_predict,
    compute_confusion_matrix,
    metrics_from_confusion_matrix,
    overlay_mask_rgb,
    preprocess_image,
)
from src.quantify import quantify_corrosion_mask, stamp_synthetic_aruco_marker
from src.stress_test import compute_image_lighting_diagnostics, generate_stress_variant
from src.train_models_v2 import build_arch_model, build_physics_6ch_tensor
from src.train_segmentation import normalize_rgb, select_device
from src.uncertainty import (
    AdaptiveHybridPipeline,
    bootstrap_metric_ci,
    calibrate_adaptive_gate_on_val,
    compute_ece,
    compute_lighting_diagnostics,
    compute_risk_coverage_curve,
    fit_temperature_scaling,
    paired_wilcoxon_test,
    predict_with_tta_uncertainty,
)


def sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


class GenericArchPipeline:
    """Unified inference wrapper for MobileNetV2 U-Net, SegFormer-B1, DeepLabV3+, and CorrFusion-Net."""

    def __init__(
        self,
        arch: str,
        checkpoint_path: Path,
        cfg: dict[str, Any],
        device: torch.device | None = None,
    ) -> None:
        self.arch = arch
        self.cfg = cfg
        self.device = device or select_device()
        self.image_size = int(cfg["image_size"])
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.use_physics_6ch = bool(ckpt.get("use_physics_6ch", arch in ("corrfusion_net", "corrfusion_former")))
        self.model = build_arch_model(arch, encoder_weights=None)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.params = sum(p.numel() for p in self.model.parameters())

    def build_input_tensor(self, image_bgr: np.ndarray) -> torch.Tensor:
        if image_bgr.shape[:2] != (self.image_size, self.image_size):
            image_bgr = cv2.resize(image_bgr, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        if self.use_physics_6ch:
            return build_physics_6ch_tensor(rgb, cfg=self.cfg)
        return normalize_rgb(rgb)

    @torch.no_grad()
    def predict_logits(self, image_bgr: np.ndarray) -> np.ndarray:
        x = self.build_input_tensor(image_bgr).unsqueeze(0).to(self.device)
        logits = self.model(x).float().squeeze(0).cpu().numpy()
        return logits

    @torch.no_grad()
    def predict(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits = self.predict_logits(image_bgr)
        shifted = logits - np.max(logits, axis=0, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=0, keepdims=True)
        mask = np.argmax(probs, axis=0).astype(np.uint8)
        return mask, probs


def per_image_miou_and_bin_dice(preds: list[np.ndarray], targets: list[np.ndarray]) -> tuple[list[float], list[float]]:
    mious: list[float] = []
    bdices: list[float] = []
    for p, t in zip(preds, targets):
        cls_ious = []
        for c in range(3):
            tp = int(np.sum((p == c) & (t == c)))
            fp = int(np.sum((p == c) & (t != c)))
            fn = int(np.sum((p != c) & (t == c)))
            if (tp + fp + fn) > 0:
                cls_ious.append(tp / (tp + fp + fn))
        mious.append(float(np.mean(cls_ious)) if cls_ious else 1.0)

        pb, tb = p > 0, t > 0
        btp = int(np.sum(pb & tb))
        bfp = int(np.sum(pb & ~tb))
        bfn = int(np.sum(~pb & tb))
        bden = 2 * btp + bfp + bfn
        bdices.append((2.0 * btp / bden) if bden > 0 else 1.0)
    return mious, bdices


def binary_metrics_from_masks(preds_bin: list[np.ndarray], targets_bin: list[np.ndarray]) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    img_ious: list[float] = []
    img_dices: list[float] = []
    gt_pcts: list[float] = []
    pr_pcts: list[float] = []

    for p, t in zip(preds_bin, targets_bin):
        pb = p > 0
        tb = t > 0
        itp = int(np.sum(pb & tb))
        ifp = int(np.sum(pb & ~tb))
        ifn = int(np.sum(~pb & tb))
        itn = int(np.sum(~pb & ~tb))
        tp += itp
        fp += ifp
        fn += ifn
        tn += itn
        img_ious.append(itp / (itp + ifp + ifn) if (itp + ifp + ifn) > 0 else 1.0)
        img_dices.append(2 * itp / (2 * itp + ifp + ifn) if (2 * itp + ifp + ifn) > 0 else 1.0)
        gt_pcts.append(100.0 * float(np.mean(tb)))
        pr_pcts.append(100.0 * float(np.mean(pb)))

    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    acc = (tp + tn) / max(1, tp + fp + fn + tn)

    return {
        "binary_iou": float(iou),
        "binary_dice": float(dice),
        "precision": float(prec),
        "recall": float(rec),
        "pixel_accuracy": float(acc),
        "area_r2": float(r2_score(gt_pcts, pr_pcts)),
        "area_mae_pct": float(mean_absolute_error(gt_pcts, pr_pcts)),
        "per_image_iou_ci": bootstrap_metric_ci(img_ious, n_resamples=1000, seed=42),
        "per_image_dice_ci": bootstrap_metric_ci(img_dices, n_resamples=1000, seed=42),
        "per_image_dices": img_dices,
    }


def evaluate_ut_agreement(preds: list[np.ndarray], gt_ut_flags: list[str], cfg: dict[str, Any]) -> dict[str, Any]:
    order = {"LOW": 0, "MODERATE": 1, "HIGH": 2}
    pred_flags = [quantify_corrosion_mask(p, cfg)["ut_priority_flag"] for p in preds]
    exact = sum(1 for pf, gf in zip(pred_flags, gt_ut_flags) if pf == gf)
    non_under = sum(1 for pf, gf in zip(pred_flags, gt_ut_flags) if order[pf] >= order[gf])
    n = max(1, len(gt_ut_flags))
    return {
        "pred_ut_flags": pred_flags,
        "ut_exact_pct": round(100.0 * exact / n, 2),
        "ut_non_undercall_pct": round(100.0 * non_under / n, 2),
    }


def plot_fig5_pareto_and_ablation(in_domain: dict[str, Any], out_path: Path) -> None:
    """Fig 5: (a) Accuracy vs Latency Pareto frontier + (b) Per-Class IoU & Active Recall ablation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.0), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.25]})

    order = [
        ("classical_cv", "Classical CV", "#7f8c8d", "s"),
        ("mobilenetv2_unet", "MobileNetV2 U-Net", "#16a085", "^"),
        ("mit_b1_segformer", "SegFormer (MiT-B1)", "#8e44ad", "D"),
        ("resnet34_deeplabv3plus", "DeepLabV3+ (R34)", "#d35400", "v"),
        ("dl_only", "ResNet34 U-Net (Raw)", "#2980b9", "o"),
        ("hybrid", "Hybrid (Uncond. CLAHE)", "#e67e22", "P"),
        ("adaptive_hybrid", "Adaptive Hybrid", "#27ae60", "X"),
        ("corrfusion_net", "CorrFusion-Net (R34)", "#c0392b", "*"),
        ("corrfusion_former", "CorrFusion-Former (MiT-B1)", "#111827", "*"),
    ]

    # Panel (a): Pareto scatter (Latency vs 3-Class mIoU, bubble size ~ params)
    for key, label, col, marker in order:
        if key not in in_domain:
            continue
        m = in_domain[key]
        lat = m["inference_time_ms_per_image"]
        miou = m["miou"] * 100.0
        params_m = max(1.0, m.get("params_m", 1.0))
        size = 110 + params_m * 10 if marker != "*" else 340
        ax1.scatter(lat, miou, s=size, color=col, marker=marker, edgecolors="#1c2833", linewidths=1.0, label=f"{label} ({params_m:.1f}M)" if key != "classical_cv" else f"{label} (0M)", zorder=5)

    # Highlight Pareto frontier (non-dominated in lower latency, higher mIoU)
    pts = [(in_domain[k]["inference_time_ms_per_image"], in_domain[k]["miou"] * 100.0) for k, *_ in order if k in in_domain]
    pts.sort(key=lambda x: x[0])
    pareto = []
    best_y = -1.0
    for x, y in pts:
        if y > best_y:
            pareto.append((x, y))
            best_y = y
    if len(pareto) >= 2:
        ax1.plot([p[0] for p in pareto], [p[1] for p in pareto], "--", color="#2c3e50", linewidth=1.6, alpha=0.75, label="Pareto Frontier", zorder=3)

    ax1.set_xlabel("Inference Latency (ms / image, Apple M1 Pro MPS)", fontsize=10.2, fontweight="bold")
    ax1.set_ylabel("Held-Out Test 3-Class mIoU (%)", fontsize=10.2, fontweight="bold")
    ax1.set_title("(a) Accuracy vs. Edge-Inference Latency Pareto Frontier", fontsize=11.3, fontweight="bold")
    ax1.set_ylim(30, 78)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, ncol=1, markerscale=0.65, labelspacing=0.45)

    # Panel (b): Grouped bar comparison across key models
    bar_keys = [k for k, *_ in order if k in in_domain]
    short_labels = [
        lbl.replace("CorrFusion-Former (MiT-B1)", "CorrFusion-\nFormer")
        .replace("CorrFusion-Net (R34)", "CorrFusion-\nNet (R34)")
        .replace(" (R34)", "\n(R34)")
        .replace(" (Raw)", "\n(Raw)")
        .replace(" (Uncond. CLAHE)", "\n(Uncond.)")
        .replace(" (MiT-B1)", "\n(MiT-B1)")
        .replace(" (6-Ch)", "\n(6-Ch)")
        .replace(" U-Net", "\nU-Net")
        .replace(" Hybrid", "\nHybrid")
        for k, lbl, *_ in order
        if k in in_domain
    ]
    x = np.arange(len(bar_keys))
    w = 0.25

    v_miou = [in_domain[k]["miou"] * 100.0 for k in bar_keys]
    v_act_iou = [in_domain[k]["per_class"]["Active Surface Corrosion"]["iou"] * 100.0 for k in bar_keys]
    v_act_rec = [in_domain[k]["per_class"]["Active Surface Corrosion"]["recall"] * 100.0 for k in bar_keys]

    b1 = ax2.bar(x - w, v_miou, w, label="3-Class mIoU", color="#2980b9", edgecolor="#1c2833", lw=0.6)
    b2 = ax2.bar(x, v_act_iou, w, label="Active Corrosion IoU", color="#c0392b", edgecolor="#1c2833", lw=0.6)
    b3 = ax2.bar(x + w, v_act_rec, w, label="Active Corrosion Recall", color="#f39c12", edgecolor="#1c2833", lw=0.6)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", rotation=90)

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=7.8)
    ax2.set_ylabel("Score (%)", fontsize=10.2, fontweight="bold")
    ax2.set_ylim(0, 96)
    ax2.set_title("(b) Multi-Architecture & Physics-Fusion Ablation (n = 66 Test)", fontsize=11.3, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Multi-Architecture Pareto Benchmark & Physics-Informed CorrFusion Ablation",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig6_stress_and_crossdomain(
    stress_results: dict[str, Any],
    ostrava_results: dict[str, Any],
    ostrava_samples: list[dict[str, Any]],
    out_path: Path,
    focal_short_name: str = "CorrFusion",
) -> None:
    """Fig 6: Top = Lighting Stress-Test + Zero-Shot Ostrava bar chart; Bottom = 3 Ostrava visual demos."""
    fig = plt.figure(figsize=(16.8, 10.0), dpi=300)
    gs_top = fig.add_gridspec(1, 2, top=0.91, bottom=0.49, left=0.055, right=0.985, wspace=0.18)
    gs_bot = fig.add_gridspec(1, 6, top=0.39, bottom=0.04, left=0.04, right=0.985, wspace=0.14)

    # Top-left: Lighting stress-test mIoU across 5 ASME Sec. V conditions
    ax_st = fig.add_subplot(gs_top[0, 0])
    conditions = ["clean", "glare", "shadow", "low_lux", "combined"]
    cond_labels = ["Clean\n(Nominal)", "Specular\nGlare", "Pipe Shadow\nGradient", "Low-Lux +\nAmber Shift", "Combined\nField Stress"]
    plot_models = [
        ("classical_cv", "Classical CV", "#7f8c8d", "--", "s"),
        ("mobilenetv2_unet", "MobileNetV2 U-Net", "#16a085", "-", "^"),
        ("mit_b1_segformer", "SegFormer MiT-B1", "#8e44ad", "-", "D"),
        ("dl_only", "ResNet34 U-Net (Raw)", "#2980b9", "-", "o"),
        ("hybrid", "Hybrid (Uncond.)", "#e67e22", "-.", "P"),
        ("corrfusion_net", "CorrFusion-Net (R34)", "#c0392b", "-", "*"),
        ("corrfusion_former", "CorrFusion-Former (MiT-B1)", "#111827", "-", "*"),
    ]
    cx = np.arange(len(conditions))
    for key, label, col, ls, mk in plot_models:
        if key not in stress_results:
            continue
        ys = [stress_results[key][c]["miou"] * 100.0 for c in conditions]
        lw = 2.6 if key in ("corrfusion_net", "corrfusion_former", "mit_b1_segformer") else 1.5
        ms = 9 if mk == "*" else 6
        ax_st.plot(cx, ys, linestyle=ls, marker=mk, color=col, linewidth=lw, markersize=ms, label=label)

    ax_st.set_xticks(cx)
    ax_st.set_xticklabels(cond_labels, fontsize=8.8)
    ax_st.set_ylabel("3-Class mIoU (%)", fontsize=10.2, fontweight="bold")
    ax_st.set_ylim(26, 74)
    ax_st.set_title("(a) ASME Sec. V Field Illumination Stress-Test (n = 66 × 5)", fontsize=11.2, fontweight="bold")
    ax_st.grid(True, linestyle="--", alpha=0.35)
    ax_st.legend(loc="lower left", fontsize=7.8, frameon=True, ncol=2)

    # Top-right: Zero-Shot Ostrava Industrial Complexes (n = 105)
    ax_os = fig.add_subplot(gs_top[0, 1])
    os_keys = [k for k, *_ in plot_models if k in ostrava_results]
    os_labels = [
        lbl.replace("CorrFusion-Former (MiT-B1)", "CorrFusion-\nFormer")
        .replace("CorrFusion-Net (R34)", "CorrFusion-\nNet (R34)")
        .replace(" (Raw)", "\n(Raw)")
        .replace(" (Uncond.)", "\n(Uncond.)")
        .replace(" (R34)", "\n(R34)")
        .replace(" (MiT-B1)", "\n(MiT-B1)")
        .replace(" (6-Ch)", "\n(6-Ch)")
        .replace(" U-Net", "\nU-Net")
        .replace(" MiT-B1", "\nMiT-B1")
        .replace(" Hybrid", "\nHybrid")
        for k, lbl, *_ in plot_models
        if k in ostrava_results
    ]
    ox = np.arange(len(os_keys))
    w = 0.34
    dices = [ostrava_results[k]["binary_dice"] * 100.0 for k in os_keys]
    ious = [ostrava_results[k]["binary_iou"] * 100.0 for k in os_keys]

    b1 = ax_os.bar(ox - w / 2, dices, w, label="Zero-Shot Binary Dice (%)", color="#c0392b", edgecolor="#1c2833", lw=0.6)
    b2 = ax_os.bar(ox + w / 2, ious, w, label="Zero-Shot Binary IoU (%)", color="#2980b9", edgecolor="#1c2833", lw=0.6)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_os.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax_os.set_xticks(ox)
    ax_os.set_xticklabels(os_labels, fontsize=8.2)
    ax_os.set_ylabel("Zero-Shot Score (%)", fontsize=10.2, fontweight="bold")
    ax_os.set_ylim(0, 102)
    ax_os.set_title("(b) Zero-Shot Cross-Domain Transfer: Ostrava Industrial Plants (n = 105)", fontsize=11.2, fontweight="bold")
    ax_os.grid(axis="y", linestyle="--", alpha=0.35)
    ax_os.legend(loc="upper right", fontsize=8.4, frameon=True)

    # Bottom row: 3 representative unseen Ostrava industrial images (Original | Pred Overlay)
    for idx, sample in enumerate(ostrava_samples[:3]):
        ax_orig = fig.add_subplot(gs_bot[0, idx * 2])
        ax_pred = fig.add_subplot(gs_bot[0, idx * 2 + 1])

        orig_rgb = cv2.cvtColor(cv2.imread(sample["image"]), cv2.COLOR_BGR2RGB)
        gt_bin = sample["gt_bin"]
        pr_mask = sample["pred_mask"]

        orig_with_gt = orig_rgb.copy()
        contours, _ = cv2.findContours((gt_bin > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(orig_with_gt, contours, -1, (0, 255, 255), 2)

        pred_vis = overlay_mask_rgb(orig_rgb, pr_mask, alpha=0.48)

        ax_orig.imshow(orig_with_gt)
        ax_orig.set_title(f"Ostrava #{idx+1} (GT Cyan)\nGT Area: {sample['gt_pct']:.1f}%", fontsize=9.0, fontweight="bold")
        ax_orig.axis("off")

        ax_pred.imshow(pred_vis)
        ax_pred.set_title(f"Zero-Shot {focal_short_name}\nDice: {sample['dice']*100:.1f}% | Pred: {sample['pred_pct']:.1f}%", fontsize=9.0, fontweight="bold")
        ax_pred.axis("off")

    fig.suptitle(
        "Field Lighting Robustness Stress-Test & Zero-Shot Cross-Domain Industrial Generalization",
        fontsize=14.0,
        fontweight="bold",
        y=0.975,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig7_uncertainty_and_risk_coverage(
    ece_before: dict[str, Any],
    ece_after: dict[str, Any],
    temp_val: float,
    rc_curve: dict[str, Any],
    example_unc: dict[str, Any],
    out_path: Path,
    focal_name: str = "CorrFusion-Net",
) -> None:
    """Fig 7: (a) Reliability Diagram, (b) Fail-Safe Risk-Coverage Curve, (c) Uncertainty Heatmap."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=300)

    # Panel (a): Reliability diagram before/after temperature scaling
    edges = np.asarray(ece_after["bin_edges"])
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = (edges[1] - edges[0]) * 0.42

    b_acc_bef = np.asarray(ece_before["bin_acc"])
    b_cnt_bef = np.asarray(ece_before["bin_count"])
    b_acc_aft = np.asarray(ece_after["bin_acc"])
    b_cnt_aft = np.asarray(ece_after["bin_count"])

    mask_b = b_cnt_bef > 0
    mask_a = b_cnt_aft > 0
    ax1.plot([0, 1], [0, 1], "k--", lw=1.4, label="Perfect Calibration")
    ax1.bar(centers[mask_b] - width / 2, b_acc_bef[mask_b], width, color="#e74c3c", alpha=0.65, edgecolor="#641e16", label=f"Uncalibrated (ECE={ece_before['ece']:.4f})")
    ax1.bar(centers[mask_a] + width / 2, b_acc_aft[mask_a], width, color="#2980b9", alpha=0.85, edgecolor="#154360", label=f"Temp-Scaled T={temp_val:.2f} (ECE={ece_after['ece']:.4f})")
    ax1.set_xlabel("Predicted Confidence", fontsize=10.0, fontweight="bold")
    ax1.set_ylabel("Empirical Pixel Accuracy", fontsize=10.0, fontweight="bold")
    ax1.set_title("(a) Probability Calibration (Reliability Diagram)", fontsize=10.8, fontweight="bold")
    ax1.set_xlim(0.3, 1.02)
    ax1.set_ylim(0.2, 1.02)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel (b): Selective Fail-Safe NDE Risk-Coverage Curve
    abst = [100.0 - c for c in rc_curve["coverage_pct"]]
    non_under = rc_curve["retained_non_undercall_safety_pct"]
    exact_ut = rc_curve["retained_exact_ut_agreement_pct"]
    mious = [v * 100.0 for v in rc_curve["retained_mean_miou"]]

    ax2.plot(abst, non_under, "o-", color="#27ae60", lw=2.4, markersize=6.5, label="UT Non-Undercall Safety (%)")
    ax2.plot(abst, exact_ut, "s-", color="#2980b9", lw=2.2, markersize=6.0, label="Exact UT Priority Agreement (%)")
    ax2.plot(abst, mious, "^--", color="#8e44ad", lw=1.8, markersize=5.5, label="Retained Mean Per-Image mIoU (%)")
    for x_v, y_v in zip(abst, non_under):
        ax2.annotate(f"{y_v:.1f}%", (x_v, y_v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.4, fontweight="bold", color="#196f3d")

    ax2.set_xlabel("Deferred to Manual Inspector Review (%)", fontsize=10.0, fontweight="bold")
    ax2.set_ylabel("Retained Automated Performance (%)", fontsize=10.0, fontweight="bold")
    ax2.set_title("(b) Fail-Safe Selective NDE Risk-Coverage Curve", fontsize=10.8, fontweight="bold")
    ax2.set_ylim(50, 104)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Panel (c): Visual Epistemic Uncertainty Heatmap on ambiguous test sample
    orig_rgb = cv2.cvtColor(cv2.imread(example_unc["image_path"]), cv2.COLOR_BGR2RGB)
    unc_map = example_unc["predictive_entropy"]
    ax3.imshow(orig_rgb)
    hm = ax3.imshow(unc_map, cmap="inferno", alpha=0.62, vmin=0.0, vmax=max(0.5, float(np.percentile(unc_map, 99.5))))
    cbar = plt.colorbar(hm, ax=ax3, fraction=0.046, pad=0.04)
    cbar.set_label("Normalized Predictive Entropy", fontsize=8.5)
    ax3.set_xticks([])
    ax3.set_yticks([])
    ax3.set_title(
        f"(c) TTA Uncertainty Map ({example_unc['sample_id']})\n"
        f"Boundary Ent.={example_unc['boundary_unc']:.3f} | MI={example_unc['epistemic_mi']:.4f}",
        fontsize=10.2,
        fontweight="bold",
    )

    fig.suptitle(
        f"Calibrated Uncertainty Quantification & Fail-Safe Human-in-the-Loop NDE Triage ({focal_name})",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.935])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full breakthrough evaluation suite for IPEIA 2027.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    class_names = [cfg["classes"][i]["name"] for i in range(3)]
    device = select_device()
    print(f"[eval-v2] Running on device={device}")

    splits = json.loads(Path(cfg["dataset"]["splits_path"]).read_text(encoding="utf-8"))
    val_records = splits["splits"]["val"]
    test_records = splits["splits"]["test"]

    thresh_payload = json.loads(Path(cfg["classical_cv"]["thresholds_path"]).read_text(encoding="utf-8"))
    classical_params = thresh_payload["best_params"]
    morph_k = int(cfg["classical_cv"]["morph_kernel_size"])

    pp_params = json.loads(Path("outputs/checkpoints/hybrid_postproc_params.json").read_text(encoding="utf-8"))["best_params"]

    # Load all neural pipelines
    dl_pipe = DLOnlyPipeline(Path("outputs/checkpoints/unet_resnet34_dl_only.pt"), cfg, device=device)
    hy_pipe = HybridCorrosionPipeline(
        Path("outputs/checkpoints/unet_resnet34_hybrid.pt"),
        cfg,
        min_area_px=int(pp_params["min_area_px"]),
        close_kernel_size=int(pp_params["close_kernel_size"]),
        device=device,
    )
    arch_pipes: dict[str, GenericArchPipeline] = {}
    for arch in ("mobilenetv2_unet", "mit_b1_segformer", "resnet34_deeplabv3plus", "corrfusion_net", "corrfusion_former"):
        ckpt_p = Path(f"outputs/checkpoints/{arch}.pt")
        if ckpt_p.exists():
            arch_pipes[arch] = GenericArchPipeline(arch, ckpt_p, cfg, device=device)
            print(f"  [loaded] {arch} ({arch_pipes[arch].params/1e6:.2f}M params)")
        else:
            print(f"  [skip] missing checkpoint: {ckpt_p}")

    # =========================================================================
    # STEP 1: Calibrate Adaptive Hybrid Gate & Temperature Scaling strictly on VAL
    # =========================================================================
    print("[step 1] Calibrating Adaptive Hybrid gate and Temperature Scaling strictly on val (n=66)...")
    val_diags, val_dl_probs, val_hy_probs, val_targets = [], [], [], []
    val_cf_logits = []
    val_cff_logits = []
    for rec in val_records:
        bgr = cv2.imread(rec["image"], cv2.IMREAD_COLOR)
        gt = np.array(Image.open(rec["mask"]), dtype=np.uint8)
        val_diags.append(compute_lighting_diagnostics(bgr, cfg))
        _, p_dl = dl_pipe.predict(bgr)
        _, p_hy, _ = hy_pipe.predict(bgr, apply_postprocess=True)
        val_dl_probs.append(p_dl)
        val_hy_probs.append(p_hy)
        val_targets.append(gt)
        if "corrfusion_net" in arch_pipes:
            val_cf_logits.append(arch_pipes["corrfusion_net"].predict_logits(bgr))
        if "corrfusion_former" in arch_pipes:
            val_cff_logits.append(arch_pipes["corrfusion_former"].predict_logits(bgr))

    gate_cal = calibrate_adaptive_gate_on_val(
        val_diags,
        val_dl_probs,
        val_hy_probs,
        val_targets,
        glare_grid=[0.04, 0.08, 0.12, 0.18],
        shadow_grid=[0.25, 0.35, 0.45, 0.55],
        class_names=class_names,
        recall_weight=0.25,
        cfg=cfg,
    )
    Path("outputs/checkpoints/adaptive_gate_params.json").write_text(json.dumps(gate_cal, indent=2), encoding="utf-8")
    adaptive_pipe = AdaptiveHybridPipeline(
        dl_pipe,
        hy_pipe,
        glare_thresh=float(gate_cal["glare_thresh"]),
        shadow_thresh=float(gate_cal["shadow_thresh"]),
        border_margin=0.20,
        cfg=cfg,
    )
    print(f"  [gate-val] glare_thresh={gate_cal['glare_thresh']}, shadow_thresh={gate_cal['shadow_thresh']}")

    cf_temp = 1.0
    if "corrfusion_net" in arch_pipes:
        cf_temp = fit_temperature_scaling(val_cf_logits, val_targets, seed=42)
        print(f"  [temp-val] CorrFusion-Net optimal temperature T = {cf_temp:.4f}")
    cff_temp = 1.0
    if "corrfusion_former" in arch_pipes:
        cff_temp = fit_temperature_scaling(val_cff_logits, val_targets, seed=42)
        print(f"  [temp-val] CorrFusion-Former optimal temperature T = {cff_temp:.4f}")

    # Unified callable registry: name -> (label, params_m, predict_fn(bgr)->mask)
    def make_eval_registry() -> list[tuple[str, str, float, Callable[[np.ndarray], np.ndarray]]]:
        reg: list[tuple[str, str, float, Callable[[np.ndarray], np.ndarray]]] = [
            (
                "classical_cv",
                "Classical CV Baseline",
                0.0,
                lambda bgr: classical_cv_predict(bgr, classical_params, cfg=cfg, apply_preprocessing=True, morph_kernel_size=morph_k),
            ),
        ]
        for arch, lbl in [
            ("mobilenetv2_unet", "MobileNetV2 U-Net"),
            ("mit_b1_segformer", "SegFormer (MiT-B1)"),
            ("resnet34_deeplabv3plus", "DeepLabV3+ (ResNet34)"),
        ]:
            if arch in arch_pipes:
                p = arch_pipes[arch]
                reg.append((arch, lbl, p.params / 1e6, lambda bgr, _p=p: _p.predict(bgr)[0]))

        reg.extend([
            ("dl_only", "ResNet34 U-Net (Raw RGB)", sum(p.numel() for p in dl_pipe.model.parameters()) / 1e6, lambda bgr: dl_pipe.predict(bgr)[0]),
            ("hybrid", "Hybrid (Uncond. Preproc + U-Net)", sum(p.numel() for p in hy_pipe.model.parameters()) / 1e6, lambda bgr: hy_pipe.predict(bgr, apply_postprocess=True)[0]),
            ("adaptive_hybrid", "Quality-Gated Adaptive Hybrid", sum(p.numel() for p in dl_pipe.model.parameters()) / 1e6, lambda bgr: adaptive_pipe.predict(bgr)["mask"]),
        ])
        if "corrfusion_net" in arch_pipes:
            p = arch_pipes["corrfusion_net"]
            reg.append(("corrfusion_net", "CorrFusion-Net (R34 6-Ch)", p.params / 1e6, lambda bgr, _p=p: _p.predict(bgr)[0]))
        if "corrfusion_former" in arch_pipes:
            p = arch_pipes["corrfusion_former"]
            reg.append(("corrfusion_former", "CorrFusion-Former (MiT-B1 6-Ch)", p.params / 1e6, lambda bgr, _p=p: _p.predict(bgr)[0]))
        return reg

    registry = make_eval_registry()

    # Warm-up neural models
    dummy_bgr = cv2.imread(test_records[0]["image"], cv2.IMREAD_COLOR)
    for _, _, _, fn in registry:
        for _ in range(2):
            fn(dummy_bgr)
    sync_device(device)

    # =========================================================================
    # STEP 2: In-Domain Held-Out Test Evaluation (n=66) + Bootstrap CIs + Wilcoxon
    # =========================================================================
    print("[step 2] Evaluating all models on held-out test set (n=66)...")
    test_bgrs = [cv2.imread(rec["image"], cv2.IMREAD_COLOR) for rec in test_records]
    test_gts = [np.array(Image.open(rec["mask"]), dtype=np.uint8) for rec in test_records]
    gt_ut_flags = [quantify_corrosion_mask(gt, cfg)["ut_priority_flag"] for gt in test_gts]

    in_domain_results: dict[str, Any] = {}
    per_image_miou_map: dict[str, list[float]] = {}
    per_image_bdice_map: dict[str, list[float]] = {}
    test_preds_by_model: dict[str, list[np.ndarray]] = {}

    for key, label, params_m, pred_fn in registry:
        preds: list[np.ndarray] = []
        times_ms: list[float] = []
        for bgr in test_bgrs:
            sync_device(device)
            t0 = time.perf_counter()
            pm = pred_fn(bgr)
            sync_device(device)
            t1 = time.perf_counter()
            preds.append(pm)
            times_ms.append((t1 - t0) * 1000.0)

        cm = compute_confusion_matrix(preds, test_gts, num_classes=3)
        m = metrics_from_confusion_matrix(cm, class_names)
        img_mious, img_bdices = per_image_miou_and_bin_dice(preds, test_gts)
        per_image_miou_map[key] = img_mious
        per_image_bdice_map[key] = img_bdices
        test_preds_by_model[key] = preds

        gt_pct = [100.0 * float(np.mean(t > 0)) for t in test_gts]
        pr_pct = [100.0 * float(np.mean(p > 0)) for p in preds]
        ut_stats = evaluate_ut_agreement(preds, gt_ut_flags, cfg)

        m["label"] = label
        m["params_m"] = round(params_m, 2)
        m["inference_time_ms_per_image"] = float(np.mean(times_ms))
        m["inference_time_std_ms"] = float(np.std(times_ms))
        m["per_image_miou_ci"] = bootstrap_metric_ci(img_mious, n_resamples=1000, seed=42)
        m["per_image_binary_dice_ci"] = bootstrap_metric_ci(img_bdices, n_resamples=1000, seed=42)
        m["area_r2"] = float(r2_score(gt_pct, pr_pct))
        m["area_mae_pct"] = float(mean_absolute_error(gt_pct, pr_pct))
        m["area_rmse_pct"] = float(root_mean_squared_error(gt_pct, pr_pct))
        m["ut_exact_pct"] = ut_stats["ut_exact_pct"]
        m["ut_non_undercall_pct"] = ut_stats["ut_non_undercall_pct"]
        in_domain_results[key] = m

        print(
            f"  {label:32s} | mIoU={m['miou']:.4f} | Dice={m['macro_dice']:.4f} | "
            f"ActRec={m['per_class']['Active Surface Corrosion']['recall']:.4f} | "
            f"R2={m['area_r2']:.4f} | UT_Safe={m['ut_non_undercall_pct']:.1f}% | {m['inference_time_ms_per_image']:.1f}ms"
        )

    # Validation-based focal model selection (zero test-set selection leakage!)
    def _val_miou_of(arch_key: str) -> float:
        p = Path(f"outputs/checkpoints/{arch_key}.pt")
        if not p.exists():
            return -1.0
        ck = torch.load(p, map_location="cpu", weights_only=False)
        return float(ck.get("best_val_miou", -1.0))

    focal_key = "corrfusion_former" if (
        "corrfusion_former" in in_domain_results
        and _val_miou_of("corrfusion_former") >= _val_miou_of("corrfusion_net")
    ) else ("corrfusion_net" if "corrfusion_net" in per_image_miou_map else "dl_only")

    wilcoxon_tests: dict[str, Any] = {}
    for anchor_key in [k for k in ("corrfusion_net", "corrfusion_former") if k in per_image_miou_map]:
        for other_key in per_image_miou_map:
            if other_key == anchor_key:
                continue
            wilcoxon_tests[f"{anchor_key}_vs_{other_key}"] = {
                "miou": paired_wilcoxon_test(per_image_miou_map[anchor_key], per_image_miou_map[other_key]),
                "binary_dice": paired_wilcoxon_test(per_image_bdice_map[anchor_key], per_image_bdice_map[other_key]),
            }

    # =========================================================================
    # STEP 3: ASME Sec. V Field Lighting Stress-Test Suite (5 conditions x 66 images)
    # =========================================================================
    print("[step 3] Running ASME Sec. V Field Lighting Stress-Test Suite (5 conditions x 66 images)...")
    conditions = ["clean", "glare", "shadow", "low_lux", "combined"]
    stress_results: dict[str, dict[str, Any]] = {k: {} for k, *_ in registry}

    for cond in conditions:
        stressed_bgrs = [
            generate_stress_variant(bgr, cond, rec["id"])
            for bgr, rec in zip(test_bgrs, test_records)
        ]
        for key, label, _, pred_fn in registry:
            if cond == "clean":
                preds = test_preds_by_model[key]
            else:
                preds = [pred_fn(sbgr) for sbgr in stressed_bgrs]
            cm = compute_confusion_matrix(preds, test_gts, num_classes=3)
            m = metrics_from_confusion_matrix(cm, class_names)
            clean_miou = in_domain_results[key]["miou"]
            stress_results[key][cond] = {
                "miou": round(float(m["miou"]), 4),
                "macro_dice": round(float(m["macro_dice"]), 4),
                "active_recall": round(float(m["per_class"]["Active Surface Corrosion"]["recall"]), 4),
                "binary_dice": round(float(m["binary_corrosion"]["dice"]), 4),
                "miou_retention_pct": round(100.0 * float(m["miou"]) / max(1e-6, clean_miou), 2),
            }
        print(f"  [stress:{cond:8s}] " + " | ".join(
            f"{k}={stress_results[k][cond]['miou']:.4f}" for k in ("classical_cv", "mit_b1_segformer", "dl_only", "corrfusion_net", "corrfusion_former") if k in stress_results
        ))

    # =========================================================================
    # STEP 4: Zero-Shot Cross-Domain Industrial Validation (Ostrava Zenodo 11235637)
    # =========================================================================
    print("[step 4] Evaluating ZERO-SHOT cross-domain generalization on Ostrava Industrial Complexes...")
    ostrava_manifest_path = Path("data/external_ostrava/manifest.json")
    ostrava_results: dict[str, Any] = {}
    ostrava_visual_samples: list[dict[str, Any]] = []

    if ostrava_manifest_path.exists():
        om = json.loads(ostrava_manifest_path.read_text(encoding="utf-8"))
        o_samples = om["samples"]
        o_bgrs = [cv2.imread(s["image"], cv2.IMREAD_COLOR) for s in o_samples]
        o_gts = [np.array(Image.open(s["mask"]), dtype=np.uint8) for s in o_samples]
        print(f"  [ostrava] Loaded {len(o_samples)} unseen industrial images (overall corrosion = {om.get('overall_corrosion_pixel_pct', 0):.2f}%)")

        o_preds_focal: list[np.ndarray] = []
        for key, label, _, pred_fn in registry:
            preds_3c = [pred_fn(bgr) for bgr in o_bgrs]
            preds_bin = [(p > 0).astype(np.uint8) for p in preds_3c]
            bm = binary_metrics_from_masks(preds_bin, o_gts)
            bm["label"] = label
            ostrava_results[key] = bm
            if key == focal_key:
                o_preds_focal = preds_3c
            print(
                f"  [ostrava] {label:32s} | Zero-Shot BinDice={bm['binary_dice']:.4f} | "
                f"BinIoU={bm['binary_iou']:.4f} | Rec={bm['recall']:.4f} | R2={bm['area_r2']:.4f}"
            )

        # Pick 3 diverse high/medium-corrosion Ostrava samples for visual figure
        scored_os = []
        for s, gt_b, pr_3c in zip(o_samples, o_gts, o_preds_focal):
            gt_p = 100.0 * float(np.mean(gt_b > 0))
            pr_p = 100.0 * float(np.mean(pr_3c > 0))
            tp = int(np.sum((pr_3c > 0) & (gt_b > 0)))
            fp = int(np.sum((pr_3c > 0) & (gt_b == 0)))
            fn = int(np.sum((pr_3c == 0) & (gt_b > 0)))
            d = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
            if gt_p >= 3.0:
                scored_os.append({"image": s["image"], "gt_bin": gt_b, "pred_mask": pr_3c, "gt_pct": gt_p, "pred_pct": pr_p, "dice": d})
        scored_os.sort(key=lambda x: x["dice"], reverse=True)
        n_s = len(scored_os)
        if n_s >= 3:
            ostrava_visual_samples = [scored_os[max(0, n_s // 8)], scored_os[n_s // 3], scored_os[n_s // 2]]
        else:
            ostrava_visual_samples = scored_os

    # =========================================================================
    # STEP 5: Calibration (ECE), 4-View TTA Epistemic Uncertainty & Risk-Coverage
    # =========================================================================
    print("[step 5] Running Temperature Scaling ECE + 4-View TTA Epistemic Uncertainty & Risk-Coverage...")
    focal_pipe = arch_pipes[focal_key] if focal_key in arch_pipes else None
    assert focal_pipe is not None
    focal_temp = cff_temp if focal_key == "corrfusion_former" else cf_temp
    focal_display_name = "CorrFusion-Former (TTA)" if focal_key == "corrfusion_former" else "CorrFusion-Net (TTA)"

    raw_probs_list, cal_probs_list = [], []
    tta_preds, tta_uncs, tta_mis, tta_maps = [], [], [], []

    for bgr in test_bgrs:
        logits = focal_pipe.predict_logits(bgr)
        sh = logits - np.max(logits, axis=0, keepdims=True)
        ex = np.exp(sh)
        raw_probs_list.append(ex / np.sum(ex, axis=0, keepdims=True))

        sh_t = (logits / focal_temp) - np.max(logits / focal_temp, axis=0, keepdims=True)
        ex_t = np.exp(sh_t)
        cal_probs_list.append(ex_t / np.sum(ex_t, axis=0, keepdims=True))

        tta_out = predict_with_tta_uncertainty(
            focal_pipe.model,
            bgr,
            temperature=focal_temp,
            input_builder=focal_pipe.build_input_tensor,
            device=device,
            color_order="bgr",
        )
        tta_preds.append(tta_out["pred_mask"])
        tta_uncs.append(float(tta_out["corrosion_boundary_uncertainty"]))
        tta_mis.append(float(tta_out["mean_epistemic_mi"]))
        tta_maps.append(tta_out)

    ece_before = compute_ece(raw_probs_list, test_gts, n_bins=15)
    ece_after = compute_ece(cal_probs_list, test_gts, n_bins=15)

    tta_cm = compute_confusion_matrix(tta_preds, test_gts, num_classes=3)
    tta_m = metrics_from_confusion_matrix(tta_cm, class_names)
    tta_img_mious, _ = per_image_miou_and_bin_dice(tta_preds, test_gts)
    tta_ut = evaluate_ut_agreement(tta_preds, gt_ut_flags, cfg)

    rc_curve = compute_risk_coverage_curve(
        uncertainty_scores=tta_uncs,
        gt_ut_flags=gt_ut_flags,
        pred_ut_flags=tta_ut["pred_ut_flags"],
        per_image_mious=tta_img_mious,
        abstention_rates=(0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
    )
    print(
        f"  [calibration:{focal_key}] ECE: {ece_before['ece']:.4f} -> {ece_after['ece']:.4f} (T={focal_temp:.3f}) | "
        f"TTA mIoU={tta_m['miou']:.4f}, MacroDice={tta_m['macro_dice']:.4f}, "
        f"UT_Safe@100%={rc_curve['retained_non_undercall_safety_pct'][0]:.1f}% -> "
        f"UT_Safe@89%={rc_curve['retained_non_undercall_safety_pct'][2]:.1f}%"
    )

    # =========================================================================
    # STEP 6: Engineering Quantification v2.0 (ArUco + API 579-1 LTA + ROI) & Sheet
    # =========================================================================
    print("[step 6] Running API 579-1 LTA Interaction, Metallic ROI, and ArUco Inspection Sheet...")
    lta_counts, interacting_imgs, roi_deltas = [], 0, []
    for bgr, pm in zip(test_bgrs, tta_preds):
        qr = quantify_corrosion_mask(pm, cfg, image_bgr=bgr)
        lta_counts.append(int(qr["num_interacting_pairs"]))
        if int(qr["num_interacting_pairs"]) > 0:
            interacting_imgs += 1
        roi_deltas.append(float(qr["pct_total_corroded_roi_adjusted"] - qr["pct_total_corroded"]))

    # Pick representative image with clear clusters + active corrosion for 1-Page API 570 Sheet (with stamped ArUco marker!)
    rep_idx = max(
        range(len(test_records)),
        key=lambda i: (
            1 if 3 <= quantify_corrosion_mask(tta_preds[i], cfg)["num_corrosion_zones"] <= 15 else 0,
            1 if 8.0 <= 100.0 * float(np.mean(tta_preds[i] > 0)) <= 35.0 else 0,
            tta_img_mious[i],
        ),
    )
    rep_rec = test_records[rep_idx]
    rep_bgr_aruco = stamp_synthetic_aruco_marker(test_bgrs[rep_idx], marker_px=64, marker_id=0)
    rep_quant_aruco = quantify_corrosion_mask(tta_preds[rep_idx], cfg, image_bgr=rep_bgr_aruco, marker_size_mm=25.0)
    rep_diag = compute_image_lighting_diagnostics(test_bgrs[rep_idx])
    generate_api570_inspection_sheet(
        image_bgr=rep_bgr_aruco,
        pred_mask=tta_preds[rep_idx],
        quant_report=rep_quant_aruco,
        uncertainty_map=tta_maps[rep_idx]["predictive_entropy"],
        lighting_diag=rep_diag,
        out_path=Path("outputs/figures/fig8_api570_inspection_sheet.png"),
        sample_id=rep_rec["id"],
        model_name=focal_display_name,
    )

    # Pick a high-uncertainty representative image for Fig 7 Panel (c)
    unc_idx = int(np.argsort(tta_uncs)[-3])
    example_unc = {
        "sample_id": test_records[unc_idx]["id"],
        "image_path": test_records[unc_idx]["image"],
        "predictive_entropy": tta_maps[unc_idx]["predictive_entropy"],
        "boundary_unc": tta_uncs[unc_idx],
        "epistemic_mi": tta_mis[unc_idx],
    }

    # =========================================================================
    # STEP 7: Save Comprehensive JSON/CSV Outputs & Generate Figures 5..8
    # =========================================================================
    def _clean_json(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        if isinstance(obj, dict):
            return {k: _clean_json(v) for k, v in obj.items() if k != "per_image_dices"}
        if isinstance(obj, list):
            return [_clean_json(v) for v in obj]
        return obj

    metrics_v2 = {
        "device": str(device),
        "num_test_images": len(test_records),
        "num_ostrava_external_images": len(ostrava_results[focal_key]["per_image_dices"]) if ostrava_results else 0,
        "adaptive_gate_params": gate_cal,
        "focal_model_key": focal_key,
        "corrfusion_temperature": round(cf_temp, 6),
        "corrfusion_former_temperature": round(cff_temp, 6),
        "focal_temperature": round(focal_temp, 6),
        "in_domain": _clean_json(in_domain_results),
        "corrfusion_tta_in_domain": {
            "miou": round(float(tta_m["miou"]), 6),
            "macro_dice": round(float(tta_m["macro_dice"]), 6),
            "pixel_accuracy": round(float(tta_m["pixel_accuracy"]), 6),
            "binary_corrosion_iou": round(float(tta_m["binary_corrosion"]["iou"]), 6),
            "binary_corrosion_dice": round(float(tta_m["binary_corrosion"]["dice"]), 6),
            "per_class": _clean_json(tta_m["per_class"]),
            "ut_exact_pct": tta_ut["ut_exact_pct"],
            "ut_non_undercall_pct": tta_ut["ut_non_undercall_pct"],
        },
        "wilcoxon_tests": _clean_json(wilcoxon_tests),
        "lighting_stress_test": _clean_json(stress_results),
        "cross_domain_ostrava": _clean_json(ostrava_results),
        "calibration": {
            "focal_model": focal_key,
            "temperature": round(focal_temp, 6),
            "ece_before": round(float(ece_before["ece"]), 6),
            "ece_after": round(float(ece_after["ece"]), 6),
            "mce_before": round(float(ece_before["mce"]), 6),
            "mce_after": round(float(ece_after["mce"]), 6),
        },
        "risk_coverage": _clean_json(rc_curve),
        "engineering_v2_summary": {
            "images_with_interacting_lta_clusters": interacting_imgs,
            "total_interacting_lta_pairs": int(sum(lta_counts)),
            "mean_roi_area_delta_pct": round(float(np.mean(roi_deltas)), 3),
            "aruco_demo_sample_id": rep_rec["id"],
            "aruco_detected_mm_per_px": rep_quant_aruco["mm_per_px"],
            "aruco_true_mm_per_px": round(25.0 / 64.0, 4),
        },
    }
    Path("outputs/metrics_v2.json").write_text(json.dumps(metrics_v2, indent=2), encoding="utf-8")

    # CSV 1: benchmark_v2.csv
    with Path("outputs/tables/benchmark_v2.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Model", "Params_M", "mIoU", "mIoU_95CI", "Macro_Dice", "Pixel_Acc", "Bin_Dice", "Degrad_IoU", "Active_IoU", "Active_Rec", "Area_R2", "Area_MAE", "UT_Exact_Pct", "UT_NonUndercall_Pct", "Latency_ms"])
        for key, label, _, _ in registry:
            m = in_domain_results[key]
            ci = m["per_image_miou_ci"]
            w.writerow([
                label, f"{m['params_m']:.2f}", f"{m['miou']:.4f}",
                f"[{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]",
                f"{m['macro_dice']:.4f}", f"{m['pixel_accuracy']:.4f}",
                f"{m['binary_corrosion']['dice']:.4f}",
                f"{m['per_class']['Coating Degradation']['iou']:.4f}",
                f"{m['per_class']['Active Surface Corrosion']['iou']:.4f}",
                f"{m['per_class']['Active Surface Corrosion']['recall']:.4f}",
                f"{m['area_r2']:.4f}", f"{m['area_mae_pct']:.2f}",
                f"{m['ut_exact_pct']:.2f}", f"{m['ut_non_undercall_pct']:.2f}",
                f"{m['inference_time_ms_per_image']:.2f}",
            ])

    # CSV 2: stress_test_results.csv
    with Path("outputs/tables/stress_test_results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Model", "Clean_mIoU", "Glare_mIoU", "Shadow_mIoU", "LowLux_mIoU", "Combined_mIoU", "Combined_Retention_Pct", "Combined_Active_Recall"])
        for key, label, _, _ in registry:
            sr = stress_results[key]
            w.writerow([
                label,
                f"{sr['clean']['miou']:.4f}",
                f"{sr['glare']['miou']:.4f}",
                f"{sr['shadow']['miou']:.4f}",
                f"{sr['low_lux']['miou']:.4f}",
                f"{sr['combined']['miou']:.4f}",
                f"{sr['combined']['miou_retention_pct']:.2f}",
                f"{sr['combined']['active_recall']:.4f}",
            ])

    # CSV 3: cross_domain_ostrava.csv
    if ostrava_results:
        with Path("outputs/tables/cross_domain_ostrava.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["Model", "ZeroShot_Bin_IoU", "ZeroShot_Bin_Dice", "Precision", "Recall", "Pixel_Acc", "Area_R2", "Area_MAE_pct"])
            for key, label, _, _ in registry:
                om = ostrava_results[key]
                w.writerow([
                    label, f"{om['binary_iou']:.4f}", f"{om['binary_dice']:.4f}",
                    f"{om['precision']:.4f}", f"{om['recall']:.4f}",
                    f"{om['pixel_accuracy']:.4f}", f"{om['area_r2']:.4f}", f"{om['area_mae_pct']:.2f}",
                ])

    # CSV 4: uncertainty_risk_coverage.csv
    with Path("outputs/tables/uncertainty_risk_coverage.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Abstention_Pct", "Coverage_Pct", "Retained_N", "UT_Exact_Pct", "UT_NonUndercall_Safety_Pct", "Undercall_Risk_Pct", "Retained_Mean_mIoU"])
        for pt in rc_curve["points"]:
            w.writerow([
                f"{100.0 - pt['coverage_pct']:.1f}",
                f"{pt['coverage_pct']:.1f}",
                pt["retained_count"],
                f"{pt['retained_exact_ut_agreement_pct']:.2f}",
                f"{pt['retained_non_undercall_safety_pct']:.2f}",
                f"{pt['retained_undercall_risk_pct']:.2f}",
                f"{pt['retained_mean_miou']:.4f}",
            ])

    # Generate 300 DPI Breakthrough Figures 5..7 (Fig 8 already generated above!)
    focal_short = "CorrFusion-Former" if focal_key == "corrfusion_former" else "CorrFusion-Net"
    plot_fig5_pareto_and_ablation(in_domain_results, Path("outputs/figures/fig5_architecture_pareto_and_ablation.png"))
    plot_fig6_stress_and_crossdomain(
        stress_results,
        ostrava_results,
        ostrava_visual_samples,
        Path("outputs/figures/fig6_lighting_stress_and_crossdomain.png"),
        focal_short_name=focal_short,
    )
    plot_fig7_uncertainty_and_risk_coverage(
        ece_before,
        ece_after,
        focal_temp,
        rc_curve,
        example_unc,
        Path("outputs/figures/fig7_uncertainty_and_risk_coverage.png"),
        focal_name=focal_short,
    )

    print("\n[DONE] Breakthrough evaluation complete! Saved metrics_v2.json, 4 CSV tables, and 300 DPI fig5..fig8.")


if __name__ == "__main__":
    main()
