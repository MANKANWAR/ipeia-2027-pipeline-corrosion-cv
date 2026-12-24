"""Generate unified v3.0 300 DPI Fig 1 (Architecture) and Fig 11 (Worst-Case Failure Modes & Uncertainty Catch)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image

from src.evaluate_breakthrough import GenericArchPipeline, select_device
from src.stress_test import compute_image_lighting_diagnostics
from src.uncertainty import fit_temperature_scaling, predict_with_tta_uncertainty


def generate_fig1_v3(out_path: Path = Path("outputs/figures/fig1_pipeline_architecture.png")) -> None:
    """Crisp 300 DPI 4-stage architecture diagram aligned with v3.0 SegFormer + PhysAug + ONNX findings."""
    fig, ax = plt.subplots(figsize=(16.5, 6.2), dpi=300)
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    # Header banner
    ax.text(
        8.25,
        5.82,
        "IPEIA 2027 (STPT-1076) — End-to-End Calibrated Offline Corrosion Screening & API 570 / API 579-1 Pipeline",
        ha="center",
        va="center",
        fontsize=13.4,
        fontweight="bold",
        color="#1b2631",
    )

    stages = [
        (
            0.35,
            1.45,
            3.55,
            3.90,
            "#eaf2f8",
            "#2471a3",
            "STAGE 1: Field Capture\n& Training-Time Physics",
            [
                "• 512×512 RGB Pipe Frame",
                "• Magnetic 25 mm ArUco Card",
                "• ASME Sec. V Lighting Check",
                "  (L*, Glare %, Shadow %)",
                "• Training-Only +PhysAug:",
                "  Shadow Ramps & Glare Spots",
                "  (Zero Test-Time CLAHE Cost)",
            ],
        ),
        (
            4.42,
            1.45,
            3.55,
            3.90,
            "#e8f8f5",
            "#148f77",
            "STAGE 2: Offline Edge\nVision Transformer (ONNX)",
            [
                "• SegFormer MiT-B1 (3-Ch)",
                "  13.68M Params, Opset 18",
                "• ARM64 CPU-Only Runtime:",
                "  91.2 ms (5.91× vs PyTorch)",
                "  95.8 ms / 10.4 FPS E2E",
                "• Compact Single-File Edge:",
                "  26.4 MiB FP16 | 13.5 MiB INT8",
                "  Exact FP32 Parity (Δ=0.0000)",
            ],
        ),
        (
            8.49,
            1.45,
            3.55,
            3.90,
            "#fef9e7",
            "#b7950b",
            "STAGE 3: Calibration &\nFail-Safe Uncertainty Gate",
            [
                "• Validation Temp. Scaling",
                "  Cuts ECE 70.5% (0.059→0.018)",
                "• 4-View TTA Epistemic Map",
                "  Predictive Entropy + BALD MI",
                "• Selective Human-in-Loop:",
                "  Top 10.6% Uncertain Frames",
                "  → Certified Inspector Review",
                "• Triage Safety: 98–100% (TTA)",
            ],
        ),
        (
            12.56,
            1.45,
            3.59,
            3.90,
            "#fdedec",
            "#b03a2e",
            "STAGE 4: API 570 / 579-1\nSpatial Quantification",
            [
                "• 3-Class Mask: Intact /",
                "  Degradation / Active Rust",
                "• Auto ArUco Scale (<0.01% err)",
                "• Structural Metallic ROI",
                "  ASTM D610 / SSPC-VIS 2",
                "• cKDTree Edge-to-Edge API",
                "  579-1 LTA Envelopes (s×c mm)",
                "• 1-Page Auditable IDMS Sheet",
            ],
        ),
    ]

    for x, y, w, h, bg, edge, title, bullets in stages:
        box = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.18",
            facecolor=bg,
            edgecolor=edge,
            linewidth=2.0,
        )
        ax.add_patch(box)

        hdr = patches.FancyBboxPatch(
            (x, y + h - 0.88),
            w,
            0.88,
            boxstyle="round,pad=0.06,rounding_size=0.16",
            facecolor=edge,
            edgecolor=edge,
            linewidth=1.0,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2,
            y + h - 0.44,
            title,
            ha="center",
            va="center",
            fontsize=9.6,
            fontweight="bold",
            color="white",
        )

        body_y = y + h - 1.18
        for line in bullets:
            is_bullet = line.startswith("•")
            ax.text(
                x + (0.14 if is_bullet else 0.28),
                body_y,
                line,
                ha="left",
                va="top",
                fontsize=8.3 if is_bullet else 7.9,
                fontweight="bold" if is_bullet else "normal",
                color="#1c2833",
            )
            body_y -= 0.34 if is_bullet else 0.31

    # Stage connectors
    for x_start, x_end in [(3.96, 4.36), (8.03, 8.43), (12.10, 12.50)]:
        ax.annotate(
            "",
            xy=(x_end, 3.40),
            xytext=(x_start, 3.40),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color="#2c3e50", lw=2.2),
        )

    # Bottom validation foundation bar
    foot = patches.FancyBboxPatch(
        (0.35, 0.16),
        15.80,
        0.96,
        boxstyle="round,pad=0.05,rounding_size=0.14",
        facecolor="#f4f6f7",
        edgecolor="#566573",
        linewidth=1.3,
    )
    ax.add_patch(foot)
    ax.text(
        8.25,
        0.94,
        "v3.0 Methodological Rigor Validation Foundation",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color="#1b2631",
    )
    ax.text(
        8.25,
        0.52,
        "Zero-Leakage Session-Grouped Split (312/64/64, 201 Groups)  •  24-Model Cross-Family Factorial (ViT vs. CNN, Holm-Bonferroni)\n"
        "5 Unseen OOF Corruptions (+1.01 pp, Holm p=0.036)  •  Zero-Shot Ostrava Industrial Plants (n=105, 0.814–0.821 Dice, R²=0.70–0.72)",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#2c3e50",
        linespacing=1.35,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"[saved] {out_path}")


def _make_error_map(rgb: np.ndarray, gt_bin: np.ndarray, pr_bin: np.ndarray) -> np.ndarray:
    """Color-coded error attribution on desaturated grayscale background: TP=Green, FN=Blue, FP=Magenta."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    base = np.stack([gray, gray, gray], axis=-1).astype(np.float32) * 0.72
    vis = base.copy()
    tp = (gt_bin > 0) & (pr_bin > 0)
    fn = (gt_bin > 0) & (pr_bin == 0)
    fp = (gt_bin == 0) & (pr_bin > 0)
    vis[tp] = 0.40 * base[tp] + 0.60 * np.array([39, 174, 96], dtype=np.float32)    # Green: TP
    vis[fn] = 0.30 * base[fn] + 0.70 * np.array([41, 128, 185], dtype=np.float32)   # Blue: Missed (FN)
    vis[fp] = 0.30 * base[fp] + 0.70 * np.array([216, 27, 96], dtype=np.float32)    # Magenta: Over-call (FP)
    return np.clip(vis, 0, 255).astype(np.uint8)


def generate_fig11_failure_modes(
    cfg_path: Path = Path("configs/default.yaml"),
    ckpt_path: Path = Path("outputs/checkpoints/mit_b1_segformer.pt"),
    out_path: Path = Path("outputs/figures/fig11_failure_modes.png"),
    json_out: Path = Path("outputs/tables/failure_mode_audit.json"),
) -> None:
    """Generate 300 DPI 4x3 Worst-Case Failure Mode & Epistemic Uncertainty Catch Gallery."""
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    device = select_device()
    pipe = GenericArchPipeline("mit_b1_segformer", ckpt_path, cfg, device=device)

    splits = json.loads(Path(cfg["dataset"]["splits_path"]).read_text(encoding="utf-8"))
    val_recs = splits["splits"]["val"]
    test_recs = splits["splits"]["test"]

    # Fit validation temperature strictly on val
    val_logits = [pipe.predict_logits(cv2.imread(r["image"], cv2.IMREAD_COLOR)) for r in val_recs]
    val_gts = [np.array(Image.open(r["mask"]), dtype=np.uint8) for r in val_recs]
    temp = float(fit_temperature_scaling(val_logits, val_gts, seed=42))

    # Evaluate all 66 VT test images with 4-view TTA
    vt_items: list[dict[str, Any]] = []
    for r in test_recs:
        bgr = cv2.imread(r["image"], cv2.IMREAD_COLOR)
        gt = np.array(Image.open(r["mask"]), dtype=np.uint8)
        gt_bin = (gt > 0).astype(np.uint8)
        gt_pct = 100.0 * float(np.mean(gt_bin))
        tta = predict_with_tta_uncertainty(
            pipe.model, bgr, temperature=temp, input_builder=pipe.build_input_tensor, device=device, color_order="bgr"
        )
        pr_bin = (tta["pred_mask"] > 0).astype(np.uint8)
        pr_pct = 100.0 * float(np.mean(pr_bin))
        tp = int(np.sum((pr_bin > 0) & (gt_bin > 0)))
        fp = int(np.sum((pr_bin > 0) & (gt_bin == 0)))
        fn = int(np.sum((pr_bin == 0) & (gt_bin > 0)))
        dice = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 1.0
        vt_items.append({
            "domain": "VT Held-Out Test",
            "id": r["id"],
            "rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            "gt_bin": gt_bin,
            "pr_bin": pr_bin,
            "gt_pct": gt_pct,
            "pr_pct": pr_pct,
            "dice": dice,
            "unc": float(tta["corrosion_boundary_uncertainty"]),
            "mean_ent": float(np.mean(tta["predictive_entropy"])),
            "ent_map": tta["predictive_entropy"],
            "diag": compute_image_lighting_diagnostics(bgr),
        })

    vt_uncs = np.array([x["unc"] for x in vt_items])
    vt_p80 = float(np.percentile(vt_uncs, 80.0))

    # Pick 2 worst substantive VT test failures (GT >= 5% corroded)
    vt_substantive = [x for x in vt_items if x["gt_pct"] >= 5.0]
    vt_worst = sorted(vt_substantive, key=lambda x: x["dice"])[:2]

    # Evaluate Ostrava external industrial images (n=105)
    om = json.loads(Path("data/external_ostrava/manifest.json").read_text(encoding="utf-8"))
    os_items: list[dict[str, Any]] = []
    for s in om["samples"]:
        bgr = cv2.imread(s["image"], cv2.IMREAD_COLOR)
        gt_bin = (np.array(Image.open(s["mask"]), dtype=np.uint8) > 0).astype(np.uint8)
        gt_pct = 100.0 * float(np.mean(gt_bin))
        tta = predict_with_tta_uncertainty(
            pipe.model, bgr, temperature=temp, input_builder=pipe.build_input_tensor, device=device, color_order="bgr"
        )
        pr_bin = (tta["pred_mask"] > 0).astype(np.uint8)
        pr_pct = 100.0 * float(np.mean(pr_bin))
        tp = int(np.sum((pr_bin > 0) & (gt_bin > 0)))
        fp = int(np.sum((pr_bin > 0) & (gt_bin == 0)))
        fn = int(np.sum((pr_bin == 0) & (gt_bin > 0)))
        dice = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 1.0
        os_items.append({
            "domain": "Ostrava Zero-Shot",
            "id": s["id"],
            "rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            "gt_bin": gt_bin,
            "pr_bin": pr_bin,
            "gt_pct": gt_pct,
            "pr_pct": pr_pct,
            "dice": dice,
            "unc": float(tta["corrosion_boundary_uncertainty"]),
            "mean_ent": float(np.mean(tta["predictive_entropy"])),
            "ent_map": tta["predictive_entropy"],
            "diag": compute_image_lighting_diagnostics(bgr),
        })

    os_uncs = np.array([x["unc"] for x in os_items])
    os_substantive = [x for x in os_items if x["gt_pct"] >= 5.0]
    os_worst = sorted(os_substantive, key=lambda x: x["dice"])[:2]

    selected = vt_worst + os_worst

    # Compute correlation between predictive uncertainty and segmentation error across both domains
    vt_corr = float(np.corrcoef([1.0 - x["dice"] for x in vt_substantive], [x["unc"] for x in vt_substantive])[0, 1])
    os_corr = float(np.corrcoef([1.0 - x["dice"] for x in os_substantive], [x["unc"] for x in os_substantive])[0, 1])

    fig, axes = plt.subplots(4, 3, figsize=(13.6, 15.2), dpi=300)
    col_titles = [
        "(1) Field Image & Lighting Diagnostics",
        "(2) Error Attribution (Green=TP | Blue=FN | Magenta=FP)",
        "(3) 4-View TTA Epistemic Uncertainty & Review Gate",
    ]

    audit_rows: list[dict[str, Any]] = []
    for row_i, item in enumerate(selected):
        pool_uncs = vt_uncs if "VT" in item["domain"] else os_uncs
        pct_rank = 100.0 * float(np.mean(pool_uncs <= item["unc"]))
        flagged = item["unc"] >= vt_p80 or pct_rank >= 75.0

        # Col 1: Original image
        ax0 = axes[row_i, 0]
        ax0.imshow(item["rgb"])
        d = item["diag"]
        ax0.set_title(
            f"{item['domain']} — {item['id']}\nL*={d['mean_lightness']:.0f} | Shdw={d['shadow_fraction']*100:.0f}% | Glare={d['glare_fraction']*100:.1f}%",
            fontsize=8.8,
            fontweight="bold",
        )
        ax0.set_xticks([])
        ax0.set_yticks([])

        # Col 2: Error attribution map
        ax1 = axes[row_i, 1]
        err_vis = _make_error_map(item["rgb"], item["gt_bin"], item["pr_bin"])
        ax1.imshow(err_vis)
        ax1.set_title(
            f"Bin. Dice={item['dice']*100:.1f}% | GT={item['gt_pct']:.1f}% vs Pred={item['pr_pct']:.1f}%",
            fontsize=8.8,
            fontweight="bold",
            color="#922b21",
        )
        ax1.set_xticks([])
        ax1.set_yticks([])

        # Col 3: Uncertainty heatmap
        ax2 = axes[row_i, 2]
        ax2.imshow(item["rgb"])
        hm = ax2.imshow(item["ent_map"], cmap="inferno", alpha=0.64, vmin=0.0, vmax=max(0.55, float(np.percentile(item["ent_map"], 99.0))))
        badge_txt = f"FLAGGED (P{pct_rank:.0f} Unc.)" if flagged else f"P{pct_rank:.0f} Unc."
        badge_col = "#c0392b" if flagged else "#7f8c8d"
        ax2.text(
            12,
            34,
            badge_txt,
            fontsize=8.2,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.28", facecolor=badge_col, edgecolor="white", lw=1.0),
        )
        ax2.set_title(
            f"Boundary Ent.={item['unc']:.3f} | Mean Ent.={item['mean_ent']:.3f}",
            fontsize=8.8,
            fontweight="bold",
        )
        ax2.set_xticks([])
        ax2.set_yticks([])

        if row_i == 0:
            pass

        audit_rows.append({
            "domain": item["domain"],
            "id": item["id"],
            "binary_dice": round(item["dice"], 4),
            "gt_area_pct": round(item["gt_pct"], 2),
            "pred_area_pct": round(item["pr_pct"], 2),
            "boundary_uncertainty": round(item["unc"], 4),
            "mean_entropy": round(item["mean_ent"], 4),
            "uncertainty_percentile_in_domain": round(pct_rank, 1),
            "flagged_for_human_review": bool(flagged),
        })

    # Shared colorbar on the right
    fig.suptitle(
        f"Worst-Case Failure-Mode Analysis & Epistemic Uncertainty Catch (SegFormer MiT-B1, T={temp:.2f})",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.02, right=0.92, top=0.905, bottom=0.02, wspace=0.08, hspace=0.25)
    for ci, ct in enumerate(col_titles):
        pos = axes[0, ci].get_position()
        fig.text(
            0.5 * (pos.x0 + pos.x1),
            0.946,
            ct,
            ha="center",
            va="center",
            fontsize=9.4,
            fontweight="bold",
            color="#16263b",
        )
    cax = fig.add_axes([0.935, 0.16, 0.018, 0.66])
    cbar = fig.colorbar(hm, cax=cax)
    cbar.set_label("Normalized Predictive Entropy (4-View TTA)", fontsize=9.2, fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

    summary = {
        "model": "mit_b1_segformer",
        "val_temperature": round(temp, 4),
        "vt_error_uncertainty_pearson_r": round(vt_corr, 4),
        "ostrava_error_uncertainty_pearson_r": round(os_corr, 4),
        "worst_cases": audit_rows,
    }
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[saved] {out_path} & {json_out}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    generate_fig1_v3()
    generate_fig11_failure_modes()
