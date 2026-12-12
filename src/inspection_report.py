"""Publication-ready 300 DPI 1-Page Automated API 570 / API 579-1 Visual NDE Screening Report.

Renders a structured engineering inspection sheet combining:
  - Engineering header banner with calibration source and ASME Sec. V lighting compliance badge
  - 3-panel visual row: (1) Field Input + ArUco Fiducial, (2) 3-Class Segmentation +
    Combined API 579-1 LTA Envelopes, (3) Pixel-Wise Epistemic Uncertainty Heatmap
  - Bottom structured engineering summary box covering full-frame & ROI-adjusted area %,
    ASTM D610 / SSPC-VIS 2 rating, planar & cylindrical-corrected defect sizing, true contour
    edge-to-edge LTA interaction screening, confidence/review status, and color-coded
    API 570 follow-up UT priority action.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib.patches as mpatches
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
import numpy as np


def _overlay_3class_mask(image_rgb: np.ndarray, pred_mask: np.ndarray, alpha: float = 0.48) -> np.ndarray:
    """Blend 3-class segmentation mask onto RGB image using standardized repo palette."""
    out = image_rgb.astype(np.float32).copy()
    colors = {
        0: np.array([46, 204, 113], dtype=np.float32),   # Intact Coating (#2ecc71)
        1: np.array([241, 196, 15], dtype=np.float32),   # Coating Degradation (#f1c40f)
        2: np.array([231, 76, 60], dtype=np.float32),    # Active Surface Corrosion (#e74c3c)
    }
    alphas = {0: 0.12, 1: alpha, 2: min(0.62, alpha + 0.10)}
    for cls_id, col in colors.items():
        m = pred_mask == cls_id
        if np.any(m):
            a = alphas[cls_id]
            out[m] = (1.0 - a) * out[m] + a * col
    return np.clip(out, 0, 255).astype(np.uint8)


def _parse_lighting_diag(
    lighting_diag: dict[str, Any] | None,
    image_bgr: np.ndarray,
) -> dict[str, Any]:
    """Normalize diverse ASME Sec. V lighting diagnostic payloads (or compute image fallback).

    Supports both explicit pass/status dicts and the numeric schema produced by
    `src.uncertainty.compute_lighting_diagnostics` / `src.stress_test.compute_image_lighting_diagnostics`
    (`glare_fraction`, `shadow_fraction`, `mean_lightness`, `std_lightness` / `contrast_std`).
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    fallback_l = float(np.mean(lab[:, :, 0]))
    fallback_glare_pct = 100.0 * float(np.mean((hsv[:, :, 2] >= 235) & (hsv[:, :, 1] <= 35)))
    fallback_shadow_pct = 100.0 * float(np.mean(lab[:, :, 0] < 60))

    diag = lighting_diag or {}

    # Extract numeric highlights if present (otherwise use image-derived values)
    mean_l = None
    for key in (
        "mean_lightness",
        "mean_luminance",
        "mean_l",
        "mean_l_star",
        "mean_brightness",
        "brightness",
    ):
        if key in diag and diag[key] is not None:
            mean_l = float(diag[key])
            break
    if mean_l is None:
        mean_l = fallback_l

    glare_pct = None
    for key in ("glare_pct", "specular_pct", "overexposed_pct"):
        if key in diag and diag[key] is not None:
            glare_pct = float(diag[key])
            break
    if glare_pct is None and "glare_fraction" in diag and diag["glare_fraction"] is not None:
        glare_pct = 100.0 * float(diag["glare_fraction"])
    if glare_pct is None:
        glare_pct = fallback_glare_pct

    shadow_pct = None
    for key in ("shadow_pct", "underexposed_pct"):
        if key in diag and diag[key] is not None:
            shadow_pct = float(diag[key])
            break
    if shadow_pct is None and "shadow_fraction" in diag and diag["shadow_fraction"] is not None:
        shadow_pct = 100.0 * float(diag["shadow_fraction"])
    has_shadow_key = shadow_pct is not None
    if shadow_pct is None:
        shadow_pct = fallback_shadow_pct

    # Resolve PASS / CAUTION / FAIL status
    raw_status = None
    for key in ("status", "verdict", "asme_status", "lighting_status", "quality_flag", "grade"):
        if key in diag and diag[key] is not None:
            raw_status = str(diag[key]).strip().upper()
            break

    if raw_status is None:
        for key in ("passed", "asme_compliant", "asme_sec_v_pass", "lighting_ok", "is_adequate"):
            if key in diag and diag[key] is not None:
                raw_status = "PASS" if bool(diag[key]) else "FAIL"
                break

    if raw_status is None:
        # Derive ASME Sec. V Art. 9 screening verdict directly from numeric illumination metrics
        if mean_l < 55.0 or mean_l > 230.0 or glare_pct > 15.0 or shadow_pct > 45.0:
            status = "FAIL"
        elif mean_l < 80.0 or mean_l > 210.0 or glare_pct > 5.0 or shadow_pct > 25.0:
            status = "CAUTION"
        else:
            status = "PASS"
    elif any(tok in raw_status for tok in ("FAIL", "POOR", "INADEQUATE", "REJECT", "CRITICAL")):
        status = "FAIL"
    elif any(tok in raw_status for tok in ("WARN", "CAUTION", "MARGINAL", "MODERATE", "SUBOPTIMAL")):
        status = "CAUTION"
    else:
        status = "PASS"

    if has_shadow_key:
        detail = f"L*={mean_l:.0f} | Glare={glare_pct:.1f}% | Shdw={shadow_pct:.0f}%"
    else:
        detail = f"L*={mean_l:.0f} | Glare={glare_pct:.1f}%"

    color_map = {
        "PASS": ("#15803d", "#dcfce7", "#bbf7d0"),
        "CAUTION": ("#b45309", "#fef3c7", "#fde68a"),
        "FAIL": ("#b91c1c", "#fee2e2", "#fecaca"),
    }
    badge_bg, _, border_col = color_map.get(status, color_map["PASS"])
    return {
        "status": status,
        "detail": detail,
        "badge_bg": badge_bg,
        "border_col": border_col,
    }


def _evaluate_uncertainty_summary(
    uncertainty_map: np.ndarray | None,
    pred_mask: np.ndarray,
    quant_report: dict[str, Any],
) -> dict[str, Any]:
    """Compute display-ready uncertainty array and confidence/review verdict."""
    h, w = pred_mask.shape[:2]
    if uncertainty_map is None:
        unc = np.zeros((h, w), dtype=np.float32)
        return {
            "array": unc,
            "vmax": 1.0,
            "mean_unc": 0.0,
            "defect_unc": 0.0,
            "p95_unc": 0.0,
            "available": False,
            "verdict_short": "N/A (No Uncertainty Map)",
            "review_status": "Not Provided — Manual Verification Advised",
            "color": "#475569",
        }

    unc = np.asarray(uncertainty_map, dtype=np.float32)
    if unc.ndim == 3:
        unc = np.mean(unc, axis=-1)
    if unc.shape[:2] != (h, w):
        unc = cv2.resize(unc, (w, h), interpolation=cv2.INTER_LINEAR)
    unc = np.nan_to_num(unc, nan=0.0, posinf=1.0, neginf=0.0)
    unc = np.clip(unc, 0.0, None)

    raw_max = float(np.max(unc)) if unc.size > 0 else 1.0
    vmax = max(1.0986, raw_max) if raw_max > 1.001 else 1.0
    mean_unc = float(np.mean(unc))
    p95_unc = float(np.percentile(unc, 95))
    corr_sel = pred_mask > 0
    defect_unc = float(np.mean(unc[corr_sel])) if np.any(corr_sel) else mean_unc

    mean_norm = mean_unc / vmax
    defect_norm = defect_unc / vmax

    custom_verdict = quant_report.get("confidence_verdict") or quant_report.get("review_status")
    if custom_verdict:
        verdict_str = str(custom_verdict)
        upper_v = verdict_str.upper()
        if "LOW" in upper_v or "REVIEW" in upper_v or "REJECT" in upper_v:
            col = "#b91c1c"
            short = "LOW CONFIDENCE"
        elif "MOD" in upper_v or "CAUTION" in upper_v or "VERIFY" in upper_v:
            col = "#b45309"
            short = "MODERATE CONF."
        else:
            col = "#15803d"
            short = "HIGH CONFIDENCE"
        review_status = verdict_str
    else:
        if defect_norm >= 0.35 or mean_norm >= 0.25:
            short = "LOW CONFIDENCE"
            review_status = "LOW — API 570 Human Review Required"
            col = "#b91c1c"
        elif defect_norm >= 0.18 or mean_norm >= 0.12:
            short = "MODERATE CONF."
            review_status = "MODERATE — Verify Defect Boundaries"
            col = "#b45309"
        else:
            short = "HIGH CONFIDENCE"
            review_status = "HIGH — Auto-Screened Reliable"
            col = "#15803d"

    return {
        "array": unc,
        "vmax": vmax,
        "mean_unc": mean_unc,
        "defect_unc": defect_unc,
        "p95_unc": p95_unc,
        "available": True,
        "verdict_short": short,
        "review_status": review_status,
        "color": col,
    }


def _truncate(text: str, max_len: int) -> str:
    """Truncate text cleanly with ellipsis if longer than max_len."""
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


def generate_api570_inspection_sheet(
    image_bgr: np.ndarray,
    pred_mask: np.ndarray,
    quant_report: dict[str, Any],
    uncertainty_map: np.ndarray | None,
    lighting_diag: dict[str, Any] | None,
    out_path: str | Path,
    sample_id: str,
    model_name: str = "CorrFusion-Net",
) -> Path:
    """Render a crisp 300 DPI 1-Page Automated API 570 / API 579-1 Visual NDE Screening Report.

    Parameters
    ----------
    image_bgr : np.ndarray
        Field inspection input image in BGR uint8 format.
    pred_mask : np.ndarray
        3-class segmentation mask (H, W) with values {0: Intact, 1: Degradation, 2: Active}.
    quant_report : dict[str, Any]
        Output dictionary from `quantify_corrosion_mask(...)` (v1 or v2).
    uncertainty_map : np.ndarray | None
        2D pixel-wise epistemic uncertainty map (entropy/variance), or None.
    lighting_diag : dict[str, Any] | None
        ASME Sec. V lighting diagnostic dictionary, or None for automatic image-based check.
    out_path : str | Path
        Destination image path (e.g., `.png` or `.pdf`), saved at 300 DPI.
    sample_id : str
        Asset or inspection image identifier.
    model_name : str, optional
        Model label shown in the report header (default: `"CorrFusion-Net"`).

    Returns
    -------
    Path
        Resolved path to the saved 300 DPI inspection sheet.
    """
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if pred_mask.ndim != 2:
        raise ValueError(f"Expected 2D pred_mask, got shape {pred_mask.shape}")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"Expected BGR image_bgr (H, W, 3), got shape {image_bgr.shape}")

    mask_h, mask_w = pred_mask.shape[:2]
    if image_bgr.shape[:2] != (mask_h, mask_w):
        disp_bgr = cv2.resize(image_bgr, (mask_w, mask_h), interpolation=cv2.INTER_AREA)
    else:
        disp_bgr = image_bgr
    disp_rgb = cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2RGB)
    overlay_rgb = _overlay_3class_mask(disp_rgb, pred_mask, alpha=0.48)

    lighting = _parse_lighting_diag(lighting_diag, disp_bgr)
    unc_info = _evaluate_uncertainty_summary(uncertainty_map, pred_mask, quant_report)

    # Extract quantification fields safely (compatible with both v1 and v2 dicts)
    mm_per_px = float(quant_report.get("mm_per_px", 0.3867))
    cal_source = str(quant_report.get("calibration_source", "reference_pipe_od"))
    aruco_calib = quant_report.get("aruco_calibration") or {}
    aruco_detected = bool(aruco_calib.get("detected", False))

    if aruco_detected:
        marker_id = aruco_calib.get("marker_id", 0)
        marker_mm = float(aruco_calib.get("marker_size_mm", 25.0))
        cal_header_str = f"ArUco Fiducial (ID={marker_id}, {marker_mm:.0f} mm) — {mm_per_px:.4f} mm/px"
        cal_short_str = f"ArUco ID {marker_id} ({marker_mm:.0f} mm) | {mm_per_px:.4f} mm/px"
    else:
        ref_spec = str(quant_report.get("reference_pipe_spec", "NPS 6 Schedule 40"))
        cal_header_str = f"Ref. Pipe OD ({ref_spec}) — {mm_per_px:.4f} mm/px"
        cal_short_str = f"Ref. {ref_spec} | {mm_per_px:.4f} mm/px"

    pct_total = float(quant_report.get("pct_total_corroded", 0.0))
    pct_degrad = float(quant_report.get("pct_coating_degradation", 0.0))
    pct_active = float(quant_report.get("pct_active_corrosion", 0.0))
    roi_cov = float(quant_report.get("roi_coverage_fraction", 1.0))
    pct_total_roi = float(quant_report.get("pct_total_corroded_roi_adjusted", pct_total))

    sspc_rating = str(quant_report.get("sspc_vis2_rating", "N/A"))
    sspc_band = str(quant_report.get("sspc_vis2_area_band", ""))
    sspc_roi_rating = str(
        quant_report.get(
            "sspc_vis2_rating_roi_adjusted",
            quant_report.get("sspc_vis2_grade_roi_adjusted", sspc_rating),
        )
    )

    num_zones = int(quant_report.get("num_corrosion_zones", 0))
    num_active_zones = int(quant_report.get("num_active_zones", 0))
    tot_area_mm2 = float(quant_report.get("total_corroded_area_mm2", 0.0))
    tot_area_curved = float(quant_report.get("total_corroded_area_curved_mm2", tot_area_mm2))
    lg_mm2 = float(quant_report.get("largest_defect_mm2", 0.0))
    lg_curved = float(quant_report.get("largest_defect_curved_mm2", lg_mm2))
    lg_dims = quant_report.get("largest_defect_dims_mm") or [0.0, 0.0]
    lg_active_mm2 = float(quant_report.get("largest_active_defect_mm2", 0.0))

    min_cent_spacing = quant_report.get("min_cluster_spacing_mm")
    min_edge_spacing = quant_report.get("min_edge_spacing_mm")
    num_pairs = int(quant_report.get("num_interacting_pairs", 0))
    num_lta_groups = int(quant_report.get("num_lta_groups", 0))
    lta_block = quant_report.get("lta_interaction") or {}
    num_merged_lta = int(lta_block.get("num_merged_lta_groups", 0))
    lta_groups = lta_block.get("lta_groups") or []
    largest_lta = quant_report.get("largest_lta_envelope_mm") or {}

    ut_flag = str(quant_report.get("ut_priority_flag", "LOW")).upper()
    ut_action = str(
        quant_report.get(
            "ut_recommended_action",
            "Monitor during routine API 570 external visual inspection cycle.",
        )
    )

    # Create standalone Agg Figure (headless-safe & notebook-safe, exact 300 DPI)
    fig = Figure(figsize=(14.4, 9.4), dpi=300, facecolor="#ffffff")
    FigureCanvasAgg(fig)

    # Full-page background canvas axis for banners, cards, dividers, and structured typography
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg_ax.set_xlim(0.0, 1.0)
    bg_ax.set_ylim(0.0, 1.0)
    bg_ax.axis("off")

    # =========================================================================
    # 1. HEADER BANNER
    # =========================================================================
    hdr_box = FancyBboxPatch(
        (0.020, 0.876),
        0.960,
        0.106,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        facecolor="#13263d",
        edgecolor="#0f1d2f",
        linewidth=1.2,
    )
    bg_ax.add_patch(hdr_box)

    # Accent strip cleanly inset along bottom edge of header
    bg_ax.add_patch(
        FancyBboxPatch(
            (0.025, 0.8765),
            0.950,
            0.0055,
            boxstyle="round,pad=0.0,rounding_size=0.002",
            facecolor="#2e86ab",
            edgecolor="none",
        )
    )

    bg_ax.text(
        0.036,
        0.949,
        "IPEIA 2027 — Automated API 570 / API 579-1 Visual NDE Screening Report",
        fontsize=14.0,
        fontweight="bold",
        color="#ffffff",
        va="center",
        ha="left",
        family="sans-serif",
    )
    meta_line = (
        f"Asset / Sample ID: {_truncate(str(sample_id), 28)}    |    "
        f"Model: {_truncate(str(model_name), 24)}    |    "
        f"Calibration: {cal_header_str}"
    )
    bg_ax.text(
        0.036,
        0.906,
        meta_line,
        fontsize=9.1,
        color="#d7e6f5",
        va="center",
        ha="left",
        family="sans-serif",
    )

    # ASME Sec. V Lighting Check Badge (top-right of header banner)
    badge_x, badge_y, badge_w, badge_h = 0.778, 0.893, 0.188, 0.074
    lighting_badge = FancyBboxPatch(
        (badge_x, badge_y),
        badge_w,
        badge_h,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        facecolor=lighting["badge_bg"],
        edgecolor=lighting["border_col"],
        linewidth=1.5,
    )
    bg_ax.add_patch(lighting_badge)
    bg_ax.text(
        badge_x + badge_w / 2.0,
        badge_y + badge_h * 0.67,
        f"ASME SEC. V LIGHTING: {lighting['status']}",
        fontsize=8.3,
        fontweight="bold",
        color="#ffffff",
        ha="center",
        va="center",
    )
    bg_ax.text(
        badge_x + badge_w / 2.0,
        badge_y + badge_h * 0.28,
        lighting["detail"],
        fontsize=7.8,
        color="#f1f5f9",
        ha="center",
        va="center",
    )

    # =========================================================================
    # 2. TOP VISUAL ROW (3 MATCHED SQUARE PANELS)
    # =========================================================================
    panel_w = 0.268
    panel_h = 0.410
    panel_y = 0.422
    p1_x = 0.028
    p2_x = 0.340
    p3_x = 0.652

    # --- Panel 1: Input Image (+ ArUco box if detected) ---
    ax1 = fig.add_axes([p1_x, panel_y, panel_w, panel_h])
    ax1.imshow(disp_rgb)
    ax1.set_xticks([])
    ax1.set_yticks([])
    for spine in ax1.spines.values():
        spine.set_edgecolor("#94a3b8")
        spine.set_linewidth(1.1)
    ax1.set_title("(1) Field Input & Scale Reference", fontsize=10.2, fontweight="bold", color="#0f172a", pad=7)

    if aruco_detected and aruco_calib.get("corners_px"):
        corners_arr = np.asarray(aruco_calib["corners_px"], dtype=np.float64)
        poly = Polygon(
            corners_arr,
            closed=True,
            fill=False,
            edgecolor="#00e5ff",
            linewidth=2.2,
            zorder=5,
        )
        ax1.add_patch(poly)
        ax1.scatter(corners_arr[:, 0], corners_arr[:, 1], s=18, c="#ffeb3b", edgecolors="#0f172a", linewidths=0.7, zorder=6)
        cx_a = float(np.mean(corners_arr[:, 0]))
        cy_top = float(np.min(corners_arr[:, 1]))
        cy_bot = float(np.max(corners_arr[:, 1]))
        lbl_y = cy_top - 10.0 if cy_top > 36.0 else min(mask_h - 10.0, cy_bot + 16.0)
        lbl_va = "bottom" if cy_top > 36.0 else "top"
        ax1.text(
            np.clip(cx_a, 62.0, mask_w - 62.0),
            lbl_y,
            f"ArUco ID {aruco_calib.get('marker_id', 0)} ({float(aruco_calib.get('marker_size_mm', 25.0)):.0f} mm)",
            color="#00e5ff",
            fontsize=7.6,
            fontweight="bold",
            ha="center",
            va=lbl_va,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", edgecolor="#00e5ff", alpha=0.88, lw=0.9),
            zorder=7,
        )

    if quant_report.get("roi_estimated") and roi_cov < 0.995:
        ax1.text(
            0.03,
            0.03,
            f"Structural ROI: {roi_cov * 100.0:.1f}%",
            transform=ax1.transAxes,
            fontsize=7.5,
            fontweight="bold",
            color="#ffffff",
            va="bottom",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", edgecolor="#64748b", alpha=0.82, lw=0.8),
        )

    bg_ax.text(
        p1_x + panel_w / 2.0,
        0.399,
        cal_short_str,
        fontsize=8.3,
        color="#334155",
        ha="center",
        va="center",
        fontweight="bold" if aruco_detected else "normal",
    )

    # --- Panel 2: 3-Class Segmentation + Interacting LTA Envelopes ---
    ax2 = fig.add_axes([p2_x, panel_y, panel_w, panel_h])
    ax2.imshow(overlay_rgb)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for spine in ax2.spines.values():
        spine.set_edgecolor("#94a3b8")
        spine.set_linewidth(1.1)
    ax2.set_title("(2) 3-Class Mask & API 579-1 LTA Envelopes", fontsize=10.2, fontweight="bold", color="#0f172a", pad=7)

    # Draw LTA envelopes: prioritize merged interacting envelopes, then top standalone LTA
    merged_groups = [g for g in lta_groups if g.get("is_merged")]
    groups_to_draw = merged_groups[:4] if merged_groups else lta_groups[:2]
    for grp in groups_to_draw:
        bx, by, bw_px, bh_px = [int(v) for v in grp["bbox_px"]]
        if bw_px <= 0 or bh_px <= 0:
            continue
        is_m = bool(grp.get("is_merged", False))
        edge_col = "#00f5ff" if is_m else "#ffffff"
        rect = Rectangle(
            (bx, by),
            bw_px,
            bh_px,
            linewidth=2.0 if is_m else 1.5,
            edgecolor=edge_col,
            facecolor="none",
            linestyle="--",
            zorder=5,
        )
        ax2.add_patch(rect)
        gid = grp.get("group_id", 1)
        s_mm = float(grp.get("combined_s_mm", 0.0))
        c_mm = float(grp.get("combined_c_mm", 0.0))
        n_mem = int(grp.get("num_members", 1))
        tag_txt = f"LTA-{gid}: {s_mm:.1f}×{c_mm:.1f}mm" + (f" (n={n_mem})" if is_m else "")
        tag_y = by - 5 if by > 24 else min(mask_h - 8, by + bh_px + 13)
        tag_va = "bottom" if by > 24 else "top"
        ax2.text(
            np.clip(bx + bw_px / 2.0, 58.0, mask_w - 58.0),
            tag_y,
            tag_txt,
            fontsize=7.2,
            fontweight="bold",
            color=edge_col,
            ha="center",
            va=tag_va,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#0f172a", edgecolor=edge_col, alpha=0.85, lw=0.8),
            zorder=6,
        )

    # Compact legend strip under Panel 2
    legend_handles = [
        mpatches.Patch(facecolor="#2ecc71", edgecolor="#1e8449", label="Intact"),
        mpatches.Patch(facecolor="#f1c40f", edgecolor="#b7950b", label="Degrad."),
        mpatches.Patch(facecolor="#e74c3c", edgecolor="#922b21", label="Active"),
        mpatches.Patch(facecolor="#0f172a", edgecolor="#00f5ff", linestyle="--", linewidth=1.2, label="LTA Env."),
    ]
    fig.legend(
        handles=legend_handles,
        loc="center",
        bbox_to_anchor=(p2_x + panel_w / 2.0, 0.399),
        ncol=4,
        frameon=False,
        fontsize=7.6,
        handlelength=1.1,
        handletextpad=0.35,
        columnspacing=0.75,
    )

    # --- Panel 3: Epistemic Uncertainty Heatmap ---
    ax3 = fig.add_axes([p3_x, panel_y, panel_w, panel_h])
    im_unc = ax3.imshow(unc_info["array"], cmap="inferno", vmin=0.0, vmax=unc_info["vmax"])
    ax3.set_xticks([])
    ax3.set_yticks([])
    for spine in ax3.spines.values():
        spine.set_edgecolor("#94a3b8")
        spine.set_linewidth(1.1)
    ax3.set_title("(3) Pixel-Wise Epistemic Uncertainty", fontsize=10.2, fontweight="bold", color="#0f172a", pad=7)

    # Confidence verdict pill overlaid neatly in bottom-left of Panel 3
    ax3.text(
        0.03,
        0.03,
        unc_info["verdict_short"],
        transform=ax3.transAxes,
        fontsize=7.7,
        fontweight="bold",
        color="#ffffff",
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=unc_info["color"], edgecolor="#ffffff", alpha=0.92, lw=0.9),
    )

    cax = fig.add_axes([p3_x + panel_w + 0.008, panel_y, 0.013, panel_h])
    cbar = fig.colorbar(im_unc, cax=cax)
    cbar.ax.tick_params(labelsize=7.6, colors="#334155")
    cbar.set_label("Uncertainty (Entropy / Var.)", fontsize=8.0, color="#334155", labelpad=5)

    unc_caption = (
        f"Mean: {unc_info['mean_unc']:.3f} | Defect: {unc_info['defect_unc']:.3f} | P95: {unc_info['p95_unc']:.3f}"
        if unc_info["available"]
        else "Uncertainty map not supplied"
    )
    bg_ax.text(
        p3_x + panel_w / 2.0,
        0.399,
        unc_caption,
        fontsize=8.1,
        color="#334155",
        ha="center",
        va="center",
    )

    # =========================================================================
    # 3. BOTTOM STRUCTURED ENGINEERING SUMMARY BOX
    # =========================================================================
    card_x, card_y, card_w, card_h = 0.020, 0.038, 0.960, 0.338
    card_bg = FancyBboxPatch(
        (card_x, card_y),
        card_w,
        card_h,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        linewidth=1.3,
    )
    bg_ax.add_patch(card_bg)

    # Card sub-header bar
    card_hdr = FancyBboxPatch(
        (card_x, card_y + card_h - 0.038),
        card_w,
        0.038,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        facecolor="#1e3a5f",
        edgecolor="#1e3a5f",
        linewidth=0.8,
    )
    bg_ax.add_patch(card_hdr)
    bg_ax.text(
        card_x + 0.016,
        card_y + card_h - 0.019,
        "QUANTITATIVE ENGINEERING SUMMARY — API 570 / API 579-1 PART 5 & 6 / ASTM D610 SCREENING",
        fontsize=9.1,
        fontweight="bold",
        color="#ffffff",
        va="center",
        ha="left",
    )

    # Column vertical dividers
    div1_x = 0.342
    div2_x = 0.660
    for dx in (div1_x, div2_x):
        bg_ax.plot([dx, dx], [0.130, 0.326], color="#cbd5e1", linewidth=1.0)

    def _draw_kv_column(
        x_left: float,
        x_right: float,
        title: str,
        rows: list[tuple[str, str, str]],
    ) -> None:
        """Render a clean labeled key-value engineering column."""
        bg_ax.text(
            x_left,
            0.316,
            title,
            fontsize=8.5,
            fontweight="bold",
            color="#1e3a5f",
            ha="left",
            va="center",
        )
        bg_ax.plot([x_left, x_right], [0.303, 0.303], color="#94a3b8", linewidth=0.7)
        y_curr = 0.281
        y_step = 0.034
        for label, value, val_color in rows:
            bg_ax.text(
                x_left,
                y_curr,
                label,
                fontsize=8.4,
                color="#475569",
                ha="left",
                va="center",
            )
            bg_ax.text(
                x_right,
                y_curr,
                value,
                fontsize=8.5,
                fontweight="bold",
                color=val_color,
                ha="right",
                va="center",
            )
            y_curr -= y_step

    # Column 1: Area % & ASTM D610 / SSPC-VIS 2
    col1_rows = [
        ("Full-Frame Corroded:", f"{pct_total:.2f}%  (Intact: {100.0 - pct_total:.2f}%)", "#0f172a"),
        ("Active / Degradation:", f"{pct_active:.2f}% Active  |  {pct_degrad:.2f}% Degrad.", "#b91c1c" if pct_active > 3.0 else "#0f172a"),
        ("ROI-Adjusted Corroded:", f"{pct_total_roi:.2f}%  (ROI: {roi_cov * 100.0:.1f}%)", "#0f172a"),
        ("ASTM D610 / SSPC-VIS 2:", f"Grade {sspc_rating}  ({sspc_band})", "#1e3a5f"),
        ("ROI-Adjusted Rating:", f"Grade {sspc_roi_rating}", "#1e3a5f"),
    ]
    _draw_kv_column(0.036, div1_x - 0.014, "AREA PERCENTAGES & ASTM D610 / SSPC-VIS 2", col1_rows)

    # Column 2: Defect Clusters & Planar/Curved Sizing
    col2_rows = [
        ("Detected Defect Zones:", f"{num_zones} clusters  ({num_active_zones} active)", "#0f172a"),
        ("Total Corroded Area:", f"{tot_area_mm2:.1f} mm² planar  ({tot_area_curved:.1f} curved)", "#0f172a"),
        ("Largest Defect (Planar):", f"{lg_mm2:.1f} mm²  ({float(lg_dims[0]):.1f} × {float(lg_dims[1]):.1f} mm)", "#0f172a"),
        ("Largest Defect (Curved):", f"{lg_curved:.1f} mm²  (×{float(quant_report.get('cylindrical_curved_factor', 1.2092)):.3f})", "#0f172a"),
        ("Largest Active Defect:", f"{lg_active_mm2:.1f} mm²", "#b91c1c" if lg_active_mm2 >= 500.0 else "#0f172a"),
    ]
    _draw_kv_column(div1_x + 0.014, div2_x - 0.014, "DEFECT CLUSTERS & CALIBRATED SIZING", col2_rows)

    # Column 3: API 579-1 LTA Interaction & Confidence/Review Status
    min_edge_str = f"{float(min_edge_spacing):.2f} mm" if min_edge_spacing is not None else "N/A (<2 clusters)"
    min_cent_str = f"{float(min_cent_spacing):.2f} mm" if min_cent_spacing is not None else "N/A"
    if largest_lta and largest_lta.get("num_members", 0) > 0:
        lta_s = float(largest_lta.get("combined_s_mm", 0.0))
        lta_c = float(largest_lta.get("combined_c_mm", 0.0))
        lta_area = float(largest_lta.get("combined_area_mm2", 0.0))
        m_ids = largest_lta.get("member_cluster_ids", [])
        ids_disp = ",".join(str(x) for x in m_ids[:5]) + ("…" if len(m_ids) > 5 else "")
        lta_env_str = f"{lta_s:.1f}×{lta_c:.1f} mm ({lta_area:.0f} mm²)"
        lta_mem_str = f"IDs [{ids_disp}]" + (" (MERGED)" if largest_lta.get("is_merged") else " (Single)")
    else:
        lta_env_str = "None detected"
        lta_mem_str = "—"

    pair_lbl = "pair" if num_pairs == 1 else "pairs"
    grp_lbl = "group" if num_lta_groups == 1 else "groups"
    col3_rows = [
        ("True Min Edge Spacing:", f"{min_edge_str}  (Cent: {min_cent_str})", "#b91c1c" if (min_edge_spacing is not None and float(min_edge_spacing) <= 25.4) else "#0f172a"),
        ("Interacting LTA Pairs:", f"{num_pairs} {pair_lbl}  →  {num_lta_groups} {grp_lbl} ({num_merged_lta} merged)", "#b45309" if num_pairs > 0 else "#0f172a"),
        ("Largest LTA Envelope:", lta_env_str, "#0f172a"),
        ("Envelope Members:", lta_mem_str, "#334155"),
        ("AI Confidence / Review:", _truncate(unc_info["review_status"], 34), unc_info["color"]),
    ]
    _draw_kv_column(div2_x + 0.014, 0.964, "API 579-1 LTA INTERACTION & AI CONFIDENCE", col3_rows)

    # =========================================================================
    # 4. BOLD COLOR-CODED API 570 UT PRIORITY ACTION BANNER
    # =========================================================================
    ut_styles = {
        "HIGH": ("#b91c1c", "#7f1d1d", "HIGH PRIORITY"),
        "MODERATE": ("#d97706", "#92400e", "MODERATE PRIORITY"),
        "LOW": ("#15803d", "#14532d", "LOW PRIORITY"),
    }
    ut_bg, ut_edge, ut_label = ut_styles.get(ut_flag, ut_styles["LOW"])

    ut_bar = FancyBboxPatch(
        (0.034, 0.052),
        0.932,
        0.064,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        facecolor=ut_bg,
        edgecolor=ut_edge,
        linewidth=1.6,
    )
    bg_ax.add_patch(ut_bar)

    # Left dark pill for priority flag
    ut_pill = FancyBboxPatch(
        (0.044, 0.062),
        0.242,
        0.044,
        boxstyle="round,pad=0.0,rounding_size=0.006",
        facecolor=ut_edge,
        edgecolor="#ffffff",
        linewidth=0.9,
    )
    bg_ax.add_patch(ut_pill)
    bg_ax.text(
        0.165,
        0.084,
        f"API 570 UT ACTION: {ut_label}",
        fontsize=9.3,
        fontweight="bold",
        color="#ffffff",
        ha="center",
        va="center",
    )
    bg_ax.text(
        0.304,
        0.084,
        _truncate(ut_action, 108),
        fontsize=9.6,
        fontweight="bold",
        color="#ffffff",
        ha="left",
        va="center",
    )

    # =========================================================================
    # 5. STANDARDS FOOTNOTE
    # =========================================================================
    bg_ax.text(
        0.50,
        0.017,
        "Standards Alignment: API 570 (Piping Inspection) | API 579-1 / ASME FFS-1 Part 5 (LTA) & Part 6 (Pitting) | "
        "ASTM D610 / SSPC-VIS 2 | ASME BPVC Sec. V Art. 9.  Visual screening aid only — verify wall loss via certified UT.",
        fontsize=7.6,
        style="italic",
        color="#64748b",
        ha="center",
        va="center",
    )

    fig.savefig(out_file, dpi=300, facecolor="#ffffff")
    return out_file
