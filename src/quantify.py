"""Spatial quantification of corrosion masks for API 570 / API 579-1 / SSPC-VIS 2 screening.

Converts 3-class pixel segmentation masks (0=Intact, 1=Coating Degradation,
2=Active Surface Corrosion) into calibrated area percentages, connected-component
defect cluster dimensions (pixels and mm), ASTM D610 / SSPC-VIS 2 rust grades,
and automated API 570 Ultrasonic Testing (UT) inspection priority flags.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def compute_sspc_vis2_grade(pct_total_corroded: float) -> tuple[int, str]:
    """Map total corroded surface area % to ASTM D610 / SSPC-VIS 2 Rust Grade (0-10)."""
    p = max(0.0, float(pct_total_corroded))
    thresholds = [
        (0.01, 10, "<=0.01%"),
        (0.03, 9, ">0.01-0.03%"),
        (0.10, 8, ">0.03-0.10%"),
        (0.30, 7, ">0.10-0.30%"),
        (1.00, 6, ">0.30-1.00%"),
        (3.00, 5, ">1.00-3.00%"),
        (10.00, 4, ">3.00-10.00%"),
        (16.00, 3, ">10.0-16.0%"),
        (33.00, 2, ">16.0-33.0%"),
        (50.00, 1, ">33.0-50.0%"),
    ]
    for upper, grade, label in thresholds:
        if p <= upper:
            return grade, label
    return 0, ">50.0-100.0%"


def determine_distribution_suffix(
    clusters: list[dict[str, Any]],
    pct_total_corroded: float,
    image_area_px: int,
) -> str:
    """Assign ASTM D610 spatial distribution suffix: S (Spot), G (General), P (Pinpoint), H (Hybrid)."""
    if pct_total_corroded <= 0.01 or not clusters:
        return "None"

    areas = [c["area_px"] for c in clusters]
    total_corr_px = float(sum(areas))
    max_area_px = float(max(areas))
    largest_share = max_area_px / total_corr_px if total_corr_px > 0 else 0.0
    small_frac = sum(1 for a in areas if a < 0.0005 * image_area_px) / len(areas)

    if len(clusters) >= 8 and small_frac >= 0.75 and largest_share < 0.30:
        return "P"  # Pinpoint rusting
    if largest_share >= 0.55 and len(clusters) <= 5:
        return "S"  # Spot rusting
    if len(clusters) >= 6 and largest_share < 0.35:
        return "G"  # General rusting
    return "H"  # Hybrid rusting


def assign_ut_priority_flag(
    pct_total_corroded: float,
    pct_active_corrosion: float,
    largest_active_mm2: float,
    cfg: dict[str, Any],
) -> tuple[str, str]:
    """Assign API 570 follow-up UT thickness inspection priority flag."""
    t = cfg["quantification"]["ut_priority_thresholds"]
    if (
        pct_active_corrosion > float(t["moderate_max_active_pct"])
        or pct_total_corroded > float(t["moderate_max_total_pct"])
        or largest_active_mm2 >= 500.0
    ):
        return (
            "HIGH",
            "Schedule immediate API 570 follow-up UT thickness grid & API 579-1 FFS screening.",
        )
    if (
        pct_active_corrosion >= float(t["low_max_active_pct"])
        or pct_total_corroded >= float(t["low_max_total_pct"])
    ):
        return (
            "MODERATE",
            "Plan targeted NDE thickness spot check and coating spot repair at next turnaround.",
        )
    return (
        "LOW",
        "Monitor during routine API 570 external visual inspection cycle.",
    )


def quantify_corrosion_mask(
    mask: np.ndarray,
    cfg: dict[str, Any],
    min_cluster_px: int = 10,
) -> dict[str, Any]:
    """Convert a 3-class segmentation mask (H, W) into calibrated engineering metrics."""
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask.shape}")

    h, w = mask.shape
    total_px = int(h * w)
    intact_px = int(np.sum(mask == 0))
    degrad_px = int(np.sum(mask == 1))
    active_px = int(np.sum(mask == 2))
    corroded_px = degrad_px + active_px

    pct_intact = 100.0 * intact_px / total_px
    pct_degrad = 100.0 * degrad_px / total_px
    pct_active = 100.0 * active_px / total_px
    pct_total_corroded = 100.0 * corroded_px / total_px

    # Calibrated physical scaling assuming reference pipe diameter spans a nominal image fraction
    qcfg = cfg["quantification"]
    pipe_od_mm = float(qcfg["pipe_od_mm"])
    span_frac = float(qcfg["assumed_pipe_span_fraction"])
    mm_per_px = pipe_od_mm / (span_frac * float(w))
    mm2_per_px = mm_per_px * mm_per_px
    # Approximate arc-length foreshortening factor over +/- 60 deg visible cylinder face: (2*pi/3) / (2*sin(pi/3)) = 1.2092
    curved_factor = (math.pi / 3.0) / math.sin(math.pi / 3.0) if qcfg.get("cylindrical_correction", True) else 1.0

    # Connected-component cluster analysis on combined corrosion mask (classes 1 and 2)
    any_corr_bin = (mask > 0).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(any_corr_bin, connectivity=8)

    clusters: list[dict[str, Any]] = []
    for lbl in range(1, num_labels):
        area_px = int(stats[lbl, cv2.CC_STAT_AREA])
        if area_px < min_cluster_px:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[lbl, 0]), float(centroids[lbl, 1])

        comp_pixels = mask[labels == lbl]
        comp_active_px = int(np.sum(comp_pixels == 2))
        comp_degrad_px = int(np.sum(comp_pixels == 1))
        dominant_class = 2 if comp_active_px >= comp_degrad_px else 1

        area_mm2 = area_px * mm2_per_px
        clusters.append(
            {
                "area_px": area_px,
                "area_mm2": round(area_mm2, 2),
                "area_curved_mm2": round(area_mm2 * curved_factor, 2),
                "active_px": comp_active_px,
                "degradation_px": comp_degrad_px,
                "dominant_class": dominant_class,
                "dominant_label": "Active Corrosion" if dominant_class == 2 else "Coating Degradation",
                "bbox_px": [x, y, bw, bh],
                "width_mm": round(bw * mm_per_px, 2),
                "height_mm": round(bh * mm_per_px, 2),
                "centroid_px": [round(cx, 1), round(cy, 1)],
            }
        )

    clusters.sort(key=lambda c: c["area_px"], reverse=True)
    for idx, c in enumerate(clusters, start=1):
        c["cluster_id"] = idx

    # Active-only connected components for active defect sizing
    active_bin = (mask == 2).astype(np.uint8)
    n_act_lbl, _, act_stats, _ = cv2.connectedComponentsWithStats(active_bin, connectivity=8)
    active_areas = [
        int(act_stats[lbl, cv2.CC_STAT_AREA])
        for lbl in range(1, n_act_lbl)
        if int(act_stats[lbl, cv2.CC_STAT_AREA]) >= min_cluster_px
    ]
    largest_active_px = max(active_areas) if active_areas else 0
    largest_active_mm2 = largest_active_px * mm2_per_px

    if clusters:
        largest = clusters[0]
        largest_px = largest["area_px"]
        largest_mm2 = largest["area_mm2"]
        largest_curved_mm2 = largest["area_curved_mm2"]
        largest_bbox_px = largest["bbox_px"]
        largest_dims_mm = [largest["width_mm"], largest["height_mm"]]
    else:
        largest_px = 0
        largest_mm2 = 0.0
        largest_curved_mm2 = 0.0
        largest_bbox_px = [0, 0, 0, 0]
        largest_dims_mm = [0.0, 0.0]

    # Minimum nearest-neighbor centroid spacing (for API 579-1 LTA interaction context)
    min_spacing_mm: float | None = None
    if len(clusters) >= 2:
        pts = np.array([c["centroid_px"] for c in clusters[:50]], dtype=np.float64)
        dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        np.fill_diagonal(dists, np.inf)
        min_spacing_mm = round(float(np.min(dists)) * mm_per_px, 2)

    rust_grade, grade_range = compute_sspc_vis2_grade(pct_total_corroded)
    dist_suffix = determine_distribution_suffix(clusters, pct_total_corroded, total_px)
    sspc_rating = f"{rust_grade}-{dist_suffix}" if dist_suffix != "None" else str(rust_grade)
    ut_flag, ut_action = assign_ut_priority_flag(
        pct_total_corroded=pct_total_corroded,
        pct_active_corrosion=pct_active,
        largest_active_mm2=largest_active_mm2,
        cfg=cfg,
    )

    return {
        "reference_pipe_spec": qcfg["reference_pipe_spec"],
        "pipe_od_mm": pipe_od_mm,
        "mm_per_px": round(mm_per_px, 4),
        "cylindrical_curved_factor": round(curved_factor, 4),
        "pct_intact": round(pct_intact, 3),
        "pct_coating_degradation": round(pct_degrad, 3),
        "pct_active_corrosion": round(pct_active, 3),
        "pct_total_corroded": round(pct_total_corroded, 3),
        "total_corroded_area_mm2": round(corroded_px * mm2_per_px, 2),
        "total_corroded_area_curved_mm2": round(corroded_px * mm2_per_px * curved_factor, 2),
        "active_corrosion_area_mm2": round(active_px * mm2_per_px, 2),
        "num_corrosion_zones": len(clusters),
        "num_active_zones": len(active_areas),
        "largest_defect_px": largest_px,
        "largest_defect_mm2": round(largest_mm2, 2),
        "largest_defect_curved_mm2": round(largest_curved_mm2, 2),
        "largest_defect_bbox_px": largest_bbox_px,
        "largest_defect_dims_mm": largest_dims_mm,
        "largest_active_defect_mm2": round(largest_active_mm2, 2),
        "min_cluster_spacing_mm": min_spacing_mm,
        "sspc_vis2_grade": rust_grade,
        "sspc_vis2_rating": sspc_rating,
        "sspc_vis2_area_band": grade_range,
        "ut_priority_flag": ut_flag,
        "ut_recommended_action": ut_action,
        "clusters": clusters,
    }
