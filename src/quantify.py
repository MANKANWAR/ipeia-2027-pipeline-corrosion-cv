"""Spatial quantification of corrosion masks for API 570 / API 579-1 / SSPC-VIS 2 screening (v2.0).

Converts 3-class pixel segmentation masks (0=Intact, 1=Coating Degradation,
2=Active Surface Corrosion) into calibrated area percentages, connected-component
defect cluster dimensions (pixels and mm), ASTM D610 / SSPC-VIS 2 rust grades,
and automated API 570 Ultrasonic Testing (UT) inspection priority flags.

v2.0 Precision Engineering Upgrades:
1. Automatic Magnetic ArUco Fiducial Scale Calibration (`detect_aruco_scale`,
   `stamp_synthetic_aruco_marker`) with subpixel corner refinement and seamless
   fallback to the reference NPS 6 Schedule 40 pipe OD scaling.
2. True Contour Edge-to-Edge Euclidean Spacing & API 579-1 Part 5/6 LTA
   Interaction Screening (`analyze_lta_interactions`) with Union-Find grouping
   into Combined LTA Envelopes.
3. Foreground Metallic / Pipe ROI Sensitivity Adjustment
   (`estimate_metallic_roi_mask`) to prevent sky, overexposed background voids,
   and black borders from diluting ASTM D610 corroded area percentages.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree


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


def _generate_aruco_bitmap(dictionary: Any, marker_id: int, marker_px: int) -> np.ndarray:
    """Generate a square grayscale ArUco marker image across OpenCV 4.x/5.x APIs."""
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(dictionary, int(marker_id), int(marker_px))
    return cv2.aruco.drawMarker(dictionary, int(marker_id), int(marker_px))


def stamp_synthetic_aruco_marker(
    image_bgr: np.ndarray,
    marker_px: int = 64,
    marker_id: int = 0,
    position: tuple[int, int] | None = None,
    quiet_zone_px: int | None = None,
    dict_id: int = cv2.aruco.DICT_4X4_50,
) -> np.ndarray:
    """Stamp a synthetic physical magnetic ArUco fiducial tag onto a copy of `image_bgr`.

    Adds a clean white quiet-zone border around the exact `marker_px x marker_px`
    ArUco bitmap so subpixel corner detectors can calibrate scale to <1% error.
    """
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"Expected BGR image shape (H, W, 3), got {image_bgr.shape}")
    if marker_px < 16:
        raise ValueError(f"marker_px must be >= 16, got {marker_px}")

    out = image_bgr.copy()
    h, w = out.shape[:2]
    qz = int(quiet_zone_px) if quiet_zone_px is not None else max(12, marker_px // 4)
    tag_size = int(marker_px) + 2 * qz

    if tag_size > min(h, w):
        qz = max(2, (min(h, w) - int(marker_px)) // 2)
        tag_size = int(marker_px) + 2 * qz
        if tag_size > min(h, w):
            raise ValueError(
                f"Marker size ({marker_px} px) with quiet zone does not fit in image ({h}x{w})."
            )

    dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
    marker_gray = _generate_aruco_bitmap(dictionary, int(marker_id), int(marker_px))

    tag = np.full((tag_size, tag_size), 255, dtype=np.uint8)
    tag[qz : qz + marker_px, qz : qz + marker_px] = marker_gray
    tag_bgr = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)

    # Subtle 1-px outer plaque edge well outside the quiet zone for realistic magnetic tag appearance
    if qz >= 6:
        cv2.rectangle(tag_bgr, (0, 0), (tag_size - 1, tag_size - 1), (110, 110, 110), 1)

    if position is None:
        margin = max(16, min(h, w) // 24)
        x0 = max(0, w - tag_size - margin)
        y0 = max(0, h - tag_size - margin)
    else:
        x0 = int(np.clip(position[0], 0, w - tag_size))
        y0 = int(np.clip(position[1], 0, h - tag_size))

    out[y0 : y0 + tag_size, x0 : x0 + tag_size] = tag_bgr
    return out


def _empty_aruco_result(marker_size_mm: float, dict_name: str = "DICT_4X4_50") -> dict[str, Any]:
    """Return consistent JSON-serializable payload when no ArUco fiducial is detected."""
    return {
        "detected": False,
        "calibration_source": "reference_pipe_od",
        "dictionary": dict_name,
        "marker_id": None,
        "marker_size_mm": round(float(marker_size_mm), 3),
        "mean_side_px": None,
        "corner_perimeter_px": None,
        "side_lengths_px": [],
        "perspective_ratio": None,
        "mm_per_px": None,
        "corners_px": [],
        "num_markers_detected": 0,
    }


def _detect_markers_compat(
    gray: np.ndarray, dictionary: Any, params: Any
) -> tuple[list[np.ndarray], np.ndarray | None]:
    """Run ArUco detection across OpenCV 4.7+/5.x (`ArucoDetector`) and legacy APIs."""
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(dictionary, params)
        corners, ids, _ = detector.detectMarkers(gray)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
    return list(corners) if corners is not None else [], ids


def detect_aruco_scale(
    image_bgr: np.ndarray | None,
    marker_size_mm: float = 25.0,
    dict_id: int = cv2.aruco.DICT_4X4_50,
    target_shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Detect a physical ArUco fiducial marker (`DICT_4X4_50`) and compute exact `mm_per_px`.

    Uses fast subpixel detection followed by local AprilTag-grade subpixel edge refinement
    on the detected marker ROI for <0.1% scale accuracy under rotation and mild perspective.
    If `target_shape = (mask_h, mask_w)` differs from `image_bgr.shape[:2]`, corner coordinates
    are mapped into `target_shape` pixel space before computing `mm_per_px`.
    """
    if marker_size_mm <= 0:
        raise ValueError(f"marker_size_mm must be > 0, got {marker_size_mm}")

    dict_name = "DICT_4X4_50" if dict_id == cv2.aruco.DICT_4X4_50 else f"DICT_{dict_id}"
    if image_bgr is None or image_bgr.size == 0 or not hasattr(cv2, "aruco"):
        return _empty_aruco_result(marker_size_mm, dict_name)

    if image_bgr.ndim == 3:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    elif image_bgr.ndim == 2:
        gray = image_bgr
    else:
        return _empty_aruco_result(marker_size_mm, dict_name)

    img_h, img_w = gray.shape[:2]
    dictionary = cv2.aruco.getPredefinedDictionary(dict_id)

    # Stage 1: Fast global detection with subpixel corner refinement
    params = cv2.aruco.DetectorParameters()
    params.minMarkerPerimeterRate = 0.015
    if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 50
        params.cornerRefinementMinAccuracy = 0.01

    corners, ids = _detect_markers_compat(gray, dictionary, params)
    used_global_apriltag = False
    if (ids is None or len(ids) == 0 or len(corners) == 0) and hasattr(
        cv2.aruco, "CORNER_REFINE_APRILTAG"
    ):
        # Fallback: AprilTag quad-edge detector handles thin quiet zones, dark rusty
        # backgrounds, and markers close to image borders where adaptive thresholding fails.
        ap_global = cv2.aruco.DetectorParameters()
        ap_global.minMarkerPerimeterRate = 0.015
        ap_global.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        corners, ids = _detect_markers_compat(gray, dictionary, ap_global)
        used_global_apriltag = True

    if ids is None or len(ids) == 0 or len(corners) == 0:
        return _empty_aruco_result(marker_size_mm, dict_name)

    ids_flat = np.asarray(ids).reshape(-1)

    # Select largest marker by perimeter for highest geometric SNR
    best_idx = 0
    best_perim = -1.0
    for idx, c in enumerate(corners):
        pts_cand = np.asarray(c, dtype=np.float64).reshape(4, 2)
        perim = float(
            sum(np.linalg.norm(pts_cand[(k + 1) % 4] - pts_cand[k]) for k in range(4))
        )
        if perim > best_perim:
            best_perim = perim
            best_idx = idx

    best_id = int(ids_flat[best_idx])
    best_pts = np.asarray(corners[best_idx], dtype=np.float64).reshape(4, 2)

    # Stage 2: High-precision local AprilTag edge refinement on padded marker ROI
    if not used_global_apriltag and hasattr(cv2.aruco, "CORNER_REFINE_APRILTAG"):
        est_side = max(16.0, best_perim / 4.0)
        pad = int(max(16, round(0.6 * est_side)))
        x_min = max(0, int(math.floor(float(np.min(best_pts[:, 0])))) - pad)
        y_min = max(0, int(math.floor(float(np.min(best_pts[:, 1])))) - pad)
        x_max = min(img_w, int(math.ceil(float(np.max(best_pts[:, 0])))) + pad)
        y_max = min(img_h, int(math.ceil(float(np.max(best_pts[:, 1])))) + pad)

        crop = gray[y_min:y_max, x_min:x_max]
        if crop.shape[0] >= 24 and crop.shape[1] >= 24:
            ap_params = cv2.aruco.DetectorParameters()
            ap_params.minMarkerPerimeterRate = 0.015
            ap_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
            crop_corners, crop_ids = _detect_markers_compat(crop, dictionary, ap_params)
            if crop_ids is not None and len(crop_ids) > 0:
                crop_ids_flat = np.asarray(crop_ids).reshape(-1)
                matches = np.where(crop_ids_flat == best_id)[0]
                if len(matches) > 0:
                    refined = np.asarray(crop_corners[int(matches[0])], dtype=np.float64).reshape(4, 2)
                    refined[:, 0] += float(x_min)
                    refined[:, 1] += float(y_min)
                    best_pts = refined

    # Map corner coordinates to target mask resolution if different from image_bgr
    if target_shape is not None and (int(target_shape[0]), int(target_shape[1])) != (img_h, img_w):
        scale_x = float(target_shape[1]) / float(img_w)
        scale_y = float(target_shape[0]) / float(img_h)
        best_pts = best_pts.copy()
        best_pts[:, 0] *= scale_x
        best_pts[:, 1] *= scale_y

    sides = [float(np.linalg.norm(best_pts[(k + 1) % 4] - best_pts[k])) for k in range(4)]
    perimeter_px = float(sum(sides))
    mean_side_px = perimeter_px / 4.0
    if mean_side_px <= 1e-6:
        return _empty_aruco_result(marker_size_mm, dict_name)

    min_side = min(sides)
    max_side = max(sides)
    perspective_ratio = max_side / min_side if min_side > 1e-6 else 1.0
    mm_per_px = float(marker_size_mm) / mean_side_px

    return {
        "detected": True,
        "calibration_source": "aruco_fiducial",
        "dictionary": dict_name,
        "marker_id": best_id,
        "marker_size_mm": round(float(marker_size_mm), 3),
        "mean_side_px": round(mean_side_px, 3),
        "corner_perimeter_px": round(perimeter_px, 2),
        "side_lengths_px": [round(s, 3) for s in sides],
        "perspective_ratio": round(perspective_ratio, 4),
        "mm_per_px": round(mm_per_px, 6),
        "corners_px": [[round(float(x), 2), round(float(y), 2)] for x, y in best_pts],
        "num_markers_detected": int(len(ids_flat)),
    }


def estimate_metallic_roi_mask(
    image_bgr: np.ndarray,
    pred_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate a conservative foreground metallic/structural ROI boolean mask.

    Excludes clear upper-frame blue sky, smooth overexposed upper-frame sky/voids,
    and pure-black border-connected masked margins, while ALWAYS retaining 100%
    of predicted corrosion pixels (`pred_mask > 0`) so ASTM D610 percentages are
    never underestimated or distorted by background sky/void pixels.
    """
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"Expected BGR image shape (H, W, 3), got {image_bgr.shape}")

    img = image_bgr
    if pred_mask is not None and pred_mask.shape[:2] != img.shape[:2]:
        img = cv2.resize(
            img,
            (int(pred_mask.shape[1]), int(pred_mask.shape[0])),
            interpolation=cv2.INTER_AREA,
        )

    h, w = img.shape[:2]
    total_px = int(h * w)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)

    b_ch = img[:, :, 0].astype(np.int16)
    r_ch = img[:, :, 2].astype(np.int16)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True

    upper_border = np.zeros((h, w), dtype=bool)
    upper_border[0, :] = True
    upper_rows = max(1, int(0.60 * h))
    upper_border[:upper_rows, 0] = True
    upper_border[:upper_rows, -1] = True

    bg_mask = np.zeros((h, w), dtype=bool)
    morph_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # 1. Pure-black border-connected letterbox / masked voids (>= 0.5% of image)
    black_raw = (v_ch <= 8).astype(np.uint8)
    n_blk, lbl_blk, stats_blk, _ = cv2.connectedComponentsWithStats(black_raw, connectivity=8)
    min_blk_area = max(16, int(0.005 * total_px))
    for i in range(1, n_blk):
        if int(stats_blk[i, cv2.CC_STAT_AREA]) >= min_blk_area:
            comp = lbl_blk == i
            if np.any(comp & border_mask):
                bg_mask |= comp

    # 2. Clear blue sky: blue-dominant, smooth texture, upper-border connected (>= 1.0% area)
    sky_raw = (
        (h_ch >= 96)
        & (h_ch <= 130)
        & (s_ch >= 45)
        & (v_ch >= 130)
        & ((b_ch - r_ch) >= 25)
    ).astype(np.uint8)
    sky_raw = cv2.morphologyEx(sky_raw, cv2.MORPH_CLOSE, morph_k)
    n_sky, lbl_sky, stats_sky, _ = cv2.connectedComponentsWithStats(sky_raw, connectivity=8)
    min_sky_area = max(32, int(0.010 * total_px))
    for i in range(1, n_sky):
        if int(stats_sky[i, cv2.CC_STAT_AREA]) >= min_sky_area:
            comp = lbl_sky == i
            if np.any(comp & upper_border) and float(grad_mag[comp].mean()) < 45.0:
                bg_mask |= comp

    # 3. Overexposed blown-out upper sky/void: very high V, very low S, smooth, upper-half centroid
    over_raw = ((v_ch >= 240) & (s_ch <= 28)).astype(np.uint8)
    over_raw = cv2.morphologyEx(over_raw, cv2.MORPH_CLOSE, morph_k)
    n_ov, lbl_ov, stats_ov, cent_ov = cv2.connectedComponentsWithStats(over_raw, connectivity=8)
    min_ov_area = max(48, int(0.015 * total_px))
    for i in range(1, n_ov):
        if int(stats_ov[i, cv2.CC_STAT_AREA]) >= min_ov_area:
            comp = lbl_ov == i
            cy = float(cent_ov[i, 1])
            if (
                np.any(comp & upper_border)
                and cy < 0.55 * float(h)
                and float(grad_mag[comp].mean()) < 35.0
            ):
                bg_mask |= comp

    roi_mask = ~bg_mask

    # Guarantee 100% retention of predicted corrosion pixels
    if pred_mask is not None:
        roi_mask |= pred_mask > 0

    return roi_mask


def _empty_lta_envelope() -> dict[str, Any]:
    """Return consistent empty Combined LTA Envelope dict when no clusters exist."""
    return {
        "dims_mm": [0.0, 0.0],
        "combined_s_mm": 0.0,
        "combined_c_mm": 0.0,
        "combined_area_mm2": 0.0,
        "combined_area_curved_mm2": 0.0,
        "envelope_area_mm2": 0.0,
        "bbox_px": [0, 0, 0, 0],
        "member_cluster_ids": [],
        "num_members": 0,
        "is_merged": False,
    }


def _resolve_cluster_label(labels: np.ndarray, cluster: dict[str, Any]) -> int | None:
    """Resolve a cluster's connected-component integer ID inside `labels` using its bbox."""
    x, y, bw, bh = [int(v) for v in cluster["bbox_px"]]
    roi = labels[y : y + bh, x : x + bw]
    if roi.size == 0:
        return None
    unique_vals, counts = np.unique(roi[roi > 0], return_counts=True)
    if unique_vals.size == 0:
        return None
    target_area = int(cluster["area_px"])
    best_idx = int(np.argmin(np.abs(counts - target_area)))
    return int(unique_vals[best_idx])


def _extract_contour_points(
    labels: np.ndarray,
    cc_label: int,
    bbox_px: list[int],
) -> np.ndarray:
    """Extract all boundary pixels (outer + inner hole contours) for a cluster."""
    x, y, bw, bh = [int(v) for v in bbox_px]
    comp_roi = (labels[y : y + bh, x : x + bw] == cc_label).astype(np.uint8)
    contours, _ = cv2.findContours(comp_roi, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if not contours:
        ys, xs = np.nonzero(comp_roi)
        if ys.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        pts = np.column_stack([xs + x, ys + y]).astype(np.float64)
        return pts
    pts = np.vstack(contours).reshape(-1, 2).astype(np.float64)
    pts[:, 0] += float(x)
    pts[:, 1] += float(y)
    return pts


def analyze_lta_interactions(
    labels: np.ndarray,
    clusters: list[dict[str, Any]],
    mm_per_px: float,
    curved_factor: float = 1.0,
    max_clusters: int = 25,
    spacing_limit_mm: float = 25.4,
    length_ratio: float = 0.5,
    cluster_label_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Compute true contour edge-to-edge spacing and API 579-1 Part 5/6 LTA interaction envelopes.

    Evaluates exact contour-to-contour Euclidean spacing between the top `max_clusters`
    corrosion clusters (default 25) via exact k-d tree boundary search, then groups
    interacting defects via Union-Find when:
        edge_spacing_mm <= max(max(L_i, L_j) * length_ratio, spacing_limit_mm)
    where L_i = max(width_mm_i, height_mm_i) and default spacing_limit_mm = 25.4 mm (1 in).
    """
    rule_params = {
        "max_clusters": int(max_clusters),
        "spacing_limit_mm": round(float(spacing_limit_mm), 3),
        "length_ratio": round(float(length_ratio), 3),
    }

    if not clusters:
        return {
            "min_edge_spacing_mm": None,
            "num_evaluated_clusters": 0,
            "num_interacting_pairs": 0,
            "num_lta_groups": 0,
            "num_merged_lta_groups": 0,
            "largest_lta_envelope_mm": _empty_lta_envelope(),
            "lta_groups": [],
            "interacting_pairs": [],
            "rule_params": rule_params,
        }

    n_eval = min(len(clusters), max(1, int(max_clusters)))
    top_clusters = clusters[:n_eval]
    mm2_per_px = float(mm_per_px) * float(mm_per_px)

    # Extract exact boundary contours & build cKDTree per cluster
    contour_pts: list[np.ndarray] = []
    trees: list[cKDTree | None] = []
    for idx, cl in enumerate(top_clusters):
        cc_lbl = (
            int(cluster_label_ids[idx])
            if (cluster_label_ids is not None and idx < len(cluster_label_ids))
            else _resolve_cluster_label(labels, cl)
        )
        if cc_lbl is None:
            pts = np.empty((0, 2), dtype=np.float64)
        else:
            pts = _extract_contour_points(labels, cc_lbl, cl["bbox_px"])
        contour_pts.append(pts)
        trees.append(cKDTree(pts) if pts.shape[0] > 0 else None)

    # Disjoint-Set (Union-Find) for LTA interaction grouping
    parent = list(range(n_eval))

    def find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def union(u: int, v: int) -> None:
        ru, rv = find(u), find(v)
        if ru != rv:
            if ru < rv:
                parent[rv] = ru
            else:
                parent[ru] = rv

    min_edge_mm: float | None = None
    interacting_pairs: list[dict[str, Any]] = []

    char_lengths_mm = [
        max(float(c["width_mm"]), float(c["height_mm"])) for c in top_clusters
    ]

    for i in range(n_eval):
        if trees[i] is None:
            continue
        for j in range(i + 1, n_eval):
            if trees[j] is None:
                continue
            # Query smaller point set against larger tree for speed (exact Euclidean distance)
            if contour_pts[j].shape[0] <= contour_pts[i].shape[0]:
                dists, _ = trees[i].query(contour_pts[j], k=1)  # type: ignore[union-attr]
            else:
                dists, _ = trees[j].query(contour_pts[i], k=1)  # type: ignore[union-attr]

            edge_px = float(np.min(dists))
            edge_mm = edge_px * float(mm_per_px)

            if min_edge_mm is None or edge_mm < min_edge_mm:
                min_edge_mm = edge_mm

            rel_thresh = max(char_lengths_mm[i], char_lengths_mm[j]) * float(length_ratio)
            eff_thresh = max(rel_thresh, float(spacing_limit_mm))

            if edge_mm <= eff_thresh + 1e-9:
                union(i, j)
                interacting_pairs.append(
                    {
                        "cluster_ids": [
                            int(top_clusters[i]["cluster_id"]),
                            int(top_clusters[j]["cluster_id"]),
                        ],
                        "edge_spacing_px": round(edge_px, 3),
                        "edge_spacing_mm": round(edge_mm, 2),
                        "threshold_mm": round(eff_thresh, 2),
                    }
                )

    interacting_pairs.sort(key=lambda p: p["edge_spacing_mm"])

    # Build Combined LTA Envelopes from Union-Find components
    grouped_indices: dict[int, list[int]] = {}
    for idx in range(n_eval):
        root = find(idx)
        grouped_indices.setdefault(root, []).append(idx)

    lta_groups: list[dict[str, Any]] = []
    for member_idxs in grouped_indices.values():
        members = [top_clusters[k] for k in member_idxs]
        x_min = min(int(c["bbox_px"][0]) for c in members)
        y_min = min(int(c["bbox_px"][1]) for c in members)
        x_max = max(int(c["bbox_px"][0]) + int(c["bbox_px"][2]) for c in members)
        y_max = max(int(c["bbox_px"][1]) + int(c["bbox_px"][3]) for c in members)

        comb_w_px = x_max - x_min
        comb_h_px = y_max - y_min
        comb_s_mm = round(comb_w_px * float(mm_per_px), 2)
        comb_c_mm = round(comb_h_px * float(mm_per_px), 2)
        total_member_px = sum(int(c["area_px"]) for c in members)
        comb_area_mm2 = round(total_member_px * mm2_per_px, 2)
        comb_area_curved_mm2 = round(total_member_px * mm2_per_px * float(curved_factor), 2)
        env_area_mm2 = round(comb_w_px * comb_h_px * mm2_per_px, 2)
        member_ids = sorted(int(c["cluster_id"]) for c in members)

        lta_groups.append(
            {
                "dims_mm": [comb_s_mm, comb_c_mm],
                "combined_s_mm": comb_s_mm,
                "combined_c_mm": comb_c_mm,
                "combined_area_mm2": comb_area_mm2,
                "combined_area_curved_mm2": comb_area_curved_mm2,
                "envelope_area_mm2": env_area_mm2,
                "bbox_px": [x_min, y_min, comb_w_px, comb_h_px],
                "member_cluster_ids": member_ids,
                "num_members": len(member_ids),
                "is_merged": len(member_ids) > 1,
            }
        )

    lta_groups.sort(
        key=lambda g: (g["combined_area_mm2"], g["envelope_area_mm2"]),
        reverse=True,
    )
    for gid, grp in enumerate(lta_groups, start=1):
        grp["group_id"] = gid

    num_merged = sum(1 for g in lta_groups if g["is_merged"])
    largest_env = dict(lta_groups[0]) if lta_groups else _empty_lta_envelope()

    return {
        "min_edge_spacing_mm": round(min_edge_mm, 2) if min_edge_mm is not None else None,
        "num_evaluated_clusters": n_eval,
        "num_interacting_pairs": len(interacting_pairs),
        "num_lta_groups": len(lta_groups),
        "num_merged_lta_groups": num_merged,
        "largest_lta_envelope_mm": largest_env,
        "lta_groups": lta_groups,
        "interacting_pairs": interacting_pairs,
        "rule_params": rule_params,
    }


def quantify_corrosion_mask(
    mask: np.ndarray,
    cfg: dict[str, Any],
    image_bgr: np.ndarray | None = None,
    marker_size_mm: float = 25.0,
    min_cluster_px: int = 10,
    lta_max_clusters: int = 25,
    lta_spacing_limit_mm: float = 25.4,
    lta_length_ratio: float = 0.5,
) -> dict[str, Any]:
    """Convert a 3-class segmentation mask (H, W) into calibrated engineering metrics.

    Preserves 100% backward compatibility with all v1 keys while adding:
      - Automatic ArUco fiducial scale calibration (`calibration_source`, `aruco_calibration`)
      - True contour edge-to-edge spacing & API 579-1 Part 5/6 LTA interaction envelopes
        (`min_edge_spacing_mm`, `num_interacting_pairs`, `num_lta_groups`,
        `largest_lta_envelope_mm`, `lta_interaction`)
      - Foreground metallic ROI sensitivity adjustment (`roi_coverage_fraction`,
        `pct_total_corroded_roi_adjusted`, `sspc_vis2_grade_roi_adjusted`)
    """
    # Legacy positional compatibility: quantify_corrosion_mask(mask, cfg, min_cluster_px)
    if isinstance(image_bgr, (int, np.integer)):
        min_cluster_px = int(image_bgr)
        image_bgr = None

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

    # Scale calibration: Automatic ArUco fiducial if detected, else reference pipe OD fallback
    qcfg = cfg["quantification"]
    pipe_od_mm = float(qcfg["pipe_od_mm"])
    span_frac = float(qcfg["assumed_pipe_span_fraction"])
    fallback_mm_per_px = pipe_od_mm / (span_frac * float(w))

    aruco_calib = detect_aruco_scale(
        image_bgr=image_bgr,
        marker_size_mm=marker_size_mm,
        target_shape=(h, w),
    )
    if aruco_calib["detected"] and aruco_calib["mean_side_px"] is not None:
        mm_per_px = float(marker_size_mm) / float(aruco_calib["mean_side_px"])
        calibration_source = "aruco_fiducial"
    else:
        mm_per_px = fallback_mm_per_px
        calibration_source = "reference_pipe_od"

    mm2_per_px = mm_per_px * mm_per_px
    # Approximate arc-length foreshortening factor over +/- 60 deg visible cylinder face:
    # (2*pi/3) / (2*sin(pi/3)) = 1.2092
    curved_factor = (
        (math.pi / 3.0) / math.sin(math.pi / 3.0)
        if qcfg.get("cylindrical_correction", True)
        else 1.0
    )

    # Connected-component cluster analysis on combined corrosion mask (classes 1 and 2)
    any_corr_bin = (mask > 0).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        any_corr_bin, connectivity=8
    )

    cluster_records: list[tuple[int, dict[str, Any]]] = []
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
        cluster_records.append(
            (
                int(lbl),
                {
                    "area_px": area_px,
                    "area_mm2": round(area_mm2, 2),
                    "area_curved_mm2": round(area_mm2 * curved_factor, 2),
                    "active_px": comp_active_px,
                    "degradation_px": comp_degrad_px,
                    "dominant_class": dominant_class,
                    "dominant_label": (
                        "Active Corrosion" if dominant_class == 2 else "Coating Degradation"
                    ),
                    "bbox_px": [x, y, bw, bh],
                    "width_mm": round(bw * mm_per_px, 2),
                    "height_mm": round(bh * mm_per_px, 2),
                    "centroid_px": [round(cx, 1), round(cy, 1)],
                },
            )
        )

    cluster_records.sort(key=lambda item: item[1]["area_px"], reverse=True)
    cluster_label_ids = [lbl for lbl, _ in cluster_records]
    clusters = [rec for _, rec in cluster_records]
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

    # Minimum nearest-neighbor centroid spacing (preserved v1 metric)
    min_spacing_mm: float | None = None
    if len(clusters) >= 2:
        pts = np.array([c["centroid_px"] for c in clusters[:50]], dtype=np.float64)
        dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        np.fill_diagonal(dists, np.inf)
        min_spacing_mm = round(float(np.min(dists)) * mm_per_px, 2)

    # v2.0: Exact contour edge-to-edge spacing & API 579-1 Part 5/6 LTA interaction screening
    lta_cfg = qcfg.get("lta_interaction", {})
    eff_max_clusters = int(lta_cfg.get("max_clusters", lta_max_clusters))
    eff_spacing_limit = float(lta_cfg.get("spacing_limit_mm", lta_spacing_limit_mm))
    eff_length_ratio = float(lta_cfg.get("length_ratio", lta_length_ratio))

    lta_interaction = analyze_lta_interactions(
        labels=labels,
        clusters=clusters,
        mm_per_px=mm_per_px,
        curved_factor=curved_factor,
        max_clusters=eff_max_clusters,
        spacing_limit_mm=eff_spacing_limit,
        length_ratio=eff_length_ratio,
        cluster_label_ids=cluster_label_ids,
    )

    # Full-frame ASTM D610 / SSPC-VIS 2 rating & API 570 UT priority
    rust_grade, grade_range = compute_sspc_vis2_grade(pct_total_corroded)
    dist_suffix = determine_distribution_suffix(clusters, pct_total_corroded, total_px)
    sspc_rating = f"{rust_grade}-{dist_suffix}" if dist_suffix != "None" else str(rust_grade)
    ut_flag, ut_action = assign_ut_priority_flag(
        pct_total_corroded=pct_total_corroded,
        pct_active_corrosion=pct_active,
        largest_active_mm2=largest_active_mm2,
        cfg=cfg,
    )

    # v2.0: Foreground metallic/structural ROI sensitivity adjustment
    if image_bgr is not None:
        roi_mask = estimate_metallic_roi_mask(image_bgr, pred_mask=mask)
        roi_px = int(np.sum(roi_mask))
        roi_coverage_fraction = float(roi_px) / float(total_px) if total_px > 0 else 1.0
        pct_total_roi = (100.0 * corroded_px / roi_px) if roi_px > 0 else 0.0
        pct_active_roi = (100.0 * active_px / roi_px) if roi_px > 0 else 0.0
        roi_grade, _ = compute_sspc_vis2_grade(pct_total_roi)
        roi_suffix = determine_distribution_suffix(
            clusters, pct_total_roi, roi_px if roi_px > 0 else total_px
        )
        roi_rating = f"{roi_grade}-{roi_suffix}" if roi_suffix != "None" else str(roi_grade)
        roi_estimated = True
    else:
        roi_coverage_fraction = 1.0
        pct_total_roi = pct_total_corroded
        pct_active_roi = pct_active
        roi_grade = rust_grade
        roi_rating = sspc_rating
        roi_estimated = False

    return {
        # --- v1 Backward-Compatible Keys (unchanged names & semantics) ---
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
        # --- v2.0 Calibration, LTA Interaction & ROI Sensitivity Keys ---
        "calibration_source": calibration_source,
        "aruco_calibration": aruco_calib,
        "min_edge_spacing_mm": lta_interaction["min_edge_spacing_mm"],
        "num_interacting_pairs": lta_interaction["num_interacting_pairs"],
        "num_lta_groups": lta_interaction["num_lta_groups"],
        "largest_lta_envelope_mm": lta_interaction["largest_lta_envelope_mm"],
        "lta_interaction": lta_interaction,
        "roi_estimated": roi_estimated,
        "roi_coverage_fraction": round(roi_coverage_fraction, 4),
        "pct_total_corroded_roi_adjusted": round(pct_total_roi, 3),
        "pct_active_corrosion_roi_adjusted": round(pct_active_roi, 3),
        "sspc_vis2_grade_roi_adjusted": roi_grade,
        "sspc_vis2_rating_roi_adjusted": roi_rating,
    }
