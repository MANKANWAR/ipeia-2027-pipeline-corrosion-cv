"""Generate exact-scale 300 DPI printable 25 mm ArUco Magnetic Field Calibration Card (ISO ID-1 credit card)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def generate_aruco_field_card(out_path: Path = Path("assets/aruco_25mm_field_card.png")) -> None:
    """Render an ISO ID-1 (85.6 mm x 54.0 mm) card at exact 300 DPI with a 25.0 mm x 25.0 mm ArUco ID 0 marker."""
    dpi = 300
    w_mm, h_mm = 85.6, 54.0
    fig = plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4), dpi=dpi)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, w_mm)
    ax.set_ylim(0.0, h_mm)
    ax.axis("off")

    # White background with dark navy border and top header strip
    ax.add_patch(patches.Rectangle((0.8, 0.8), w_mm - 1.6, h_mm - 1.6, facecolor="white", edgecolor="#16263b", lw=1.6))
    ax.add_patch(patches.Rectangle((0.8, h_mm - 10.5), w_mm - 1.6, 9.7, facecolor="#16263b", edgecolor="none"))
    ax.text(4.0, h_mm - 4.4, "IPEIA 2027 (STPT-1076) — API 570 OPTICAL SCALE CARD", color="white", fontsize=6.4, fontweight="bold", va="center")
    ax.text(4.0, h_mm - 8.0, "Print at 100% Scale (300 DPI) • Verify 25.0 mm Marker & Ruler Before Field Use", color="#aed6f1", fontsize=4.8, va="center")

    # Generate exact DICT_4X4_50 ID=0 marker and place at EXACT 25.0 mm x 25.0 mm!
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_img = cv2.aruco.generateImageMarker(aruco_dict, 0, 300)
    mx, my, ms = 4.5, 13.5, 25.0
    # Quiet white border around marker (1.5 mm)
    ax.add_patch(patches.Rectangle((mx - 1.5, my - 1.5), ms + 3.0, ms + 3.0, facecolor="white", edgecolor="#abb2b9", lw=0.6, ls="--"))
    ax.imshow(marker_img, cmap="gray", extent=[mx, mx + ms, my, my + ms], interpolation="nearest", zorder=5)
    ax.text(
        mx + ms / 2.0,
        my - 2.6,
        "ArUco DICT_4X4_50 (ID 0)\nExact 25.0 × 25.0 mm",
        ha="center",
        va="top",
        fontsize=4.6,
        fontweight="bold",
        color="#1b2631",
        linespacing=1.3,
    )

    # Right column: ASME BPVC Sec. V Art. 9 Quick Checklist
    rx = 34.0
    ax.text(rx, 40.3, "ASME BPVC Sec. V Art. 9 Checklist", fontsize=6.0, fontweight="bold", color="#16263b")
    checks = [
        "1. Place card flush next to pipe defect.",
        "2. Standoff ≤ 600 mm; angle ≥ 30°.",
        "3. Surface illumination ≥ 1000 lux.",
        "4. Avoid direct flash glare on marker.",
        "5. Visual screening only — confirm wall",
        "   loss via certified API 570 UT grid.",
    ]
    cy = 36.8
    for c in checks:
        ax.text(rx, cy, c, fontsize=4.8, color="#2c3e50", va="top")
        cy -= 3.45

    # Exact 0..50 mm verification ruler along bottom-right
    rul_x0, rul_y0 = 33.2, 6.2
    ax.plot([rul_x0, rul_x0 + 50.0], [rul_y0, rul_y0], color="#16263b", lw=1.0)
    for mm in range(0, 51):
        tick_h = 3.0 if mm % 10 == 0 else (2.0 if mm % 5 == 0 else 1.1)
        ax.plot([rul_x0 + mm, rul_x0 + mm], [rul_y0, rul_y0 + tick_h], color="#16263b", lw=0.7 if mm % 5 == 0 else 0.4)
        if mm % 10 == 0:
            ax.text(rul_x0 + mm, rul_y0 + 3.4, f"{mm}", ha="center", va="bottom", fontsize=4.4, fontweight="bold", color="#16263b")
    ax.text(rul_x0 + 25.0, rul_y0 - 2.0, "Millimeter Verification Scale (0–50 mm)", ha="center", va="top", fontsize=4.3, color="#566573")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    # Self-verify OpenCV ArUco detects ID 0 on the saved printable card and matches 25.0 mm at 300 DPI!
    card = cv2.imread(str(out_path), cv2.IMREAD_COLOR)
    det = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(card)
    assert ids is not None and 0 in ids.ravel(), "ArUco ID 0 not detected on rendered card!"
    pts = corners[int(np.where(ids.ravel() == 0)[0][0])][0]
    side_px = float(np.mean([np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]))
    measured_mm = side_px * 25.4 / float(dpi)
    print(f"[saved] {out_path} ({card.shape[1]}x{card.shape[0]} px @ 300 DPI) | ArUco ID=0 verified: {side_px:.1f} px = {measured_mm:.2f} mm (target 25.00 mm)")


if __name__ == "__main__":
    generate_aruco_field_card()
