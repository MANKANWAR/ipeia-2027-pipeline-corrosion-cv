"""Generate 300 DPI Figure 10: Scene-Leakage Sensitivity Audit & Controlled 2x2 x 3-Seed Factorial Rigor."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_fig10(
    leakage_path: Path = Path("outputs/tables/leakage_sensitivity_audit.json"),
    factorial_path: Path = Path("outputs/factorial_v3/factorial_results.json"),
    out_path: Path = Path("outputs/figures/fig10_factorial_and_leakage_rigor.png"),
) -> None:
    leak = json.loads(leakage_path.read_text(encoding="utf-8"))
    fac = json.loads(factorial_path.read_text(encoding="utf-8"))
    cs = fac["cell_summary"]
    ps = fac["paired_statistics_holm"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1,
        3,
        figsize=(18.2, 5.8),
        dpi=300,
        gridspec_kw={"width_ratios": [1.05, 1.25, 1.05]},
    )

    # ------------------------------------------------------------------
    # Panel (a): Same-Scene Leakage Inflation on Original Image-Level Split
    # ------------------------------------------------------------------
    m_keys = [
        ("mobilenetv2_unet", "MobileNetV2\nU-Net"),
        ("resnet34_deeplabv3plus", "DeepLabV3+\n(R34)"),
        ("dl_only", "ResNet34\nU-Net"),
        ("mit_b1_segformer", "SegFormer\nMiT-B1"),
        ("corrfusion_net", "CorrFusion-\nNet"),
        ("corrfusion_former", "CorrFusion-\nFormer"),
    ]
    x1 = np.arange(len(m_keys))
    w1 = 0.36
    sh_vals = [leak["models"][k]["shared_session_miou"] * 100.0 for k, _ in m_keys]
    dj_vals = [leak["models"][k]["disjoint_session_miou"] * 100.0 for k, _ in m_keys]
    gaps = [leak["models"][k]["leakage_gap_pp"] for k, _ in m_keys]

    ax1.bar(x1 - w1 / 2, sh_vals, w1, label=f"Session-Shared (n={leak['n_shared']})", color="#e67e22", edgecolor="#1c2833", lw=0.6)
    ax1.bar(x1 + w1 / 2, dj_vals, w1, label=f"Session-Disjoint (n={leak['n_disjoint']})", color="#2980b9", edgecolor="#1c2833", lw=0.6)
    for i, (sv, dv, g) in enumerate(zip(sh_vals, dj_vals, gaps)):
        ax1.text(i, max(sv, dv) + 0.55, f"+{g:.2f} pp", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#922b21")

    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in m_keys], fontsize=7.8)
    ax1.set_ylabel("Held-Out Test 3-Class mIoU (%)", fontsize=9.8, fontweight="bold")
    ax1.set_ylim(63.0, 74.0)
    ax1.set_title("(a) Inspection-Session Leakage Audit (Old Split)", fontsize=10.8, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True)

    # ------------------------------------------------------------------
    # Panel (b): 2x2 x 3-Seed Controlled Factorial (Grouped Split + Ostrava)
    # ------------------------------------------------------------------
    cells = [
        ("segformer_noaug", "SegFormer 3-Ch (No Aug)", "#3498db"),
        ("segformer_physaug", "SegFormer 3-Ch (+PhysAug)", "#1e8449"),
        ("corrfusion_noaug", "CorrFusion 6-Ch (No Aug)", "#d35400"),
        ("corrfusion_physaug", "CorrFusion 6-Ch (+PhysAug)", "#7d3c98"),
    ]
    suites = [
        ("clean_miou", "Clean Grouped\n(n=64 mIoU)"),
        ("in_fam_mean_miou", "In-Family Stress\n(4 Cond. mIoU)"),
        ("oof_mean_miou", "Out-of-Family\n(5 Corr. mIoU)"),
        ("ostrava_bin_dice", "Zero-Shot Ostrava\n(n=105 Dice)"),
    ]
    x2 = np.arange(len(suites))
    w2 = 0.19
    offsets = [-1.5 * w2, -0.5 * w2, 0.5 * w2, 1.5 * w2]

    for (ck, clbl, col), off in zip(cells, offsets):
        means = [cs[ck][sk]["mean"] * 100.0 for sk, _ in suites]
        sds = [cs[ck][sk]["sd"] * 100.0 for sk, _ in suites]
        bars = ax2.bar(
            x2 + off,
            means,
            w2,
            yerr=sds,
            capsize=2.5,
            label=clbl,
            color=col,
            edgecolor="#1c2833",
            lw=0.6,
            error_kw={"elinewidth": 1.0, "ecolor": "#1c2833"},
        )
        for b, m_v, s_v in zip(bars, means, sds):
            ax2.text(
                b.get_x() + b.get_width() / 2,
                m_v + s_v + 0.7,
                f"{m_v:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold",
                rotation=90,
            )

    # Annotate Holm-Bonferroni significance badges cleanly above each group
    sig_notes = [
        (0, "n.s.\n(p_holm≥0.16)"),
        (1, "3Ch+Aug > 6Ch+Aug\n(p_holm=0.0008***)"),
        (2, "3Ch+Aug > NoAug*\n& > 6Ch***"),
        (3, "3Ch > 6Ch\n(p_holm<1e-5***)"),
    ]
    for idx_s, note in sig_notes:
        top_y = max(cs[ck][suites[idx_s][0]]["mean"] * 100.0 + cs[ck][suites[idx_s][0]]["sd"] * 100.0 for ck, _, _ in cells)
        ax2.text(idx_s, top_y + 5.6, note, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1c2833")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([slbl for _, slbl in suites], fontsize=8.2)
    ax2.set_ylabel("Score (%, Mean ± SD, 3 Seeds)", fontsize=9.8, fontweight="bold")
    ax2.set_ylim(50.0, 99.0)
    ax2.set_title("(b) Controlled 2×2 × 3-Seed Factorial (Zero Leakage)", fontsize=10.8, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=7.3, frameon=True, ncol=2)

    # ------------------------------------------------------------------
    # Panel (c): Out-of-Family Corruption Breakdown (5 Unseen Corruptions)
    # ------------------------------------------------------------------
    oof_specs = [
        ("oof_defocus_miou", "Defocus\nBlur"),
        ("oof_jpeg_miou", "JPEG\n(Q=18)"),
        ("oof_wb_cool_miou", "Cool LED\nWB Cast"),
        ("oof_haze_miou", "Refinery\nSteam Haze"),
        ("oof_noise_miou", "High-ISO\nNoise"),
    ]
    x3 = np.arange(len(oof_specs))
    markers = ["o", "s", "^", "D"]
    for (ck, clbl, col), mk in zip(cells, markers):
        ys = [cs[ck][ok]["mean"] * 100.0 for ok, _ in oof_specs]
        es = [cs[ck][ok]["sd"] * 100.0 for ok, _ in oof_specs]
        lw = 2.4 if ck == "segformer_physaug" else 1.5
        ax3.errorbar(
            x3,
            ys,
            yerr=es,
            marker=mk,
            color=col,
            linewidth=lw,
            markersize=6.2,
            capsize=3.0,
            label=clbl,
        )

    ax3.set_xticks(x3)
    ax3.set_xticklabels([olbl for _, olbl in oof_specs], fontsize=8.0)
    ax3.set_ylabel("Out-of-Family 3-Class mIoU (%)", fontsize=9.8, fontweight="bold")
    ax3.set_ylim(51.8, 66.5)
    ax3.set_title("(c) Unseen Out-of-Family Corruptions (3 Seeds)", fontsize=10.8, fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(loc="lower right", fontsize=7.3, frameon=True, framealpha=0.95)

    fig.suptitle(
        "Methodological Rigor Audit: Session-Leakage Quantification & De-Confounded 2×2 × 3-Seed Factorial",
        fontsize=13.4,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    generate_fig10()
