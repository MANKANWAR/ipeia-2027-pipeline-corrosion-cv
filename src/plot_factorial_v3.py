"""Generate 300 DPI Figure 10: Scene-Leakage Audit & Complete 24-Model Cross-Family Factorial (Transformer vs. CNN)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_fig10(
    leakage_path: Path = Path("outputs/tables/leakage_sensitivity_audit.json"),
    tf_path: Path = Path("outputs/factorial_v3/factorial_results.json"),
    cnn_path: Path = Path("outputs/factorial_v3_cnn/factorial_results.json"),
    out_path: Path = Path("outputs/figures/fig10_factorial_and_leakage_rigor.png"),
) -> None:
    leak = json.loads(leakage_path.read_text(encoding="utf-8"))
    tf = json.loads(tf_path.read_text(encoding="utf-8"))
    cnn = json.loads(cnn_path.read_text(encoding="utf-8"))
    cs_tf = tf["cell_summary"]
    cs_cnn = cnn["cell_summary"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1,
        3,
        figsize=(18.6, 6.0),
        dpi=300,
        gridspec_kw={"width_ratios": [1.0, 1.38, 1.08]},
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
        ax1.text(i, max(sv, dv) + 0.50, f"+{g:.2f} pp", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#922b21")

    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in m_keys], fontsize=7.6)
    ax1.set_ylabel("Held-Out Test 3-Class mIoU (%)", fontsize=9.8, fontweight="bold")
    ax1.set_ylim(63.0, 74.0)
    ax1.set_title("(a) Inspection-Session Leakage Audit (Old Split)", fontsize=10.6, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True)

    # ------------------------------------------------------------------
    # Panel (b): 24-Model Cross-Family Zero-Leakage Factorial (3 Seeds Each)
    # ------------------------------------------------------------------
    # Show all 4 Transformer cells + top 2 CNN cells (ResNet34 NoAug & CorrFusion-Net +PhysAug)
    bar_specs = [
        (cs_tf, "segformer_noaug", "SegFormer 3-Ch (No Aug)", "#3498db"),
        (cs_tf, "segformer_physaug", "SegFormer 3-Ch (+PhysAug)", "#1e8449"),
        (cs_tf, "corrfusion_physaug", "CorrFusion-Former 6-Ch (+Aug)", "#8e44ad"),
        (cs_cnn, "resnet34_noaug", "ResNet34 U-Net 3-Ch (No Aug)", "#95a5a6"),
        (cs_cnn, "corrfusion_net_physaug", "CorrFusion-Net 6-Ch (+Aug)", "#c0392b"),
    ]
    suites = [
        ("clean_miou", "Clean Grouped\n(n=64 mIoU)"),
        ("in_fam_mean_miou", "In-Family Stress\n(4 Cond. mIoU)"),
        ("oof_mean_miou", "Out-of-Family\n(5 Corr. mIoU)"),
        ("ostrava_bin_dice", "Zero-Shot Ostrava\n(n=105 Dice)"),
    ]
    x2 = np.arange(len(suites))
    w2 = 0.155
    offsets = [-2 * w2, -1 * w2, 0.0, 1 * w2, 2 * w2]

    for (src_dict, ck, clbl, col), off in zip(bar_specs, offsets):
        means = [src_dict[ck][sk]["mean"] * 100.0 for sk, _ in suites]
        sds = [src_dict[ck][sk]["sd"] * 100.0 for sk, _ in suites]
        bars = ax2.bar(
            x2 + off,
            means,
            w2,
            yerr=sds,
            capsize=2.0,
            label=clbl,
            color=col,
            edgecolor="#1c2833",
            lw=0.55,
            error_kw={"elinewidth": 0.9, "ecolor": "#1c2833"},
        )
        for b, m_v, s_v in zip(bars, means, sds):
            ax2.text(
                b.get_x() + b.get_width() / 2,
                m_v + s_v + 0.65,
                f"{m_v:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.2,
                fontweight="bold",
                rotation=90,
            )

    sig_notes = [
        (0, "ViT > CNN\n(p_holm≤0.015*)"),
        (1, "3Ch+Aug > 6Ch***\n& > CNN (p<1e-6***)"),
        (2, "3Ch+Aug > All\n(p_holm≤0.036*)"),
        (3, "ViT > 6Ch*** &\n> CNN (p≤0.017*)"),
    ]
    for idx_s, note in sig_notes:
        top_y = max(sd_d[ck][suites[idx_s][0]]["mean"] * 100.0 + sd_d[ck][suites[idx_s][0]]["sd"] * 100.0 for sd_d, ck, _, _ in bar_specs)
        ax2.text(idx_s, top_y + 5.3, note, ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#1c2833")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([slbl for _, slbl in suites], fontsize=8.0)
    ax2.set_ylabel("Score (%, Mean ± SD, 3 Seeds)", fontsize=9.8, fontweight="bold")
    ax2.set_ylim(48.0, 99.0)
    ax2.set_title("(b) 24-Model Cross-Family Zero-Leakage Factorial", fontsize=10.6, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=6.9, frameon=True, ncol=2)

    # ------------------------------------------------------------------
    # Panel (c): Out-of-Family Corruption Profile (Transformer vs. CNN)
    # ------------------------------------------------------------------
    oof_specs = [
        ("oof_defocus_miou", "Defocus\nBlur"),
        ("oof_jpeg_miou", "JPEG\n(Q=18)"),
        ("oof_wb_cool_miou", "Cool LED\nWB Cast"),
        ("oof_haze_miou", "Refinery\nSteam Haze"),
        ("oof_noise_miou", "High-ISO\nNoise"),
    ]
    x3 = np.arange(len(oof_specs))
    markers = ["o", "s", "D", "^", "v"]
    for (src_dict, ck, clbl, col), mk in zip(bar_specs, markers):
        ys = [src_dict[ck][ok]["mean"] * 100.0 for ok, _ in oof_specs]
        es = [src_dict[ck][ok]["sd"] * 100.0 for ok, _ in oof_specs]
        lw = 2.4 if ck == "segformer_physaug" else 1.45
        ls = "--" if src_dict is cs_cnn else "-"
        ax3.errorbar(
            x3,
            ys,
            yerr=es,
            marker=mk,
            linestyle=ls,
            color=col,
            linewidth=lw,
            markersize=5.8,
            capsize=2.6,
            label=clbl,
        )

    ax3.set_xticks(x3)
    ax3.set_xticklabels([olbl for _, olbl in oof_specs], fontsize=7.8)
    ax3.set_ylabel("Out-of-Family 3-Class mIoU (%)", fontsize=9.8, fontweight="bold")
    ax3.set_ylim(40.0, 66.8)
    ax3.set_title("(c) Unseen Out-of-Family Corruptions (ViT vs. CNN)", fontsize=10.6, fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.95)

    fig.suptitle(
        "Methodological Rigor Audit: Session Leakage & Complete 24-Model Cross-Family Factorial (ViT vs. CNN, 3 Seeds)",
        fontsize=13.0,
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
