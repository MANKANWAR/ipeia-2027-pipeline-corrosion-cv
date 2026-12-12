# 2027 IPEIA Student Poster Content (Submission ID: STPT-1076)

**Title:** Robust, Uncertainty-Aware Computer Vision for External Pipeline Corrosion Screening: Leakage-Safe Multi-Seed Ablation, Cross-Domain Transfer, Offline Edge Deployment, and API 570 / API 579-1 Quantification  
**Track:** 2027 IPEIA Conference & Exhibition — Student Poster Track  

---

<!-- POSTER_BODY_START -->
## 1. Problem & Motivation
External corrosion and coating breakdown threaten carbon-steel process piping. Under **API 570**, external visual inspection triggers Ultrasonic Testing (UT) and **API 579-1 / ASME FFS-1** evaluations. Yet human **ASTM D610 / SSPC-VIS 2** grading suffers subjectivity under glare, pipe shadows, and uncalibrated area estimates. We build a calibrated, offline-deployable visual NDE screening pipeline backed by leakage-safe multi-seed statistical evaluation.

## 2. Methodology & Methodological Rigor
We evaluated **9 pipelines** on 440 annotated carbon-steel images (DOI: `10.7294/16624663`; **Intact**, **Coating Degradation**, **Active Corrosion**) and **105 unseen Czech industrial plant photos** strictly zero-shot (Zenodo Ostrava, `10.5281/zenodo.11235637`):
- **Leakage-Safe Grouped Split:** Auditing the Virginia Tech dataset revealed `36/66` test images shared inspection sessions with training, inflating mIoU by `+1.01` to `+2.26 pp`. We built a zero-leakage session-grouped split (`312/64/64`, `0` shared sessions).
- **Controlled 2×2 × 3-Seed Factorial (12 T4 GPU runs):** Decoupled 6-channel CIELAB residual gating (`PhysicsChannelGate`) from training-time shadow/glare randomization (`PhysAug`) on identical `SegFormer MiT-B1` (`13.7M`) backbones, evaluated on 4 ASME Sec. V lighting stresses, **5 unseen out-of-family corruptions** (defocus, JPEG, cool LED cast, steam haze, ISO noise), and Ostrava transfer with **Holm-Bonferroni** correction.
- **Calibration, ArUco & ONNX Edge:** Validation Temperature Scaling, magnetic **ArUco** scaling (`<0.01%` error), contour edge-to-edge **API 579-1 LTA** grouping, and GPU-free ARM64 CPU ONNX export.

*Layout Assets:* `fig1_pipeline_architecture.png`, `fig8_api570_inspection_sheet.png`

## 3. Visual Results
Across flash glare, dark shadows, and unseen industrial fittings, calibrated `SegFormer MiT-B1 + PhysAug` separates coating breakdown (**Yellow**) from active corrosion (**Red**) and outputs a 1-page **API 570 Screening Sheet** with ArUco scale, merged LTA envelopes ($s \times c$ in mm), entropy heatmaps, and visual-triage actions.

*Layout Assets:* `fig2_qualitative_grid.png`, `fig6_lighting_stress_and_crossdomain.png`

## 4. Controlled 3-Seed Results & Edge Performance
Zero-leakage grouped test (`n=64`), unseen corruptions, zero-shot Ostrava (`n=105`), and ARM64 CPU ONNX (`512×512`):

| MiT-B1 Cell (3 Seeds, Mean ± SD) | Clean mIoU | In-Fam. Stress | Out-of-Family | Ostrava Dice ($R^2$) | CPU ONNX E2E |
| :--- | :---: | :---: | :---: | :---: | :---: |
| SegFormer 3-Ch (No Aug) | **0.668 ± 0.011** | 0.614 ± 0.013 | 0.598 ± 0.003 | **0.821 ± 0.019** (0.72) | **95.8 ms** (10.4 FPS) |
| **SegFormer 3-Ch (+PhysAug)** | 0.666 ± 0.004 | **0.625 ± 0.007** | **0.608 ± 0.003** | 0.814 ± 0.022 (0.70) | **95.8 ms** (10.4 FPS) |
| CorrFusion 6-Ch (No Aug) | 0.663 ± 0.017 | 0.602 ± 0.032 | 0.585 ± 0.014 | 0.771 ± 0.094 (0.54) | 119.3 ms (8.4 FPS) |
| CorrFusion 6-Ch (+PhysAug) | 0.656 ± 0.014 | 0.602 ± 0.022 | 0.585 ± 0.004 | 0.795 ± 0.049 (0.66) | 119.3 ms (8.4 FPS) |

**Key Discovery:** Training-time `PhysAug` on plain 3-ch `SegFormer` significantly outperforms 6-ch CIELAB gating on lighting stress (`p_holm=0.00083`), unseen corruptions (`p_holm=0.00053`; beats NoAug `p_holm=0.036`), and zero-shot Ostrava (`p_holm<1e-5`), cuts **ECE 70.5%**, and achieves `97.4%` (`98.3%` at `10.6%` deferral) mask-derived visual-triage safety.

*Layout Assets:* `fig10_factorial_and_leakage_rigor.png`, `fig9_edge_onnx_deployment.png`

## 5. Engineering Impact & Next Steps
- **Simpler, Faster Offline Field AI:** ONNX accelerates 3-ch `SegFormer` **`5.91×`** to **`10.4 FPS`** GPU-free (`26.4 MiB` FP16 / `13.5 MiB` INT8, exact FP32 parity `ΔmIoU ≤ 1e-6`).
- **Next Steps:** Pair multi-diameter refinery piping datasets with physical UT wall-thickness ground truth and LiDAR depth during API 570 rounds.
<!-- POSTER_BODY_END -->
