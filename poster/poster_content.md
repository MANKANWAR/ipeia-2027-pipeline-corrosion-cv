# 2027 IPEIA Student Poster Content (Submission ID: STPT-1076)

**Title:** Physics-Informed, Uncertainty-Aware Computer Vision for Automated Detection, Cross-Domain Screening, and API 570 / API 579-1 Spatial Quantification of Pipeline External Corrosion  
**Track:** 2027 IPEIA Conference & Exhibition — Student Poster Track  

---

<!-- POSTER_BODY_START -->
## 1. Problem & Motivation
External corrosion and coating failure threaten carbon-steel process piping. Under **API 570**, external visual inspection triggers Ultrasonic Testing (UT) and **API 579-1 / ASME FFS-1** evaluations. Yet human **ASTM D610 / SSPC-VIS 2** grading suffers high inter-inspector variability under pipe shadows, glare, and uncalibrated area estimates. We introduce the **CorrFusion** family (**CorrFusion-Net** and **CorrFusion-Former**) for calibrated segmentation, physical sizing, fail-safe UT triage, and offline tablet execution.

## 2. Methodology
We benchmarked **9 pipelines** on 440 annotated steel images (DOI: `10.7294/16624663`, 308/66/66 split; **Intact**, **Coating Degradation**, **Active Corrosion**), ran **zero-shot external validation** on **105 unseen Czech industrial plant images** (Zenodo Ostrava, `10.5281/zenodo.11235637`), and tested a 5-condition **ASME Sec. V lighting stress suite**:
- **`PhysicsChannelGate`:** A zero-initialized residual gate fuses 6 channels (`[RGB, L*_CLAHE, a*, b*]`) into ResNet34 U-Net (**CorrFusion-Net**, `24.4M`) and SegFormer MiT-B1 (**CorrFusion-Former**, `13.7M`).
- **Calibration & Triage:** Validation Temperature Scaling + 4-view TTA epistemic uncertainty route ambiguous frames to manual review.
- **Quantification v2.0 & ONNX Edge:** Magnetic **ArUco** scaling (`<0.01%` error), contour edge-to-edge **API 579-1 LTA** grouping, metallic ROI grading, and bit-accurate CPU-only ONNX export.

*Layout Assets:* `fig1_pipeline_architecture.png`, `fig8_api570_inspection_sheet.png`

## 3. Visual Results
Across flash glare, dark shadows, and unseen industrial plants, **CorrFusion-Former** accurately separates coating degradation (**Yellow**) from active corrosion (**Red**) while generating a 1-page **API 570 Screening Sheet** with ArUco scale, merged LTA envelopes ($s \times c$ in mm), uncertainty heatmaps, and UT actions.

*Layout Assets:* `fig2_qualitative_grid.png`, `fig6_lighting_stress_and_crossdomain.png`

## 4. Quantitative Performance
Held-out test ($n=66$), ASME Sec. V combined stress, zero-shot Ostrava ($n=105$), and offline ARM64 CPU ONNX runtime:

| Model | mIoU | Combined Stress | Ostrava Dice ($R^2$) | UT Safe | CPU ONNX (FP32) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Classical CV** | 0.3655 | 0.3555 | 0.6838 (0.03) | 89.4% | — |
| **MobileNetV2 U-Net** | 0.6808 | 0.5560 | 0.7249 (0.34) | 89.4% | **88.9 ms** (25 MiB) |
| **SegFormer (MiT-B1)** | 0.6908 | 0.6109 | 0.7983 (0.56) | 93.9% | 91.2 ms (52 MiB) |
| **ResNet34 U-Net (Raw)** | 0.6896 | 0.5812 | 0.7340 (0.38) | 92.4% | 135.6 ms (93 MiB) |
| **CorrFusion-Net (24.4M)** | **0.6995** | 0.5895 | 0.7421 (0.45) | 95.5% | 173.6 ms (93 MiB) |
| **CorrFusion-Former (13.7M)** | 0.6947 | **0.6393 (92%)** | **0.8042 (0.62)** | **97.0%** | **103.5 ms** (53 MiB) |

With 4-view TTA, **CorrFusion-Net reaches 0.7020 mIoU** (`R²=0.945`, `MAE=2.95%`), while **CorrFusion-Former** leads **Active Corrosion IoU (`0.6775`)**, exact UT agreement (`90.9%`), combined field stress (`92.0%` retention), and zero-shot Ostrava transfer (`80.4%` Dice). Temperature Scaling slashes **ECE by 70.3%–77.2%**, lifting **UT non-undercall safety to 98.31%** at `10.6%` manual deferral.

*Layout Assets:* `fig5_architecture_pareto_and_ablation.png`, `fig7_uncertainty_and_risk_coverage.png`, `fig9_edge_onnx_deployment.png`

## 5. Engineering Impact & Next Steps
- **Fail-Safe Offline Field Screening:** ONNX Runtime accelerates **CorrFusion-Former 5.61×** to **9.7 FPS** (`8.4 FPS` end-to-end, `26.5 MiB` FP16 / `13.6 MiB` INT8) on GPU-free ARM64 CPUs with exact FP32 parity (`ΔmIoU ≤ 1e-6`).
- **Next Steps:** Validate on multi-diameter refinery piping with magnetic ArUco + LiDAR depth during live API 570 plant rounds.
<!-- POSTER_BODY_END -->
