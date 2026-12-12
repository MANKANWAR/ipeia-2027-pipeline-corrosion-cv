# 2027 IPEIA Student Poster Content (Submission ID: STPT-1076)

**Title:** Physics-Informed, Uncertainty-Aware Computer Vision for Automated Detection, Cross-Domain Screening, and API 570 / API 579-1 Spatial Quantification of Pipeline External Corrosion  
**Track:** 2027 IPEIA Conference & Exhibition — Student Poster Track  

---

<!-- POSTER_BODY_START -->
## 1. Problem & Motivation
External corrosion and coating breakdown threaten carbon-steel piping integrity. Under **API 570**, external visual inspection triggers Ultrasonic Testing (UT) and **API 579-1 / ASME FFS-1** Fitness-for-Service evaluations. Yet human **ASTM D610 / SSPC-VIS 2** rust grading suffers high inter-inspector variability under pipe shadows, specular glare, and uncalibrated area estimates. We introduce **CorrFusion-Net**—a physics-informed, uncertainty-aware pipeline delivering calibrated defect masks, physical dimensions, and fail-safe UT triage.

## 2. Methodology
We benchmarked **8 pipelines** on 440 annotated steel images (DOI: `10.7294/16624663`, 308/66/66 split; 3 classes: **Intact**, **Coating Degradation**, **Active Corrosion**), evaluated **zero-shot cross-domain transfer** on **105 unseen industrial plant images** (Zenodo Ostrava, `10.5281/zenodo.11235637`), and ran a 5-condition **ASME Sec. V lighting stress test**:
- **CorrFusion-Net:** A zero-initialized residual `PhysicsChannelGate` fuses 6 channels (`[RGB, L*_CLAHE, a*, b*]`) into a pretrained ResNet34 U-Net, learning pixel-wise lighting adaptation.
- **Calibration & Triage:** Validation Temperature Scaling ($T=1.53$) + 4-view TTA epistemic uncertainty route ambiguous frames to manual review.
- **Quantification v2.0:** Automatic **ArUco** fiducial scaling (`<0.01%` error), contour edge-to-edge **API 579-1 LTA** interaction grouping, and metallic ROI-adjusted SSPC-VIS 2 grading.

*Layout Asset:* `outputs/figures/fig1_pipeline_architecture.png`, `outputs/figures/fig8_api570_inspection_sheet.png`

## 3. Visual Results
Across flash glare, dark shadows, and unseen Czech industrial fittings, our pipeline accurately segments coating breakdown (**Yellow**) vs. active corrosion (**Red**) and generates a 1-page **API 570 Screening Sheet** combining ArUco calibration, merged LTA envelopes ($s \times c$ in mm), epistemic uncertainty heatmaps, and UT priority actions.

*Layout Asset:* `outputs/figures/fig2_qualitative_grid.png`, `outputs/figures/fig6_lighting_stress_and_crossdomain.png`

## 4. Quantitative Performance
On held-out test images ($n=66$, Apple M1 Pro MPS) and zero-shot Ostrava industrial plants ($n=105$):

| Model | mIoU | Dice | Area $R^2$ / MAE | Glare / Shadow | Ostrava Dice | UT Safe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical CV** | 0.3655 | 0.4918 | -0.989 / 18.4% | 0.357 / 0.357 | 0.6838 | 89.4% |
| **MobileNetV2 U-Net** | 0.6808 | 0.7990 | 0.894 / 4.01% | 0.618 / 0.621 | 0.7249 | 89.4% |
| **SegFormer (MiT-B1)** | 0.6908 | 0.8062 | 0.923 / 3.80% | 0.643 / 0.651 | **0.7983** | 93.9% |
| **ResNet34 U-Net (Raw)** | 0.6896 | 0.8051 | 0.940 / 3.24% | 0.623 / 0.644 | 0.7340 | 92.4% |
| **CorrFusion-Net (6-Ch)** | **0.6995** | **0.8131** | **0.945 / 2.95%** | **0.645 / 0.665** | 0.7421 | **95.5%** |

With 4-view TTA, **CorrFusion-Net reaches 0.7020 mIoU** (`0.8149` Dice), beats MobileNetV2 ($p=0.0060$) and DeepLabV3+ ($p=0.0035$), slashes calibration **ECE by 70.3%** (`0.0380 → 0.0113`), and reaches **98.31% UT non-undercall safety** when deferring the 10.6% most uncertain frames.

*Layout Assets:* `outputs/figures/fig5_architecture_pareto_and_ablation.png`, `outputs/figures/fig7_uncertainty_and_risk_coverage.png`

## 5. Engineering Impact & Next Steps
- **Fail-Safe NDE Screening:** Replaces subjective rust grading with auditable API 570 / API 579-1 reports at ~16–24 FPS while automatically flagging uncertain frames for certified inspectors.
- **Architectural Discovery:** Physics channel gating excels at local glare/shadow precision, while Transformer self-attention (`SegFormer`) leads zero-shot industrial transfer (`79.8%` Dice, `93.9%` recall).
- **Next Steps:** Unite `PhysicsChannelGate` with SegFormer, validate on refinery piping with magnetic ArUco + LiDAR depth, and deploy to field tablets.
<!-- POSTER_BODY_END -->
