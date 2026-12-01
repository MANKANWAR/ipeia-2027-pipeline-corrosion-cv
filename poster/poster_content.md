# 2027 IPEIA Student Poster Content (Submission ID: STPT-1076)

**Title:** Automated Detection and Spatial Quantification of Pipeline External Corrosion Using Computer Vision and Deep Learning  
**Track:** 2027 IPEIA Conference & Exhibition — Student Poster Track  

---

<!-- POSTER_BODY_START -->
## 1. Problem & Motivation
External corrosion and coating breakdown threaten carbon-steel process piping integrity. Under **API 570**, external visual inspection triggers Ultrasonic Testing (UT) and **API 579-1 / ASME FFS-1** (Parts 4–6) Fitness-for-Service assessments. However, visual grading under **ASTM D610 / SSPC-VIS 2** relies on subjective human estimates—especially at low maintenance thresholds (Grades 9–6, 0.03%–1.00%)—causing high inter-inspector variability under shadows, glare, and rust staining. We present a reproducible computer vision pipeline delivering calibrated defect masks, physical area metrics, defect cluster dimensions, and automated UT follow-up triage.

## 2. Methodology
We evaluated 440 pixel-annotated structural steel images (DOI: `10.7294/16624663`, CC0) remapped into three NDE classes—**Intact Coating (75.71%)**, **Coating Degradation (12.90%)**, and **Active Surface Corrosion (11.39%)**—via a deterministic 70/15/15 stratified split (308/66/66):
1. **Classical CV Baseline:** Train-calibrated HSV/CIELAB thresholding with $5 \times 5$ morphology.
2. **Deep Learning Only:** Pretrained **ResNet34 U-Net** (24.4M params, weighted CE + Soft Dice loss) on raw RGB images.
3. **Hybrid Pipeline:** **OpenCV preprocessing** (HSV glare Telea inpainting, CIELAB $L^*$-CLAHE, bilateral denoising) + **ResNet34 U-Net** + **spatial quantification** (NPS 6 Sch 40 pipe, $\text{OD} = 168.3\text{ mm}$, $0.3867\text{ mm/px}$, cylindrical arc factor $1.2092\times$) computing % area, 8-connected clusters ($\text{mm}^2$), SSPC-VIS 2 ratings, and API 570 UT flags (`LOW`, `MODERATE`, `HIGH`).

*Layout Asset:* `outputs/figures/fig1_pipeline_architecture.png`

## 3. Visual Results
Across challenging field lighting—including direct flash glare and heavy flaking oxidation—the Hybrid Pipeline accurately tracks ground-truth corrosion boundaries and produces an auditable engineering overlay (**Green** = Intact, **Yellow** = Coating Degradation, **Red** = Active Surface Corrosion) annotated with corroded area percentage, SSPC-VIS 2 grade, zone count, largest defect size ($\text{mm}^2$), and UT priority flag.

*Layout Asset:* `outputs/figures/fig2_qualitative_grid.png`

## 4. Quantitative Performance
On held-out test images ($n = 66$, Apple M1 Pro MPS), deep learning nearly doubles accuracy over Classical CV:

| Method | mIoU | Macro Dice | Pixel Acc. | Bin. Dice | Area $R^2$ / MAE | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical CV** | 0.3655 | 0.4918 | 66.99% | 0.5324 | -0.989 / 18.40% | 11.7 ms |
| **DL-Only** | **0.6896** | **0.8051** | **89.64%** | **0.8547** | **0.940** / **3.24%** | 47.2 ms |
| **Hybrid** | 0.6802 | 0.7985 | 88.90% | 0.8411 | 0.927 / 3.48% | 68.2 ms |

While DL-Only leads in mIoU, the **Hybrid Pipeline** achieves the highest defect recall on **Coating Degradation (0.6971)** and **Active Corrosion (0.7775)**, extracting 452 defect clusters across the test set ($\text{median} = 29.4\text{ mm}^2$) with **86.36%** exact UT priority agreement and a **93.94% non-undercall safety rate**.

*Layout Assets:* `outputs/figures/fig3_performance_comparison.png`, `outputs/figures/fig4_spatial_quantification.png`

## 5. Engineering Impact & Next Steps
- **Standardized Visual NDE:** Replaces subjective human rust estimates with repeatable, traceable API 570 and ASTM D610/SSPC-VIS 2 screening at ~15–21 FPS.
- **Safety-First Triage:** A 93.94% non-undercall UT flagging rate prioritizes scarce NDE resources directly toward high-risk active corrosion zones.
- **Next Steps:** Collect multi-diameter field piping imagery with magnetic scale fiducials, implement glare-triggered conditional preprocessing, and deploy models on inspection tablets.
<!-- POSTER_BODY_END -->
