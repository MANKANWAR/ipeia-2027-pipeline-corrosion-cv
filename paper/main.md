# Physics-Informed, Uncertainty-Aware Computer Vision for Automated Detection, Cross-Domain Screening, and API 570 / API 579-1 Spatial Quantification of Pipeline External Corrosion

**2027 IPEIA Conference & Exhibition — Student Poster Track (Submission ID: STPT-1076)**  
**Author:** Mankanwar Singh

---

## Abstract

External corrosion and protective coating breakdown pose persistent containment hazards to carbon-steel process piping, yet routine visual screening under **API 570** and **ASTM D610 / SSPC-VIS 2** remains vulnerable to inspector subjectivity, field glare, underside pipe shadows, and uncalibrated area estimation. We introduce **CorrFusion-Net**, a physics-informed, uncertainty-aware segmentation and spatial quantification framework unifying OpenCV illumination physics with deep learning and standards-compliant Non-Destructive Examination (NDE) triage. A zero-initialized, squeeze-and-excitation residual `PhysicsChannelGate` fuses raw RGB with glare-inpainted CIELAB $L^*$-CLAHE luminance and $(a^*, b^*)$ iron-oxide chromaticity cues into a ResNet34 U-Net. Across 440 pixel-annotated structural steel images (70/15/15 stratified split: 308/66/66), we benchmark **eight pipelines** spanning Classical CV, lightweight CNNs (MobileNetV2 U-Net, DeepLabV3+, ResNet34 U-Net), a Vision Transformer (SegFormer MiT-B1), Unconditional and Quality-Gated Adaptive Hybrid pipelines, and **CorrFusion-Net**. On the held-out test set ($n=66$), CorrFusion-Net achieves the highest accuracy at **0.6995 mIoU** (**0.7020 mIoU** and **0.8149 Macro Dice** with 4-view TTA), **$R^2 = 0.9451$** ($\text{MAE} = 2.95\%$) area agreement, and **95.45%** UT non-undercall safety—significantly outperforming Classical CV ($p = 1.7\times 10^{-12}$), MobileNetV2 ($p = 0.0060$), and DeepLabV3+ ($p = 0.0035$). Under an **ASME BPVC Section V** field illumination stress-test suite, CorrFusion-Net outperforms raw ResNet34 U-Net by **+2.21 pp** under glare, **+2.08 pp** under pipe shadows, and **+4.52 pp** under low-lux amber lighting. Zero-shot external evaluation on **105 unseen Czech industrial plant images** (Zenodo Ostrava) uncovers complementary cross-domain strength in **SegFormer MiT-B1 (0.7983 Binary Dice, 93.89% recall)** and superior CNN area $R^2$ in CorrFusion-Net (0.4454 vs. 0.3755). Post-hoc Temperature Scaling ($T=1.533$) cuts ECE by **70.3%** ($0.0380 \rightarrow 0.0113$), and routing the 10.6% most uncertain frames to manual review elevates UT non-undercall safety to **98.31%**. Automatic magnetic ArUco fiducial calibration ($<0.01\%$ synthetic error), contour edge-to-edge API 579-1 LTA interaction grouping, and metallic ROI adjustment generate auditable 1-page API 570 screening sheets.

---

## 1. Introduction & Industry Motivation

External corrosion and coating failure are primary degradation mechanisms for carbon-steel process piping (**API 570**, 5th Ed., 2024; **API RP 583**, 2021). Routine visual examination triggers Ultrasonic Testing (UT) Thickness Monitoring Locations (TMLs) and feeds axial/circumferential extents ($s, c$) and defect interaction spacing into **API 579-1 / ASME FFS-1** Parts 4–6 Fitness-for-Service assessments. Despite **ASME BPVC Section V, Article 9** geometry ($\le 600\text{ mm}$, $\ge 30^\circ$) and lighting ($\ge 1000\text{ lux}$) rules, human **ASTM D610 / SSPC-VIS 2** area grading suffers severe inter-inspector variability across logarithmic thresholds (Grades 9–6 span 0.03%–1.00%).

Four gaps limit industrial AI adoption: (1) unconditional global CLAHE degrades clean-image precision while raw RGB CNNs degrade under glare/shadow; (2) lack of external zero-shot cross-domain industrial testing; (3) overconfident silent failures without uncertainty-gated human review; and (4) uncalibrated pixel masks lacking physical `mm/px` scaling, structural ROI adjustment, and API 579-1 contour interaction rules.

---

## 2. Methodology

![End-to-End Architecture](../outputs/figures/fig1_pipeline_architecture.png)

### 2.1 Datasets & Zero-Shot Cross-Domain Protocol
- **In-Domain (Virginia Tech, DOI: `10.7294/16624663`, CC0):** 440 annotated $512\times 512$ carbon-steel images remapped into **Intact Coating (75.71%)**, **Coating Degradation (12.90%)**, and **Active Surface Corrosion (11.39%)**; deterministic 70/15/15 stratified split (`seed=42` → 308 train / 66 val / 66 test).
- **Zero-Shot External Industrial Benchmark (Ostrava Industrial Complexes, DOI: `10.5281/zenodo.11235637`, CC BY 4.0):** 105 unseen high-res DSLR images from heavy industrial plants in Ostrava, Czech Republic (26.15% overall corroded pixels, 102/105 corroded) evaluated **strictly zero-shot** (no training or fine-tuning).

### 2.2 CorrFusion-Net & Multi-Architecture Benchmark
- **CorrFusion-Net:** Feeds 6 channels $\mathbf{X}_6 = [R, G, B, L^*_{\text{CLAHE}}, a^*, b^*]$ into a zero-initialized Squeeze-and-Excitation spatial `PhysicsChannelGate` ($<25\text{k}$ params) that adds a learned per-pixel illumination correction onto raw RGB before a pretrained ResNet34 U-Net: $\mathbf{X}_{\text{fused}} = \mathbf{X}_{\text{RGB}} + \mathcal{G}_\theta(\mathbf{X}_6)$. Combined with physics-guided photometric randomization during training (distinct from test stress seeds), it preserves clean RGB texture while rescuing shadowed/glared steel.
- **Baselines (same `308/66/66` split, weighted CE + Soft Dice loss, AdamW + CosineAnnealingLR):** Classical CV (HSV/CIELAB), MobileNetV2 U-Net (`6.63M`), SegFormer MiT-B1 (`13.68M`), DeepLabV3+ ResNet34 (`22.44M`), ResNet34 U-Net Raw (`24.44M`), Unconditional Hybrid (`24.44M`), and Quality-Gated Adaptive Hybrid (`glare >= 0.18` or `shadow >= 0.55`).

### 2.3 Uncertainty Calibration, Selective NDE & Engineering Quantification v2.0
- **Calibration & TTA Uncertainty:** Validation-fitted Temperature Scaling ($T = 1.533$) + 4-view TTA (identity, hflip, vflip, $\gamma=0.90$) yielding normalized entropy and BALD epistemic mutual information for selective Risk-Coverage abstention.
- **Quantification v2.0 (`src/quantify.py` + `src/inspection_report.py`):** Automatic `cv2.aruco` (`DICT_4X4_50`, 25 mm) magnetic scale calibration (`<0.01%` synthetic error) with NPS 6 Sch 40 fallback (`0.3867 mm/px`, cylindrical arc factor `1.2092×`), exact contour edge-to-edge `cKDTree` API 579-1 LTA interaction grouping (`d_edge <= max(0.5*max(L_i, L_j), 25.4 mm)`), metallic ROI-adjusted ASTM D610 grading, and 1-page API 570 screening sheet generation.

---

## 3. Experimental Results

### 3.1 In-Domain Benchmark (`n = 66` Held-Out Test, Apple M1 Pro MPS)

| Model / Pipeline | Params | 3-Cls mIoU | Img mIoU 95% CI | Macro Dice | Degrad. IoU | Active IoU | Active Rec. | Area $R^2$ / MAE | UT Exact | UT Safe | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical CV Baseline | 0.0M | 0.3655 | [0.303, 0.347] | 0.4918 | 0.1038 | 0.3156 | 0.5275 | -0.989 / 18.40% | 72.73% | 89.39% | **11.3 ms** |
| MobileNetV2 U-Net | 6.6M | 0.6808 | [0.561, 0.616] | 0.7990 | 0.4987 | 0.6484 | 0.7661 | 0.894 / 4.01% | 83.33% | 89.39% | 41.9 ms |
| DeepLabV3+ (ResNet34) | 22.4M | 0.6794 | [0.569, 0.627] | 0.7974 | 0.4953 | 0.6410 | 0.7508 | 0.918 / 3.70% | 83.33% | 87.88% | 51.3 ms |
| SegFormer (MiT-B1) | 13.7M | 0.6908 | [0.580, 0.644] | 0.8062 | 0.5022 | 0.6707 | **0.8214** | 0.923 / 3.80% | 83.33% | 93.94% | 49.4 ms |
| ResNet34 U-Net (Raw RGB) | 24.4M | 0.6896 | [0.576, 0.634] | 0.8051 | 0.5054 | 0.6566 | 0.7660 | 0.940 / 3.24% | 84.85% | 92.42% | 44.2 ms |
| Hybrid (Uncond. CLAHE) | 24.4M | 0.6802 | [0.577, 0.636] | 0.7985 | 0.4982 | 0.6466 | 0.7775 | 0.927 / 3.48% | 86.36% | 93.94% | 64.6 ms |
| Quality-Gated Adaptive | 24.4M | 0.6886 | [0.576, 0.635] | 0.8042 | 0.5023 | 0.6576 | 0.7678 | 0.938 / 3.32% | 84.85% | 92.42% | 52.5 ms |
| **CorrFusion-Net (6-Ch)** | 24.4M | 0.6995 | [0.590, 0.645] | 0.8131 | 0.5229 | 0.6687 | 0.7782 | **0.945 / 2.95%** | **87.88%** | **95.45%** | 61.8 ms |
| **CorrFusion-Net + 4-View TTA** | 24.4M | **0.7020** | — | **0.8149** | **0.5238** | **0.6743** | 0.7780 | — | **87.88%** | **95.45%** | — |

*Paired Wilcoxon signed-rank tests confirm statistically significant gains for CorrFusion-Net over Classical CV ($p=1.72\times 10^{-12}$), MobileNetV2 ($p=0.0060$), DeepLabV3+ ($p=0.0035$), and Unconditional Hybrid Binary Dice ($p=0.0029$).*

![Multi-Architecture Pareto & Ablation](../outputs/figures/fig5_architecture_pareto_and_ablation.png)

### 3.2 ASME Sec. V Lighting Stress-Test & Zero-Shot Ostrava Cross-Domain Transfer

| Model | Clean | Glare | Shadow | Low-Lux | Combined | Retention | Ostrava Bin. Dice | Ostrava Bin. IoU | Ostrava Recall | Ostrava $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical CV | 0.3655 | 0.3570 | 0.3566 | 0.3001 | 0.3555 | 97.25% | 0.6838 | 0.5195 | 0.7446 | 0.0275 |
| MobileNetV2 U-Net | 0.6808 | 0.6176 | 0.6206 | 0.5212 | 0.5560 | 81.67% | 0.7249 | 0.5685 | 0.7313 | 0.3378 |
| DeepLabV3+ (R34) | 0.6794 | 0.6202 | 0.6355 | 0.5054 | 0.5696 | 83.84% | 0.7454 | 0.5941 | 0.7652 | 0.4038 |
| **SegFormer (MiT-B1)** | 0.6908 | 0.6433 | 0.6510 | **0.6189** | **0.6109** | **88.44%** | **0.7983** | **0.6643** | **0.9389** | **0.5619** |
| ResNet34 U-Net (Raw) | 0.6896 | 0.6225 | 0.6441 | 0.5076 | 0.5812 | 84.29% | 0.7340 | 0.5798 | 0.6988 | 0.3755 |
| Hybrid (Uncond.) | 0.6802 | 0.6266 | 0.6475 | 0.4738 | 0.5876 | 86.39% | 0.7494 | 0.5992 | 0.7548 | 0.3810 |
| Adaptive Hybrid | 0.6886 | 0.6224 | 0.6492 | 0.5040 | 0.5822 | 84.55% | 0.7340 | 0.5798 | 0.6988 | 0.3755 |
| **CorrFusion-Net (6-Ch)** | **0.6995** | **0.6446** | **0.6649** | 0.5528 | 0.5895 | 84.27% | 0.7421 | 0.5899 | 0.7087 | 0.4454 |

![Lighting Stress-Test & Zero-Shot Ostrava](../outputs/figures/fig6_lighting_stress_and_crossdomain.png)

### 3.3 Uncertainty Calibration, Selective Risk-Coverage & API 570 Inspection Sheet

![Uncertainty Calibration & Risk-Coverage](../outputs/figures/fig7_uncertainty_and_risk_coverage.png)

- **Temperature Scaling ($T=1.533$):** Cuts ECE by **70.3%** (`0.0380 → 0.0113`).
- **Fail-Safe Selective NDE:** Deferring the **10.6% most uncertain frames (7/66)** to manual review reduces UT undercall risk by **63%** (`4.55% → 1.69%`), elevating **UT Non-Undercall Safety to 98.31%** and exact UT agreement to **89.83%** (91.30% at 30.3% deferral).
- **Engineering Quantification v2.0:** Detected **795 interacting API 579-1 LTA pairs** across 58/66 test images, confirmed `<0.01%` ArUco scale error (`0.3906 mm/px` vs true `0.390625 mm/px`), and quantified a `+0.94%` mean area uplift from metallic ROI sky exclusion.

![1-Page Automated API 570 Screening Report](../outputs/figures/fig8_api570_inspection_sheet.png)

![Qualitative Comparison Grid](../outputs/figures/fig2_qualitative_grid.png)

---

## 4. Discussion, Conclusion & Future Work

Our benchmarks uncover a clear architectural complementarity: **CorrFusion-Net**'s learned 6-channel physics gate leads in-domain segmentation (**0.7020 mIoU** w/ TTA), sub-3% area estimation ($R^2=0.9451$, $\text{MAE}=2.95\%$), local specular glare & pipe shadow resilience, and fail-safe UT triage (**98.31%** safety @ 89.4% coverage), whereas **SegFormer MiT-B1**'s hierarchical self-attention leads global low-lux color shifts (**88.44% retention**) and zero-shot cross-domain industrial plant generalization (**0.7983 Binary Dice**, **93.89% recall** on Ostrava). Uniting `PhysicsChannelGate` with a SegFormer backbone, curating refinery piping imagery with magnetic ArUco + LiDAR depth, and deploying CoreML/ONNX models to handheld tablets form our immediate roadmap.
