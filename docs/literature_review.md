# Literature Review & Industry Standards Synthesis

**Project:** Automated Detection and Spatial Quantification of Pipeline External Corrosion Using Computer Vision and Deep Learning  
**Submission ID:** STPT-1076 (2027 IPEIA Conference & Exhibition — Student Poster Track)

---

## 1. Deep Learning for Corrosion Semantic Segmentation

Deep learning has transformed automated visual inspection of civil and industrial metallic infrastructure by replacing brittle manual feature engineering with end-to-end hierarchical representation learning. Early convolutional neural network (CNN) approaches relied on sliding-window patch classification: Atha and Jahanshahi (2018) evaluated `VGG16` and `ZFNet` alongside custom compact CNNs (`Corrosion7`, `Corrosion5`, `VGG15`) on metallic surfaces, achieving up to 98.47% F1-score with fine-tuned VGG16 and 96.57%–96.89% F1-score with lightweight networks suitable for UAV and robotic deployment. Nash et al. (2018, 2022) reviewed materials degradation deep learning and introduced Bayesian uncertainty estimation (`SpotRust`, a modified HRNetV2) to flag low-confidence pixels, demonstrating ensemble performance of 0.55 mIoU / 0.70 F1 alongside pixel-wise epistemic/aleatoric confidence maps.

To obtain pixel-precise defect boundaries required for area quantification, encoder–decoder semantic segmentation architectures became standard:
- **U-Net (Ronneberger et al., 2015)** coupled with **ResNet encoders (He et al., 2016)** preserves fine spatial detail via multi-scale skip connections, making it effective on limited industrial datasets through ImageNet transfer learning.
- **DeepLabV3+ (Chen et al., 2018)** employs atrous spatial pyramid pooling (ASPP) and depthwise separable convolutions to capture multi-scale context. Bianchi and Hebdon (2021, 2022) released the 440-image open-access *Corrosion Condition State Semantic Segmentation Dataset* (DOI: `10.7294/16624663`) annotated into four AASHTO/BIRM condition states (*Good, Fair, Poor, Severe*) and demonstrated an 86.67% F1-score using DeepLabV3+ (ResNet-50 backbone).
- **Transformer & Hybrid Architectures:** SegFormer (Xie et al., 2021) pairs hierarchical Mix Transformer encoders with a lightweight MLP decoder; Abid et al. (2023) reported 71.16% mIoU and 81.39% mean accuracy on corrosion segmentation. Guo et al. (2024) proposed `MCD-Net` combining convolution and transformer blocks, reaching 73.55% mIoU and 84.53% F1 and outperforming U-Net (VGG16, 63.65% mIoU), HRNet (65.91% mIoU), SegFormer (68.07% mIoU), and DeepLabV3+ (68.12% mIoU). Gao et al. (2025) enhanced HRNetV2 with CBAM attention and LitePPM for drainage pipe CCTV corrosion, attaining 95.92% mIoU and 98.54% accuracy.
- **Instance Segmentation:** Ameli et al. (2024) benchmarked YOLOv8 (Jocher et al., 2023) against Mask R-CNN on steel bridge corrosion (YOLOv8: 0.853 precision, 0.726 $\text{mAP}_{50}$, 0.730 F1; Mask R-CNN: 0.922 recall, 0.745 F1), while Chen et al. (2025) added attention modules to YOLOv8 for metal corrosion-grade recognition (96.3% mAP, 93.6% F1).

---

## 2. Classical Computer Vision Preprocessing for Metallic Surfaces

Field photography of in-service process piping exhibits severe illumination variability—deep underside shadows, direct sunlight, artificial inspection torch hotspots, and specular glare on glossy epoxy or polyurethane coatings. Classical computer vision provides fast, physically grounded normalization prior to segmentation:

1. **Specular Highlight Suppression & Inpainting:** Glossy painted steel and bare metal produce saturated, low-saturation white highlights (`high V`, `low S` in HSV). Detecting localized specular pixels and reconstructing underlying texture via **Telea's Fast Marching Method (FMM) inpainting (Telea, 2004)** (`cv2.inpaint(..., cv2.INPAINT_TELEA)`) mitigates glare-induced false negatives while preserving surrounding coating edges.
2. **Luminance-Only Contrast Normalization (CLAHE in CIELAB):** **Contrast Limited Adaptive Histogram Equalization (CLAHE; Zuiderveld, 1994)** improves local contrast in shadowed regions while bounding noise amplification via a clip limit. Applying CLAHE strictly to the CIELAB lightness channel ($L^*$) avoids distorting chromaticity channels ($a^*, b^*$), which carry essential red–orange–brown iron oxide signatures.
3. **Color-Space & Texture Thresholding:** Medeiros et al. (2010) showed on petroleum refinery carbon-steel vessels and piping that combining color descriptors with GLCM texture improves nondestructive corrosion detection. Shen et al. (2013, 2018) and Bonnín-Pascual & Ortiz (2014) demonstrated that separating chromaticity from intensity via HSV and CIELAB ($\Delta E^*$) isolates rust hues across changing outdoor lighting, though pure thresholding remains vulnerable to rust rundown staining and dark shadows.

---

## 3. Pressure Equipment Integrity, Coating Grading, & Visual NDE Standards

Automated visual inspection outputs are only actionable for plant integrity engineers if mapped onto governing codes and practices:

| Standard / Code | Scope & Relevance | Quantitative Requirements & Screening Role |
| :--- | :--- | :--- |
| **API 570 (5th Ed., 2024)** | In-service inspection, rating, repair, and alteration of metallic process piping | Mandates external visual inspections and Thickness Monitoring Locations (TMLs) to identify localized corrosion and coating failure prior to loss of containment. |
| **API RP 583 (2nd Ed., 2021)** | Corrosion Under Insulation and Fireproofing (CUI/CUF) | Guides visual screening after insulation removal where trapped moisture creates irregular external pitting, flaking scale, and blistering. |
| **API 579-1 / ASME FFS-1 (2021)** | Fitness-For-Service assessment of in-service equipment | **Part 4 (General Metal Loss)**, **Part 5 (Local Metal Loss / LTAs)**, and **Part 6 (Pitting Corrosion)** require physical defect dimensions—axial extent ($s$), circumferential extent ($c$), and defect spacing for interaction checks—alongside Ultrasonic Testing (UT) wall thickness ($t_{mm}$). |
| **ASTM D610-08(2019) / AMPP (SSPC-VIS 2)** | Standard practice for evaluating degree of rusting on painted steel surfaces | Defines a logarithmic **0–10 Rust Grade** scale based on corroded surface area percentage (e.g., Grade 9 $\le 0.03\%$, Grade 7 $\le 0.30\%$, Grade 6 $\le 1.00\%$, Grade 5 $\le 3.00\%$, Grade 4 $\le 10.00\%$) plus distribution suffixes (**S** Spot, **G** General, **P** Pinpoint, **H** Hybrid). Excludes harmless rust rundown staining. |
| **ASME BPVC Section V, Article 9 (2025)** | Nondestructive Examination — Visual Examination (VT) | Specifies direct VT geometry (eye within 600 mm / 24 in, viewing angle $\ge 30^\circ$), minimum **100 fc (1000 lux)** illumination (T-953), and annual near-distance Jaeger J1 / color acuity checks (T-923). |

### ASTM D610 / SSPC-VIS 2 Rust Grade Thresholds
Grades 10 to 4 follow $R = 6 - 2\log_{10}(P)$ and Grades 4 to 0 follow $R = 8 - 4\log_{10}(P)$:
- **Grade 10:** $\le 0.01\%$ | **Grade 9:** $>0.01\%\text{–}0.03\%$ | **Grade 8:** $>0.03\%\text{–}0.10\%$ | **Grade 7:** $>0.10\%\text{–}0.30\%$
- **Grade 6:** $>0.30\%\text{–}1.00\%$ | **Grade 5:** $>1.00\%\text{–}3.00\%$ | **Grade 4:** $>3.00\%\text{–}10.00\%$ | **Grade 3:** $>10.0\%\text{–}16.0\%$
- **Grade 2:** $>16.0\%\text{–}33.0\%$ | **Grade 1:** $>33.0\%\text{–}50.0\%$ | **Grade 0:** $>50.0\%\text{–}100.0\%$

---

## 4. Comparative Summary of Prior Methods

| Study / Method | Architecture / Features | Dataset / Domain | Illumination / Glare Handling | Spatial Quantification | Integrity Standard Alignment |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Medeiros et al. (2010) | GLCM texture + HSI/color classifier | Refinery carbon-steel surfaces | HSI intensity separation | None (patch classification) | Qualitative NDE |
| Shen et al. (2013, 2018) | HSV/CIELAB + ANN | Painted steel bridges | Perceptual $L^*$ / Hue separation | Rust area % | ASTM D610 / SSPC-VIS 2 |
| Atha & Jahanshahi (2018) | Sliding-window VGG16 / Corrosion7 | Metallic structures | None | Coarse bounding patches | None |
| Bianchi & Hebdon (2022) | DeepLabV3+ (ResNet-50) | 440 VDOT bridge images (4 classes) | Data augmentation only | Pixel mask condition state | AASHTO / BIRM |
| Nash et al. (2022) | Bayesian HRNetV2 (SpotRust) | Crowdsourced steel corrosion | None | Pixel mask + uncertainty map | None |
| Abid et al. (2023) | SegFormer (MiT) | Corrosion imagery | None | Pixel mask only | None |
| Guo et al. (2024) | MCD-Net (CNN + Transformer) | Metal corrosion images | None | Pixel mask only | None |
| Ameli et al. (2024) | YOLOv8 / Mask R-CNN | Steel bridges | Augmentation | Instance area + condition rating | AASHTO |
| **Proposed Hybrid Pipeline (2027)** | **HSV/Telea Glare + CIELAB CLAHE + ResNet34 U-Net + Morphology** | **Multi-class structural steel proxy for process piping** | **Explicit specular glare inpainting + $L^*$ CLAHE** | **% area, connected-component count, max defect $\text{mm}^2$, bounding box ($s, c$), cylindrical correction** | **ASTM D610 / SSPC-VIS 2 grade + API 570 / 579-1 UT screening flag** |

---

## 5. Research Gap Statement

1. **Inspector-to-Inspector Variability in Visual NDE:** Under API 570 and ASME BPVC Section V Article 9, external visual screening relies heavily on subjective human estimates of coating breakdown and ASTM D610 / SSPC-VIS 2 rust percentages. Disagreement is sharpest near maintenance action boundaries (Grades 9–6, spanning 0.03% to 1.0% surface area) and when distinguishing harmless rust rundown staining from active coating delamination.
2. **Sensitivity of Raw Deep Learning to Field Lighting & Glare:** Pure RGB segmentation models trained without explicit illumination normalization suffer false negatives over specular glare hotspots on glossy industrial coatings and false positives inside deep pipe shadows or oil/dirt smudges. Conversely, classical HSV/CIELAB thresholding alone lacks spatial semantic context and misclassifies rust bleed or background brown hues.
3. **Disconnect Between Pixel Metrics and Fitness-for-Service Screening:** Prior computer vision studies typically stop at pixel-level benchmarks (mIoU, F1-score) without converting masks into calibrated engineering quantities—defect cluster counts, largest contiguous area ($\text{mm}^2$), axial/circumferential extents ($s, c$), and objective UT thickness inspection priority flags required by API 570 and API 579-1 / ASME FFS-1 (Parts 4–6).

By integrating **classical OpenCV glare suppression and luminance-only CLAHE** with a **lightweight ResNet34 U-Net**, **morphological post-processing**, and a **calibrated spatial quantification module**, the proposed hybrid pipeline delivers repeatable, auditable visual NDE screening that directly supports API 570 inspection prioritization and reduces inter-inspector subjectivity.
