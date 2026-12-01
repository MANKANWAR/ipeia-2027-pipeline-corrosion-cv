# Automated Detection and Spatial Quantification of Pipeline External Corrosion Using Computer Vision and Deep Learning

**2027 IPEIA Conference & Exhibition — Student Poster Track (Submission ID: STPT-1076)**  
**Author:** Mankanwar Singh

---

## Abstract

External corrosion and protective coating breakdown threaten the containment integrity of in-service carbon-steel process piping, yet routine visual examination under **API 570** and **ASTM D610 / SSPC-VIS 2** relies on subjective human estimates of rusted surface area. This study presents and benchmarks an end-to-end, reproducible computer vision pipeline integrating classical OpenCV illumination normalization with deep learning semantic segmentation and calibrated spatial quantification. Using 440 pixel-annotated structural steel inspection images remapped into three engineering classes—**Intact Coating (75.71%)**, **Coating Degradation (12.90%)**, and **Active Surface Corrosion (11.39%)**—with a deterministic 70/15/15 stratified split (308 train / 66 validation / 66 test), we evaluate: (1) a train-calibrated **Classical CV Baseline** (HSV/CIELAB thresholding), (2) a **Deep Learning Only** ResNet34 U-Net on raw RGB inputs, and (3) a **Hybrid Pipeline** combining HSV specular-glare Telea inpainting, CIELAB $L^*$-channel CLAHE, bilateral denoising, and ResNet34 U-Net. On the held-out test set ($n = 66$), deep learning improves 3-class **mIoU** from **0.3655** (Classical CV) to **0.6896** (DL-Only) and **0.6802** (Hybrid), with **Macro Dice/F1** rising from **0.4918** to **0.8051** and **0.7985**. While DL-Only achieves marginally higher mIoU and lower latency (47.15 vs. 68.20 ms/image on Apple M1 Pro MPS), the Hybrid Pipeline achieves the highest defect recall across both Coating Degradation (**0.6971**) and Active Surface Corrosion (**0.7775**). Downstream spatial quantification converts pixel masks into calibrated defect cluster areas ($\text{mm}^2$ on an NPS 6 Schedule 40 reference pipe, $\text{OD} = 168.3\text{ mm}$), ASTM D610/SSPC-VIS 2 rust grades, and API 570 Ultrasonic Testing (UT) priority flags, achieving $R^2 = 0.9269$ ($\text{MAE} = 3.48\%$) against ground-truth corroded area, **86.36%** exact UT priority agreement, and a **93.94%** non-undercall safety rate.

---

## 1. Introduction & Industry Motivation

External corrosion and protective coating degradation are leading integrity threats for in-service carbon-steel process piping across refining, petrochemical, and midstream facilities (API 570, 5th Ed., 2024; API RP 583, 2021). Under **API 570**, external visual inspections provide the primary screening gate to detect coating blistering, delamination, atmospheric rusting, and Corrosion Under Insulation (CUI) before wall thinning compromises containment. When localized metal loss or pitting is identified, Non-Destructive Examination (NDE)—such as spot or automated Ultrasonic Testing (UT)—captures remaining wall thickness ($t_{mm}$), axial extent ($s$), and circumferential extent ($c$) for **API 579-1 / ASME FFS-1** (Parts 4–6) Fitness-for-Service evaluations.

In practice, routine visual inspection suffers from substantial inspector-to-inspector variability. While **ASME BPVC Section V, Article 9** standardizes direct visual geometry ($\le 600\text{ mm}$ distance, $\ge 30^\circ$ viewing angle), minimum lighting ($\ge 1000\text{ lux}$), and annual Jaeger J1 acuity checks, grading corrosion severity under **ASTM D610 / AMPP SSPC-VIS 2** remains subjective. Estimating surface percentages across logarithmic thresholds—particularly Grades 9 through 6 spanning **0.03% to 1.00%**—is error-prone under field shadows, specular glare on glossy coatings, and harmless rust rundown staining.

This research addresses that gap via a reproducible, open-source Python workflow linking classical OpenCV preprocessing, transfer-learned semantic segmentation, and calibrated spatial quantification to standardize API 570 external visual screening.

---

## 2. Related Work

### 2.1 Deep Learning for Corrosion Semantic Segmentation
Early CNN approaches framed corrosion detection as patch classification: Atha and Jahanshahi (2018) reported 96.57%–98.47% F1-score using custom compact CNNs (`Corrosion7`) and VGG16, while Nash et al. (2018, 2022) introduced Bayesian uncertainty estimation (`SpotRust`, modified HRNetV2, 0.55 mIoU / 0.70 F1 ensemble) to flag low-confidence regions. Pixel-wise semantic segmentation architectures such as **U-Net** (Ronneberger et al., 2015) with **ResNet** encoders (He et al., 2016) and **DeepLabV3+** (Chen et al., 2018) enabled direct defect area measurement; Bianchi and Hebdon (2021, 2022) published the 440-image *Corrosion Condition State Semantic Segmentation Dataset* (`10.7294/16624663`) and achieved 86.67% F1 with DeepLabV3+ (ResNet-50). Recent works explore transformers and attention modules—including **SegFormer** (Xie et al., 2021; Abid et al., 2023: 71.16% mIoU), **MCD-Net** (Guo et al., 2024: 73.55% mIoU / 84.53% F1), **YOLOv8** (Jocher et al., 2023; Ameli et al., 2024; Chen et al., 2025: 96.3% mAP), and CBAM-enhanced HRNetV2 for drainage pipe CCTV (Gao et al., 2025: 95.92% mIoU)—but rarely convert pixel masks into API 570 / API 579-1 screening metrics.

### 2.2 Classical Computer Vision Preprocessing
On metallic surfaces, **CLAHE** (Zuiderveld, 1994) enhances shadowed contrast without over-amplifying homogeneous noise. Medeiros et al. (2010) fused color and GLCM texture features on refinery steel vessels, while Shen et al. (2013, 2018) and Bonnín-Pascual and Ortiz (2014) used HSV and CIELAB perceptual spaces to decouple rust chromaticity from illumination intensity. Localized specular glare on glossy coatings can be suppressed in real time via HSV highlight thresholding and **Telea Fast Marching Method (FMM) inpainting** (Telea, 2004).

### 2.3 Research Gap
Pure color thresholding lacks semantic context and fails on shadows or warm-toned backgrounds, while raw RGB deep networks lack explicit glare/illumination normalization and output uncalibrated pixel masks. Combining OpenCV preprocessing, lightweight segmentation, and calibrated spatial metrics creates an auditable bridge between field visual examination and NDE scheduling.

---

## 3. Methodology

![End-to-End Hybrid Pipeline Architecture](../outputs/figures/fig1_pipeline_architecture.png)

### 3.1 Dataset, Class Remapping, and Stratified Splits
We utilize the open-access *Corrosion Condition State Semantic Segmentation Dataset* (v2, CC0, DOI: `10.7294/16624663`), containing 440 unique $512 \times 512$ RGB structural steel images (zero duplicate hashes). Programmatic verification against JSON polygon labels confirmed four mask RGB values remapped into three process-piping NDE classes:
- **Class 0 — Intact Coating / Background (`75.71%`):** RGB `(0,0,0)` (Good/Background)
- **Class 1 — Coating Degradation (`12.90%`):** RGB `(128,0,0)` (`2_Fair_Steel_Corrosion`)
- **Class 2 — Active Surface Corrosion (`11.39%`):** RGB `(0,128,0)` + `(128,128,0)` (`3_Poor` 8.78% + `4_Severe` 2.61%)

Painted structural carbon steel serves as an open-access visual proxy for coated external carbon-steel piping. All 440 images were split via deterministic stratification (`seed = 42`, 70/15/15) into **308 train**, **66 validation**, and **66 held-out test** images (`data/splits/splits.json`).

### 3.2 Stage 1: Classical CV Preprocessing & Baseline
1. **Specular Glare Suppression:** HSV pixels with $V \ge 235$ and $S \le 35$ (filtering connected regions between 4 px and 12% of image area so diffuse sky is untouched) are dilated ($3 \times 3$) and inpainted using `cv2.INPAINT_TELEA` ($\text{radius} = 3$).
2. **Luminance-Only CLAHE & Denoising:** CLAHE ($\text{clipLimit} = 2.0$, $8 \times 8$ tiles) is applied solely to the CIELAB $L^*$ channel to preserve $a^*, b^*$ rust chromaticity, followed by edge-preserving bilateral filtering ($d = 5$, $\sigma_c = \sigma_s = 35$).
3. **Classical CV Baseline:** A 96-combination HSV/CIELAB grid search with $5 \times 5$ elliptical morphology was calibrated strictly on the 308 training images, yielding optimal parameters (`active_a_min=134`, `active_v_max=190`, `degrad_a_min=130`, `degrad_b_min=132`, `hsv_s_min=55`, `hue_max=24`; train calibration mIoU = 0.3732).

### 3.3 Stages 2–3: ResNet34 U-Net & Post-Processing
Two identical **U-Net (ResNet34 ImageNet encoder, 24.44M params)** models were trained for 35 epochs (batch size 8, Apple M1 Pro MPS, `AdamW` with encoder LR $3\times 10^{-4}$ and decoder LR $1\times 10^{-3}$, CosineAnnealingLR, and 50/50 weighted Cross-Entropy $[0.70, 1.25, 1.35]$ + Multi-Class Soft Dice loss):
- **DL-Only:** raw RGB inputs (`best_val_mIoU = 0.6681` at Epoch 34, 1478.9 s).
- **Hybrid:** Stage 1 preprocessed inputs (`best_val_mIoU = 0.6507` at Epoch 34, 1568.2 s).

Validation-only tuning of morphological closing, hole filling, and minimum cluster filtering (`n = 66` val) selected `(min_area_px=0, close_kernel_size=0)` because aggressive morphological smoothing reduced validation mIoU (`0.6483` vs `0.6507`).

### 3.4 Stage 4: Calibrated Spatial Quantification & Screening
Assuming a reference **NPS 6 Schedule 40 pipe** ($\text{OD} = 168.3\text{ mm}$) occupying 85% of the 512-px frame width ($0.3867\text{ mm/px}$, $0.1495\text{ mm}^2/\text{px}$, cylindrical $\pm 60^\circ$ arc correction factor $1.2092\times$), Stage~4 computes:
- **Area Percentages:** intact, coating degradation ($P_1$), active corrosion ($P_2$), and total corroded ($P_{\text{tot}}$).
- **8-Connected Cluster Metrics:** zone count ($\ge 10\text{ px}$), largest defect area ($\text{mm}^2$), bounding dimensions ($s, c$ proxy in mm), and minimum inter-cluster spacing (mm).
- **ASTM D610 / SSPC-VIS 2 Rating:** Grades 10–0 with spatial suffix (`S`, `G`, `P`, `H`).
- **API 570 UT Priority Flag:** **HIGH** ($P_2 > 3.0\%$, $P_{\text{tot}} > 10.0\%$, or largest active defect $\ge 500\text{ mm}^2$), **MODERATE** ($P_2 \ge 0.5\%$ or $P_{\text{tot}} \ge 2.0\%$), or **LOW**.

---

## 4. Experimental Setup & Results

### 4.1 Held-Out Test Set Benchmark (`n = 66`, MPS GPU / OpenCV CPU)

| Method | 3-Class mIoU | Macro Dice / F1 | Macro Prec / Rec | Pixel Acc. | Binary Corr. IoU / Dice | Per-Class IoU (Intact / Degrad. / Active) | Area $R^2$ / MAE | Latency (ms/img) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical CV Baseline** | 0.3655 | 0.4918 | 0.4847 / 0.5072 | 0.6699 | 0.3628 / 0.5324 | 0.6772 / 0.1038 / 0.3156 | -0.9893 / 18.40% | **11.69** |
| **DL-Only (ResNet34 U-Net)** | **0.6896** | **0.8051** | **0.8080** / 0.8032 | **0.8964** | **0.7462** / **0.8547** | **0.9068** / **0.5054** / **0.6566** | **0.9395** / **3.24%** | 47.15 |
| **Hybrid Pipeline** | 0.6802 | 0.7985 | 0.7933 / **0.8047** | 0.8890 | 0.7258 / 0.8411 | 0.8958 / 0.4982 / 0.6466 | 0.9269 / 3.48% | 68.20 |

![Quantitative Benchmark Comparison](../outputs/figures/fig3_performance_comparison.png)

Both ResNet34 U-Net approaches surpass Classical CV by **+31.47 to +32.41 percentage points in mIoU** and turn negative area correlation ($R^2 = -0.9893$) into strong quantitative agreement ($R^2 = 0.9269\text{–}0.9395$). Crucially, the **Hybrid Pipeline** achieves the highest defect recall on both **Coating Degradation (0.6971 vs. 0.6911)** and **Active Surface Corrosion (0.7775 vs. 0.7660)**, maximizing sensitivity against missed defects.

### 4.2 Qualitative & Spatial Quantification Results

![Qualitative Comparison Grid](../outputs/figures/fig2_qualitative_grid.png)

![Spatial Quantification and Screening](../outputs/figures/fig4_spatial_quantification.png)

Across the 66 held-out test images, Stage~4 detects **452 discrete corrosion clusters** (mean 6.85 zones/image, median cluster area **29.4 mm²**) and achieves **$R^2 = 0.9269$** ($\text{MAE} = 3.48\%$, $\text{RMSE} = 5.21\%$) between predicted and ground-truth corroded surface area. Against ground-truth UT priority classifications (47 HIGH, 16 MODERATE, 3 LOW), the Hybrid Pipeline assigns 52 HIGH, 7 MODERATE, and 7 LOW flags—delivering **86.36% exact agreement (57/66)** and a **93.94% non-undercall safety rate (62/66)**.

---

## 5. Discussion, Field Deployment Workflow & Limitations

- **DL-Only vs. Hybrid Trade-Off:** Unconditional Stage~1 preprocessing enhances shadow/glare defect recall (+0.60 pp Degradation, +1.15 pp Active Corrosion) at a modest cost of $-0.94$ pp mIoU and $+21.05$ ms/image CPU overhead because global $L^*$-CLAHE slightly amplifies chromatic noise on weathered concrete/primer and Telea inpainting smooths fine specular texture. Conditionally triggering Stage~1 only on high-glare or low-contrast frames offers a practical production optimization.
- **Field Deployment Workflow:** Inspectors capture standardized images ($\le 600\text{ mm}$, $\ge 1000\text{ lux}$ per ASME Section~V Art.~9) with a magnetic fiducial target or known pipe OD; edge inference (~15–21 FPS) outputs color-coded overlays, ASTM D610/SSPC-VIS 2 grades, defect cluster extents ($s, c$), and API 570 UT priority tickets into the plant IDMS.
- **Limitations:** (1) Structural bridge steel imagery serves as an open-access proxy for coated piping; (2) pixel-to-mm conversion assumes nominal pipe OD framing without stereo/LiDAR depth; (3) visual imaging cannot detect hidden CUI beneath intact jacketing (API RP 583); and (4) rust rundown staining remains challenging without multi-view or thickness verification.

---

## 6. Conclusion & Future Work

We delivered a reproducible open-source benchmark and spatial quantification framework linking computer vision directly to API 570 and ASTM D610/SSPC-VIS 2 inspection workflows. Deep learning raises 3-class mIoU from 0.3655 to 0.6802–0.6896 while enabling calibrated defect sizing ($R^2 = 0.9269$–$0.9395$) and 93.94% non-undercall UT screening safety. Future work will curate an in-service piping dataset with magnetic fiducial scale markers, evaluate conditional glare-triggered preprocessing, add Bayesian confidence maps, and package CoreML/ONNX models for tablet deployment.

---

## References

1. Abid, S., Amroune, M., Bendib, I., & Haouam, M.-Y. (2023). SegFormer: Semantic Segmentation Based Transformers For Corrosion Detection. *ICNAS*, 1–6. DOI: `10.1109/icnas59892.2023.10330461`
2. Ameli, Z., Nesheli, S. J., & Landis, E. N. (2024). Deep Learning-Based Steel Bridge Corrosion Segmentation and Condition Rating Using Mask RCNN and YOLOv8. *Infrastructures*, 9(1), 3. DOI: `10.3390/infrastructures9010003`
3. American Petroleum Institute. (2021). *API RP 583: Corrosion Under Insulation and Fireproofing* (2nd ed.).
4. American Petroleum Institute. (2024). *API 570: Piping Inspection Code* (5th ed.).
5. API & ASME. (2021). *API 579-1/ASME FFS-1: Fitness-For-Service* (Parts 4–6).
6. AMPP (formerly SSPC). (2000). *SSPC-VIS 2: Standard Method of Evaluating Degree of Rusting on Painted Steel Surfaces*.
7. ASME. (2025). *ASME BPVC Section V: Nondestructive Examination, Article 9: Visual Examination*.
8. ASTM International. (2019). *ASTM D610-08(2019): Standard Practice for Evaluating Degree of Rusting on Painted Steel Surfaces*. DOI: `10.1520/D0610-08R19`
9. Atha, D. J., & Jahanshahi, M. R. (2018). Evaluation of deep learning approaches based on convolutional neural networks for corrosion detection. *Structural Health Monitoring*, 17(5), 1110–1128. DOI: `10.1177/1475921717737051`
10. Bianchi, E., & Hebdon, M. (2021). *Corrosion Condition State Semantic Segmentation Dataset*. Virginia Tech University Libraries. DOI: `10.7294/16624663`
11. Bianchi, E., & Hebdon, M. (2022). Development of Extendable Open-Source Structural Inspection Datasets. *J. Comput. Civ. Eng.*, 36(6), 04022039. DOI: `10.1061/(ASCE)CP.1943-5487.0001045`
12. Bonnín-Pascual, F., & Ortiz, A. (2014). Corrosion Detection for Automated Visual Inspection. In *Developments in Corrosion Protection*, IntechOpen, 619–632. DOI: `10.5772/57209`
13. Chen, H., Cao, Y., Cao, S., & Piao, H. (2025). A Study of Corrosion-Grade Recognition on Metal Surfaces Based on Improved YOLOv8 Model. *Sensors*, 25(8), 2630. DOI: `10.3390/s25082630`
14. Chen, L.-C., Zhu, Y., Papandreou, G., Schroff, F., & Adam, H. (2018). Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation. *ECCV*, 833–851. DOI: `10.1007/978-3-030-01234-2_49`
15. Gao, L., et al. (2025). An Improved HRNetV2-Based Semantic Segmentation Algorithm for Pipe Corrosion Detection in Smart City Drainage Networks. *J. Imaging*, 11(10), 325. DOI: `10.3390/jimaging11100325`
16. Guo, J., Wang, L., & Hua, L. (2024). Efficient Metal Corrosion Area Detection Model Combining Convolution and Transformer. *Applied Sciences*, 14(21), 9900. DOI: `10.3390/app14219900`
17. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *IEEE CVPR*, 770–778. DOI: `10.1109/CVPR.2016.90`
18. Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8* (v8.0.0).
19. Medeiros, F. N. S., Ramalho, G. L. B., Bento, M. P., & Medeiros, L. C. L. (2010). On the Evaluation of Texture and Color Features for Nondestructive Corrosion Detection. *EURASIP J. Adv. Signal Process.*, 817473. DOI: `10.1155/2010/817473`
20. Nash, W. T., Drummond, T. W., & Birbilis, N. (2018). A review of deep learning in the study of materials degradation. *npj Materials Degradation*, 2(1), 37. DOI: `10.1038/s41529-018-0058-x`
21. Nash, W., Zheng, L., & Birbilis, N. (2022). Deep learning corrosion detection with confidence. *npj Materials Degradation*, 6(1), 26. DOI: `10.1038/s41529-022-00232-6`
22. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI*, 234–241. DOI: `10.1007/978-3-319-24574-4_28`
23. Shen, H.-K., Chen, P.-H., & Chang, L.-M. (2013). Automated steel bridge coating rust defect recognition method based on color and texture feature. *Automation in Construction*, 31, 338–356. DOI: `10.1016/j.autcon.2012.11.003`
24. Shen, H.-K., Chen, P.-H., & Chang, L.-M. (2018). Human-visual-perception-like intensity recognition for color rust images based on artificial neural network. *Automation in Construction*, 90, 178–187. DOI: `10.1016/j.autcon.2018.02.023`
25. Telea, A. (2004). An Image Inpainting Technique Based on the Fast Marching Method. *J. Graphics Tools*, 9(1), 23–34. DOI: `10.1080/10867651.2004.10487596`
26. Xie, E., Wang, W., Yu, Z., Anandkumar, A., Álvarez, J. M., & Luo, P. (2021). SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. *NeurIPS*, 34, 12077–12090.
27. Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. In *Graphics Gems IV*, 474–485. DOI: `10.1016/B978-0-12-336156-1.50061-6`
