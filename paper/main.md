# Robust, Uncertainty-Aware Computer Vision for External Pipeline Corrosion Screening: Leakage-Safe 24-Model Cross-Family Factorial, Failure Analysis, Offline Edge Deployment, and API 570 / API 579-1 Quantification

**2027 IPEIA Conference & Exhibition — Student Poster Track (Submission ID: STPT-1076)**  
**Author:** Mankanwar Singh  
**Affiliation:** Faculty of Applied Science, University of British Columbia (`smankanwar0@gmail.com`)

---

## Abstract

External corrosion and protective coating breakdown pose persistent containment hazards to carbon-steel process piping, yet routine visual screening under **API 570** and **ASTM D610 / SSPC-VIS 2** remains vulnerable to inspector subjectivity, field glare, pipe shadows, and uncalibrated area estimation. We present a reproducible computer vision, uncertainty calibration, and spatial quantification framework evaluated on 440 pixel-annotated structural steel images (Virginia Tech, DOI: `10.7294/16624663`) and **105 unseen Czech heavy-industrial plant images** evaluated strictly zero-shot (Ostrava, DOI: `10.5281/zenodo.11235637`).

Two rigorous methodological audits reshape field deployment recommendations:
1. **Inspection-Session Leakage Audit:** Standard image-level splitting places `36/66` test and `41/66` validation images into training inspection sessions, inflating test mIoU by **`+1.01` to `+2.26 pp`** across all 6 neural architectures. We build a zero-leakage session-grouped split (`312/64/64`, `201` groups, `0` shared sessions).
2. **Complete 24-Model Cross-Family Factorial (`2×2×2×3` seeds on identical Tesla T4 CUDA):** Comparing Vision Transformer (`SegFormer MiT-B1`, `13.7M`) vs. CNN (`ResNet34 U-Net`, `24.4M`), 6-channel CIELAB residual input gating (`PhysicsChannelGate`) vs. raw 3-channel RGB, and training-time photometric shadow/glare randomization (`PhysAug`) across clean imagery, 4 ASME Sec. V stresses, **5 unseen out-of-family corruptions** (defocus, JPEG, cool LED WB cast, refinery steam haze, high-ISO noise), and zero-shot Ostrava transfer proves across **16/16 Holm-Bonferroni cross-family tests** that **plain 3-channel `SegFormer MiT-B1 + PhysAug`** beats every 24.4M CNN configuration across all four suites (`p_holm ≤ 0.017`, reaching `p_holm ≤ 1.8e-9` on unseen corruptions) and beats 6-channel Transformer gating on stress (`p_holm = 0.00083`), unseen corruptions (`p_holm = 0.00053`, and over unaugmented SegFormer `p_holm = 0.0364`), and Ostrava (`0.8138–0.8212` Binary Dice, `R² = 0.701–0.716`, `p_holm < 1e-5`).

Validation Temperature Scaling cuts ECE by **70.5%** (`0.0594 → 0.0175`), worst-case failure auditing confirms conservative over-call behavior with strong in-domain error–uncertainty correlation (`r = 0.613`) catching the worst VT (`P85`) and Ostrava (`P98`) failures, mask-derived API 570 visual-triage safety reaches `97.40 ± 1.81%` (`98.31%` at `10.6%` deferral), and offline CPU-only ARM64 ONNX deployment achieves exact FP32 parity (`ΔmIoU ≤ 1e-6`) at **`95.8 ms` (`10.4 FPS`)** end-to-end (`26.4 MiB` FP16 / `13.5 MiB` INT8), bundled into a zero-dependency local inspector web app (`app/inspector_demo.py`) and printable 300 DPI `25 mm` ArUco scale card.

---

## 1. End-to-End v3.0 Architecture

![v3.0 End-to-End Architecture](../outputs/figures/fig1_pipeline_architecture.png)

---

## 2. Complete 24-Model Cross-Family Zero-Leakage Factorial (`312/64/64`, Tesla T4 CUDA)

![Leakage Audit & 24-Model Cross-Family Factorial](../outputs/figures/fig10_factorial_and_leakage_rigor.png)

| Factorial Cell (3 Seeds Each, Mean ± SD) | Params | Clean mIoU | Triage Safe* | ECE (Post-$T$) | In-Fam. Mean | Combined | OOF Mean | Ostrava Dice | Ostrava Dark | Ostrava $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SegFormer (3-Ch, No PhysAug) | 13.7M | **0.6679 ± 0.0113** | 96.88 ± 0.00% | **0.0174 ± 0.0051** | 0.6137 ± 0.0130 | 0.6017 ± 0.0123 | 0.5979 ± 0.0034 | **0.8212 ± 0.0191** | **0.8351 ± 0.0284** | **0.716 ± 0.069** |
| **SegFormer (3-Ch, +PhysAug)** | 13.7M | 0.6659 ± 0.0043 | 97.40 ± 1.81% | 0.0175 ± 0.0023 | **0.6253 ± 0.0067** | **0.6191 ± 0.0072** | **0.6080 ± 0.0028** | 0.8138 ± 0.0224 | 0.8279 ± 0.0270 | 0.701 ± 0.096 |
| CorrFusion-Former (6-Ch, No Aug) | 13.7M | 0.6629 ± 0.0172 | 96.36 ± 0.91% | 0.0184 ± 0.0043 | 0.6015 ± 0.0316 | 0.5900 ± 0.0457 | 0.5849 ± 0.0140 | 0.7707 ± 0.0941 | 0.7700 ± 0.1209 | 0.542 ± 0.280 |
| CorrFusion-Former (6-Ch, +PhysAug) | 13.7M | 0.6559 ± 0.0142 | 96.88 ± 1.56% | 0.0193 ± 0.0018 | 0.6016 ± 0.0221 | 0.5992 ± 0.0181 | 0.5850 ± 0.0040 | 0.7947 ± 0.0486 | 0.8016 ± 0.0564 | 0.656 ± 0.139 |
| ResNet34 U-Net (3-Ch, No PhysAug) | 24.4M | 0.6567 ± 0.0039 | 96.88 ± 0.00% | 0.0240 ± 0.0065 | 0.5856 ± 0.0107 | 0.5849 ± 0.0184 | 0.5495 ± 0.0127 | 0.7269 ± 0.0058 | 0.7279 ± 0.0085 | 0.355 ± 0.016 |
| ResNet34 U-Net (3-Ch, +PhysAug) | 24.4M | 0.6399 ± 0.0008 | **98.44 ± 0.00%** | 0.0239 ± 0.0068 | 0.5738 ± 0.0102 | 0.5691 ± 0.0128 | 0.5470 ± 0.0230 | 0.7303 ± 0.0211 | 0.7492 ± 0.0229 | 0.381 ± 0.059 |
| CorrFusion-Net (6-Ch, No PhysAug) | 24.4M | 0.6472 ± 0.0124 | 97.40 ± 1.81% | 0.0218 ± 0.0043 | 0.5741 ± 0.0134 | 0.5787 ± 0.0150 | 0.5472 ± 0.0087 | 0.7168 ± 0.0678 | 0.7266 ± 0.0690 | 0.320 ± 0.184 |
| CorrFusion-Net (6-Ch, +PhysAug) | 24.4M | 0.6452 ± 0.0070 | 96.36 ± 0.91% | 0.0231 ± 0.0035 | 0.5871 ± 0.0111 | 0.5898 ± 0.0126 | 0.5586 ± 0.0159 | 0.7443 ± 0.0430 | 0.7739 ± 0.0487 | 0.428 ± 0.095 |

*\*Mask-derived API 570 visual-triage non-undercall proxy (predicted vs. ground-truth visual masks; not physical UT thickness data).*

- **16/16 Cross-Family Holm-Bonferroni Wins:** `SegFormer 3-Ch + PhysAug` (`13.7M`) beats ALL four `24.4M` CNN cells across Clean (`p_holm ≤ 0.0152`), In-Family Stress (`p_holm ≤ 1.52e-7`), Out-of-Family Corruptions (`p_holm ≤ 1.78e-9`), and Zero-Shot Ostrava (`p_holm ≤ 0.0171`).
- **Architectural Sign-Flip:** `Gate × PhysAug` interaction is positive on CNNs (`+2.48 pp` in-family, `+2.41 pp` Ostrava; non-significant after Holm correction `p_holm ≥ 0.096`) and negative on Transformers (`-1.15 pp` in-family, `-1.00 pp` OOF), yet even the best 6-ch CNN trails plain 3-ch `SegFormer + PhysAug` by `3.8–7.0 pp`.

---

## 3. Offline CPU-Only ONNX Deployment, Failure Modes & API 570 Sheet

![Offline Edge ONNX Deployment](../outputs/figures/fig9_edge_onnx_deployment.png)

![Worst-Case Failure Modes & Epistemic Catch](../outputs/figures/fig11_failure_modes.png)

![Uncertainty Calibration & Risk-Coverage](../outputs/figures/fig7_uncertainty_and_risk_coverage.png)

![1-Page Automated API 570 Screening Report](../outputs/figures/fig8_api570_inspection_sheet.png)

- **Offline CPU Edge (`outputs/tables/edge_deployment_benchmark.csv`):** ONNX Runtime accelerates 3-ch `SegFormer MiT-B1` **`5.91×`** (`539.5 → 91.2 ms`; **`95.8 ms` / `10.4 FPS` E2E**, `26.4 MiB` FP16 / `13.5 MiB` INT8, exact FP32 parity `ΔmIoU = 0.00000`).
- **Failure-Mode Transparency (`outputs/tables/failure_mode_audit.json`):** All 4 worst errors across VT & Ostrava are conservative over-calls (patina, rust-stained concrete, brown wood, stained yellow paint); in-domain error–uncertainty correlation `r = 0.6125` catches the worst VT (`P85`) and worst Ostrava (`P98`) failures automatically.
- **Booth-Ready Field Tools:** Zero-dependency offline CPU web console (`app/inspector_demo.py`), exact-scale 300 DPI printable `25.0 mm` ArUco field card (`assets/aruco_25mm_field_card.png`), and CPU-only ONNX walkthrough notebook (`notebooks/end_to_end_demo.ipynb`).
