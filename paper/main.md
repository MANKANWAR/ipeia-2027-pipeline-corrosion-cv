# Robust, Uncertainty-Aware Computer Vision for External Pipeline Corrosion Screening: Leakage-Safe Multi-Seed Ablation, Cross-Domain Transfer, Offline Edge Deployment, and API 570 / API 579-1 Quantification

**2027 IPEIA Conference & Exhibition — Student Poster Track (Submission ID: STPT-1076)**  
**Author:** Mankanwar Singh

---

## Abstract

External corrosion and protective coating breakdown pose persistent containment hazards to carbon-steel process piping, yet routine visual screening under **API 570** and **ASTM D610 / SSPC-VIS 2** remains vulnerable to inspector subjectivity, field glare, pipe shadows, and uncalibrated area estimation. We present a reproducible computer vision, uncertainty calibration, and spatial quantification framework evaluated across **9 pipelines** on 440 pixel-annotated structural steel images (Virginia Tech, DOI: `10.7294/16624663`) and **105 unseen Czech heavy-industrial plant images** evaluated strictly zero-shot (Ostrava, DOI: `10.5281/zenodo.11235637`).

Crucially, two rigorous methodological audits overturn earlier confounded single-seed conclusions and yield a simpler, faster, and more reliable field architecture:
1. **Inspection-Session Leakage Audit:** Standard image-level splitting on the Virginia Tech dataset places `36/66` test and `41/66` validation images in the same inspection sessions as training data, inflating test mIoU by **`+1.01` to `+2.26 pp`** across all 6 neural architectures. We build a zero-leakage session-grouped split (`312` train / `64` val / `64` test, `201` groups, `0` shared sessions).
2. **De-Confounded 2×2 × 3-Seed Factorial (`12` runs on identical Tesla T4 CUDA):** Decoupling our 6-channel CIELAB residual gate (`PhysicsChannelGate`) from training-time photometric domain randomization (`PhysAug`) on identical `SegFormer MiT-B1` backbones proves with Holm-Bonferroni correction that **plain 3-channel `SegFormer MiT-B1 + PhysAug` (`13.7M`)** significantly outperforms 6-channel `CorrFusion-Former` across in-family ASME Sec. V lighting stress (`0.6253 ± 0.0067` vs. `0.6016 ± 0.0221`, `p_holm = 0.00083`), five unseen out-of-family corruptions (`0.6080 ± 0.0028` vs. `0.5850 ± 0.0040`, `p_holm = 0.00053`, and over unaugmented `SegFormer` `0.5979 ± 0.0034`, `p_holm = 0.0364`), and zero-shot Ostrava industrial transfer (`0.8138–0.8212` Binary Dice, `R² = 0.701–0.716`, vs. `0.7707–0.7947`, `p_holm < 1e-5`), with `2–5×` lower seed variance and zero inference-time preprocessing cost.

Validation-fitted Temperature Scaling cuts calibration ECE by **70.5%** (`0.0594 → 0.0175`), mask-derived API 570 visual-triage non-undercall safety reaches **`97.40 ± 1.81%`** (`98.31%` at `10.6%` uncertainty-gated manual deferral), and CPU-only ARM64 ONNX Runtime deployment verifies exact FP32 parity (`ΔmIoU ≤ 1e-6`) while accelerating 3-channel `SegFormer MiT-B1` **`5.91×`** to **`91.2 ms`** (**`95.8 ms` / `10.4 FPS` end-to-end**, `26.4 MiB` FP16 / `13.5 MiB` INT8), paired with automatic ArUco calibration (`<0.01%` synthetic error) and contour edge-to-edge API 579-1 LTA screening sheets.

---

## 1. Methodological Rigor Audit (v3.0)

![Leakage Audit & Controlled 2x2 x 3-Seed Factorial](../outputs/figures/fig10_factorial_and_leakage_rigor.png)

### 1.1 Inspection-Session Leakage Quantification (Old Image-Level Split, `n = 66`)

| Architecture | All Test (`n=66`) | Session-Shared (`n=36`) | Session-Disjoint (`n=30`) | Leakage Inflation |
| :--- | :---: | :---: | :---: | :---: |
| MobileNetV2 U-Net | 0.6808 | 0.6885 | 0.6718 | **+1.67 pp** |
| DeepLabV3+ (ResNet34) | 0.6794 | 0.6832 | 0.6731 | **+1.01 pp** |
| ResNet34 U-Net (Raw) | 0.6896 | 0.6997 | 0.6771 | **+2.26 pp** |
| SegFormer (MiT-B1) | 0.6908 | 0.6965 | 0.6831 | **+1.35 pp** |
| CorrFusion-Net (6-Ch) | 0.6995 | 0.7081 | 0.6897 | **+1.84 pp** |
| CorrFusion-Former (6-Ch) | 0.6947 | 0.7038 | 0.6840 | **+1.97 pp** |

### 1.2 Controlled 2×2 × 3-Seed Factorial (Zero-Leakage Grouped Split `312/64/64`, Tesla T4 CUDA)

| Factorial Cell (`MiT-B1`, 3 Seeds) | Clean mIoU | Active IoU | Triage Safe* | ECE (Post-$T$) | In-Fam. Mean | Combined | OOF Mean | Ostrava Dice | Ostrava Dark | Ostrava $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SegFormer (3-Ch, No PhysAug) | **0.6679 ± 0.0113** | 0.6348 ± 0.0124 | 96.88 ± 0.00% | **0.0174 ± 0.0051** | 0.6137 ± 0.0130 | 0.6017 ± 0.0123 | 0.5979 ± 0.0034 | **0.8212 ± 0.0191** | **0.8351 ± 0.0284** | **0.716 ± 0.069** |
| **SegFormer (3-Ch, +PhysAug)** | 0.6659 ± 0.0043 | **0.6351 ± 0.0090** | **97.40 ± 1.81%** | 0.0175 ± 0.0023 | **0.6253 ± 0.0067** | **0.6191 ± 0.0072** | **0.6080 ± 0.0028** | 0.8138 ± 0.0224 | 0.8279 ± 0.0270 | 0.701 ± 0.096 |
| CorrFusion (6-Ch, No PhysAug) | 0.6629 ± 0.0172 | 0.6320 ± 0.0277 | 96.36 ± 0.91% | 0.0184 ± 0.0043 | 0.6015 ± 0.0316 | 0.5900 ± 0.0457 | 0.5849 ± 0.0140 | 0.7707 ± 0.0941 | 0.7700 ± 0.1209 | 0.542 ± 0.280 |
| CorrFusion (6-Ch, +PhysAug) | 0.6559 ± 0.0142 | 0.6117 ± 0.0252 | 96.88 ± 1.56% | 0.0193 ± 0.0018 | 0.6016 ± 0.0221 | 0.5992 ± 0.0181 | 0.5850 ± 0.0040 | 0.7947 ± 0.0486 | 0.8016 ± 0.0564 | 0.656 ± 0.139 |

*\*Mask-derived API 570 visual-triage non-undercall proxy (threshold agreement between predicted and ground-truth visual masks; not physical UT thickness measurements).*

**Holm-Bonferroni Corrected Planned Contrasts (Seed-Averaged Per-Image, 2,000-Resample Bootstrap 95% Diff CIs):**
- **Clean mIoU:** 6-Ch+Aug vs. 3-Ch+Aug: `-0.0069 [-0.0189, +0.0041]`, `p_holm = 0.686` (n.s.)
- **In-Family ASME Sec. V Stress:** 3-Ch+Aug vs. 3-Ch NoAug: `+0.0086 [+0.0009, +0.0167]`, `p_holm = 0.052`; **6-Ch+Aug vs. 3-Ch+Aug: `-0.0191 [-0.0282, -0.0103]`, `p_holm = 0.00083`** (3-Ch+Aug significantly better)
- **Out-of-Family Corruptions (5 unseen):** **3-Ch+Aug vs. 3-Ch NoAug: `+0.0082 [+0.0006, +0.0157]`, `p_holm = 0.0364`** (significantly better — especially steam haze `+2.88 pp` & JPEG `+2.03 pp`); **6-Ch+Aug vs. 3-Ch+Aug: `-0.0169 [-0.0251, -0.0091]`, `p_holm = 0.00053`**
- **Zero-Shot Ostrava (`n = 105`):** **6-Ch NoAug vs. 3-Ch NoAug: `-0.0349 [-0.0480, -0.0225]`, `p_holm = 2.93e-7`**; **6-Ch+Aug vs. 3-Ch NoAug: `-0.0280 [-0.0466, -0.0121]`, `p_holm = 6.90e-6`**

---

## 2. Exploratory 9-Pipeline Breadth Scan & Offline ONNX Edge Deployment

![Multi-Architecture Pareto & Ablation](../outputs/figures/fig5_architecture_pareto_and_ablation.png)

![Lighting Stress-Test & Zero-Shot Ostrava](../outputs/figures/fig6_lighting_stress_and_crossdomain.png)

### Offline CPU-Only ONNX Edge Deployment (ARM64, 8 Threads, Opset 18, `512×512`)

| Model | FP32 / FP16 / INT8 | PyTorch CPU | ORT FP32 CPU | Speedup | E2E ORT (FPS) | Max `\|Δlogit\|` | FP32 mIoU (`Δ`) | FP16 mIoU | INT8 mIoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MobileNetV2 U-Net (3-Ch) | 25.3 / 12.7 / 6.5 MiB | 204.9 ms | **88.9 ms** | 2.30× | **93.2 ms (10.7)** | `9.80e-5` | 0.6808 (`0.00000`) | 0.6810 | 0.6539 |
| **SegFormer MiT-B1 (3-Ch)** | 52.4 / 26.4 / 13.5 MiB | 539.5 ms | 91.2 ms | **5.91×** | 95.8 ms (10.4) | `5.37e-5` | 0.6908 (`0.00000`) | 0.6908 | 0.6905 |
| CorrFusion-Former (6-Ch) | 52.5 / 26.5 / 13.6 MiB | 580.6 ms | 103.5 ms | 5.61× | 119.3 ms (8.4) | `5.20e-5` | 0.6947 (`0.00000`) | 0.6947 | 0.6914 |
| DeepLabV3+ R34 (3-Ch) | 85.6 / 42.8 / 21.5 MiB | 202.2 ms | 119.6 ms | 1.69× | 124.2 ms (8.1) | `5.01e-5` | 0.6794 (`0.00000`) | 0.6794 | 0.6794 |
| ResNet34 U-Net (3-Ch) | 93.2 / 46.6 / 23.4 MiB | 220.5 ms | 135.6 ms | 1.63× | 139.8 ms (7.2) | `4.41e-5` | 0.6896 (`0.00000`) | 0.6896 | 0.6871 |
| CorrFusion-Net (6-Ch) | 93.3 / 46.7 / 23.5 MiB | 286.0 ms | 173.6 ms | 1.65× | 190.0 ms (5.3) | **`3.72e-5`** | **0.6995** (`0.00000`) | **0.6995** | **0.6973** |

![Offline Edge ONNX Deployment](../outputs/figures/fig9_edge_onnx_deployment.png)

---

## 3. Uncertainty Calibration & API 570 / API 579-1 Engineering Output

![Uncertainty Calibration & Risk-Coverage](../outputs/figures/fig7_uncertainty_and_risk_coverage.png)

![1-Page Automated API 570 Screening Report](../outputs/figures/fig8_api570_inspection_sheet.png)

- **Calibration & Fail-Safe Deferral:** Validation Temperature Scaling cuts ECE by **70.5%** on `SegFormer + PhysAug` (`0.0594 → 0.0175`), and routing the `10.6%` most uncertain frames to manual inspector review lifts mask-derived API 570 visual-triage non-undercall safety to **98.31%**.
- **Engineering Quantification v2.0:** Automatic `DICT_4X4_50` magnetic ArUco scaling (`<0.01%` synthetic error), contour edge-to-edge API 579-1 LTA grouping (`795` interacting pairs across `58/66` frames), and structural metallic ROI-adjusted ASTM D610 grading (`+0.94%` mean area uplift).
- **Recommended Field Configuration:** **`SegFormer MiT-B1 (3-Ch) + PhysAug`** — highest combined lighting & out-of-family corruption resilience, strong zero-shot industrial transfer (`0.814–0.821` Ostrava Dice), `2–5×` lower cross-seed variance, and **`10.4 FPS` (`95.8 ms`)** end-to-end offline ARM64 CPU execution (`26.4 MiB` FP16 / `13.5 MiB` INT8).
