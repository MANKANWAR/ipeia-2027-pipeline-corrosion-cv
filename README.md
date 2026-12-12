# Robust, Uncertainty-Aware Pipeline External Corrosion Screening & API 570 / API 579-1 Spatial Quantification

**Submission ID:** STPT-1076 — *2027 IPEIA Conference & Exhibition (Student Poster Track)*

An end-to-end, reproducible research framework for external pipeline corrosion visual screening combining **inspection-session leakage auditing**, a **de-confounded 2×2 × 3-seed controlled factorial (`12` runs)**, **ASME BPVC Section V** lighting stress tests + **5 unseen out-of-family corruptions**, **zero-shot external industrial validation** (Ostrava Industrial Complexes, `n = 105`), **Holm-Bonferroni corrected statistics**, post-hoc Temperature Scaling + fail-safe selective deferral, bit-accurate **offline CPU-only ONNX edge deployment**, and automatic **ArUco** + **API 579-1 LTA** 1-page visual inspection reporting.

---

## Key Scientific Findings (v3.0 Methodological Rigor Audit)

### 1. Inspection-Session Leakage Audit (`data/splits/splits_v3_grouped.json`)
Auditing the Virginia Tech structural steel dataset (`DOI: 10.7294/16624663`, 440 images) revealed consecutive inspection-session frames split across train/val/test (`36/66` test and `41/66` val images shared an inspection session with training), inflating held-out mIoU by **`+1.01` to `+2.26 pp`** across all 6 neural architectures ([leakage_sensitivity_audit.json](outputs/tables/leakage_sensitivity_audit.json)). Grouping images into `201` disjoint inspection sessions (`src/make_grouped_split.py`) yields a zero-leakage **`312 / 64 / 64`** split (`0` shared sessions).

### 2. Controlled 2×2 × 3-Seed Factorial (`n = 64` Zero-Leakage Grouped Test & `n = 105` Zero-Shot Ostrava, Tesla T4 CUDA)
Decoupling 6-channel CIELAB residual input gating (`PhysicsChannelGate`) from training-time photometric shadow/glare randomization (`PhysAug`) on identical `SegFormer MiT-B1` (`13.7M`) backbones proved that **training-time `PhysAug` on unmodified 3-channel `SegFormer MiT-B1`** significantly outperforms 6-channel CIELAB gating across every robustness, out-of-family, and zero-shot axis, with `2–5×` lower seed variance and zero inference-time preprocessing cost:

| Factorial Cell (`MiT-B1`, 3 Seeds, Mean ± SD) | Clean Grouped mIoU | Triage Proxy Safe* | ECE (Post-$T$) | In-Family Stress | Combined Stress | OOF Corruptions (5 Unseen) | Ostrava Zero-Shot Dice ($R^2$) | CPU ONNX E2E |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SegFormer (3-Ch, No PhysAug) | **0.6679 ± 0.0113** | 96.88 ± 0.00% | **0.0174 ± 0.0051** | 0.6137 ± 0.0130 | 0.6017 ± 0.0123 | 0.5979 ± 0.0034 | **0.8212 ± 0.0191** (**0.716**) | **95.8 ms (10.4 FPS)** |
| **SegFormer (3-Ch, +PhysAug)** | 0.6659 ± 0.0043 | **97.40 ± 1.81%** | 0.0175 ± 0.0023 | **0.6253 ± 0.0067** | **0.6191 ± 0.0072** | **0.6080 ± 0.0028** | 0.8138 ± 0.0224 (0.701) | **95.8 ms (10.4 FPS)** |
| CorrFusion-Former (6-Ch, No PhysAug) | 0.6629 ± 0.0172 | 96.36 ± 0.91% | 0.0184 ± 0.0043 | 0.6015 ± 0.0316 | 0.5900 ± 0.0457 | 0.5849 ± 0.0140 | 0.7707 ± 0.0941 (0.542) | 119.3 ms (8.4 FPS) |
| CorrFusion-Former (6-Ch, +PhysAug) | 0.6559 ± 0.0142 | 96.88 ± 1.56% | 0.0193 ± 0.0018 | 0.6016 ± 0.0221 | 0.5992 ± 0.0181 | 0.5850 ± 0.0040 | 0.7947 ± 0.0486 (0.656) | 119.3 ms (8.4 FPS) |

- **Holm-Bonferroni Significance:** `SegFormer 3-Ch + PhysAug` significantly beats `CorrFusion-Former 6-Ch + PhysAug` on In-Family Stress (`p_holm = 0.00083`) and Out-of-Family Corruptions (`p_holm = 0.00053`), significantly beats unaugmented `SegFormer` on Out-of-Family Corruptions (`p_holm = 0.0364`, led by refinery steam haze `+2.88 pp` & JPEG `+2.03 pp`), and 3-ch `SegFormer` significantly beats 6-ch `CorrFusion` on zero-shot Ostrava (`p_holm = 2.93e-7` / `6.90e-6`).
- *\*Mask-derived API 570 visual-triage proxy (threshold agreement between predicted and ground-truth visual masks; not physical ultrasonic thickness measurements). Deferring the `10.6%` most uncertain frames elevates visual-triage safety to `98.31%`.*

### 3. Offline CPU-Only ONNX Edge Deployment (ARM64, 8 Threads, Opset 18, `512×512`)

| Model | FP32 / FP16 / INT8 | PyTorch CPU | ORT FP32 CPU | Speedup | E2E ORT (FPS) | Max `\|Δlogit\|` | FP32 mIoU (`Δ`) | FP16 mIoU | INT8 mIoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MobileNetV2 U-Net (3-Ch) | 25.3 / 12.7 / 6.5 MiB | 204.9 ms | **88.9 ms** | 2.30× | **93.2 ms (10.7)** | `9.80e-5` | 0.6808 (`0.00000`) | 0.6810 | 0.6539 |
| **SegFormer MiT-B1 (3-Ch)** | 52.4 / 26.4 / 13.5 MiB | 539.5 ms | 91.2 ms | **5.91×** | 95.8 ms (10.4) | `5.37e-5` | 0.6908 (`0.00000`) | 0.6908 | 0.6905 |
| CorrFusion-Former (6-Ch) | 52.5 / 26.5 / 13.6 MiB | 580.6 ms | 103.5 ms | 5.61× | 119.3 ms (8.4) | `5.20e-5` | 0.6947 (`0.00000`) | 0.6947 | 0.6914 |
| DeepLabV3+ R34 (3-Ch) | 85.6 / 42.8 / 21.5 MiB | 202.2 ms | 119.6 ms | 1.69× | 124.2 ms (8.1) | `5.01e-5` | 0.6794 (`0.00000`) | 0.6794 | 0.6794 |
| ResNet34 U-Net (3-Ch) | 93.2 / 46.6 / 23.4 MiB | 220.5 ms | 135.6 ms | 1.63× | 139.8 ms (7.2) | `4.41e-5` | 0.6896 (`0.00000`) | 0.6896 | 0.6871 |
| CorrFusion-Net (6-Ch) | 93.3 / 46.7 / 23.5 MiB | 286.0 ms | 173.6 ms | 1.65× | 190.0 ms (5.3) | **`3.72e-5`** | **0.6995** (`0.00000`) | **0.6995** | **0.6973** |

---

## Repository Structure

```text
Research IPEIA/
├── configs/default.yaml                 # Centralized seeds, preprocessing, model & API 570 parameters
├── data/
│   ├── README.md                        # In-domain (VT 10.7294/16624663) & external Ostrava docs
│   ├── splits/
│   │   ├── splits.json                  # Original image-level 308/66/66 split (breadth scan)
│   │   ├── session_groups.json          # 201 inspection-session clusters & leakage audit
│   │   └── splits_v3_grouped.json       # Zero-leakage session-grouped 312/64/64 split
│   └── external_ostrava/manifest.json   # 105-image Zenodo 11235637 zero-shot industrial manifest
├── docs/
│   ├── literature_review.md             # Verified review of CV/DL corrosion & API/ASME/AMPP standards
│   └── comprehensive_concepts_guide.md  # Full study & IPEIA 2027 judge Q&A guide
├── notebooks/end_to_end_demo.ipynb      # Interactive inference & spatial quantification walkthrough
├── outputs/
│   ├── checkpoints/                     # Saved threshold, postproc & adaptive-gate JSONs (.pt ignored)
│   ├── edge_onnx/                       # edge_benchmark.json (.onnx artifacts ignored in git)
│   ├── factorial_v3/                    # 12-run controlled factorial JSON & CSVs (.pt ignored)
│   ├── figures/                         # 10 x 300 DPI publication figures (fig1..fig10)
│   ├── tables/                          # benchmark_v2, stress_test, ostrava, leakage_audit, edge_deployment
│   └── metrics_v2.json                  # Breadth scan metrics, Wilcoxon tests & ECE
├── paper/
│   ├── main.tex                         # Two-column LaTeX paper (Overleaf-ready, 0 errors)
│   ├── main.md                          # Synchronized Markdown paper
│   └── references.bib                   # 33 verified BibTeX references
├── poster/poster_content.md             # 400–500 word IPEIA 2027 Student Poster copy
├── src/
│   ├── download_data.py                 # Virginia Tech Figshare downloader (MD5 verified)
│   ├── download_external.py             # Zenodo 11235637 Ostrava downloader & manifest builder
│   ├── make_grouped_split.py            # Inspection-session clustering & zero-leakage grouped split
│   ├── preprocess.py                    # Glare Telea inpainting, L*-CLAHE, splits & Classical CV
│   ├── stress_test.py                   # 5 ASME Sec. V lighting stresses + 5 unseen OOF corruptions
│   ├── train_segmentation.py            # v1 ResNet34 U-Net trainer
│   ├── train_models_v2.py               # Multi-arch trainer with decoupled --phys-aug, --seed & AMP
│   ├── run_factorial_v3.py              # Controlled 2x2 x 3-seed factorial trainer & Holm evaluator
│   ├── plot_factorial_v3.py             # Generates 300 DPI fig10_factorial_and_leakage_rigor.png
│   ├── hybrid_pipeline.py               # Inference wrappers & validation postproc tuning
│   ├── uncertainty.py                   # Temp scaling, 4-view TTA, Risk-Coverage, bootstrap CIs & Holm
│   ├── quantify.py                      # v2.0 ArUco calibration, API 579-1 LTA grouping & ROI grading
│   ├── inspection_report.py             # Automated 1-page 300 DPI API 570 visual NDE report generator
│   ├── export_edge_onnx.py              # Offline ONNX FP32/FP16/INT8 export, parity & CPU edge benchmark
│   ├── evaluate.py                      # v1 3-method benchmark & fig1..fig4
│   └── evaluate_breakthrough.py         # 9-pipeline breadth scan & fig5..fig8
├── tests/
│   ├── test_uncertainty.py              # 19 unit tests for calibration, TTA, adaptive gate & stats
│   ├── test_quantify_v2.py              # 6 unit tests for ArUco (<0.01% err), LTA grouping & sheet
│   ├── test_edge_onnx.py                # 5 CPU-only ONNX FP32/FP16/INT8 export & parity tests
│   └── test_v3_rigor.py                 # 4 unit tests for zero-leakage split, OOF corruptions & Holm stats
└── requirements.txt
```

---

## Quick Reproduction

```bash
# 1. Environment & datasets
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/download_data.py --config configs/default.yaml
PYTHONPATH=. .venv/bin/python src/preprocess.py --config configs/default.yaml
PYTHONPATH=. .venv/bin/python src/make_grouped_split.py
.venv/bin/python src/download_external.py --download --build-manifest

# 2. Run controlled 2x2 x 3-seed factorial (12 models on zero-leakage grouped split)
PYTHONPATH=. .venv/bin/python src/run_factorial_v3.py --epochs 22 --patience 6 --batch-size 8 --amp --num-workers 2
MPLCONFIGDIR=/tmp/mpl_cache PYTHONPATH=. .venv/bin/python src/plot_factorial_v3.py

# 3. Run all 34 unit tests & CPU-only ONNX edge benchmark
PYTHONPATH=. .venv/bin/python tests/test_uncertainty.py
MPLCONFIGDIR=/tmp/mpl_cache PYTHONPATH=. .venv/bin/python tests/test_quantify_v2.py
MPLCONFIGDIR=/tmp/mpl_cache PYTHONPATH=. .venv/bin/python tests/test_edge_onnx.py
PYTHONPATH=. .venv/bin/python tests/test_v3_rigor.py
MPLCONFIGDIR=/tmp/mpl_cache PYTHONPATH=. .venv/bin/python src/export_edge_onnx.py --config configs/default.yaml
```
