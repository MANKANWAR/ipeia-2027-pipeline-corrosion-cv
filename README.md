# Robust, Uncertainty-Aware Pipeline External Corrosion Screening & API 570 / API 579-1 Spatial Quantification

**Submission ID:** STPT-1076 — *2027 IPEIA Conference & Exhibition (Student Poster Track)*

An end-to-end, reproducible visual NDE screening framework combining **inspection-session leakage auditing**, a **complete 24-model zero-leakage cross-family controlled factorial (`SegFormer MiT-B1` ViT vs. `ResNet34 U-Net` CNN × `PhysicsChannelGate` × `PhysAug` × `3` seeds)**, **ASME BPVC Section V** lighting stresses + **5 unseen out-of-family corruptions**, **zero-shot external industrial validation** (Ostrava Industrial Complexes, `n = 105`), **Holm-Bonferroni corrected statistics**, transparent **worst-case failure auditing**, bit-accurate **offline CPU-only ONNX edge deployment**, a **zero-dependency offline booth/tablet web console (`app/inspector_demo.py`)**, and a printable 300 DPI **`25.0 mm` magnetic ArUco scale card**.

---

## Core Scientific Findings (v3.0 Rigor Study)

### 1. Inspection-Session Leakage Audit (`data/splits/splits_v3_grouped.json`)
Auditing the Virginia Tech structural steel dataset (`DOI: 10.7294/16624663`, 440 images) revealed consecutive inspection-session frames split across train/val/test (`36/66` test and `41/66` val images shared an inspection session with training), inflating held-out mIoU by **`+1.01` to `+2.26 pp`** across all 6 neural models ([leakage_sensitivity_audit.json](outputs/tables/leakage_sensitivity_audit.json)). Grouping images into `201` disjoint inspection sessions (`src/make_grouped_split.py`) yields a zero-leakage **`312 / 64 / 64`** split (`0` shared sessions).

### 2. Complete 24-Model Cross-Family Zero-Leakage Factorial (`312/64/64` & `n = 105` Ostrava, Tesla T4 CUDA)

| Factorial Cell (3 Seeds Each, Mean ± SD) | Params | Clean Grouped mIoU | Triage Proxy Safe* | ECE (Post-$T$) | In-Family Stress | Out-of-Family (5 Unseen) | Ostrava Zero-Shot Dice ($R^2$) | CPU ONNX E2E |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SegFormer (3-Ch, No PhysAug) | 13.7M | **0.6679 ± 0.0113** | 96.88 ± 0.00% | **0.0174 ± 0.0051** | 0.6137 ± 0.0130 | 0.5979 ± 0.0034 | **0.8212 ± 0.0191** (**0.716**) | **95.8 ms (10.4 FPS)** |
| **SegFormer (3-Ch, +PhysAug)** | 13.7M | 0.6659 ± 0.0043 | 97.40 ± 1.81% | 0.0175 ± 0.0023 | **0.6253 ± 0.0067** | **0.6080 ± 0.0028** | 0.8138 ± 0.0224 (0.701) | **95.8 ms (10.4 FPS)** |
| CorrFusion-Former (6-Ch, No Aug) | 13.7M | 0.6629 ± 0.0172 | 96.36 ± 0.91% | 0.0184 ± 0.0043 | 0.6015 ± 0.0316 | 0.5849 ± 0.0140 | 0.7707 ± 0.0941 (0.542) | 119.3 ms (8.4 FPS) |
| CorrFusion-Former (6-Ch, +PhysAug) | 13.7M | 0.6559 ± 0.0142 | 96.88 ± 1.56% | 0.0193 ± 0.0018 | 0.6016 ± 0.0221 | 0.5850 ± 0.0040 | 0.7947 ± 0.0486 (0.656) | 119.3 ms (8.4 FPS) |
| ResNet34 U-Net (3-Ch, No PhysAug) | 24.4M | 0.6567 ± 0.0039 | 96.88 ± 0.00% | 0.0210 ± 0.0048 | 0.5856 ± 0.0107 | 0.5495 ± 0.0127 | 0.7269 ± 0.0058 (0.355) | 139.8 ms (7.2 FPS) |
| ResNet34 U-Net (3-Ch, +PhysAug) | 24.4M | 0.6399 ± 0.0008 | **98.44 ± 0.00%** | 0.0218 ± 0.0029 | 0.5738 ± 0.0102 | 0.5470 ± 0.0230 | 0.7303 ± 0.0211 (0.381) | 139.8 ms (7.2 FPS) |
| CorrFusion-Net (6-Ch, No PhysAug) | 24.4M | 0.6472 ± 0.0124 | 97.40 ± 0.90% | 0.0214 ± 0.0036 | 0.5741 ± 0.0134 | 0.5472 ± 0.0087 | 0.7168 ± 0.0678 (0.320) | 190.0 ms (5.3 FPS) |
| CorrFusion-Net (6-Ch, +PhysAug) | 24.4M | 0.6452 ± 0.0070 | 96.36 ± 0.90% | 0.0219 ± 0.0022 | 0.5871 ± 0.0111 | 0.5586 ± 0.0159 | 0.7443 ± 0.0430 (0.428) | 190.0 ms (5.3 FPS) |

- **16/16 Cross-Family Holm-Bonferroni Wins:** `SegFormer 3-Ch + PhysAug` (`13.7M`, `95.8 ms` CPU) significantly beats ALL four `24.4M` CNN cells across Clean (`p_holm ≤ 0.015`), In-Family Stress (`p_holm ≤ 1.5e-7`), Out-of-Family Corruptions (`p_holm ≤ 1.8e-9`), and Zero-Shot Ostrava (`p_holm ≤ 0.017`).
- **De-Confounded Within-Family Insight:** On Vision Transformers, training-time `PhysAug` significantly improves unseen corruptions (`p_holm = 0.0364`; steam haze `+2.88 pp`, JPEG `+2.03 pp`) while 6-ch CIELAB gating degrades robustness (`p_holm ≤ 0.00083`) and Ostrava transfer (`p_holm < 1e-5`). On CNNs, `Gate × PhysAug` shows a positive interaction (`CorrFusion-Net + PhysAug` modestly edges raw CNNs, `p_holm ≥ 0.096`), yet even the best 6-ch CNN trails 3-ch `SegFormer + PhysAug` by `3.8–7.0 pp`.
- **Worst-Case Failure Audit (`outputs/figures/fig11_failure_modes.png`):** All 4 worst errors across VT & Ostrava are conservative over-calls (patina, rust-stained concrete, brown wood, stained yellow paint) rather than missed active pits, with in-domain error–uncertainty Pearson `r = 0.6125` flagging the worst VT (`P85`) and Ostrava (`P98`) cases automatically.
- *\*Mask-derived API 570 visual-triage proxy (threshold agreement between predicted and ground-truth visual masks; not physical ultrasonic wall-thickness data).*

---

## Live Offline Booth Demo & Printable Field Card

```bash
# 1. Start the zero-dependency offline CPU ONNX web app (no Wi-Fi or GPU needed!)
PYTHONPATH=. .venv/bin/python app/inspector_demo.py --port 8501
# Open http://127.0.0.1:8501 to upload pipe photos or click VT/Ostrava presets & export 300 DPI API 570 reports

# 2. Run automated HTTP smoke test
PYTHONPATH=. .venv/bin/python app/inspector_demo.py --smoke-test
```

- **Printable 300 DPI `25.0 mm` ArUco Magnetic Scale Card:** [`assets/aruco_25mm_field_card.png`](assets/aruco_25mm_field_card.png) (ISO ID-1 credit-card format with `DICT_4X4_50` ID 0 marker, 0–50 mm ruler, and ASME Sec. V Art. 9 checklist).
- **IPEIA 2027 90-Second Pitch & Booth Playbook:** [`poster/judge_pitch_and_booth_guide.md`](poster/judge_pitch_and_booth_guide.md).

---

## Repository Structure

```text
Research IPEIA/
├── app/inspector_demo.py                # Zero-dependency offline CPU ONNX inspector web app
├── assets/
│   ├── aruco_25mm_field_card.png        # Exact-scale 300 DPI printable 25.0 mm ArUco field card
│   ├── ubc_logo.png                     # Official UBC logo used on the 48"×48" IPEIA poster
│   └── github_qr_code.png               # Scannable QR code linking to this repository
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
├── notebooks/end_to_end_demo.ipynb      # CPU-only ONNX end-to-end screening walkthrough
├── outputs/
│   ├── edge_onnx/edge_benchmark.json    # 6-model FP32/FP16/INT8 CPU ONNX benchmark (.onnx ignored)
│   ├── factorial_v3/                    # 12-run Transformer factorial JSON & Holm CSVs (.pt ignored)
│   ├── factorial_v3_cnn/                # 12-run CNN factorial JSON, Holm CSVs & cross-family stats
│   ├── figures/                         # 11 x 300 DPI paper figures (fig1..fig11) + 5 poster-scale figures (poster/)
│   └── tables/                          # benchmark_v2, leakage_audit, failure_mode_audit, edge_deployment
├── paper/
│   ├── main.tex                         # Overleaf-ready two-column LaTeX paper (0 lint errors)
│   ├── main.md                          # Synchronized Markdown paper
│   └── references.bib                   # 33 verified BibTeX references
├── poster/
│   ├── IPEIA_2027_STPT1076_Poster.pptx  # Print-ready 48"×48" official IPEIA Student Poster (UBC)
│   ├── IPEIA_2027_STPT1076_Poster_preview.png # High-res visual verification render of final poster
│   ├── poster_content.md                # 400–500 word IPEIA 2027 Student Poster copy
│   └── judge_pitch_and_booth_guide.md   # 90-second judge pitch, layout map & booth demo checklist
├── src/
│   ├── make_grouped_split.py            # Inspection-session clustering & zero-leakage grouped split
│   ├── stress_test.py                   # 5 ASME Sec. V lighting stresses + 5 unseen OOF corruptions
│   ├── train_models_v2.py               # Multi-arch trainer with decoupled --phys-aug, --seed & AMP
│   ├── run_factorial_v3.py              # Controlled 2x2x3 factorial trainer (--family transformer|cnn)
│   ├── plot_factorial_v3.py             # Generates 300 DPI fig10 (24-model cross-family rigor)
│   ├── plot_fig1_and_fig11.py           # Generates v3.0 fig1 & fig11 worst-case failure gallery
│   ├── generate_field_card.py           # Generates & self-verifies 300 DPI 25 mm ArUco scale card
│   ├── uncertainty.py                   # Temp scaling, 4-view TTA, Risk-Coverage, bootstrap CIs & Holm
│   ├── quantify.py                      # v2.0 ArUco calibration, API 579-1 LTA grouping & ROI grading
│   ├── inspection_report.py             # 300 DPI 1-page API 570 visual NDE report generator
│   ├── build_poster_figures.py          # Generates 5 dedicated large-font 300 DPI poster figures
│   ├── build_ipeia_poster.py            # Programmatic 48"×48" official IPEIA PPTX poster builder
│   └── export_edge_onnx.py              # Offline ONNX FP32/FP16/INT8 export, parity & CPU benchmark
├── tests/                               # 34/34 unit tests (uncertainty, quantify_v2, edge_onnx, v3_rigor)
└── requirements.txt
```

---

## Quick Reproduction

```bash
# 1. Environment & datasets
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/download_data.py --config configs/default.yaml
PYTHONPATH=. .venv/bin/python src/preprocess.py --config configs/default.yaml
PYTHONPATH=. .venv/bin/python src/make_grouped_split.py
.venv/bin/python src/download_external.py --download --build-manifest

# 2. Complete 24-model cross-family controlled factorial (12 Transformer + 12 CNN runs)
PYTHONPATH=. .venv/bin/python src/run_factorial_v3.py --family transformer --epochs 22 --patience 6 --batch-size 8 --amp --num-workers 2
PYTHONPATH=. .venv/bin/python src/run_factorial_v3.py --family cnn --epochs 22 --patience 6 --batch-size 8 --amp --num-workers 2
MPLCONFIGDIR=/tmp/mpl_cache PYTHONPATH=. .venv/bin/python src/plot_factorial_v3.py

# 3. Verify all 34 unit tests, offline ONNX edge suite, and booth web app
PYTHONPATH=. .venv/bin/python tests/test_uncertainty.py
MPLCONFIGDIR=/tmp/mpl_cache PYTHONPATH=. .venv/bin/python tests/test_quantify_v2.py
MPLCONFIGDIR=/tmp/mpl_cache PYTHONPATH=. .venv/bin/python tests/test_edge_onnx.py
PYTHONPATH=. .venv/bin/python tests/test_v3_rigor.py
PYTHONPATH=. .venv/bin/python app/inspector_demo.py --smoke-test
```
