# Physics-Informed, Uncertainty-Aware Pipeline External Corrosion Detection & API 570 / API 579-1 Spatial Quantification

**Submission ID:** STPT-1076 — *2027 IPEIA Conference & Exhibition (Student Poster Track)*

An end-to-end, reproducible research framework introducing **CorrFusion-Net** (a physics-informed 6-channel illumination-invariant residual-gated segmentation architecture), multi-architecture Pareto benchmarking across CNNs and Vision Transformers, controlled **ASME BPVC Section V** lighting stress testing, **zero-shot external industrial cross-domain validation** (Ostrava Industrial Complexes, `n = 105`), calibrated epistemic uncertainty with fail-safe selective NDE triage, and automatic **ArUco** + **API 579-1 LTA** visual inspection reporting.

---

## Breakthrough Benchmark Results

### 1. In-Domain Held-Out Test Set (`n = 66`, Virginia Tech DOI `10.7294/16624663`, Apple M1 Pro MPS)

| Model / Pipeline | Params | 3-Cls mIoU | Macro Dice | Area $R^2$ / MAE | Glare / Shadow mIoU | Ostrava Zero-Shot Dice (`n=105`) | UT Safe | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical CV Baseline | 0.0M | 0.3655 | 0.4918 | -0.989 / 18.40% | 0.3570 / 0.3566 | 0.6838 | 89.4% | **11.3 ms** |
| MobileNetV2 U-Net | 6.6M | 0.6808 | 0.7990 | 0.894 / 4.01% | 0.6176 / 0.6206 | 0.7249 | 89.4% | 41.9 ms |
| DeepLabV3+ (ResNet34) | 22.4M | 0.6794 | 0.7974 | 0.918 / 3.70% | 0.6202 / 0.6355 | 0.7454 | 87.9% | 51.3 ms |
| **SegFormer (MiT-B1)** | 13.7M | 0.6908 | 0.8062 | 0.923 / 3.80% | 0.6433 / 0.6510 | **0.7983** *(93.9% Rec)* | 93.9% | 49.4 ms |
| ResNet34 U-Net (Raw RGB) | 24.4M | 0.6896 | 0.8051 | 0.940 / 3.24% | 0.6225 / 0.6441 | 0.7340 | 92.4% | 44.2 ms |
| Hybrid (Uncond. CLAHE) | 24.4M | 0.6802 | 0.7985 | 0.927 / 3.48% | 0.6266 / 0.6475 | 0.7494 | 93.9% | 64.6 ms |
| Quality-Gated Adaptive | 24.4M | 0.6886 | 0.8042 | 0.938 / 3.32% | 0.6224 / 0.6492 | 0.7340 | 92.4% | 52.5 ms |
| **CorrFusion-Net (6-Ch)** | 24.4M | **0.6995** | **0.8131** | **0.945 / 2.95%** | **0.6446 / 0.6649** | 0.7421 *(Top CNN $R^2$)* | **95.5%** | 61.8 ms |
| **CorrFusion-Net + 4-View TTA** | 24.4M | **0.7020** | **0.8149** | — | — | — | **95.5% → 98.3%*** | — |

*\*Fail-Safe Selective NDE: Post-hoc Temperature Scaling (`T = 1.533`) cuts Expected Calibration Error by **70.3%** (`0.0380 → 0.0113`), and deferring the **10.6% most uncertain frames** to manual inspector review lifts API 570 UT non-undercall safety from **95.45% → 98.31%**.*

---

## Repository Structure

```text
Research IPEIA/
├── configs/default.yaml                 # Centralized seeds, preprocessing, model & API 570 parameters
├── data/
│   ├── README.md                        # In-domain (VT 10.7294/16624663) & external Ostrava docs
│   ├── splits/splits.json               # Deterministic 308 train / 66 val / 66 test split manifest
│   └── external_ostrava/manifest.json   # 105-image Zenodo 11235637 zero-shot industrial manifest
├── docs/
│   ├── literature_review.md             # Verified review of CV/DL corrosion & API/ASME/AMPP standards
│   └── comprehensive_concepts_guide.md  # Full study & IPEIA 2027 judge Q&A guide
├── notebooks/end_to_end_demo.ipynb      # Interactive inference & spatial quantification walkthrough
├── outputs/
│   ├── checkpoints/                     # Saved threshold, postproc & adaptive-gate JSONs (.pt ignored)
│   ├── figures/                         # 8 x 300 DPI publication figures (fig1..fig8)
│   ├── tables/                          # benchmark_v2.csv, stress_test, cross_domain_ostrava, risk_coverage
│   ├── metrics.json                     # v1 3-method benchmark
│   └── metrics_v2.json                  # Full 8-model breakthrough metrics, Wilcoxon p-values & ECE
├── paper/
│   ├── main.tex                         # Two-column LaTeX paper (Overleaf-ready, 0 errors)
│   ├── main.md                          # Synchronized Markdown paper
│   └── references.bib                   # 33 verified BibTeX references
├── poster/poster_content.md             # 400–500 word IPEIA 2027 Student Poster copy
├── src/
│   ├── download_data.py                 # Virginia Tech Figshare downloader (MD5 verified)
│   ├── download_external.py             # Zenodo 11235637 Ostrava downloader & manifest builder
│   ├── preprocess.py                    # Glare Telea inpainting, L*-CLAHE, splits & Classical CV
│   ├── stress_test.py                   # ASME Sec. V 5-condition lighting stress-test generator
│   ├── train_segmentation.py            # v1 ResNet34 U-Net trainer (dl_only & hybrid)
│   ├── train_models_v2.py               # MobileNetV2, SegFormer-B1, DeepLabV3+, CorrFusion-Net
│   ├── hybrid_pipeline.py               # End-to-end inference wrappers & val postproc tuning
│   ├── uncertainty.py                   # Temperature scaling, 4-view TTA, Risk-Coverage & Wilcoxon
│   ├── quantify.py                      # v2.0 ArUco calibration, API 579-1 LTA grouping & ROI grading
│   ├── inspection_report.py             # Automated 1-page 300 DPI API 570 visual NDE report generator
│   ├── evaluate.py                      # v1 3-method benchmark & fig1..fig4
│   └── evaluate_breakthrough.py         # Full 8-model breakthrough benchmark & fig5..fig8
├── tests/
│   ├── test_uncertainty.py              # 19 unit tests for calibration, TTA, adaptive gate & stats
│   └── test_quantify_v2.py              # 6 unit tests for ArUco (<0.01% err), LTA grouping & PDF/PNG sheet
└── requirements.txt
```

---

## Quick Reproduction

```bash
# 1. Environment
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Download in-domain (VT) & external zero-shot (Ostrava) datasets
.venv/bin/python src/download_data.py --config configs/default.yaml
PYTHONPATH=. .venv/bin/python src/preprocess.py --config configs/default.yaml
.venv/bin/python src/download_external.py --download --build-manifest

# 3. Train models (MPS / CUDA / CPU)
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/train_segmentation.py --mode dl_only
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/train_segmentation.py --mode hybrid
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/train_models_v2.py --arch mobilenetv2_unet --epochs 30
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/train_models_v2.py --arch mit_b1_segformer --epochs 25
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/train_models_v2.py --arch resnet34_deeplabv3plus --epochs 25
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/train_models_v2.py --arch corrfusion_net --epochs 30

# 4. Run unit tests & full breakthrough evaluation (generates metrics_v2.json, CSVs & fig5..fig8)
PYTHONPATH=. .venv/bin/python tests/test_uncertainty.py
MPLCONFIGDIR=/tmp/mpl_cache PYTHONPATH=. .venv/bin/python tests/test_quantify_v2.py
MPLCONFIGDIR=/tmp/mpl_cache PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/evaluate_breakthrough.py
```
