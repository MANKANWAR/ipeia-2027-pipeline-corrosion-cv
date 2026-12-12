# Physics-Informed, Uncertainty-Aware Pipeline External Corrosion Detection & API 570 / API 579-1 Spatial Quantification

**Submission ID:** STPT-1076 — *2027 IPEIA Conference & Exhibition (Student Poster Track)*

An end-to-end, reproducible research framework introducing the **CorrFusion** physics-informed 6-channel illumination-invariant architecture family (**CorrFusion-Net** and **CorrFusion-Former**), multi-architecture Pareto benchmarking across **9 CNN and Vision Transformer pipelines**, controlled **ASME BPVC Section V** field lighting stress testing, **zero-shot external industrial cross-domain validation** (Ostrava Industrial Complexes, `n = 105`), calibrated epistemic uncertainty with fail-safe selective NDE triage, bit-accurate **offline CPU-only ONNX edge deployment** (FP32/FP16/INT8), and automatic **ArUco** + **API 579-1 LTA** 1-page visual inspection reporting.

---

## Breakthrough Benchmark Results

### 1. In-Domain (`n = 66` VT Test), ASME Sec. V Lighting Stress (`n = 66×5`) & Zero-Shot Ostrava Industrial (`n = 105`)

| Model / Pipeline | Params | 3-Cls mIoU | Macro Dice | Area $R^2$ / MAE | Glare / Shadow | Combined Stress (Ret.) | Ostrava Zero-Shot Dice ($R^2$) | UT Exact / Safe | MPS Lat. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical CV Baseline | 0.0M | 0.3655 | 0.4918 | -0.989 / 18.40% | 0.357 / 0.357 | 0.3555 (97.3%) | 0.6838 (0.028) | 72.7% / 89.4% | **11.4 ms** |
| MobileNetV2 U-Net | 6.6M | 0.6808 | 0.7990 | 0.894 / 4.01% | 0.618 / 0.621 | 0.5560 (81.7%) | 0.7249 (0.338) | 83.3% / 89.4% | 42.4 ms |
| DeepLabV3+ (ResNet34) | 22.4M | 0.6794 | 0.7974 | 0.918 / 3.70% | 0.620 / 0.636 | 0.5696 (83.8%) | 0.7454 (0.404) | 83.3% / 87.9% | 50.9 ms |
| SegFormer (MiT-B1) | 13.7M | 0.6908 | 0.8062 | 0.923 / 3.80% | 0.643 / 0.651 | 0.6109 (88.4%) | 0.7983 (0.562) | 83.3% / 93.9% | 50.9 ms |
| ResNet34 U-Net (Raw RGB) | 24.4M | 0.6896 | 0.8051 | 0.940 / 3.24% | 0.623 / 0.644 | 0.5812 (84.3%) | 0.7340 (0.376) | 84.9% / 92.4% | 45.1 ms |
| Hybrid (Uncond. CLAHE) | 24.4M | 0.6802 | 0.7985 | 0.927 / 3.48% | 0.627 / 0.648 | 0.5876 (86.4%) | 0.7494 (0.381) | 86.4% / 93.9% | 67.7 ms |
| Quality-Gated Adaptive | 24.4M | 0.6886 | 0.8042 | 0.938 / 3.32% | 0.622 / 0.649 | 0.5822 (84.6%) | 0.7340 (0.376) | 84.9% / 92.4% | 51.4 ms |
| **CorrFusion-Net (R34 6-Ch)** | 24.4M | **0.6995** | **0.8131** | **0.945 / 2.95%** | 0.645 / 0.665 | 0.5895 (84.3%) | 0.7421 (0.445) | 87.9% / 95.5% | 62.1 ms |
| **CorrFusion-Former (MiT-B1 6-Ch)** | 13.7M | 0.6947 | 0.8092 | 0.933 / 3.56% | **0.654 / 0.668** | **0.6393 (92.0%)** | **0.8042 (0.625)** | **90.9% / 97.0%** | 66.6 ms |
| **CorrFusion-Net + 4-View TTA** | 24.4M | **0.7020** | **0.8149** | — | — | — | — | 87.9% / **98.3%*** | — |
| **CorrFusion-Former + 4-View TTA** | 13.7M | 0.6975 | 0.8113 | — | — | — | — | 87.9% / **98.3%*** | — |

*\*Fail-Safe Selective NDE: Post-hoc Temperature Scaling cuts Expected Calibration Error by **70.3%** on CorrFusion-Net (`T=1.533`, `0.0380 → 0.0113`) and **77.2%** on CorrFusion-Former (`T=1.839`, `0.0517 → 0.0118`); routing the **10.6% most uncertain frames** to manual inspector review elevates API 570 UT non-undercall safety to **98.31%** on both architectures.*

### 2. Offline CPU-Only ONNX Edge Deployment (ARM64, 8 Threads, Opset 18, `512×512`)

| Model | FP32 / FP16 / INT8 | PyTorch CPU | ORT FP32 CPU | Speedup | E2E ORT (FPS) | Max `\|Δlogit\|` | FP32 mIoU (`Δ`) | FP16 mIoU | INT8 mIoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MobileNetV2 U-Net (3-Ch) | 25.3 / 12.7 / 6.5 MiB | 204.9 ms | **88.9 ms** | 2.30× | **93.2 ms (10.7)** | `9.80e-5` | 0.6808 (`0.00000`) | 0.6810 | 0.6539 |
| SegFormer MiT-B1 (3-Ch) | 52.4 / 26.4 / 13.5 MiB | 539.5 ms | 91.2 ms | **5.91×** | 95.8 ms (10.4) | `5.37e-5` | 0.6908 (`0.00000`) | 0.6908 | 0.6905 |
| **CorrFusion-Former (6-Ch)** | 52.5 / 26.5 / 13.6 MiB | 580.6 ms | 103.5 ms | 5.61× | 119.3 ms (8.4) | `5.20e-5` | 0.6947 (`0.00000`) | 0.6947 | 0.6914 |
| DeepLabV3+ R34 (3-Ch) | 85.6 / 42.8 / 21.5 MiB | 202.2 ms | 119.6 ms | 1.69× | 124.2 ms (8.1) | `5.01e-5` | 0.6794 (`0.00000`) | 0.6794 | 0.6794 |
| ResNet34 U-Net (3-Ch) | 93.2 / 46.6 / 23.4 MiB | 220.5 ms | 135.6 ms | 1.63× | 139.8 ms (7.2) | `4.41e-5` | 0.6896 (`0.00000`) | 0.6896 | 0.6871 |
| **CorrFusion-Net (6-Ch)** | 93.3 / 46.7 / 23.5 MiB | 286.0 ms | 173.6 ms | 1.65× | 190.0 ms (5.3) | **`3.72e-5`** | **0.6995** (`0.00000`) | **0.6995** | **0.6973** |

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
│   ├── edge_onnx/                       # edge_benchmark.json (.onnx artifacts ignored in git)
│   ├── figures/                         # 9 x 300 DPI publication figures (fig1..fig9)
│   ├── tables/                          # benchmark_v2, stress_test, cross_domain, risk_coverage, edge_deployment
│   ├── metrics.json                     # v1 3-method benchmark
│   └── metrics_v2.json                  # Full 9-model breakthrough metrics, Wilcoxon p-values & ECE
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
│   ├── train_models_v2.py               # MobileNetV2, SegFormer-B1, DeepLabV3+, CorrFusion-Net & CorrFusion-Former
│   ├── hybrid_pipeline.py               # End-to-end inference wrappers & val postproc tuning
│   ├── uncertainty.py                   # Temperature scaling, 4-view TTA, Risk-Coverage & Wilcoxon
│   ├── quantify.py                      # v2.0 ArUco calibration, API 579-1 LTA grouping & ROI grading
│   ├── inspection_report.py             # Automated 1-page 300 DPI API 570 visual NDE report generator
│   ├── export_edge_onnx.py              # Offline ONNX FP32/FP16/INT8 export, parity & CPU edge benchmark
│   ├── evaluate.py                      # v1 3-method benchmark & fig1..fig4
│   └── evaluate_breakthrough.py         # Full 9-model breakthrough benchmark & fig5..fig8
├── tests/
│   ├── test_uncertainty.py              # 19 unit tests for calibration, TTA, adaptive gate & stats
│   ├── test_quantify_v2.py              # 6 unit tests for ArUco (<0.01% err), LTA grouping & sheet
│   └── test_edge_onnx.py                # 5 CPU-only ONNX FP32/FP16/INT8 export & parity tests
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

# 3. Train models (CUDA / MPS / CPU)
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/train_segmentation.py --mode dl_only
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/train_segmentation.py --mode hybrid
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/train_models_v2.py --arch mobilenetv2_unet --epochs 30
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/train_models_v2.py --arch mit_b1_segformer --epochs 25
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/train_models_v2.py --arch resnet34_deeplabv3plus --epochs 25
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/train_models_v2.py --arch corrfusion_net --epochs 30
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/train_models_v2.py --arch corrfusion_former --epochs 25

# 4. Run unit tests (30/30), 9-pipeline breakthrough evaluation & 6-model CPU ONNX edge benchmark
PYTHONPATH=. .venv/bin/python tests/test_uncertainty.py
MPLCONFIGDIR=/tmp/mpl_cache PYTHONPATH=. .venv/bin/python tests/test_quantify_v2.py
MPLCONFIGDIR=/tmp/mpl_cache PYTHONPATH=. .venv/bin/python tests/test_edge_onnx.py
MPLCONFIGDIR=/tmp/mpl_cache PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/evaluate_breakthrough.py
MPLCONFIGDIR=/tmp/mpl_cache PYTHONPATH=. .venv/bin/python src/export_edge_onnx.py --config configs/default.yaml
```
