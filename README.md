# Automated Detection and Spatial Quantification of Pipeline External Corrosion Using Computer Vision and Deep Learning

**Submission ID:** STPT-1076 — *2027 IPEIA Conference & Exhibition (Student Poster Track)*

An end-to-end, reproducible Python pipeline combining classical OpenCV preprocessing (HSV specular glare Telea inpainting and CIELAB $L^*$-channel CLAHE) with a ResNet34 U-Net semantic segmentation model and calibrated spatial quantification to support **API 570**, **API 579-1 / ASME FFS-1**, and **ASTM D610 / SSPC-VIS 2** visual NDE screening.

---

## Key Benchmark Results (Held-Out Test Set, `n = 66`)

| Method | 3-Class mIoU | Macro Dice / F1 | Pixel Accuracy | Binary Corr. Dice | Area $R^2$ / MAE | Latency (ms/img) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical CV Baseline** (HSV + CIELAB) | 0.3655 | 0.4918 | 66.99% | 0.5324 | -0.9893 / 18.40% | **11.69** |
| **Deep Learning Only** (ResNet34 U-Net) | **0.6896** | **0.8051** | **89.64%** | **0.8547** | **0.9395** / **3.24%** | 47.15 |
| **Hybrid Pipeline** (Preproc + U-Net) | 0.6802 | 0.7985 | 88.90% | 0.8411 | 0.9269 / 3.48% | 68.20 |

- **Highest Defect Recall (Hybrid):** `0.6971` on Coating Degradation and `0.7775` on Active Surface Corrosion.
- **API 570 UT Screening Agreement (Hybrid):** `86.36%` exact agreement (`57/66`) and **`93.94%` non-undercall safety rate** (`62/66`).

---

## Repository Structure

```text
Research IPEIA/
├── configs/default.yaml              # Centralized seeds, preprocessing, model & API 570 parameters
├── data/
│   ├── README.md                     # Dataset DOI (10.7294/16624663), CC0 license & 70/15/15 splits
│   └── splits/splits.json            # Deterministic 308 train / 66 val / 66 test split manifest
├── docs/literature_review.md         # Verified review of CV/DL corrosion & API/ASME/AMPP standards
├── notebooks/end_to_end_demo.ipynb   # Interactive inference & spatial quantification walkthrough
├── outputs/
│   ├── checkpoints/                  # Saved PyTorch weights & calibrated classical/postproc configs
│   ├── figures/                      # 300 DPI publication figures (fig1..fig4)
│   ├── tables/                       # benchmark_results.csv, test_quantification_report.csv, histories
│   └── metrics.json                  # Full held-out test metrics, confusion matrices & screening stats
├── paper/
│   ├── main.tex                      # Two-column LaTeX research paper
│   ├── main.md                       # Synchronized Markdown research paper
│   └── references.bib                # 27 verified BibTeX references
├── poster/poster_content.md          # Condensed 400–500 word IPEIA 2027 Student Poster copy
├── src/
│   ├── download_data.py              # Reproducible Figshare/VT downloader with MD5 verification
│   ├── preprocess.py                 # Glare inpainting, L*-CLAHE, splits & Classical CV baseline
│   ├── train_segmentation.py         # ResNet34 U-Net trainer (dl_only and hybrid modes)
│   ├── hybrid_pipeline.py            # End-to-end Hybrid & DL-Only wrappers + val postproc tuning
│   ├── quantify.py                   # Calibrated cluster sizing, SSPC-VIS 2 & API 570 UT flagging
│   └── evaluate.py                   # Full benchmark evaluator & 300 DPI figure generator
└── requirements.txt
```

---

## Quick Reproduction

```bash
# 1. Create Python 3.12 environment and install dependencies
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Download dataset (DOI: 10.7294/16624663) and run classical preprocessing + baseline
.venv/bin/python src/download_data.py --config configs/default.yaml
PYTHONPATH=. .venv/bin/python src/preprocess.py --config configs/default.yaml

# 3. Train DL-Only and Hybrid ResNet34 U-Net models
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/train_segmentation.py --config configs/default.yaml --mode dl_only
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/train_segmentation.py --config configs/default.yaml --mode hybrid

# 4. Tune validation post-processing, evaluate on test set, and regenerate 300 DPI figures
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/hybrid_pipeline.py --config configs/default.yaml --tune-val
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/evaluate.py --config configs/default.yaml
```
