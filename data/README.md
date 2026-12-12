# Dataset Documentation

## 1. Source, License, and Citation
- **Title:** *Corrosion Condition State Semantic Segmentation Dataset* (Version 2)
- **Authors:** Eric Bianchi (Virginia Tech) and Matthew Hebdon (UT Austin)
- **Publisher:** University Libraries, Virginia Tech
- **DOI:** `10.7294/16624663.v2` (Figshare Article ID: `16624663`)
- **Direct URL:** https://doi.org/10.7294/16624663
- **License:** CC0 1.0 Universal (Public Domain Dedication) — `https://creativecommons.org/publicdomain/zero/1.0/`
- **Raw Metadata Archive:** `data/raw/dataset_metadata.json`

## 2. Dataset Composition & Class Remapping
- **Total Annotated Images:** **440** (`512 × 512` RGB images paired with pixel-level semantic masks)
- **Original Source Split:** 396 Train + 44 Test images from Virginia Department of Transportation (VDOT) bridge inspection reports (zero duplicate image hashes across source folders).
- **Original 4-Class Annotation (AASHTO / BIRM Guidelines):**
  - RGB `(0, 0, 0)` — **Good / Background** (`75.71%` of pixels)
  - RGB `(128, 0, 0)` — **Fair Steel Corrosion** (`2_Fair_Steel_Corrosion`, `12.90%` of pixels)
  - RGB `(0, 128, 0)` — **Poor Steel Corrosion** (`3_Poor_Steel_Corrosion`, `8.78%` of pixels)
  - RGB `(128, 128, 0)` — **Severe Steel Corrosion** (`4_Severe_Steel_Corrosion`, `2.61%` of pixels)

- **Remapped 3-Class Engineering Taxonomy (for Process Piping Visual NDE):**

| Class ID | Engineering Class | Original Condition States | Color Code | Dataset Pixel Share |
| :---: | :--- | :--- | :--- | :---: |
| `0` | **Intact Coating / Background** | Good / Background `(0, 0, 0)` | Green (`#2ecc71`) | `75.71%` |
| `1` | **Coating Degradation** | Fair `(128, 0, 0)` | Yellow (`#f1c40f`) | `12.90%` |
| `2` | **Active Surface Corrosion** | Poor `(0, 128, 0)` + Severe `(128, 128, 0)` | Red (`#e74c3c`) | `11.39%` |

## 3. Reproducible 70 / 15 / 15 Stratified Splits
To support unbiased hyperparameter tuning, early stopping, and held-out evaluation, all 440 unique samples were pooled and partitioned via stratified random splitting (`seed = 42` in `configs/default.yaml`) based on dominant per-image corrosion severity (`2_active` if Active Corrosion $\ge 0.5\%$, else `1_degrad` if Coating Degradation $\ge 0.5\%$, else `0_intact`):

| Split | Ratio | Total Images | `2_active` | `1_degrad` | `0_intact` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 70% | **308** | 226 | 76 | 6 |
| **Validation** | 15% | **66** | 49 | 16 | 1 |
| **Test** | 15% | **66** | 48 | 17 | 1 |
| **Total** | 100% | **440** | **323** | **109** | **8** |

Exact file paths and zero-overlap verification are stored in `data/splits/splits.json`.

## 4. Domain-Transfer Transparency Note
The underlying imagery captures painted structural carbon steel from in-service civil infrastructure rather than dedicated process piping. It serves as an open-access, pixel-annotated **structural steel proxy** exhibiting identical iron-oxide chromaticity, coating chalking/delamination, shadow gradients, and specular reflections encountered on coated external carbon-steel piping. Cylindrical curvature foreshortening and pipe-specific calibration assumptions are explicitly modeled in the downstream spatial quantification module and discussed as domain-shift limitations in the paper.

## 5. Reproduction Commands
```bash
.venv/bin/python src/download_data.py --config configs/default.yaml
.venv/bin/python src/preprocess.py --config configs/default.yaml
```


---

## 6. External Zero-Shot Cross-Domain Dataset (Industrial Complexes in Ostrava)
- **Title:** *Corrosion in Industrial Complexes in Ostrava*
- **Author:** Matěj Frič (2024)
- **Repository / DOI:** Zenodo `10.5281/zenodo.11235637` (`https://zenodo.org/api/records/11235637`)
- **License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)
- **Composition:** **105** high-resolution (`2048 × 2048` DSLR, resized to `512 × 512` for inference) images from heavy industrial infrastructure & metallic plant piping in Ostrava, Czech Republic.
  - Raw RGB mask tuples: `(0, 0, 0)` Background vs. `(61, 245, 61)` Corroded → binarized cleanly to `{0, 1}`.
  - `102 / 105` images contain corrosion (`26.15%` overall pixel share; median `17.13%` per image).
- **Strict Zero-Shot Protocol:** Zero Ostrava images are used in training, threshold calibration, or temperature scaling—all 105 images serve strictly as an external out-of-distribution generalization benchmark (`data/external_ostrava/manifest.json`).
- **Reproduction:**
  ```bash
  .venv/bin/python src/download_external.py --download --build-manifest
  ```
