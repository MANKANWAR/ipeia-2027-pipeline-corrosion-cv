# 2027 IPEIA Student Poster Content (Submission ID: STPT-1076)

**Title:** Robust, Uncertainty-Aware Computer Vision for External Pipeline Corrosion Screening: Leakage-Safe 24-Model Cross-Family Factorial, Failure Analysis, Offline Edge Deployment, and API 570 / API 579-1 Quantification  
**Track:** 2027 IPEIA Conference & Exhibition — Student Poster Track  

---

<!-- POSTER_BODY_START -->
## 1. Problem & Motivation
External corrosion and coating failure threaten carbon-steel piping. Under **API 570**, external visual inspection triggers Ultrasonic Testing (UT) and **API 579-1** evaluations, yet manual **ASTM D610 / SSPC-VIS 2** grading suffers subjectivity under glare, pipe shadows, and uncalibrated sizing. We build a calibrated, offline-deployable visual NDE screening system backed by leakage-safe multi-seed statistical validation.

## 2. Methodology & Rigor Audit
Across 440 annotated steel images (DOI: `10.7294/16624663`; **Intact**, **Coating Degradation**, **Active Corrosion**) and **105 unseen Czech industrial plant photos** tested strictly zero-shot (Zenodo Ostrava, `10.5281/zenodo.11235637`):
- **Session-Leakage Audit:** Image-level splitting leaked `36/66` test frames across inspection sessions, inflating mIoU by `+1.01–2.26 pp`. We built a zero-leakage session-grouped split (`312/64/64`, `201` groups, `0` shared sessions).
- **24-Model Cross-Family Factorial (`3` Seeds, T4 CUDA):** Decoupled encoder family (**SegFormer MiT-B1** `13.7M` vs. **ResNet34 U-Net** `24.4M`), 6-ch CIELAB gating (`PhysicsChannelGate`), and training-time shadow/glare randomization (`PhysAug`) across 4 ASME Sec. V stresses, **5 unseen out-of-family corruptions** (defocus, JPEG, cool LED, steam haze, ISO noise), and Ostrava with **Holm-Bonferroni** correction.
- **Calibration, ArUco & ONNX:** Temperature Scaling, magnetic `25 mm` **ArUco** scaling (`<0.01%` synthetic error), contour edge-to-edge **API 579-1 LTA** grouping, and GPU-free CPU ONNX export.

*Assets:* `fig1_pipeline_architecture.png`, `fig8_api570_inspection_sheet.png`

## 3. Visual Results & Failure Audit
Calibrated `SegFormer MiT-B1 + PhysAug` delineates coating degradation (**Yellow**) vs. active corrosion (**Red**) and emits a 1-page **API 570 Sheet** with ArUco scale, merged LTA envelopes ($s \times c$ mm), and entropy maps. Auditing our 4 worst VT/Ostrava errors shows conservative over-calls (patina, stained concrete/wood) rather than missed active pits, with epistemic uncertainty flagging the worst VT (`P85`) and Ostrava (`P98`) cases (`r=0.613` in-domain).

*Assets:* `fig11_failure_modes.png`, `assets/aruco_25mm_field_card.png`

## 4. 24-Model Results & CPU ONNX Speed
Zero-leakage grouped test (`n=64`), unseen corruptions, zero-shot Ostrava (`n=105`), and ARM64 CPU ONNX (`512×512`):

| Cell (3 Seeds, Mean ± SD) | Clean | Stress | OOF | Ostrava Dice | CPU ONNX |
| :--- | :---: | :---: | :---: | :---: | :---: |
| SegFormer 3-Ch (No Aug) | **0.668±.011** | 0.614±.013 | 0.598±.003 | **0.821±.019** | **95.8 ms** |
| **SegFormer 3-Ch (+PhysAug)** | 0.666±.004 | **0.625±.007** | **0.608±.003** | 0.814±.022 | **95.8 ms** |
| CorrFusion-Former (+Aug) | 0.656±.014 | 0.602±.022 | 0.585±.004 | 0.795±.049 | 119.3 ms |
| ResNet34 U-Net (No Aug) | 0.657±.004 | 0.586±.011 | 0.550±.013 | 0.727±.006 | 139.8 ms |
| CorrFusion-Net (+Aug) | 0.645±.007 | 0.587±.011 | 0.559±.016 | 0.744±.043 | 190.0 ms |

**Key Proof:** `SegFormer 3-Ch + PhysAug` beats ALL four `24.4M` CNN cells on **16/16 Holm-Bonferroni tests** (`p_holm ≤ 0.017`, `p_holm ≤ 1.8e-9` OOF) and beats 6-ch Transformer gating (`p_holm ≤ 0.00083`), cuts **ECE 70.5%**, and reaches `97.4%` (`98.3%` at `10.6%` deferral) mask-derived visual-triage safety.

*Assets:* `fig10_factorial_and_leakage_rigor.png`, `fig9_edge_onnx_deployment.png`

## 5. Engineering Impact & Next Steps
- **Offline Field Console:** Runs `5.91×` faster via ONNX CPU (`10.4 FPS`, `26.4 MiB` FP16, `ΔmIoU ≤ 1e-6`) in `app/inspector_demo.py` with our printable `25 mm` ArUco card.
- **Next Steps:** Physical caliper + ArUco + LiDAR validation on curved refinery pipe spools paired with API 570 UT grids.
<!-- POSTER_BODY_END -->
