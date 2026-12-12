# IPEIA 2027 Student Poster Playbook (STPT-1076)

## 1. 90-Second Judge Pitch (Memorize This Flow)

> **Hook (15 s):** "Under API 570, external visual inspection is the first gate before Ultrasonic Testing and API 579-1 Fitness-for-Service — yet ASTM D610 rust grading is notoriously subjective under pipe shadows and flash glare. We built an end-to-end, offline visual NDE screening system that runs on a standard GPU-free tablet CPU at 10.4 FPS and outputs a calibrated 1-page API 570 / API 579-1 screening sheet."
>
> **Engineering Core (25 s):** "It takes a normal pipe photo next to a magnetic 25 mm ArUco card (*hold up printed [aruco_25mm_field_card.png](../assets/aruco_25mm_field_card.png)*), automatically recovers exact mm/pixel scale with under 0.01% synthetic error, segments intact coating vs. coating degradation vs. active corrosion, computes exact contour edge-to-edge API 579-1 LTA spacing via `cKDTree`, and flags ambiguous frames for manual inspector review using Temperature-Scaled epistemic uncertainty."
>
> **The Scientific Twist Judges Love (35 s):** "What makes this study rigorous is that we audited our own assumptions like a hostile reviewer. First, we caught inspection-session leakage in the standard Virginia Tech corrosion benchmark — 36 of 66 test images shared inspection sessions with training, inflating mIoU by 1.0 to 2.3 percentage points — so we built a zero-leakage session-grouped split. Second, we ran a de-confounded multi-seed factorial across both CNNs and Vision Transformers, including five unseen out-of-family corruptions like refinery steam haze and JPEG compression, plus 105 completely unseen Czech industrial plant photos tested strictly zero-shot. That proved a simpler, faster design wins: training-time photometric randomization on a standard 3-channel Vision Transformer (`SegFormer MiT-B1 + PhysAug`) significantly beats complex 6-channel CLAHE input gating, generalizes zero-shot to Ostrava industrial plants at 81–82% Dice, and cuts calibration error by 70.5%."
>
> **Close (15 s):** "Best of all, it exports bit-accurately to a single 26 MiB FP16 ONNX file running offline on CPU at 96 ms/image — and I have it running live right here on my laptop if you'd like to scan a pipe photo."

---

## 2. Recommended Poster Visual Layout (2027 IPEIA Student Poster Template)

- **Top Banner:** Title, Mankanwar Singh, Submission ID `STPT-1076`, GitHub QR Code (`https://github.com/MANKANWAR/ipeia-2027-pipeline-corrosion-cv`).
- **Left Column (Problem & Architecture):**
  - Section 1 (`Problem & Motivation`) + Section 2 (`Methodology & Methodological Rigor`) from [poster_content.md](poster_content.md).
  - Visual: **`outputs/figures/fig1_pipeline_architecture.png`** (4-stage offline pipeline).
- **Center Column (Core Scientific Proof & Failure Transparency):**
  - Section 4 (`Controlled 3-Seed Results & Edge Performance` compact table).
  - Visual 1 (Hero Figure): **`outputs/figures/fig10_factorial_and_leakage_rigor.png`** (Leakage Audit + 2×2×3 Factorial + Unseen Corruptions).
  - Visual 2: **`outputs/figures/fig9_edge_onnx_deployment.png`** (`5.91×` CPU ONNX speedup & compact tablet footprint).
- **Right Column (Field Output, Honest Failure Modes & Next Steps):**
  - Section 3 (`Visual Results`) + Section 5 (`Engineering Impact & Next Steps`).
  - Visual 1: **`outputs/figures/fig8_api570_inspection_sheet.png`** (Auditable 1-page API 570 / API 579-1 report).
  - Visual 2 (Optional compact inset or tablet display): **`outputs/figures/fig11_failure_modes.png`** (Worst-case failure modes caught at `P85`–`P98` epistemic uncertainty).

---

## 3. Live Booth Demo Checklist (100% Offline — No Wi-Fi Needed)

1. Print [assets/aruco_25mm_field_card.png](../assets/aruco_25mm_field_card.png) at **100% scale (300 DPI)** and mount onto a magnetic card blank; verify the printed 0–50 mm scale bar with a ruler.
2. Start the offline inspector web app before judges arrive:
   ```bash
   PYTHONPATH=. .venv/bin/python app/inspector_demo.py --port 8501
   ```
3. Open `http://127.0.0.1:8501` in fullscreen browser mode:
   - Click any **VT** or **Ostrava Plant** preset to demonstrate ~95 ms CPU ONNX inference, automatic ArUco scaling (`0.3906 mm/px`), entropy heatmap, and instant 1-page API 570 sheet download.
   - Or upload a live phone photo of a corroded sample holding your printed 25 mm ArUco card beside it (uncheck *"Stamp Demo 25 mm ArUco Card"* so OpenCV detects your physical card live!).

---

## 4. Tough Judge Questions — Crisp, Evidence-Grounded Answers

1. **Q: Does your "97.4% / 98.3% UT safety" mean you validated against real Ultrasonic Testing wall-thickness measurements?**  
   *A:* No — we explicitly label that as a **mask-derived API 570 visual-triage proxy**: whether API 570 area/severity thresholds applied to our predicted mask agree with (or conservatively exceed) the same thresholds applied to the ground-truth visual mask. Visual screening prioritizes *where* to send UT technicians; it never replaces UT wall-thickness measurements.
2. **Q: Why did your custom 6-channel `PhysicsChannelGate` lose to standard 3-channel `SegFormer + PhysAug`?**  
   *A:* Two reasons confirmed across 3 seeds: adding a randomly initialized BatchNorm conv gate ahead of pretrained Transformer patch embeddings destabilized optimization on ~312 training images (2–5× higher seed variance), and CLAHE amplified unseen high-ISO noise and camera-gain differences on Ostrava plants. Moving the shadow/glare physics strictly into training-time augmentation (`+PhysAug`) gave better robustness, tighter variance, and saved 23.5 ms/frame on CPU.
3. **Q: What happens when your model gets a photo wrong in the field?**  
   *A:* Show `fig11_failure_modes.png`. Our four worst errors are conservative over-calls (weathered Corten patina, rust-stained concrete, brown wood behind a rusty key, stained yellow paint) — never silent misses of severe active pits — and our 4-view TTA entropy gate automatically flags the worst VT (`P85`) and Ostrava (`P98`) failures for human review (`r = 0.61` error-uncertainty correlation in-domain).
4. **Q: Can this detect Corrosion Under Insulation (CUI)?**  
   *A:* No — optical cameras only inspect exposed surfaces, per API RP 583. Its role is exposed piping/structural screening, coating condition trending, and documenting exposed steel once jacketing is stripped.
5. **Q: How accurate is your millimeter sizing on curved pipes?**  
   *A:* Planar ArUco recovery achieves `<0.01%` synthetic error across 48–96 px markers, and we apply a nominal `1.2092×` cylindrical arc-foreshortening factor (`±60°`). Physical benchtop caliper validation on curved spools and mobile LiDAR depth integration are our immediate next step.
