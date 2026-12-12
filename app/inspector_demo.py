"""Offline IPEIA 2027 Booth & Field Tablet Inspector Web App (Zero External Web Dependencies).

Runs 100% offline on standard CPU-only laptops/tablets using Python's stdlib
ThreadingHTTPServer + ONNX Runtime (`mit_b1_segformer_fp32.onnx`, ~95 ms CPU) +
`src/quantify.py` (ArUco + API 579-1 LTA) + `src/inspection_report.py`.

Usage:
    PYTHONPATH=. .venv/bin/python app/inspector_demo.py --port 8501
    PYTHONPATH=. .venv/bin/python app/inspector_demo.py --smoke-test
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import tempfile
import threading
import time
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import cv2
import numpy as np
import onnxruntime as ort
import yaml

from src.inspection_report import generate_api570_inspection_sheet
from src.preprocess import overlay_mask_rgb
from src.quantify import quantify_corrosion_mask, stamp_synthetic_aruco_marker
from src.stress_test import compute_image_lighting_diagnostics
from src.train_segmentation import IMAGENET_MEAN, IMAGENET_STD


class OfflineOnnxInspectorEngine:
    """Thread-safe CPU-only ONNX SegFormer + API 570 / API 579-1 quantification engine."""

    def __init__(
        self,
        cfg_path: Path = ROOT / "configs/default.yaml",
        onnx_path: Path = ROOT / "outputs/edge_onnx/mit_b1_segformer_fp32.onnx",
        num_threads: int = 8,
    ) -> None:
        self.cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        self.image_size = int(self.cfg["image_size"])
        self.onnx_path = onnx_path
        if not self.onnx_path.exists():
            raise FileNotFoundError(
                f"ONNX model not found at {self.onnx_path}. "
                f"Run: PYTHONPATH=. .venv/bin/python src/export_edge_onnx.py --models mit_b1_segformer"
            )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(int(num_threads), os.cpu_count() or 4))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 3, 1, 1)
        self._lock = threading.Lock()

        # Warm up 1 pass
        dummy = np.zeros((1, 3, self.image_size, self.image_size), dtype=np.float32)
        self.session.run([self.output_name], {self.input_name: dummy})

        # Discover built-in demo presets (VT held-out test + Ostrava industrial plants)
        self.presets = self._discover_presets()

    def _discover_presets(self) -> list[dict[str, str]]:
        presets: list[dict[str, str]] = []
        vt_splits = ROOT / "data/splits/splits_v3_grouped.json"
        if not vt_splits.exists():
            vt_splits = ROOT / "data/splits/splits.json"
        if vt_splits.exists():
            sp = json.loads(vt_splits.read_text(encoding="utf-8"))
            test_recs = sp["splits"]["test"]
            # Pick 3 diverse severity examples
            by_act = sorted(test_recs, key=lambda r: float(r.get("pct_active", 0.0)))
            picks = [by_act[len(by_act) // 3], by_act[(2 * len(by_act)) // 3], by_act[-2]]
            for tag, rec in zip(["VT Moderate", "VT High", "VT Severe"], picks):
                p = ROOT / rec["image"]
                if p.exists():
                    presets.append({"id": f"vt:{rec['id']}", "label": f"{tag} ({rec['id']})", "path": str(p)})
        om_path = ROOT / "data/external_ostrava/manifest.json"
        if om_path.exists():
            om = json.loads(om_path.read_text(encoding="utf-8"))
            samples = [s for s in om["samples"] if (ROOT / s["image"]).exists()]
            for idx in (5, 22, 60):
                if idx < len(samples):
                    s = samples[idx]
                    presets.append({"id": f"os:{s['id']}", "label": f"Ostrava Plant ({s['id']})", "path": str(ROOT / s["image"])})
        return presets

    def inspect_bgr(
        self,
        bgr: np.ndarray,
        sample_id: str = "uploaded_pipe",
        stamp_demo_aruco: bool = False,
        marker_size_mm: float = 25.0,
    ) -> dict[str, Any]:
        if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("Invalid BGR image input.")

        t0 = time.perf_counter()
        bgr_512 = cv2.resize(bgr, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        if stamp_demo_aruco:
            bgr_512 = stamp_synthetic_aruco_marker(bgr_512, marker_px=64, marker_id=0)

        rgb = cv2.cvtColor(bgr_512, cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        x = (x - self.mean) / self.std
        t_pre = time.perf_counter()

        with self._lock:
            logits = self.session.run([self.output_name], {self.input_name: np.ascontiguousarray(x)})[0][0]
        t_inf = time.perf_counter()

        # Softmax + normalized predictive entropy proxy (single-pass)
        sh = logits - np.max(logits, axis=0, keepdims=True)
        ex = np.exp(sh)
        probs = ex / np.sum(ex, axis=0, keepdims=True)
        pred_mask = np.argmax(probs, axis=0).astype(np.uint8)
        entropy = -np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0)), axis=0) / float(np.log(3.0))

        diag = compute_image_lighting_diagnostics(bgr_512)
        quant = quantify_corrosion_mask(pred_mask, self.cfg, image_bgr=bgr_512, marker_size_mm=marker_size_mm)

        # Render visuals as PNG data URIs
        overlay_rgb = overlay_mask_rgb(rgb, pred_mask, alpha=0.48)

        # Entropy heatmap overlay
        ent_u8 = np.clip(entropy * 255.0, 0, 255).astype(np.uint8)
        ent_color = cv2.cvtColor(cv2.applyColorMap(ent_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        ent_vis = np.clip(0.38 * rgb.astype(np.float32) + 0.62 * ent_color.astype(np.float32), 0, 255).astype(np.uint8)

        # Render 1-page API 570 screening sheet into temp PNG
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            sheet_path = Path(tf.name)
        try:
            generate_api570_inspection_sheet(
                image_bgr=bgr_512,
                pred_mask=pred_mask,
                quant_report=quant,
                uncertainty_map=entropy,
                lighting_diag=diag,
                out_path=sheet_path,
                sample_id=sample_id,
                model_name="SegFormer MiT-B1 (ONNX CPU)",
            )
            sheet_b64 = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
        finally:
            sheet_path.unlink(missing_ok=True)

        t_end = time.perf_counter()

        def _rgb_to_b64(img_rgb: np.ndarray) -> str:
            ok, buf = cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
            assert ok
            return base64.b64encode(buf.tobytes()).decode("ascii")

        return {
            "sample_id": sample_id,
            "timing_ms": {
                "preproc_ms": round((t_pre - t0) * 1000.0, 1),
                "onnx_cpu_ms": round((t_inf - t_pre) * 1000.0, 1),
                "total_with_report_ms": round((t_end - t0) * 1000.0, 1),
            },
            "lighting": {k: round(float(v), 4) for k, v in diag.items()},
            "quant": {
                "pct_intact": quant["pct_intact"],
                "pct_degradation": quant["pct_coating_degradation"],
                "pct_active": quant["pct_active_corrosion"],
                "pct_total_corroded": quant["pct_total_corroded"],
                "pct_total_corroded_roi_adjusted": quant["pct_total_corroded_roi_adjusted"],
                "astm_d610_grade": quant["sspc_vis2_rating"],
                "astm_d610_grade_roi_adjusted": quant["sspc_vis2_rating_roi_adjusted"],
                "ut_priority_flag": quant["ut_priority_flag"],
                "ut_recommendation": quant["ut_recommended_action"],
                "calibration_mode": quant["calibration_source"],
                "mm_per_px": quant["mm_per_px"],
                "num_corrosion_zones": quant["num_corrosion_zones"],
                "num_interacting_pairs": quant["num_interacting_pairs"],
                "num_lta_envelopes": quant["num_lta_groups"],
                "largest_defect_area_mm2": quant["largest_defect_mm2"],
                "mean_entropy": round(float(np.mean(entropy)), 4),
            },
            "images_b64": {
                "original": _rgb_to_b64(rgb),
                "overlay": _rgb_to_b64(overlay_rgb),
                "entropy": _rgb_to_b64(ent_vis),
                "sheet": sheet_b64,
            },
        }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>IPEIA 2027 (STPT-1076) — Offline Corrosion Visual NDE Inspector</title>
<style>
  :root { --navy:#16263b; --blue:#2471a3; --teal:#148f77; --red:#c0392b; --amber:#d68910; --bg:#f4f6f8; --card:#ffffff; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; background:var(--bg); color:#1c2833; }
  header { background:var(--navy); color:#fff; padding:16px 26px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }
  header h1 { margin:0; font-size:1.18rem; }
  header .sub { font-size:0.84rem; color:#aed6f1; }
  .pill { background:#148f77; padding:4px 10px; border-radius:999px; font-size:0.78rem; font-weight:700; }
  main { max-width:1280px; margin:20px auto; padding:0 18px 40px; }
  .panel { background:var(--card); border-radius:10px; padding:18px; box-shadow:0 2px 10px rgba(0,0,0,0.06); margin-bottom:18px; }
  .controls { display:flex; flex-wrap:wrap; gap:12px; align-items:center; }
  button, .btn { background:var(--blue); color:#fff; border:none; border-radius:7px; padding:9px 14px; font-weight:600; cursor:pointer; font-size:0.88rem; text-decoration:none; display:inline-block; }
  button:hover, .btn:hover { opacity:0.9; }
  button.preset { background:#ebf5fb; color:#1b4f72; border:1px solid #aed6f1; }
  button.dl { background:var(--teal); }
  .grid3 { display:grid; grid-template-columns:repeat(auto-fit, minmax(280px, 1fr)); gap:14px; margin-top:14px; }
  .imgbox { background:#fafbfc; border:1px solid #d5dbdb; border-radius:8px; padding:10px; text-align:center; }
  .imgbox img { width:100%; border-radius:6px; display:block; }
  .imgbox h3 { margin:0 0 8px; font-size:0.9rem; color:var(--navy); }
  .kpis { display:grid; grid-template-columns:repeat(auto-fit, minmax(175px, 1fr)); gap:10px; margin-top:14px; }
  .kpi { background:#f8f9f9; border-left:4px solid var(--blue); border-radius:6px; padding:10px 12px; }
  .kpi .k { font-size:0.74rem; text-transform:uppercase; color:#566573; font-weight:700; }
  .kpi .v { font-size:1.12rem; font-weight:800; margin-top:3px; }
  .banner { padding:12px 16px; border-radius:8px; color:#fff; font-weight:700; margin-top:14px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }
  .banner.HIGH { background:var(--red); }
  .banner.MODERATE { background:var(--amber); }
  .banner.LOW { background:var(--teal); }
  #status { font-size:0.86rem; color:#2471a3; font-weight:600; margin-left:auto; }
</style>
</head>
<body>
<header>
  <div>
    <h1>IPEIA 2027 (STPT-1076) — Offline Corrosion Visual NDE Screening Console</h1>
    <div class="sub">SegFormer MiT-B1 (ONNX CPU, 100% Offline) • Automatic ArUco Scaling • API 570 / API 579-1 LTA Screening</div>
  </div>
  <span class="pill">OFFLINE ARM64 CPU ONNX</span>
</header>
<main>
  <div class="panel">
    <div class="controls">
      <input type="file" id="fileInput" accept="image/*" />
      <label style="font-size:0.86rem;display:flex;align-items:center;gap:6px;">
        <input type="checkbox" id="stampAruco" checked /> Stamp Demo 25 mm ArUco Card
      </label>
      <button onclick="runUpload()">Run Offline Inspection</button>
      <span id="status">Ready — select a preset or upload a pipe image.</span>
    </div>
    <div class="controls" id="presets" style="margin-top:12px;"></div>
  </div>

  <div id="results" style="display:none;">
    <div id="utBanner" class="banner LOW">
      <span id="utText"></span>
      <a id="dlSheet" class="btn dl" download="api570_screening_sheet.png">Download 300 DPI API 570 Report</a>
    </div>
    <div class="kpis" id="kpis"></div>
    <div class="grid3">
      <div class="imgbox"><h3>(1) Input Field Frame</h3><img id="imgOrig" /></div>
      <div class="imgbox"><h3>(2) 3-Class Mask (Green=Intact | Yellow=Degrad. | Red=Active)</h3><img id="imgOver" /></div>
      <div class="imgbox"><h3>(3) Normalized Predictive Entropy Map</h3><img id="imgEnt" /></div>
    </div>
    <div class="panel" style="margin-top:16px;">
      <h3 style="margin-top:0;">Generated 1-Page API 570 / API 579-1 Inspection Sheet</h3>
      <img id="imgSheet" style="width:100%;border:1px solid #d5dbdb;border-radius:6px;" />
    </div>
  </div>
</main>
<script>
async function loadPresets() {
  const res = await fetch('/api/presets');
  const list = await res.json();
  const box = document.getElementById('presets');
  box.innerHTML = '<strong style="font-size:0.84rem;color:#566573;">Demo Presets:</strong>';
  list.forEach(p => {
    const b = document.createElement('button');
    b.className = 'preset';
    b.textContent = p.label;
    b.onclick = () => runPreset(p.id);
    box.appendChild(b);
  });
}
async function runPreset(presetId) {
  document.getElementById('status').textContent = 'Running CPU ONNX inference...';
  const stamp = document.getElementById('stampAruco').checked;
  const res = await fetch('/api/inspect', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({preset_id: presetId, stamp_aruco: stamp})
  });
  renderResult(await res.json());
}
async function runUpload() {
  const f = document.getElementById('fileInput').files[0];
  if (!f) { alert('Choose an image file first or click a preset.'); return; }
  document.getElementById('status').textContent = 'Running CPU ONNX inference...';
  const b64 = await new Promise((resolve) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result.split(',')[1]);
    r.readAsDataURL(f);
  });
  const stamp = document.getElementById('stampAruco').checked;
  const res = await fetch('/api/inspect', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({image_b64: b64, sample_id: f.name, stamp_aruco: stamp})
  });
  renderResult(await res.json());
}
function renderResult(d) {
  if (d.error) { document.getElementById('status').textContent = 'Error: ' + d.error; return; }
  document.getElementById('results').style.display = 'block';
  document.getElementById('status').textContent =
    `Done — ONNX CPU: ${d.timing_ms.onnx_cpu_ms} ms | Preproc: ${d.timing_ms.preproc_ms} ms | Sheet: ${d.timing_ms.total_with_report_ms} ms`;
  const q = d.quant;
  const b = document.getElementById('utBanner');
  b.className = 'banner ' + q.ut_priority_flag;
  document.getElementById('utText').textContent =
    `API 570 VISUAL-TRIAGE PROXY: ${q.ut_priority_flag} — ${q.ut_recommendation}`;
  const cards = [
    ['ONNX CPU Latency', `${d.timing_ms.onnx_cpu_ms} ms (${(1000/Math.max(1,d.timing_ms.onnx_cpu_ms)).toFixed(1)} FPS)`],
    ['Total Corroded (ROI)', `${q.pct_total_corroded.toFixed(2)}% (${q.pct_total_corroded_roi_adjusted.toFixed(2)}%)`],
    ['Active / Degrad.', `${q.pct_active.toFixed(2)}% / ${q.pct_degradation.toFixed(2)}%`],
    ['ASTM D610 (ROI)', `${q.astm_d610_grade} (${q.astm_d610_grade_roi_adjusted})`],
    ['Scale Calibration', `${q.calibration_mode} (${q.mm_per_px} mm/px)`],
    ['API 579-1 LTA Zones', `${q.num_corrosion_zones} zones | ${q.num_interacting_pairs} pairs`],
    ['Mean Entropy', `${q.mean_entropy.toFixed(4)} (L*=${d.lighting.mean_lightness.toFixed(0)})`],
  ];
  document.getElementById('kpis').innerHTML = cards.map(([k,v]) =>
    `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div></div>`
  ).join('');
  document.getElementById('imgOrig').src = 'data:image/png;base64,' + d.images_b64.original;
  document.getElementById('imgOver').src = 'data:image/png;base64,' + d.images_b64.overlay;
  document.getElementById('imgEnt').src = 'data:image/png;base64,' + d.images_b64.entropy;
  const sheetUri = 'data:image/png;base64,' + d.images_b64.sheet;
  document.getElementById('imgSheet').src = sheetUri;
  document.getElementById('dlSheet').href = sheetUri;
  document.getElementById('dlSheet').download = `API570_${d.sample_id.replace(/[^a-zA-Z0-9_-]/g,'_')}.png`;
}
loadPresets();
</script>
</body>
</html>
"""


def make_handler(engine: OfflineOnnxInspectorEngine) -> type[BaseHTTPRequestHandler]:
    preset_map = {p["id"]: p for p in engine.presets}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/presets":
                self._send_json([{"id": p["id"], "label": p["label"]} for p in engine.presets])
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != "/api/inspect":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                stamp = bool(req.get("stamp_aruco", False))
                if "preset_id" in req:
                    pid = str(req["preset_id"])
                    if pid not in preset_map:
                        self._send_json({"error": f"Unknown preset {pid}"}, status=400)
                        return
                    bgr = cv2.imread(preset_map[pid]["path"], cv2.IMREAD_COLOR)
                    sample_id = pid.split(":", 1)[-1]
                elif "image_b64" in req:
                    raw = base64.b64decode(req["image_b64"])
                    arr = np.frombuffer(raw, dtype=np.uint8)
                    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    sample_id = str(req.get("sample_id", "uploaded"))
                else:
                    self._send_json({"error": "Provide preset_id or image_b64"}, status=400)
                    return
                res = engine.inspect_bgr(bgr, sample_id=sample_id, stamp_demo_aruco=stamp)
                self._send_json(res, status=200)
            except Exception as exc:  # pragma: no cover - runtime safety
                self._send_json({"error": str(exc)}, status=500)

    return Handler


def run_smoke_test(engine: OfflineOnnxInspectorEngine) -> None:
    """Spin up an ephemeral local HTTP server, test GET /api/presets and POST /api/inspect, and shut down."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/presets", timeout=10) as resp:
            presets = json.loads(resp.read().decode("utf-8"))
        assert len(presets) >= 1, "No presets discovered"
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/inspect",
            data=json.dumps({"preset_id": presets[0]["id"], "stamp_aruco": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        assert "quant" in out and "images_b64" in out
        assert out["quant"]["calibration_mode"].startswith("aruco")
        assert len(out["images_b64"]["sheet"]) > 10000
        print(
            f"[smoke-test PASS] presets={len(presets)} | sample={out['sample_id']} | "
            f"onnx_cpu={out['timing_ms']['onnx_cpu_ms']}ms | cal={out['quant']['calibration_mode']} "
            f"({out['quant']['mm_per_px']} mm/px) | grade={out['quant']['astm_d610_grade']} | "
            f"triage={out['quant']['ut_priority_flag']}"
        )
    finally:
        server.shutdown()
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline IPEIA 2027 Corrosion Inspector Web App (CPU ONNX).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--onnx-path", type=Path, default=ROOT / "outputs/edge_onnx/mit_b1_segformer_fp32.onnx")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    engine = OfflineOnnxInspectorEngine(onnx_path=args.onnx_path)
    if args.smoke_test:
        run_smoke_test(engine)
        return

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[offline-inspector] Serving at http://{args.host}:{args.port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[offline-inspector] Stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
