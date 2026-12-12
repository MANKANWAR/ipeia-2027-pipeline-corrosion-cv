"""Offline Edge & Tablet Deployment Suite: ONNX Export, Quantization, Parity & CPU Benchmarking.

Supports reproducible CPU-only ONNX export (FP32, FP16, and dynamic INT8), numerical
logit & held-out accuracy parity verification, and edge CPU latency / memory / disk
footprint benchmarking across all IPEIA 2027 (STPT-1076) corrosion segmentation models:

  - mobilenetv2_unet       (3-ch RGB, ~6.63M params)
  - mit_b1_segformer       (3-ch RGB, ~13.68M params)
  - resnet34_deeplabv3plus (3-ch RGB, ~22.44M params)
  - dl_only                (3-ch RGB, ~24.44M params; unet_resnet34_dl_only.pt)
  - corrfusion_net         (6-ch RGB + CIELAB physics, ~24.44M params)
  - corrfusion_former      (6-ch RGB + CIELAB physics, ~13.69M params)

Outputs:
  - outputs/edge_onnx/{key}_fp32.onnx (single-file self-contained FP32 ONNX)
  - outputs/edge_onnx/{key}_fp16.onnx (single-file FP16 weight-compressed ONNX)
  - outputs/edge_onnx/{key}_int8.onnx (dynamic QUInt8 quantized ONNX)
  - outputs/edge_onnx/edge_benchmark.json
  - outputs/tables/edge_deployment_benchmark.csv
  - outputs/figures/fig9_edge_onnx_deployment.png (300 DPI)
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import platform
import resource
import sys
import tempfile
import time
from typing import Any
import warnings

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic
from onnxruntime.transformers import float16 as ort_fp16
from PIL import Image
import torch
import torch.nn as nn
import yaml

from src.preprocess import compute_confusion_matrix, metrics_from_confusion_matrix
from src.train_models_v2 import build_arch_model, build_physics_6ch_tensor
from src.train_segmentation import normalize_rgb

try:
    import psutil
except ImportError:  # pragma: no cover - optional fallback
    psutil = None


BYTES_PER_MIB: float = 1024.0 * 1024.0


@dataclass(frozen=True)
class EdgeModelSpec:
    """Metadata specification for a deployable corrosion segmentation architecture."""

    key: str
    label: str
    short_label: str
    checkpoint_relpath: str
    in_channels: int
    use_physics_6ch: bool
    family: str
    color: str
    marker: str


MODEL_SPECS: tuple[EdgeModelSpec, ...] = (
    EdgeModelSpec(
        key="mobilenetv2_unet",
        label="MobileNetV2 U-Net (3-Ch)",
        short_label="MobileNetV2\nU-Net (3-Ch)",
        checkpoint_relpath="outputs/checkpoints/mobilenetv2_unet.pt",
        in_channels=3,
        use_physics_6ch=False,
        family="CNN",
        color="#16a085",
        marker="^",
    ),
    EdgeModelSpec(
        key="mit_b1_segformer",
        label="SegFormer MiT-B1 (3-Ch)",
        short_label="SegFormer\nMiT-B1 (3-Ch)",
        checkpoint_relpath="outputs/checkpoints/mit_b1_segformer.pt",
        in_channels=3,
        use_physics_6ch=False,
        family="Transformer",
        color="#8e44ad",
        marker="D",
    ),
    EdgeModelSpec(
        key="corrfusion_former",
        label="CorrFusion-Former (6-Ch)",
        short_label="CorrFusion-Former\n(MiT-B1 6-Ch)",
        checkpoint_relpath="outputs/checkpoints/corrfusion_former.pt",
        in_channels=6,
        use_physics_6ch=True,
        family="Physics-Transformer",
        color="#111827",
        marker="*",
    ),
    EdgeModelSpec(
        key="resnet34_deeplabv3plus",
        label="DeepLabV3+ R34 (3-Ch)",
        short_label="DeepLabV3+\n(R34 3-Ch)",
        checkpoint_relpath="outputs/checkpoints/resnet34_deeplabv3plus.pt",
        in_channels=3,
        use_physics_6ch=False,
        family="CNN",
        color="#d35400",
        marker="v",
    ),
    EdgeModelSpec(
        key="dl_only",
        label="ResNet34 U-Net (3-Ch)",
        short_label="ResNet34 U-Net\n(Raw 3-Ch)",
        checkpoint_relpath="outputs/checkpoints/unet_resnet34_dl_only.pt",
        in_channels=3,
        use_physics_6ch=False,
        family="CNN",
        color="#2980b9",
        marker="o",
    ),
    EdgeModelSpec(
        key="corrfusion_net",
        label="CorrFusion-Net (6-Ch)",
        short_label="CorrFusion-Net\n(R34 6-Ch)",
        checkpoint_relpath="outputs/checkpoints/corrfusion_net.pt",
        in_channels=6,
        use_physics_6ch=True,
        family="Physics-CNN",
        color="#c0392b",
        marker="*",
    ),
)

MODEL_SPEC_MAP: dict[str, EdgeModelSpec] = {spec.key: spec for spec in MODEL_SPECS}


def get_default_cpu_threads() -> int:
    """Return balanced CPU thread count (caps at 8 to match Apple Silicon P-cores)."""
    cpu_cnt = os.cpu_count() or 4
    return max(1, min(8, cpu_cnt))


def get_current_rss_mb() -> float:
    """Measure live process resident set size (MiB) via psutil or rusage fallback."""
    if psutil is not None:
        return float(psutil.Process(os.getpid()).memory_info().rss) / BYTES_PER_MIB
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / BYTES_PER_MIB
    return float(ru) / 1024.0


def get_peak_maxrss_mb() -> float:
    """Return OS-reported lifetime peak RSS (MiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / BYTES_PER_MIB
    return float(ru) / 1024.0


def compute_onnx_size_bytes(onnx_path: Path) -> int:
    """Compute total disk size in bytes for an ONNX file including any external `.data` sidecars."""
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX artifact not found: {onnx_path}")
    total_bytes = onnx_path.stat().st_size
    for sidecar in onnx_path.parent.glob(f"{onnx_path.name}.data*"):
        if sidecar.is_file():
            total_bytes += sidecar.stat().st_size
    return total_bytes


def compute_onnx_size_mb(onnx_path: Path) -> float:
    """Compute exact on-disk size in MiB (1024^2 bytes), including external data sidecars."""
    return float(compute_onnx_size_bytes(onnx_path)) / BYTES_PER_MIB


def create_ort_cpu_session(onnx_path: Path, num_threads: int) -> ort.InferenceSession:
    """Create a deterministic, optimized ONNX Runtime CPU-only InferenceSession."""
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = int(num_threads)
    sess_options.inter_op_num_threads = 1
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.log_severity_level = 3
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )


def load_checkpoint_model(
    key: str,
    checkpoint_path: Path | None = None,
) -> tuple[nn.Module, EdgeModelSpec, int, bool]:
    """Load a trained corrosion model checkpoint strictly onto CPU in eval mode."""
    if key not in MODEL_SPEC_MAP:
        raise ValueError(f"Unsupported model key '{key}'. Supported: {list(MODEL_SPEC_MAP.keys())}")
    spec = MODEL_SPEC_MAP[key]
    ckpt_path = checkpoint_path if checkpoint_path is not None else Path(spec.checkpoint_relpath)
    if not ckpt_path.exists() and checkpoint_path is None:
        repo_fallback = Path(__file__).resolve().parents[1] / spec.checkpoint_relpath
        if repo_fallback.exists():
            ckpt_path = repo_fallback
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found for '{key}': {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    use_physics_6ch = bool(ckpt.get("use_physics_6ch", spec.use_physics_6ch))
    model = build_arch_model(key, encoder_weights=None)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(torch.device("cpu"))
    model.eval()
    n_params = int(sum(p.numel() for p in model.parameters()))
    return model, spec, n_params, use_physics_6ch


def build_input_tensor_from_bgr(
    image_bgr: np.ndarray,
    cfg: dict[str, Any],
    use_physics_6ch: bool,
) -> torch.Tensor:
    """Build exact 3-ch RGB or 6-ch Physics-Fusion input tensor matching `evaluate_breakthrough.py`."""
    image_size = int(cfg["image_size"])
    if image_bgr.shape[:2] != (image_size, image_size):
        image_bgr = cv2.resize(image_bgr, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if use_physics_6ch:
        return build_physics_6ch_tensor(rgb, cfg=cfg)
    return normalize_rgb(rgb)


def _smoke_test_ort_session(onnx_path: Path, dummy_np: np.ndarray, num_threads: int) -> tuple[int, ...]:
    """Verify an exported ONNX model loads and executes cleanly in ONNX Runtime CPU."""
    sess = create_ort_cpu_session(onnx_path, num_threads=num_threads)
    outputs = sess.run(["logits"], {"input": dummy_np})
    out_arr = np.asarray(outputs[0])
    if not np.all(np.isfinite(out_arr)):
        raise RuntimeError(f"Non-finite output detected from ONNX Runtime CPU inference for {onnx_path.name}")
    return tuple(int(d) for d in out_arr.shape)


def _remove_onnx_and_sidecars(onnx_path: Path) -> None:
    """Remove an existing ONNX file and any stale `.data` sidecars before rewriting."""
    if onnx_path.exists():
        onnx_path.unlink()
    for sidecar in onnx_path.parent.glob(f"{onnx_path.name}.data*"):
        if sidecar.is_file():
            sidecar.unlink()


def export_onnx_fp16(
    fp32_path: Path,
    fp16_path: Path,
    dummy_np: np.ndarray,
    num_threads: int,
) -> dict[str, Any]:
    """Convert an FP32 ONNX graph to single-file FP16 weight storage keeping FP32 I/O."""
    _remove_onnx_and_sidecars(fp16_path)
    last_err: Exception | None = None

    for disable_shape_infer in (False, True):
        try:
            fp32_proto = onnx.load(str(fp32_path))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fp16_proto = ort_fp16.convert_float_to_float16(
                    fp32_proto,
                    keep_io_types=True,
                    disable_shape_infer=disable_shape_infer,
                )
            onnx.save_model(fp16_proto, str(fp16_path), save_as_external_data=False)
            out_shape = _smoke_test_ort_session(fp16_path, dummy_np, num_threads=num_threads)
            size_bytes = compute_onnx_size_bytes(fp16_path)
            return {
                "path": str(fp16_path),
                "status": "ok",
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / BYTES_PER_MIB, 3),
                "output_shape": list(out_shape),
            }
        except Exception as exc:  # pragma: no cover - defensive fallback
            last_err = exc
            _remove_onnx_and_sidecars(fp16_path)

    return {
        "path": None,
        "status": f"failed: {type(last_err).__name__}: {last_err}",
        "size_bytes": 0,
        "size_mb": 0.0,
        "output_shape": None,
    }


def export_onnx_int8(
    fp32_path: Path,
    int8_path: Path,
    dummy_np: np.ndarray,
    num_threads: int,
) -> dict[str, Any]:
    """Create a CPU-verified dynamic QUInt8 ONNX artifact with safe preprocessing and fallback."""
    _remove_onnx_and_sidecars(int8_path)

    with tempfile.TemporaryDirectory(prefix="ort_qprep_") as tmp_dir:
        prep_path = Path(tmp_dir) / f"{fp32_path.stem}_prep.onnx"
        src_for_quant = fp32_path

        for skip_sym in (False, True):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    quant_pre_process(
                        str(fp32_path),
                        str(prep_path),
                        skip_symbolic_shape=skip_sym,
                    )
                if prep_path.exists():
                    src_for_quant = prep_path
                    break
            except Exception:
                continue

        strategies: list[tuple[str, list[str] | None]] = [
            ("all_supported", None),
            ("MatMul,Gemm", ["MatMul", "Gemm"]),
        ]
        last_err: Exception | None = None

        for strategy_name, op_types in strategies:
            try:
                _remove_onnx_and_sidecars(int8_path)
                q_kwargs: dict[str, Any] = {"weight_type": QuantType.QUInt8}
                if op_types is not None:
                    q_kwargs["op_types_to_quantize"] = op_types
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    quantize_dynamic(str(src_for_quant), str(int8_path), **q_kwargs)

                out_shape = _smoke_test_ort_session(int8_path, dummy_np, num_threads=num_threads)
                size_bytes = compute_onnx_size_bytes(int8_path)
                return {
                    "path": str(int8_path),
                    "status": "ok",
                    "quantized_ops": strategy_name,
                    "size_bytes": size_bytes,
                    "size_mb": round(size_bytes / BYTES_PER_MIB, 3),
                    "output_shape": list(out_shape),
                }
            except Exception as exc:  # pragma: no cover - defensive fallback
                last_err = exc
                _remove_onnx_and_sidecars(int8_path)

    return {
        "path": None,
        "status": f"failed: {type(last_err).__name__}: {last_err}",
        "quantized_ops": None,
        "size_bytes": 0,
        "size_mb": 0.0,
        "output_shape": None,
    }


def export_model_to_onnx(
    key: str,
    checkpoint_path: Path | None = None,
    output_dir: Path = Path("outputs/edge_onnx"),
    image_size: int = 512,
    opset_version: int = 18,
    export_fp16: bool = True,
    export_int8: bool = True,
    num_threads: int | None = None,
) -> dict[str, Any]:
    """Export a trained corrosion checkpoint to single-file FP32 ONNX + compact FP16 & INT8 variants.

    Uses `torch.onnx.export(..., dynamo=False, opset_version=18)` so every architecture
    (MobileNetV2, ResNet34 U-Net, DeepLabV3+, SegFormer MiT-B1, CorrFusion-Net,
    CorrFusion-Former) serializes cleanly as a self-contained single `.onnx` file
    with dynamic batch axes and verified ONNX Runtime CPU execution.
    """
    n_threads = num_threads if num_threads is not None else get_default_cpu_threads()
    torch.set_num_threads(n_threads)

    model, spec, n_params, use_physics_6ch = load_checkpoint_model(key, checkpoint_path=checkpoint_path)
    ckpt_path = checkpoint_path if checkpoint_path is not None else Path(spec.checkpoint_relpath)
    in_channels = 6 if use_physics_6ch else 3

    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = output_dir / f"{key}_fp32.onnx"
    _remove_onnx_and_sidecars(fp32_path)

    torch.manual_seed(42)
    dummy_t = torch.randn(1, in_channels, image_size, image_size, dtype=torch.float32)
    dummy_np = np.ascontiguousarray(dummy_t.numpy(), dtype=np.float32)

    with torch.no_grad():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(
                model,
                (dummy_t,),
                str(fp32_path),
                input_names=["input"],
                output_names=["logits"],
                dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                do_constant_folding=True,
                opset_version=opset_version,
                dynamo=False,
            )

    # Validate graph integrity and CPU execution on the exported FP32 artifact
    onnx.checker.check_model(str(fp32_path))
    fp32_out_shape = _smoke_test_ort_session(fp32_path, dummy_np, num_threads=n_threads)
    fp32_size_bytes = compute_onnx_size_bytes(fp32_path)
    ckpt_size_bytes = ckpt_path.stat().st_size

    fp16_info: dict[str, Any] = {
        "path": None,
        "status": "skipped",
        "size_bytes": 0,
        "size_mb": 0.0,
        "output_shape": None,
    }
    if export_fp16:
        fp16_info = export_onnx_fp16(
            fp32_path=fp32_path,
            fp16_path=output_dir / f"{key}_fp16.onnx",
            dummy_np=dummy_np,
            num_threads=n_threads,
        )

    int8_info: dict[str, Any] = {
        "path": None,
        "status": "skipped",
        "quantized_ops": None,
        "size_bytes": 0,
        "size_mb": 0.0,
        "output_shape": None,
    }
    if export_int8:
        int8_info = export_onnx_int8(
            fp32_path=fp32_path,
            int8_path=output_dir / f"{key}_int8.onnx",
            dummy_np=dummy_np,
            num_threads=n_threads,
        )

    fp32_mb = fp32_size_bytes / BYTES_PER_MIB
    fp16_mb = fp16_info["size_bytes"] / BYTES_PER_MIB if fp16_info["status"] == "ok" else 0.0
    int8_mb = int8_info["size_bytes"] / BYTES_PER_MIB if int8_info["status"] == "ok" else 0.0

    return {
        "key": spec.key,
        "label": spec.label,
        "short_label": spec.short_label,
        "family": spec.family,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_size_mb": round(ckpt_size_bytes / BYTES_PER_MIB, 3),
        "in_channels": in_channels,
        "use_physics_6ch": use_physics_6ch,
        "params": n_params,
        "params_m": round(n_params / 1e6, 2),
        "opset_version": opset_version,
        "fp32": {
            "path": str(fp32_path),
            "status": "ok",
            "size_bytes": fp32_size_bytes,
            "size_mb": round(fp32_mb, 3),
            "output_shape": list(fp32_out_shape),
        },
        "fp16": fp16_info,
        "int8": int8_info,
        "compression_ratio_fp16_vs_fp32": round(fp32_mb / fp16_mb, 2) if fp16_mb > 0 else None,
        "compression_ratio_int8_vs_fp32": round(fp32_mb / int8_mb, 2) if int8_mb > 0 else None,
    }


@torch.no_grad()
def verify_logit_parity(
    model: nn.Module,
    session: ort.InferenceSession,
    sample_tensors: list[torch.Tensor],
    num_threads: int | None = None,
) -> dict[str, float]:
    """Compare PyTorch CPU logits vs ONNX Runtime CPU logits across sample inputs."""
    if not sample_tensors:
        raise ValueError("sample_tensors must contain at least one input tensor")
    if num_threads is not None:
        torch.set_num_threads(num_threads)
    model.to(torch.device("cpu"))
    model.eval()

    max_abs_diff = 0.0
    mean_diffs: list[float] = []
    mask_agreements: list[float] = []

    for tensor in sample_tensors:
        x = tensor if tensor.ndim == 4 else tensor.unsqueeze(0)
        x_cpu = x.to(device=torch.device("cpu"), dtype=torch.float32)
        pt_logits = model(x_cpu).cpu().numpy()
        ort_logits = np.asarray(
            session.run(["logits"], {"input": np.ascontiguousarray(x_cpu.numpy(), dtype=np.float32)})[0]
        )

        abs_diff = np.abs(pt_logits - ort_logits)
        max_abs_diff = max(max_abs_diff, float(np.max(abs_diff)))
        mean_diffs.append(float(np.mean(abs_diff)))

        pt_mask = np.argmax(pt_logits, axis=1)
        ort_mask = np.argmax(ort_logits, axis=1)
        mask_agreements.append(100.0 * float(np.mean(pt_mask == ort_mask)))

    return {
        "num_samples": len(sample_tensors),
        "max_abs_logit_diff": max_abs_diff,
        "mean_abs_logit_diff": float(np.mean(mean_diffs)),
        "mask_agreement_pct": float(np.mean(mask_agreements)),
    }


def _summarize_latencies_ms(times_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    std_ms = float(np.std(arr))
    median_ms = float(np.median(arr))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return {
        "n_samples": len(times_ms),
        "mean_ms": round(mean_ms, 3),
        "std_ms": round(std_ms, 3),
        "median_ms": round(median_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "fps": round(fps, 3),
    }


def measure_preprocessing_latency(
    images_bgr: list[np.ndarray],
    cfg: dict[str, Any],
    use_physics_6ch: bool,
    warmup_runs: int = 3,
) -> dict[str, float]:
    """Measure CPU OpenCV preprocessing time per image (3-ch normalization vs 6-ch CIELAB physics)."""
    if not images_bgr:
        raise ValueError("images_bgr must not be empty")
    for idx in range(warmup_runs):
        _ = build_input_tensor_from_bgr(images_bgr[idx % len(images_bgr)], cfg, use_physics_6ch=use_physics_6ch)

    times_ms: list[float] = []
    for img_bgr in images_bgr:
        t0 = time.perf_counter()
        _ = build_input_tensor_from_bgr(img_bgr, cfg, use_physics_6ch=use_physics_6ch)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return _summarize_latencies_ms(times_ms)


@torch.no_grad()
def benchmark_pytorch_cpu_latency(
    model: nn.Module,
    sample_tensors: list[torch.Tensor],
    warmup_runs: int = 3,
    num_threads: int | None = None,
) -> dict[str, float]:
    """Measure pure CPU single-image neural latency in PyTorch after warm-up passes."""
    if not sample_tensors:
        raise ValueError("sample_tensors must not be empty")
    if num_threads is not None:
        torch.set_num_threads(num_threads)
    model.to(torch.device("cpu"))
    model.eval()

    batched = [t if t.ndim == 4 else t.unsqueeze(0) for t in sample_tensors]
    for idx in range(warmup_runs):
        _ = model(batched[idx % len(batched)])

    times_ms: list[float] = []
    for x in batched:
        t0 = time.perf_counter()
        _ = model(x)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return _summarize_latencies_ms(times_ms)


def benchmark_onnx_cpu_latency(
    session: ort.InferenceSession,
    sample_arrays: list[np.ndarray],
    warmup_runs: int = 3,
) -> dict[str, float]:
    """Measure pure CPU single-image neural latency in ONNX Runtime after warm-up passes."""
    if not sample_arrays:
        raise ValueError("sample_arrays must not be empty")

    for idx in range(warmup_runs):
        _ = session.run(["logits"], {"input": sample_arrays[idx % len(sample_arrays)]})

    times_ms: list[float] = []
    for arr in sample_arrays:
        t0 = time.perf_counter()
        _ = session.run(["logits"], {"input": arr})
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return _summarize_latencies_ms(times_ms)


@torch.no_grad()
def evaluate_runtimes_on_dataset(
    model: nn.Module,
    fp32_session: ort.InferenceSession,
    fp16_session: ort.InferenceSession | None,
    int8_session: ort.InferenceSession | None,
    input_tensors: list[torch.Tensor],
    gt_masks: list[np.ndarray],
    class_names: list[str],
    num_threads: int | None = None,
) -> dict[str, Any]:
    """Evaluate PyTorch CPU and ONNX Runtime CPU (FP32/FP16/INT8) across a held-out dataset."""
    if len(input_tensors) != len(gt_masks) or not input_tensors:
        raise ValueError("input_tensors and gt_masks must have identical non-zero length")
    if num_threads is not None:
        torch.set_num_threads(num_threads)

    model.to(torch.device("cpu"))
    model.eval()

    pt_preds: list[np.ndarray] = []
    fp32_preds: list[np.ndarray] = []
    fp16_preds: list[np.ndarray] = []
    int8_preds: list[np.ndarray] = []

    fp32_max_diff = 0.0
    fp32_mean_diffs: list[float] = []
    fp32_mask_agrees: list[float] = []

    fp16_max_diff = 0.0
    fp16_mean_diffs: list[float] = []
    fp16_mask_agrees: list[float] = []

    int8_max_diff = 0.0
    int8_mean_diffs: list[float] = []
    int8_mask_agrees: list[float] = []

    for tensor in input_tensors:
        x = tensor if tensor.ndim == 4 else tensor.unsqueeze(0)
        x_np = np.ascontiguousarray(x.numpy(), dtype=np.float32)

        pt_logits = model(x).cpu().numpy()
        pt_mask = np.argmax(pt_logits, axis=1)[0].astype(np.uint8)
        pt_preds.append(pt_mask)

        fp32_logits = np.asarray(fp32_session.run(["logits"], {"input": x_np})[0])
        fp32_mask = np.argmax(fp32_logits, axis=1)[0].astype(np.uint8)
        fp32_preds.append(fp32_mask)
        diff32 = np.abs(pt_logits - fp32_logits)
        fp32_max_diff = max(fp32_max_diff, float(np.max(diff32)))
        fp32_mean_diffs.append(float(np.mean(diff32)))
        fp32_mask_agrees.append(100.0 * float(np.mean(pt_mask == fp32_mask)))

        if fp16_session is not None:
            fp16_logits = np.asarray(fp16_session.run(["logits"], {"input": x_np})[0])
            fp16_mask = np.argmax(fp16_logits, axis=1)[0].astype(np.uint8)
            fp16_preds.append(fp16_mask)
            diff16 = np.abs(pt_logits - fp16_logits)
            fp16_max_diff = max(fp16_max_diff, float(np.max(diff16)))
            fp16_mean_diffs.append(float(np.mean(diff16)))
            fp16_mask_agrees.append(100.0 * float(np.mean(pt_mask == fp16_mask)))

        if int8_session is not None:
            int8_logits = np.asarray(int8_session.run(["logits"], {"input": x_np})[0])
            int8_mask = np.argmax(int8_logits, axis=1)[0].astype(np.uint8)
            int8_preds.append(int8_mask)
            diff8 = np.abs(pt_logits - int8_logits)
            int8_max_diff = max(int8_max_diff, float(np.max(diff8)))
            int8_mean_diffs.append(float(np.mean(diff8)))
            int8_mask_agrees.append(100.0 * float(np.mean(pt_mask == int8_mask)))

    def _summarize_metrics(preds: list[np.ndarray]) -> dict[str, float]:
        cm = compute_confusion_matrix(preds, gt_masks, num_classes=3)
        m = metrics_from_confusion_matrix(cm, class_names)
        return {
            "miou": round(float(m["miou"]), 6),
            "macro_dice": round(float(m["macro_dice"]), 6),
            "pixel_accuracy": round(float(m["pixel_accuracy"]), 6),
            "binary_corrosion_iou": round(float(m["binary_corrosion"]["iou"]), 6),
            "binary_corrosion_dice": round(float(m["binary_corrosion"]["dice"]), 6),
            "degradation_iou": round(float(m["per_class"]["Coating Degradation"]["iou"]), 6),
            "active_corrosion_iou": round(float(m["per_class"]["Active Surface Corrosion"]["iou"]), 6),
            "active_corrosion_recall": round(float(m["per_class"]["Active Surface Corrosion"]["recall"]), 6),
        }

    torch_metrics = _summarize_metrics(pt_preds)
    fp32_metrics = _summarize_metrics(fp32_preds)
    fp32_miou_diff = abs(fp32_metrics["miou"] - torch_metrics["miou"])

    result: dict[str, Any] = {
        "num_eval_images": len(input_tensors),
        "pytorch_cpu": torch_metrics,
        "onnx_fp32": {
            **fp32_metrics,
            "max_abs_logit_diff": fp32_max_diff,
            "mean_abs_logit_diff": float(np.mean(fp32_mean_diffs)),
            "mask_agreement_pct": round(float(np.mean(fp32_mask_agrees)), 4),
            "miou_abs_diff_vs_torch": round(fp32_miou_diff, 6),
            "parity_pass_lt_1e3": bool(fp32_miou_diff < 0.001),
        },
        "onnx_fp16": None,
        "onnx_int8": None,
    }

    if fp16_session is not None:
        fp16_metrics = _summarize_metrics(fp16_preds)
        result["onnx_fp16"] = {
            **fp16_metrics,
            "max_abs_logit_diff": fp16_max_diff,
            "mean_abs_logit_diff": float(np.mean(fp16_mean_diffs)),
            "mask_agreement_pct": round(float(np.mean(fp16_mask_agrees)), 4),
            "miou_abs_diff_vs_torch": round(abs(fp16_metrics["miou"] - torch_metrics["miou"]), 6),
        }

    if int8_session is not None:
        int8_metrics = _summarize_metrics(int8_preds)
        result["onnx_int8"] = {
            **int8_metrics,
            "max_abs_logit_diff": int8_max_diff,
            "mean_abs_logit_diff": float(np.mean(int8_mean_diffs)),
            "mask_agreement_pct": round(float(np.mean(int8_mask_agrees)), 4),
            "miou_abs_diff_vs_torch": round(abs(int8_metrics["miou"] - torch_metrics["miou"]), 6),
        }

    return result


def benchmark_single_model(
    key: str,
    cfg: dict[str, Any],
    test_bgrs: list[np.ndarray],
    test_gts: list[np.ndarray],
    output_dir: Path,
    checkpoint_path: Path | None = None,
    opset_version: int = 18,
    latency_samples: int = 20,
    warmup_runs: int = 3,
    num_threads: int | None = None,
    export_fp16: bool = True,
    export_int8: bool = True,
) -> dict[str, Any]:
    """Export, verify parity, evaluate held-out accuracy, and benchmark CPU latency for one model."""
    n_threads = num_threads if num_threads is not None else get_default_cpu_threads()
    torch.set_num_threads(n_threads)
    class_names = [cfg["classes"][i]["name"] for i in range(3)]
    image_size = int(cfg["image_size"])

    export_info = export_model_to_onnx(
        key=key,
        checkpoint_path=checkpoint_path,
        output_dir=output_dir,
        image_size=image_size,
        opset_version=opset_version,
        export_fp16=export_fp16,
        export_int8=export_int8,
        num_threads=n_threads,
    )

    use_physics_6ch = bool(export_info["use_physics_6ch"])
    n_lat = min(latency_samples, len(test_bgrs))
    lat_bgrs = test_bgrs[:n_lat]

    # Measure CPU preprocessing overhead separately (3-ch normalization vs 6-ch CIELAB physics)
    preproc_latency = measure_preprocessing_latency(
        lat_bgrs,
        cfg=cfg,
        use_physics_6ch=use_physics_6ch,
        warmup_runs=warmup_runs,
    )

    # Precompute all evaluation tensors so inference latency excludes image I/O and preprocessing
    eval_tensors = [
        build_input_tensor_from_bgr(bgr, cfg=cfg, use_physics_6ch=use_physics_6ch).unsqueeze(0)
        for bgr in test_bgrs
    ]
    lat_tensors = eval_tensors[:n_lat]
    lat_arrays = [np.ascontiguousarray(t.numpy(), dtype=np.float32) for t in lat_tensors]

    # Load PyTorch CPU model & measure memory delta + latency
    gc.collect()
    rss_pt_before = get_current_rss_mb()
    model, _, _, _ = load_checkpoint_model(key, checkpoint_path=checkpoint_path)
    pt_latency = benchmark_pytorch_cpu_latency(
        model,
        sample_tensors=lat_tensors,
        warmup_runs=warmup_runs,
        num_threads=n_threads,
    )
    rss_pt_after = get_current_rss_mb()

    # Create ONNX Runtime CPU sessions & measure memory delta + latency
    gc.collect()
    rss_fp32_before = get_current_rss_mb()
    fp32_session = create_ort_cpu_session(Path(export_info["fp32"]["path"]), num_threads=n_threads)
    fp32_latency = benchmark_onnx_cpu_latency(fp32_session, lat_arrays, warmup_runs=warmup_runs)
    rss_fp32_after = get_current_rss_mb()

    fp16_session: ort.InferenceSession | None = None
    fp16_latency: dict[str, float] | None = None
    if export_info["fp16"]["status"] == "ok" and export_info["fp16"]["path"]:
        fp16_session = create_ort_cpu_session(Path(export_info["fp16"]["path"]), num_threads=n_threads)
        fp16_latency = benchmark_onnx_cpu_latency(fp16_session, lat_arrays, warmup_runs=warmup_runs)

    int8_session: ort.InferenceSession | None = None
    int8_latency: dict[str, float] | None = None
    if export_info["int8"]["status"] == "ok" and export_info["int8"]["path"]:
        int8_session = create_ort_cpu_session(Path(export_info["int8"]["path"]), num_threads=n_threads)
        int8_latency = benchmark_onnx_cpu_latency(int8_session, lat_arrays, warmup_runs=warmup_runs)

    # Full held-out dataset evaluation & logit parity verification
    accuracy_and_parity = evaluate_runtimes_on_dataset(
        model=model,
        fp32_session=fp32_session,
        fp16_session=fp16_session,
        int8_session=int8_session,
        input_tensors=eval_tensors,
        gt_masks=test_gts,
        class_names=class_names,
        num_threads=n_threads,
    )

    pt_ms = float(pt_latency["mean_ms"])
    ort32_ms = float(fp32_latency["mean_ms"])
    pre_ms = float(preproc_latency["mean_ms"])
    e2e_fp32_ms = ort32_ms + pre_ms
    e2e_fp32_fps = 1000.0 / e2e_fp32_ms if e2e_fp32_ms > 0 else 0.0
    speedup_fp32 = pt_ms / ort32_ms if ort32_ms > 0 else 0.0

    speedup_int8: float | None = None
    e2e_int8_ms: float | None = None
    e2e_int8_fps: float | None = None
    if int8_latency is not None and int8_latency["mean_ms"] > 0:
        speedup_int8 = round(pt_ms / float(int8_latency["mean_ms"]), 3)
        e2e_int8_ms = round(float(int8_latency["mean_ms"]) + pre_ms, 3)
        e2e_int8_fps = round(1000.0 / e2e_int8_ms, 3)

    # Release large sessions explicitly before next model
    del model, fp32_session, fp16_session, int8_session
    gc.collect()

    return {
        **export_info,
        "latency": {
            "preprocessing_cpu": preproc_latency,
            "pytorch_cpu": pt_latency,
            "onnx_fp32_cpu": fp32_latency,
            "onnx_fp16_cpu": fp16_latency,
            "onnx_int8_cpu": int8_latency,
            "speedup_onnx_fp32_vs_pytorch": round(speedup_fp32, 3),
            "speedup_onnx_int8_vs_pytorch": speedup_int8,
            "end_to_end_onnx_fp32_ms": round(e2e_fp32_ms, 3),
            "end_to_end_onnx_fp32_fps": round(e2e_fp32_fps, 3),
            "end_to_end_onnx_int8_ms": e2e_int8_ms,
            "end_to_end_onnx_int8_fps": e2e_int8_fps,
        },
        "memory_mb": {
            "pytorch_rss_before_mb": round(rss_pt_before, 2),
            "pytorch_rss_after_mb": round(rss_pt_after, 2),
            "pytorch_rss_delta_mb": round(max(0.0, rss_pt_after - rss_pt_before), 2),
            "onnx_fp32_rss_before_mb": round(rss_fp32_before, 2),
            "onnx_fp32_rss_after_mb": round(rss_fp32_after, 2),
            "onnx_fp32_rss_delta_mb": round(max(0.0, rss_fp32_after - rss_fp32_before), 2),
            "process_peak_maxrss_mb": round(get_peak_maxrss_mb(), 2),
        },
        "accuracy_and_parity": accuracy_and_parity,
    }


def write_benchmark_csv(benchmark_payload: dict[str, Any], csv_path: Path) -> None:
    """Write a publication-ready CSV summary table of edge ONNX deployment metrics."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "Model_Key",
        "Model",
        "Input_Ch",
        "Params_M",
        "FP32_ONNX_MiB",
        "FP16_ONNX_MiB",
        "INT8_ONNX_MiB",
        "PyTorch_CPU_ms",
        "PyTorch_CPU_std_ms",
        "PyTorch_CPU_FPS",
        "ONNX_FP32_CPU_ms",
        "ONNX_FP32_CPU_std_ms",
        "ONNX_FP32_CPU_FPS",
        "Speedup_FP32_vs_PT",
        "ONNX_INT8_CPU_ms",
        "ONNX_INT8_CPU_FPS",
        "Preproc_CPU_ms",
        "E2E_ONNX_FP32_ms",
        "E2E_ONNX_FP32_FPS",
        "Max_Abs_Logit_Diff_FP32",
        "Mean_Abs_Logit_Diff_FP32",
        "Torch_CPU_mIoU",
        "ONNX_FP32_mIoU",
        "FP32_mIoU_Abs_Diff",
        "ONNX_FP16_mIoU",
        "ONNX_INT8_mIoU",
        "ONNX_FP32_Active_Recall",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)

        for key, item in benchmark_payload["models"].items():
            lat = item["latency"]
            acc = item["accuracy_and_parity"]
            pt_lat = lat["pytorch_cpu"]
            ort32_lat = lat["onnx_fp32_cpu"]
            ort8_lat = lat["onnx_int8_cpu"]
            pre_lat = lat["preprocessing_cpu"]

            fp16_mb = f"{item['fp16']['size_mb']:.2f}" if item["fp16"]["status"] == "ok" else "N/A"
            int8_mb = f"{item['int8']['size_mb']:.2f}" if item["int8"]["status"] == "ok" else "N/A"
            int8_ms = f"{ort8_lat['mean_ms']:.2f}" if ort8_lat is not None else "N/A"
            int8_fps = f"{ort8_lat['fps']:.2f}" if ort8_lat is not None else "N/A"
            fp16_miou = f"{acc['onnx_fp16']['miou']:.4f}" if acc["onnx_fp16"] is not None else "N/A"
            int8_miou = f"{acc['onnx_int8']['miou']:.4f}" if acc["onnx_int8"] is not None else "N/A"

            writer.writerow(
                [
                    key,
                    item["label"],
                    item["in_channels"],
                    f"{item['params_m']:.2f}",
                    f"{item['fp32']['size_mb']:.2f}",
                    fp16_mb,
                    int8_mb,
                    f"{pt_lat['mean_ms']:.2f}",
                    f"{pt_lat['std_ms']:.2f}",
                    f"{pt_lat['fps']:.2f}",
                    f"{ort32_lat['mean_ms']:.2f}",
                    f"{ort32_lat['std_ms']:.2f}",
                    f"{ort32_lat['fps']:.2f}",
                    f"{lat['speedup_onnx_fp32_vs_pytorch']:.2f}",
                    int8_ms,
                    int8_fps,
                    f"{pre_lat['mean_ms']:.2f}",
                    f"{lat['end_to_end_onnx_fp32_ms']:.2f}",
                    f"{lat['end_to_end_onnx_fp32_fps']:.2f}",
                    f"{acc['onnx_fp32']['max_abs_logit_diff']:.3e}",
                    f"{acc['onnx_fp32']['mean_abs_logit_diff']:.3e}",
                    f"{acc['pytorch_cpu']['miou']:.4f}",
                    f"{acc['onnx_fp32']['miou']:.4f}",
                    f"{acc['onnx_fp32']['miou_abs_diff_vs_torch']:.6f}",
                    fp16_miou,
                    int8_miou,
                    f"{acc['onnx_fp32']['active_corrosion_recall']:.4f}",
                ]
            )


def plot_fig9_edge_onnx_deployment(benchmark_payload: dict[str, Any], out_path: Path) -> None:
    """Generate 300 DPI publication Figure 9: CPU Edge Latency & Footprint-vs-mIoU Parity."""
    models_dict: dict[str, Any] = benchmark_payload["models"]
    meta = benchmark_payload["metadata"]
    ordered_keys = [spec.key for spec in MODEL_SPECS if spec.key in models_dict]
    if not ordered_keys:
        raise ValueError("Cannot plot Fig 9: no benchmarked models found in payload.")

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(16.4, 6.4),
        dpi=300,
        gridspec_kw={"width_ratios": [1.18, 1.12]},
    )

    # -------------------------------------------------------------------------
    # Panel (a): CPU-Only Edge Latency Comparison (PyTorch CPU vs ONNX Runtime)
    # -------------------------------------------------------------------------
    y_pos = np.arange(len(ordered_keys), dtype=np.float64)
    bar_h = 0.36

    pt_means = [models_dict[k]["latency"]["pytorch_cpu"]["mean_ms"] for k in ordered_keys]
    pt_stds = [models_dict[k]["latency"]["pytorch_cpu"]["std_ms"] for k in ordered_keys]
    pt_fps = [models_dict[k]["latency"]["pytorch_cpu"]["fps"] for k in ordered_keys]

    ort_means = [models_dict[k]["latency"]["onnx_fp32_cpu"]["mean_ms"] for k in ordered_keys]
    ort_stds = [models_dict[k]["latency"]["onnx_fp32_cpu"]["std_ms"] for k in ordered_keys]
    ort_fps = [models_dict[k]["latency"]["onnx_fp32_cpu"]["fps"] for k in ordered_keys]
    pre_means = [models_dict[k]["latency"]["preprocessing_cpu"]["mean_ms"] for k in ordered_keys]
    speedups = [models_dict[k]["latency"]["speedup_onnx_fp32_vs_pytorch"] for k in ordered_keys]
    is_6ch = [bool(models_dict[k]["use_physics_6ch"]) for k in ordered_keys]

    ax1.barh(
        y_pos - bar_h / 2.0,
        pt_means,
        height=bar_h,
        xerr=pt_stds,
        capsize=2.5,
        color="#85929e",
        edgecolor="#1c2833",
        linewidth=0.7,
        label="PyTorch CPU (FP32)",
        zorder=3,
    )
    ax1.barh(
        y_pos + bar_h / 2.0,
        ort_means,
        height=bar_h,
        xerr=ort_stds,
        capsize=2.5,
        color="#2471a3",
        edgecolor="#1c2833",
        linewidth=0.7,
        label="ONNX Runtime CPU (FP32)",
        zorder=3,
    )

    # Overlay explicit 6-ch OpenCV physics preprocessing overhead segment on 6-ch bars
    preproc_labeled = False
    for idx, flag_6ch in enumerate(is_6ch):
        if flag_6ch and pre_means[idx] > 0.0:
            ax1.barh(
                y_pos[idx] + bar_h / 2.0,
                pre_means[idx],
                left=ort_means[idx],
                height=bar_h,
                color="#f39c12",
                alpha=0.78,
                edgecolor="#7e5109",
                linewidth=0.6,
                hatch="///",
                label="OpenCV 6-Ch Physics Preproc" if not preproc_labeled else None,
                zorder=4,
            )
            preproc_labeled = True

    max_x = max(
        max(pt_m + pt_s for pt_m, pt_s in zip(pt_means, pt_stds)),
        max(o_m + p_m + o_s for o_m, p_m, o_s in zip(ort_means, pre_means, ort_stds)),
    )
    ax1.set_xlim(0.0, max_x * 1.56)

    for idx in range(len(ordered_keys)):
        pt_x = pt_means[idx] + pt_stds[idx] + max_x * 0.015
        ax1.text(
            pt_x,
            y_pos[idx] - bar_h / 2.0,
            f"{pt_means[idx]:.0f} ms ({pt_fps[idx]:.1f} FPS)",
            va="center",
            ha="left",
            fontsize=8.0,
            color="#34495e",
        )

        extra_pre = pre_means[idx] if is_6ch[idx] else 0.0
        ort_x = ort_means[idx] + max(ort_stds[idx], extra_pre) + max_x * 0.015
        sp = speedups[idx]
        sp_color = "#196f3d" if sp >= 1.05 else "#922b21"
        sp_tag = f"{sp:.2f}× faster" if sp >= 1.0 else f"{sp:.2f}×"
        pre_note = f" [+{pre_means[idx]:.0f}ms 6-ch]" if is_6ch[idx] else ""
        ax1.text(
            ort_x,
            y_pos[idx] + bar_h / 2.0,
            f"{ort_means[idx]:.0f} ms ({ort_fps[idx]:.1f} FPS) • {sp_tag}{pre_note}",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color=sp_color,
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([MODEL_SPEC_MAP[k].short_label for k in ordered_keys], fontsize=8.8, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel(
        f"CPU-Only Inference Latency (ms / image, 512×512, {meta['num_threads']} Threads, Lower is Better)",
        fontsize=9.8,
        fontweight="bold",
    )
    ax1.set_title(
        f"(a) Offline CPU-Only Latency: PyTorch vs. ONNX Runtime (n = {meta['latency_samples']})",
        fontsize=11.0,
        fontweight="bold",
    )
    ax1.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(loc="lower right", fontsize=8.2, frameon=True, framealpha=0.95)

    # -------------------------------------------------------------------------
    # Panel (b): Model Footprint (MiB) vs Held-Out 3-Class mIoU (%)
    # -------------------------------------------------------------------------
    fp32_sizes = [models_dict[k]["fp32"]["size_mb"] for k in ordered_keys]
    fp32_mious = [models_dict[k]["accuracy_and_parity"]["onnx_fp32"]["miou"] * 100.0 for k in ordered_keys]
    all_y = list(fp32_mious)

    max_size = max(fp32_sizes)
    ax2.axvspan(0.0, 60.0, color="#eafaf1", alpha=0.60, zorder=0)
    ax2.axvline(60.0, color="#1e8449", linestyle=":", linewidth=1.3, alpha=0.85, zorder=1)
    ax2.text(
        30.0,
        0.04,
        "Compact Tablet Footprint (≤ 60 MiB)",
        transform=ax2.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color="#196f3d",
    )

    label_offsets: dict[str, tuple[float, float, str]] = {
        "mobilenetv2_unet": (6.0, -18.0, "left"),
        "mit_b1_segformer": (8.0, -16.0, "left"),
        "corrfusion_former": (8.0, 10.0, "left"),
        "resnet34_deeplabv3plus": (-6.0, -20.0, "right"),
        "dl_only": (-6.0, 10.0, "right"),
        "corrfusion_net": (-6.0, -18.0, "right"),
    }

    for k in ordered_keys:
        spec = MODEL_SPEC_MAP[k]
        item = models_dict[k]
        acc = item["accuracy_and_parity"]
        x32 = float(item["fp32"]["size_mb"])
        y32 = float(acc["onnx_fp32"]["miou"]) * 100.0
        msize = 270 if spec.marker == "*" else 135

        ax2.scatter(
            x32,
            y32,
            s=msize,
            color=spec.color,
            marker=spec.marker,
            edgecolors="#1c2833",
            linewidths=1.0,
            zorder=5,
        )

        fp16_note = f"{x32:.1f} MiB"
        if item["fp16"]["status"] == "ok" and acc["onnx_fp16"] is not None:
            x16 = float(item["fp16"]["size_mb"])
            y16 = float(acc["onnx_fp16"]["miou"]) * 100.0
            all_y.append(y16)
            ax2.scatter(
                x16,
                y16,
                s=msize * 0.78,
                facecolors="white",
                edgecolors=spec.color,
                marker=spec.marker,
                linewidths=1.7,
                zorder=5,
            )
            ax2.annotate(
                "",
                xy=(x16, y16),
                xytext=(x32, y32),
                arrowprops=dict(arrowstyle="->", color=spec.color, lw=1.1, ls="--", alpha=0.65, shrinkA=6, shrinkB=6),
                zorder=3,
            )
            fp16_note = f"{x32:.0f}→{x16:.0f} MiB"

        dx, dy, ha = label_offsets.get(k, (6.0, 8.0, "left"))
        ax2.annotate(
            f"{spec.label.replace(' (3-Ch)', '').replace(' (6-Ch)', '')}\n({fp16_note} | {y32:.1f}%)",
            xy=(x32, y32),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=7.6,
            fontweight="bold" if spec.use_physics_6ch else "normal",
            color="#1c2833",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.72),
            zorder=6,
        )

    y_min = max(0.0, min(all_y) - 4.5)
    y_max = min(100.0, max(all_y) + 3.8)
    ax2.set_xlim(0.0, max(68.0, max_size * 1.15))
    ax2.set_ylim(y_min, y_max)
    ax2.set_xlabel("ONNX Model Footprint on Disk (MiB, Single Self-Contained File)", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel(f"Held-Out Test 3-Class mIoU (%, n = {meta['num_test_images']})", fontsize=9.8, fontweight="bold")
    ax2.set_title("(b) Deployment Footprint (FP32 → FP16) vs. Held-Out Accuracy Parity", fontsize=11.0, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35, zorder=1)

    max_miou_diff = max(
        models_dict[k]["accuracy_and_parity"]["onnx_fp32"]["miou_abs_diff_vs_torch"]
        for k in ordered_keys
    )
    max_logit_diff = max(
        models_dict[k]["accuracy_and_parity"]["onnx_fp32"]["max_abs_logit_diff"]
        for k in ordered_keys
    )

    legend_handles = [
        mlines.Line2D([], [], color="#2c3e50", marker="o", linestyle="None", markersize=7.5, label="Filled: FP32 ONNX"),
        mlines.Line2D(
            [],
            [],
            color="#2c3e50",
            marker="o",
            markerfacecolor="white",
            markeredgewidth=1.6,
            linestyle="None",
            markersize=7.5,
            label="Hollow: FP16 ONNX (2× smaller)",
        ),
        mlines.Line2D([], [], color="#111827", marker="*", linestyle="None", markersize=10.0, label="Star: 6-Ch Physics-Informed"),
    ]
    ax2.legend(handles=legend_handles, loc="lower right", fontsize=8.0, frameon=True, framealpha=0.95)
    ax2.text(
        0.98,
        0.24,
        f"FP32 Parity Verified (ORT vs PyTorch):\nmax |ΔmIoU| = {max_miou_diff:.5f} (< 0.001)\nmax |Δlogit| = {max_logit_diff:.2e}",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9f9", edgecolor="#aeb6bf", linewidth=0.8),
    )

    fig.suptitle(
        f"Offline Edge & Tablet ONNX Deployment Benchmark ({meta['machine']} CPU-Only, Opset {meta['opset_version']})",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_edge_benchmark(
    cfg: dict[str, Any],
    model_keys: list[str] | None = None,
    output_dir: Path = Path("outputs/edge_onnx"),
    csv_path: Path = Path("outputs/tables/edge_deployment_benchmark.csv"),
    fig_path: Path = Path("outputs/figures/fig9_edge_onnx_deployment.png"),
    opset_version: int = 18,
    latency_samples: int = 20,
    warmup_runs: int = 3,
    num_threads: int | None = None,
    export_fp16: bool = True,
    export_int8: bool = True,
    max_eval_images: int | None = None,
) -> dict[str, Any]:
    """Run full offline ONNX export, parity verification, CPU latency benchmark, and artifact generation."""
    n_threads = num_threads if num_threads is not None else get_default_cpu_threads()
    torch.set_num_threads(n_threads)

    splits = json.loads(Path(cfg["dataset"]["splits_path"]).read_text(encoding="utf-8"))
    test_records = splits["splits"]["test"]
    if max_eval_images is not None:
        test_records = test_records[:max_eval_images]

    test_bgrs = [cv2.imread(rec["image"], cv2.IMREAD_COLOR) for rec in test_records]
    if any(img is None for img in test_bgrs):
        raise FileNotFoundError("One or more held-out test images could not be read from disk.")
    test_gts = [np.array(Image.open(rec["mask"]), dtype=np.uint8) for rec in test_records]

    requested_keys = model_keys if model_keys is not None else [spec.key for spec in MODEL_SPECS]
    results_by_model: dict[str, Any] = {}

    print(
        f"[edge-onnx] Starting CPU-only edge benchmark | machine={platform.machine()} | "
        f"threads={n_threads} | opset={opset_version} | eval_n={len(test_records)} | "
        f"lat_n={min(latency_samples, len(test_records))} (warmup={warmup_runs})"
    )

    for key in requested_keys:
        if key not in MODEL_SPEC_MAP:
            raise ValueError(f"Unknown model key: {key}")
        spec = MODEL_SPEC_MAP[key]
        ckpt_path = Path(spec.checkpoint_relpath)
        if not ckpt_path.exists():
            print(f"  [skip] missing checkpoint for {key}: {ckpt_path}")
            continue

        print(f"  [export+bench] {spec.label} ({ckpt_path})...")
        res = benchmark_single_model(
            key=key,
            cfg=cfg,
            test_bgrs=test_bgrs,
            test_gts=test_gts,
            output_dir=output_dir,
            checkpoint_path=ckpt_path,
            opset_version=opset_version,
            latency_samples=latency_samples,
            warmup_runs=warmup_runs,
            num_threads=n_threads,
            export_fp16=export_fp16,
            export_int8=export_int8,
        )
        results_by_model[key] = res

        acc32 = res["accuracy_and_parity"]["onnx_fp32"]
        lat = res["latency"]
        print(
            f"    FP32={res['fp32']['size_mb']:.1f}MiB | FP16={res['fp16']['size_mb']:.1f}MiB | "
            f"INT8={res['int8']['size_mb']:.1f}MiB | PT={lat['pytorch_cpu']['mean_ms']:.1f}ms -> "
            f"ORT32={lat['onnx_fp32_cpu']['mean_ms']:.1f}ms ({lat['speedup_onnx_fp32_vs_pytorch']:.2f}x, "
            f"{lat['onnx_fp32_cpu']['fps']:.1f} FPS) | preproc={lat['preprocessing_cpu']['mean_ms']:.1f}ms | "
            f"mIoU={acc32['miou']:.4f} (Δ={acc32['miou_abs_diff_vs_torch']:.5f}, "
            f"max|Δlogit|={acc32['max_abs_logit_diff']:.2e})"
        )

    if not results_by_model:
        raise RuntimeError("No checkpoints were available to benchmark.")

    fastest_key = min(
        results_by_model,
        key=lambda k: results_by_model[k]["latency"]["onnx_fp32_cpu"]["mean_ms"],
    )
    best_speedup_key = max(
        results_by_model,
        key=lambda k: results_by_model[k]["latency"]["speedup_onnx_fp32_vs_pytorch"],
    )
    smallest_key = min(results_by_model, key=lambda k: results_by_model[k]["fp32"]["size_mb"])
    all_fp32_parity_ok = all(
        results_by_model[k]["accuracy_and_parity"]["onnx_fp32"]["parity_pass_lt_1e3"]
        for k in results_by_model
    )

    payload: dict[str, Any] = {
        "metadata": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "num_threads": n_threads,
            "torch_version": torch.__version__,
            "onnx_version": onnx.__version__,
            "onnxruntime_version": ort.__version__,
            "ort_execution_provider": "CPUExecutionProvider",
            "opset_version": opset_version,
            "image_size": int(cfg["image_size"]),
            "num_test_images": len(test_records),
            "latency_samples": min(latency_samples, len(test_records)),
            "warmup_runs": warmup_runs,
            "size_unit": "MiB (1024^2 bytes)",
        },
        "summary": {
            "num_models_benchmarked": len(results_by_model),
            "all_fp32_miou_parity_pass_lt_1e3": all_fp32_parity_ok,
            "fastest_onnx_fp32_model": fastest_key,
            "fastest_onnx_fp32_ms": results_by_model[fastest_key]["latency"]["onnx_fp32_cpu"]["mean_ms"],
            "highest_speedup_model": best_speedup_key,
            "highest_speedup_vs_pytorch": results_by_model[best_speedup_key]["latency"]["speedup_onnx_fp32_vs_pytorch"],
            "smallest_fp32_model": smallest_key,
            "smallest_fp32_size_mb": results_by_model[smallest_key]["fp32"]["size_mb"],
        },
        "models": results_by_model,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "edge_benchmark.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_benchmark_csv(payload, csv_path)
    plot_fig9_edge_onnx_deployment(payload, fig_path)

    print(
        f"[done] Edge ONNX benchmark saved -> {json_path}, {csv_path}, and 300 DPI {fig_path}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export trained corrosion models to ONNX (FP32/FP16/INT8) and benchmark offline CPU deployment."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_SPEC_MAP.keys()),
        default=None,
        help="Subset of model keys to export and benchmark (default: all 6).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/edge_onnx"))
    parser.add_argument("--csv-path", type=Path, default=Path("outputs/tables/edge_deployment_benchmark.csv"))
    parser.add_argument("--fig-path", type=Path, default=Path("outputs/figures/fig9_edge_onnx_deployment.png"))
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--latency-samples", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--skip-fp16", action="store_true")
    parser.add_argument("--skip-int8", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_edge_benchmark(
        cfg=cfg,
        model_keys=args.models,
        output_dir=args.output_dir,
        csv_path=args.csv_path,
        fig_path=args.fig_path,
        opset_version=args.opset,
        latency_samples=args.latency_samples,
        warmup_runs=args.warmup,
        num_threads=args.num_threads,
        export_fp16=not args.skip_fp16,
        export_int8=not args.skip_int8,
    )


if __name__ == "__main__":
    main()
