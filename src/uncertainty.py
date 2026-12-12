"""Uncertainty calibration, 4-view TTA epistemic uncertainty, fail-safe NDE gating, and statistical rigor.

Implements five core modules for IPEIA 2027 (STPT-1076):
1. Post-Hoc Temperature Scaling & Calibration (`fit_temperature_scaling`, `compute_ece`).
2. 4-View Test-Time Augmentation (TTA) Epistemic Uncertainty (`predict_with_tta_uncertainty`)
   supporting both 3-channel RGB/preprocessed models and 6-channel physics-fusion models via `input_builder`.
3. Selective Fail-Safe NDE Risk-Coverage Analysis (`compute_risk_coverage_curve`) deferring
   high-uncertainty frames to "MANUAL INSPECTOR REVIEW".
4. Quality-Gated Adaptive Hybrid (`compute_lighting_diagnostics`, `AdaptiveHybridPipeline`,
   `calibrate_adaptive_gate_on_val`) with smooth confidence-weighted border-zone probability blending.
5. Statistical Rigor Engine (`bootstrap_metric_ci`, `paired_wilcoxon_test`).
"""

from __future__ import annotations

import inspect
import math
import os
from pathlib import Path
from typing import Any, Callable, Sequence

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import wilcoxon
import torch
import torch.nn as nn

from src.hybrid_pipeline import (
    DLOnlyPipeline,
    HybridCorrosionPipeline,
    morphological_postprocess,
)
from src.preprocess import (
    compute_confusion_matrix,
    metrics_from_confusion_matrix,
    preprocess_image,
)
from src.train_segmentation import normalize_rgb


UT_FLAG_ORDER: dict[str, int] = {"LOW": 0, "MODERATE": 1, "HIGH": 2}
DEFAULT_CLASS_NAMES: tuple[str, ...] = (
    "Intact Coating",
    "Coating Degradation",
    "Active Surface Corrosion",
)
MANUAL_REVIEW_LABEL: str = "MANUAL INSPECTOR REVIEW"


# ---------------------------------------------------------------------------
# Internal Array / Shape Helpers
# ---------------------------------------------------------------------------


def _to_numpy(arr: np.ndarray | torch.Tensor, dtype: Any = None) -> np.ndarray:
    """Safely convert a NumPy array or PyTorch tensor (CPU/MPS/CUDA) to NumPy."""
    if isinstance(arr, torch.Tensor):
        out = arr.detach().cpu().numpy()
    else:
        out = np.asarray(arr)
    if dtype is not None:
        out = out.astype(dtype, copy=False)
    return out


def _as_sequence(
    items: Sequence[np.ndarray | torch.Tensor] | np.ndarray | torch.Tensor,
) -> list[np.ndarray | torch.Tensor]:
    """Normalize a single array/tensor or sequence of arrays/tensors into a list."""
    if isinstance(items, (np.ndarray, torch.Tensor)):
        return [items]
    return list(items)


def _flatten_prediction_and_target(
    pred: np.ndarray | torch.Tensor,
    target: np.ndarray | torch.Tensor,
    dtype: Any = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten logits/probabilities and integer targets to (N, C) and (N,).

    Supports channel-first (C, H, W) / (B, C, H, W), channel-last (H, W, C) / (B, H, W, C),
    and pre-flattened (N, C) layouts.
    """
    p = _to_numpy(pred, dtype=dtype)
    t = _to_numpy(target, dtype=np.int64)

    if p.ndim == 3 and t.ndim == 2:
        if p.shape[1:] == t.shape:
            # (C, H, W) -> (H*W, C)
            p_flat = np.transpose(p, (1, 2, 0)).reshape(-1, p.shape[0])
        elif p.shape[:2] == t.shape:
            # (H, W, C) -> (H*W, C)
            p_flat = p.reshape(-1, p.shape[2])
        else:
            raise ValueError(f"Incompatible shapes: pred={p.shape}, target={t.shape}")
        t_flat = t.reshape(-1)
    elif p.ndim == 4 and t.ndim == 3:
        if p.shape[0] == t.shape[0] and p.shape[2:] == t.shape[1:]:
            # (B, C, H, W) -> (B*H*W, C)
            p_flat = np.transpose(p, (0, 2, 3, 1)).reshape(-1, p.shape[1])
        elif p.shape[:3] == t.shape:
            # (B, H, W, C) -> (B*H*W, C)
            p_flat = p.reshape(-1, p.shape[3])
        else:
            raise ValueError(f"Incompatible 4D/3D shapes: pred={p.shape}, target={t.shape}")
        t_flat = t.reshape(-1)
    elif p.ndim == 2 and t.ndim == 1:
        if p.shape[0] != t.shape[0]:
            raise ValueError(f"Mismatched flattened lengths: pred={p.shape}, target={t.shape}")
        p_flat = p
        t_flat = t
    else:
        raise ValueError(f"Unsupported pred/target ranks: pred.ndim={p.ndim}, target.ndim={t.ndim}")

    num_classes = p_flat.shape[1]
    if num_classes < 2:
        raise ValueError(f"Expected at least 2 classes, got {num_classes}")
    if t_flat.size > 0 and (np.any(t_flat < 0) or np.any(t_flat >= num_classes)):
        raise ValueError(
            f"Target labels out of range [0, {num_classes - 1}]: "
            f"min={int(t_flat.min())}, max={int(t_flat.max())}"
        )
    return p_flat, t_flat


def _softmax_numpy(logits: np.ndarray, axis: int = 0) -> np.ndarray:
    """Numerically stable softmax in NumPy."""
    z = np.asarray(logits, dtype=np.float64)
    z_max = np.max(z, axis=axis, keepdims=True)
    exp_z = np.exp(z - z_max)
    return exp_z / np.sum(exp_z, axis=axis, keepdims=True)


def _normalized_entropy(probs: np.ndarray, axis: int = 0, eps: float = 1e-8) -> np.ndarray:
    """Compute Shannon entropy normalized by log(C) to [0, 1]."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    num_classes = p.shape[axis]
    log_c = math.log(num_classes)
    raw = -np.sum(p * np.log(p + eps), axis=axis)
    return np.clip(raw / log_c, 0.0, 1.0)


def _infer_model_device(model: nn.Module) -> torch.device:
    """Infer device of a PyTorch module safely even if it has no parameters."""
    first_param = next(model.parameters(), None)
    if first_param is not None:
        return first_param.device
    first_buf = next(model.buffers(), None)
    if first_buf is not None:
        return first_buf.device
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# 1. Post-Hoc Temperature Scaling & Calibration
# ---------------------------------------------------------------------------


def apply_temperature_scaling(
    logits: np.ndarray | torch.Tensor,
    temperature: float,
    class_axis: int = 0,
) -> np.ndarray:
    """Scale logits by 1/T and apply softmax to obtain calibrated probabilities."""
    temp = float(temperature)
    if not np.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    z = _to_numpy(logits, dtype=np.float64)
    return _softmax_numpy(z / temp, axis=class_axis).astype(np.float32)


def fit_temperature_scaling(
    val_logits_list: Sequence[np.ndarray | torch.Tensor] | np.ndarray | torch.Tensor,
    val_targets_list: Sequence[np.ndarray | torch.Tensor] | np.ndarray | torch.Tensor,
    max_pixels: int = 200_000,
    bounds: tuple[float, float] = (0.05, 10.0),
    seed: int = 42,
) -> float:
    """Fit a scalar post-hoc temperature T > 0 strictly on validation logits via NLL minimization.

    Uses deterministic proportional class-stratified subsampling when total validation pixels
    exceed `max_pixels` (preserving true empirical class priors for unbiased NLL), and
    optimizes log(T) with bounded scalar optimization (`scipy.optimize.minimize_scalar`).
    """
    logits_seq = _as_sequence(val_logits_list)
    targets_seq = _as_sequence(val_targets_list)
    if len(logits_seq) == 0 or len(logits_seq) != len(targets_seq):
        raise ValueError(
            f"val_logits_list and val_targets_list must be non-empty and equal length "
            f"(got {len(logits_seq)} and {len(targets_seq)})"
        )
    if max_pixels < 1:
        raise ValueError(f"max_pixels must be >= 1, got {max_pixels}")
    t_min, t_max = float(bounds[0]), float(bounds[1])
    if not (0.0 < t_min < t_max):
        raise ValueError(f"Invalid temperature bounds: {bounds}")

    # First pass: inspect total pixel count without concatenating huge arrays.
    total_pixels = 0
    num_classes: int | None = None

    for lg, tg in zip(logits_seq, targets_seq):
        tg_np = _to_numpy(tg, dtype=np.int64)
        total_pixels += int(tg_np.size)

    if total_pixels == 0:
        raise ValueError("Validation targets contain zero pixels.")

    if total_pixels <= max_pixels:
        logits_chunks: list[np.ndarray] = []
        target_chunks: list[np.ndarray] = []
        for lg, tg in zip(logits_seq, targets_seq):
            p_flat, t_flat = _flatten_prediction_and_target(lg, tg, dtype=np.float64)
            if num_classes is None:
                num_classes = p_flat.shape[1]
            elif p_flat.shape[1] != num_classes:
                raise ValueError(f"Inconsistent class count: expected {num_classes}, got {p_flat.shape[1]}")
            logits_chunks.append(p_flat)
            target_chunks.append(t_flat)
        sampled_logits = np.concatenate(logits_chunks, axis=0)
        sampled_targets = np.concatenate(target_chunks, axis=0)
    else:
        rng = np.random.default_rng(int(seed))
        frac = float(max_pixels) / float(total_pixels)
        logits_chunks = []
        target_chunks = []
        present_classes: set[int] = set()
        sampled_classes: set[int] = set()
        fallback_examples: dict[int, tuple[np.ndarray, int]] = {}

        for lg, tg in zip(logits_seq, targets_seq):
            p_flat, t_flat = _flatten_prediction_and_target(lg, tg, dtype=np.float64)
            if num_classes is None:
                num_classes = p_flat.shape[1]
            elif p_flat.shape[1] != num_classes:
                raise ValueError(f"Inconsistent class count: expected {num_classes}, got {p_flat.shape[1]}")

            for cls_id in range(num_classes):
                idx_c = np.flatnonzero(t_flat == cls_id)
                if idx_c.size == 0:
                    continue
                present_classes.add(cls_id)
                if cls_id not in fallback_examples:
                    pick = int(idx_c[0])
                    fallback_examples[cls_id] = (p_flat[pick : pick + 1].copy(), cls_id)

                # Unbiased randomized rounding preserves exact empirical class frequencies.
                exp_k = idx_c.size * frac
                k_floor = int(math.floor(exp_k))
                k = k_floor + (1 if rng.random() < (exp_k - k_floor) else 0)
                k = min(k, int(idx_c.size))
                if k > 0:
                    chosen = rng.choice(idx_c, size=k, replace=False)
                    logits_chunks.append(p_flat[chosen])
                    target_chunks.append(t_flat[chosen])
                    sampled_classes.add(cls_id)

        # Guarantee every class present in validation is represented at least once.
        for cls_id in sorted(present_classes - sampled_classes):
            ex_logit, ex_cls = fallback_examples[cls_id]
            logits_chunks.append(ex_logit)
            target_chunks.append(np.array([ex_cls], dtype=np.int64))

        sampled_logits = np.concatenate(logits_chunks, axis=0)
        sampled_targets = np.concatenate(target_chunks, axis=0)

    if not np.all(np.isfinite(sampled_logits)):
        raise ValueError("Non-finite values detected in validation logits.")

    n_samples = sampled_targets.shape[0]
    row_idx = np.arange(n_samples)
    true_logits = sampled_logits[row_idx, sampled_targets]

    def _nll_for_log_t(log_t: float) -> float:
        inv_t = math.exp(-log_t)
        scaled = sampled_logits * inv_t
        lse = logsumexp(scaled, axis=1)
        return float(np.mean(lse - true_logits * inv_t))

    res = minimize_scalar(
        _nll_for_log_t,
        bounds=(math.log(t_min), math.log(t_max)),
        method="bounded",
        options={"xatol": 1e-5},
    )
    opt_t = float(math.exp(float(res.x)))
    nll_opt = float(res.fun)
    nll_one = _nll_for_log_t(0.0)

    # If logits are degenerate (e.g., all constant) and T=1 achieves identical NLL, stay at 1.0.
    if nll_opt >= nll_one - 1e-12:
        return 1.0
    return opt_t


def compute_ece(
    probs_list: Sequence[np.ndarray | torch.Tensor] | np.ndarray | torch.Tensor,
    targets_list: Sequence[np.ndarray | torch.Tensor] | np.ndarray | torch.Tensor,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE), Maximum Calibration Error (MCE), and reliability bins.

    Streams per image so full 512x512 test splits are evaluated over every pixel with low memory.
    Uses standard Guo et al. (2017) equal-width binning over [0, 1].

    Returns a dict with:
        - `ece`: float in [0, 1]
        - `mce`: float in [0, 1]
        - `n_bins`: int
        - `total_pixels`: int
        - `overall_accuracy`: float
        - `overall_confidence`: float
        - `bin_edges`: np.ndarray of shape (n_bins + 1,)
        - `bin_conf`: np.ndarray of shape (n_bins,), mean confidence per bin (0.0 if empty)
        - `bin_acc`: np.ndarray of shape (n_bins,), empirical accuracy per bin (0.0 if empty)
        - `bin_count`: np.ndarray of shape (n_bins,), int64 pixel count per bin
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    probs_seq = _as_sequence(probs_list)
    targets_seq = _as_sequence(targets_list)
    if len(probs_seq) == 0 or len(probs_seq) != len(targets_seq):
        raise ValueError(
            f"probs_list and targets_list must be non-empty and equal length "
            f"(got {len(probs_seq)} and {len(targets_seq)})"
        )

    bin_edges = np.linspace(0.0, 1.0, int(n_bins) + 1, dtype=np.float64)
    inner_edges = bin_edges[1:-1]

    bin_count = np.zeros(n_bins, dtype=np.int64)
    bin_conf_sum = np.zeros(n_bins, dtype=np.float64)
    bin_acc_sum = np.zeros(n_bins, dtype=np.float64)

    for pr, tg in zip(probs_seq, targets_seq):
        p_flat, t_flat = _flatten_prediction_and_target(pr, tg, dtype=np.float64)
        if p_flat.shape[0] == 0:
            continue
        if not np.all(np.isfinite(p_flat)):
            raise ValueError("Non-finite values detected in probabilities.")

        conf = np.clip(np.max(p_flat, axis=1), 0.0, 1.0)
        preds = np.argmax(p_flat, axis=1)
        correct = (preds == t_flat).astype(np.float64)

        # Bin 0 covers [0, 1/M]; bin m > 0 covers (m/M, (m+1)/M].
        bin_idx = np.searchsorted(inner_edges, conf, side="left")
        bin_count += np.bincount(bin_idx, minlength=n_bins).astype(np.int64)
        bin_conf_sum += np.bincount(bin_idx, weights=conf, minlength=n_bins)
        bin_acc_sum += np.bincount(bin_idx, weights=correct, minlength=n_bins)

    total_pixels = int(bin_count.sum())
    if total_pixels == 0:
        raise ValueError("Inputs contain zero pixels.")

    non_empty = bin_count > 0
    bin_conf = np.zeros(n_bins, dtype=np.float64)
    bin_acc = np.zeros(n_bins, dtype=np.float64)
    bin_conf[non_empty] = bin_conf_sum[non_empty] / bin_count[non_empty]
    bin_acc[non_empty] = bin_acc_sum[non_empty] / bin_count[non_empty]

    gaps = np.abs(bin_acc - bin_conf)
    weights = bin_count.astype(np.float64) / float(total_pixels)
    ece = float(np.sum(weights[non_empty] * gaps[non_empty]))
    mce = float(np.max(gaps[non_empty])) if np.any(non_empty) else 0.0
    overall_acc = float(bin_acc_sum.sum() / float(total_pixels))
    overall_conf = float(bin_conf_sum.sum() / float(total_pixels))

    return {
        "ece": ece,
        "mce": mce,
        "n_bins": int(n_bins),
        "total_pixels": total_pixels,
        "overall_accuracy": overall_acc,
        "overall_confidence": overall_conf,
        "bin_edges": bin_edges,
        "bin_conf": bin_conf,
        "bin_acc": bin_acc,
        "bin_count": bin_count,
    }


# ---------------------------------------------------------------------------
# 2. 4-View Test-Time Augmentation (TTA) Epistemic Uncertainty
# ---------------------------------------------------------------------------


def apply_gamma_correction(image: np.ndarray, gamma: float = 0.90) -> np.ndarray:
    """Apply deterministic pixel-wise gamma transform (I/255)^gamma * 255 via LUT."""
    g = float(gamma)
    if not np.isfinite(g) or g <= 0.0:
        raise ValueError(f"gamma must be finite and > 0, got {gamma}")
    img = np.ascontiguousarray(image)
    if img.dtype == np.uint8:
        lut = np.clip(
            np.round(((np.arange(256, dtype=np.float32) / 255.0) ** g) * 255.0),
            0.0,
            255.0,
        ).astype(np.uint8)
        return cv2.LUT(img, lut)
    img_f = img.astype(np.float32)
    scale = 255.0 if float(np.max(img_f)) > 1.0 else 1.0
    norm = np.clip(img_f / scale, 0.0, 1.0)
    return (np.power(norm, g) * scale).astype(img.dtype)


def default_rgb_input_builder(image_bgr: np.ndarray) -> torch.Tensor:
    """Convert uint8 BGR image to normalized 3-channel CHW float32 tensor."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return normalize_rgb(rgb)


def make_hybrid_input_builder(cfg: dict[str, Any]) -> Callable[[np.ndarray], torch.Tensor]:
    """Build an input_builder applying classical OpenCV glare+CLAHE before RGB normalization."""

    def _builder(image_bgr: np.ndarray) -> torch.Tensor:
        pre_bgr = preprocess_image(image_bgr, cfg)
        pre_rgb = cv2.cvtColor(pre_bgr, cv2.COLOR_BGR2RGB)
        return normalize_rgb(pre_rgb)

    return _builder


def _to_batch_tensor(tensor_like: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Ensure input_builder output is a float32 tensor of shape (1, C, H, W)."""
    t = tensor_like if isinstance(tensor_like, torch.Tensor) else torch.as_tensor(tensor_like)
    t = t.float()
    if t.ndim == 3:
        return t.unsqueeze(0)
    if t.ndim == 4 and t.shape[0] == 1:
        return t
    raise ValueError(f"Expected input_builder output shape (C, H, W) or (1, C, H, W), got {tuple(t.shape)}")


@torch.no_grad()
def predict_with_tta_uncertainty(
    model: nn.Module,
    image: np.ndarray,
    temperature: float = 1.0,
    input_builder: Callable[[np.ndarray], torch.Tensor | np.ndarray] | None = None,
    device: torch.device | None = None,
    gamma: float = 0.90,
    boundary_kernel_size: int = 5,
    color_order: str = "bgr",
    return_view_probs: bool = False,
) -> dict[str, Any]:
    """Run deterministic 4-view TTA and compute calibrated predictive & epistemic uncertainty.

    Views:
        1. Identity
        2. Horizontal Flip (logits un-flipped along W)
        3. Vertical Flip (logits un-flipped along H)
        4. Mild Gamma/Brightness perturbation (`gamma=0.90` applied before feature extraction)

    Supports both 3-channel RGB/preprocessed models and 6-channel physics-fusion models
    via `input_builder(view_image) -> Tensor[(C, H, W) or (1, C, H, W)]`.
    """
    temp = float(temperature)
    if not np.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel image (H, W, 3), got shape {image.shape}")

    if input_builder is None:
        order = color_order.lower()
        if order == "bgr":
            builder: Callable[[np.ndarray], torch.Tensor | np.ndarray] = default_rgb_input_builder
        elif order == "rgb":
            builder = normalize_rgb
        else:
            raise ValueError(f"color_order must be 'bgr' or 'rgb', got {color_order!r}")
    else:
        builder = input_builder

    # Build 4 deterministic views before feature extraction.
    view_identity = np.ascontiguousarray(image)
    view_hflip = np.ascontiguousarray(image[:, ::-1, :])
    view_vflip = np.ascontiguousarray(image[::-1, :, :])
    view_gamma = apply_gamma_correction(view_identity, gamma=gamma)
    views = (view_identity, view_hflip, view_vflip, view_gamma)

    view_tensors = [_to_batch_tensor(builder(v)) for v in views]
    batch = torch.cat(view_tensors, dim=0)

    target_device = device if device is not None else _infer_model_device(model)
    batch = batch.to(target_device)

    was_training = model.training
    model.eval()
    try:
        raw_out = model(batch)
    finally:
        if was_training:
            model.train()

    if isinstance(raw_out, dict):
        logits_batch = raw_out["out"]
    else:
        logits_batch = raw_out

    if logits_batch.ndim != 4 or logits_batch.shape[0] != 4:
        raise ValueError(f"Expected model output shape (4, C, H, W), got {tuple(logits_batch.shape)}")

    # Un-flip spatial views back into the original image coordinate frame.
    logits_aligned = logits_batch.float().clone()
    logits_aligned[1] = torch.flip(logits_aligned[1], dims=[-1])  # Undo horizontal flip
    logits_aligned[2] = torch.flip(logits_aligned[2], dims=[-2])  # Undo vertical flip

    # Apply calibrated temperature scaling per view -> probabilities p_k (4, C, H, W).
    scaled_logits = logits_aligned / temp
    view_probs_t = torch.softmax(scaled_logits, dim=1)
    view_probs = view_probs_t.detach().cpu().numpy().astype(np.float64)  # (4, C, H, W)

    num_classes = view_probs.shape[1]
    log_c = math.log(num_classes)
    eps = 1e-8

    mean_probs = np.mean(view_probs, axis=0)  # (C, H, W)
    pred_mask = np.argmax(mean_probs, axis=0).astype(np.uint8)

    # Predictive entropy H(mean_p), normalized by log(C) to [0, 1].
    h_mean_raw = -np.sum(mean_probs * np.log(np.clip(mean_probs, 0.0, 1.0) + eps), axis=0)
    predictive_entropy = np.clip(h_mean_raw / log_c, 0.0, 1.0)

    # Expected view entropy E_k[H(p_k)] (aleatoric component).
    h_views_raw = -np.sum(view_probs * np.log(np.clip(view_probs, 0.0, 1.0) + eps), axis=1)
    expected_entropy_raw = np.mean(h_views_raw, axis=0)
    aleatoric_entropy = np.clip(expected_entropy_raw / log_c, 0.0, 1.0)

    # Mutual Information / BALD epistemic uncertainty: H(mean_p) - E_k[H(p_k)], normalized by log(C).
    epistemic_mi = np.clip((h_mean_raw - expected_entropy_raw) / log_c, 0.0, 1.0)

    # Scalar image-level uncertainty summaries.
    mean_entropy = float(np.mean(predictive_entropy))
    mean_epistemic_mi = float(np.mean(epistemic_mi))

    corroded_bin = (pred_mask > 0).astype(np.uint8)
    if np.any(corroded_bin):
        if boundary_kernel_size > 1:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (int(boundary_kernel_size), int(boundary_kernel_size))
            )
            roi_mask = cv2.dilate(corroded_bin, kernel, iterations=1) > 0
        else:
            roi_mask = corroded_bin > 0
        corrosion_boundary_uncertainty = float(np.mean(predictive_entropy[roi_mask]))
    else:
        # Intact prediction fallback: top-5% highest-uncertainty pixels detect subtle missed defects.
        flat_ent = predictive_entropy.ravel()
        top_k = max(1, int(math.ceil(0.05 * flat_ent.size)))
        top_vals = np.partition(flat_ent, flat_ent.size - top_k)[flat_ent.size - top_k :]
        corrosion_boundary_uncertainty = float(np.mean(top_vals))

    result: dict[str, Any] = {
        "mean_probs": mean_probs.astype(np.float32),
        "pred_mask": pred_mask,
        "predictive_entropy": predictive_entropy.astype(np.float32),
        "aleatoric_entropy": aleatoric_entropy.astype(np.float32),
        "epistemic_mi": epistemic_mi.astype(np.float32),
        "mean_entropy": mean_entropy,
        "mean_epistemic_mi": mean_epistemic_mi,
        "corrosion_boundary_uncertainty": corrosion_boundary_uncertainty,
        "temperature": temp,
        "gamma": float(gamma),
    }
    if return_view_probs:
        result["view_probs"] = view_probs.astype(np.float32)
    return result


# ---------------------------------------------------------------------------
# 3. Selective Fail-Safe NDE Risk-Coverage Analysis
# ---------------------------------------------------------------------------


def _normalize_ut_flag(flag: str | int) -> int:
    """Convert UT priority flag ('LOW'/'MODERATE'/'HIGH' or 0/1/2) to ordinal int."""
    if isinstance(flag, (int, np.integer)) and not isinstance(flag, bool):
        val = int(flag)
        if val not in (0, 1, 2):
            raise ValueError(f"Integer UT flag must be in {{0, 1, 2}}, got {flag}")
        return val
    if isinstance(flag, str):
        key = flag.strip().upper()
        if key in UT_FLAG_ORDER:
            return UT_FLAG_ORDER[key]
    raise ValueError(f"Unsupported UT priority flag: {flag!r}. Expected LOW, MODERATE, or HIGH.")


def compute_risk_coverage_curve(
    uncertainty_scores: Sequence[float]
    | Sequence[tuple[float, str | int, str | int, float]]
    | Sequence[dict[str, Any]],
    gt_ut_flags: Sequence[str | int] | None = None,
    pred_ut_flags: Sequence[str | int] | None = None,
    per_image_mious: Sequence[float] | None = None,
    abstention_rates: Sequence[float] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
) -> dict[str, Any]:
    """Sweep selective manual-review abstention rates (0%..30%, coverage 100%..70%).

    Accepts either:
        - Four parallel sequences: `(uncertainty_scores, gt_ut_flags, pred_ut_flags, per_image_mious)`
        - Or a single sequence of 4-tuples `(uncertainty_score, gt_ut_flag, pred_ut_flag, per_image_miou)`
        - Or a single sequence of dicts with keys
          `('uncertainty_score', 'gt_ut_flag', 'pred_ut_flag', 'per_image_miou')`.

    Defers the highest-uncertainty frames to "MANUAL INSPECTOR REVIEW" and reports retained
    coverage %, retained count, exact UT agreement %, non-undercall safety rate %,
    undercall risk %, and mean mIoU.
    """
    if gt_ut_flags is None and pred_ut_flags is None and per_image_mious is None:
        records = list(uncertainty_scores)
        if not records:
            raise ValueError("Input records must be non-empty.")
        u_list: list[float] = []
        gt_list: list[str | int] = []
        pr_list: list[str | int] = []
        miou_list: list[float] = []
        for rec in records:
            if isinstance(rec, dict):
                u_list.append(float(rec["uncertainty_score"]))
                gt_list.append(rec["gt_ut_flag"])
                pr_list.append(rec["pred_ut_flag"])
                miou_list.append(float(rec["per_image_miou"]))
            else:
                u_val, gt_val, pr_val, miou_val = rec  # type: ignore[misc]
                u_list.append(float(u_val))
                gt_list.append(gt_val)
                pr_list.append(pr_val)
                miou_list.append(float(miou_val))
    else:
        if gt_ut_flags is None or pred_ut_flags is None or per_image_mious is None:
            raise ValueError(
                "Provide all four sequences (uncertainty_scores, gt_ut_flags, pred_ut_flags, per_image_mious) "
                "or pass a single sequence of tuples/dicts."
            )
        u_list = [float(x) for x in uncertainty_scores]  # type: ignore[arg-type]
        gt_list = list(gt_ut_flags)
        pr_list = list(pred_ut_flags)
        miou_list = [float(x) for x in per_image_mious]

    n = len(u_list)
    if n == 0:
        raise ValueError("Input arrays must be non-empty.")
    if not (len(gt_list) == len(pr_list) == len(miou_list) == n):
        raise ValueError(
            f"All per-image inputs must have identical length "
            f"(got {n}, {len(gt_list)}, {len(pr_list)}, {len(miou_list)})."
        )

    scores = np.asarray(u_list, dtype=np.float64)
    gt_lvl = np.asarray([_normalize_ut_flag(f) for f in gt_list], dtype=np.int64)
    pred_lvl = np.asarray([_normalize_ut_flag(f) for f in pr_list], dtype=np.int64)
    mious = np.asarray(miou_list, dtype=np.float64)

    if not (np.all(np.isfinite(scores)) and np.all(np.isfinite(mious))):
        raise ValueError("uncertainty_scores and per_image_mious must contain finite numbers.")

    rates = [float(r) for r in abstention_rates]
    if not rates:
        raise ValueError("abstention_rates must be non-empty.")
    for r in rates:
        if not (0.0 <= r < 1.0):
            raise ValueError(f"Each abstention rate must be in [0.0, 1.0), got {r}")

    # Stable ascending sort: lowest uncertainty retained, highest deferred to manual review.
    order = np.argsort(scores, kind="mergesort")

    points: list[dict[str, Any]] = []
    for rate in rates:
        n_deferred = int(round(rate * n))
        n_deferred = max(0, min(n - 1, n_deferred))
        n_retained = n - n_deferred

        retained_idx = order[:n_retained]
        exact_mask = pred_lvl[retained_idx] == gt_lvl[retained_idx]
        non_under_mask = pred_lvl[retained_idx] >= gt_lvl[retained_idx]
        undercall_mask = pred_lvl[retained_idx] < gt_lvl[retained_idx]

        coverage_pct = 100.0 * float(n_retained) / float(n)
        actual_abstention_pct = 100.0 * float(n_deferred) / float(n)
        exact_pct = 100.0 * float(np.mean(exact_mask))
        non_under_pct = 100.0 * float(np.mean(non_under_mask))
        undercall_pct = 100.0 * float(np.mean(undercall_mask))
        retained_miou = float(np.mean(mious[retained_idx]))
        threshold = float(scores[retained_idx[-1]])

        points.append(
            {
                "target_abstention_pct": round(100.0 * rate, 4),
                "abstention_rate_pct": round(actual_abstention_pct, 4),
                "coverage_pct": round(coverage_pct, 4),
                "retained_count": int(n_retained),
                "deferred_count": int(n_deferred),
                "deferred_action": MANUAL_REVIEW_LABEL,
                "uncertainty_threshold": threshold,
                "retained_exact_ut_agreement_pct": round(exact_pct, 4),
                "retained_non_undercall_safety_pct": round(non_under_pct, 4),
                "retained_undercall_risk_pct": round(undercall_pct, 4),
                "retained_mean_miou": round(retained_miou, 6),
            }
        )

    cov_arr = np.array([pt["coverage_pct"] for pt in points], dtype=np.float64)
    risk_arr = np.array([pt["retained_undercall_risk_pct"] for pt in points], dtype=np.float64)
    sort_cov = np.argsort(cov_arr)
    cov_sorted = cov_arr[sort_cov]
    risk_sorted = risk_arr[sort_cov]
    cov_span = float(cov_sorted[-1] - cov_sorted[0])
    if cov_span > 0.0:
        aurc_undercall_pct = float(np.trapezoid(risk_sorted, cov_sorted) / cov_span)
    else:
        aurc_undercall_pct = float(risk_sorted[0])

    return {
        "num_images": int(n),
        "deferred_action": MANUAL_REVIEW_LABEL,
        "points": points,
        "coverage_pct": [pt["coverage_pct"] for pt in points],
        "retained_count": [pt["retained_count"] for pt in points],
        "deferred_count": [pt["deferred_count"] for pt in points],
        "retained_exact_ut_agreement_pct": [pt["retained_exact_ut_agreement_pct"] for pt in points],
        "retained_non_undercall_safety_pct": [pt["retained_non_undercall_safety_pct"] for pt in points],
        "retained_undercall_risk_pct": [pt["retained_undercall_risk_pct"] for pt in points],
        "retained_mean_miou": [pt["retained_mean_miou"] for pt in points],
        "aurc_undercall_pct": round(aurc_undercall_pct, 4),
    }


# ---------------------------------------------------------------------------
# 4. Quality-Gated Adaptive Hybrid Pipeline & Validation Gate Calibration
# ---------------------------------------------------------------------------


def compute_lighting_diagnostics(
    image_bgr: np.ndarray,
    cfg: dict[str, Any] | None = None,
    v_min: int = 235,
    s_max: int = 35,
    max_glare_region_fraction: float = 0.12,
    min_glare_spot_px: int = 4,
    shadow_l_max: int = 60,
) -> dict[str, float]:
    """Compute per-frame illumination diagnostics for adaptive pipeline gating.

    Metrics:
        - `glare_fraction`: fraction of pixels belonging to localized specular highlights
          (HSV V >= 235 & S <= 35 with connected-component area in [4, 0.12 * H * W]).
        - `shadow_fraction`: fraction of pixels in deep shadow (CIELAB L* < 60 on 0..255 scale).
        - `mean_lightness`: mean CIELAB L* channel intensity (0..255).
        - `std_lightness`: standard deviation of CIELAB L* intensity.
    """
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"Expected BGR image shape (H, W, 3), got {image_bgr.shape}")

    if cfg is not None and "preprocessing" in cfg and "glare" in cfg["preprocessing"]:
        gcfg = cfg["preprocessing"]["glare"]
        v_min = int(gcfg.get("v_min", v_min))
        s_max = int(gcfg.get("s_max", s_max))
        max_glare_region_fraction = float(gcfg.get("max_region_fraction", max_glare_region_fraction))

    h, w = image_bgr.shape[:2]
    total_px = float(h * w)

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    raw_glare = ((hsv[:, :, 2] >= v_min) & (hsv[:, :, 1] <= s_max)).astype(np.uint8)
    localized_glare_px = 0
    if int(raw_glare.sum()) > 0:
        max_area = int(max_glare_region_fraction * total_px)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(raw_glare, connectivity=8)
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            valid = (areas >= int(min_glare_spot_px)) & (areas <= max_area)
            localized_glare_px = int(np.sum(areas[valid]))

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0]
    shadow_fraction = float(np.mean(l_ch < int(shadow_l_max)))
    mean_lightness = float(np.mean(l_ch))
    std_lightness = float(np.std(l_ch))

    return {
        "glare_fraction": float(localized_glare_px / total_px),
        "shadow_fraction": shadow_fraction,
        "mean_lightness": mean_lightness,
        "std_lightness": std_lightness,
    }


def compute_adaptive_route(
    diagnostics: dict[str, float],
    glare_thresh: float,
    shadow_thresh: float,
    border_margin: float = 0.20,
) -> tuple[str, float, float]:
    """Determine routing ('dl_only', 'blend', 'hybrid'), lighting weight, and severity ratio."""
    margin = float(border_margin)
    if not (0.0 <= margin < 0.5):
        raise ValueError(f"border_margin must be in [0.0, 0.5), got {border_margin}")

    def _ratio(value: float, threshold: float) -> float:
        if threshold <= 0.0:
            return float("inf") if value > 0.0 else 0.0
        return float(value) / float(threshold)

    r_glare = _ratio(float(diagnostics["glare_fraction"]), float(glare_thresh))
    r_shadow = _ratio(float(diagnostics["shadow_fraction"]), float(shadow_thresh))
    severity = max(r_glare, r_shadow)

    if margin == 0.0:
        if severity >= 1.0:
            return "hybrid", 1.0, severity
        return "dl_only", 0.0, severity

    low = 1.0 - margin
    high = 1.0 + margin
    if severity < low:
        return "dl_only", 0.0, severity
    if severity > high:
        return "hybrid", 1.0, severity

    lighting_weight = float(np.clip((severity - low) / (high - low), 0.0, 1.0))
    return "blend", lighting_weight, severity


def blend_probabilities_confidence_weighted(
    probs_dl: np.ndarray,
    probs_hybrid: np.ndarray,
    lighting_weight: float,
    certainty_dl: np.ndarray | None = None,
    certainty_hybrid: np.ndarray | None = None,
    eps: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Smoothly blend DL-only and Hybrid class probabilities weighted by lighting & model certainty.

    At `lighting_weight = 0`, reduces strictly to `probs_dl`.
    At `lighting_weight = 1`, reduces strictly to `probs_hybrid`.
    At `lighting_weight = 0.5`, pixels follow pure certainty-weighted fusion
    `c_hy / (c_hy + c_dl)` where `c = 1 - H(p) / log(C)`.
    """
    p_dl = np.asarray(probs_dl, dtype=np.float64)
    p_hy = np.asarray(probs_hybrid, dtype=np.float64)
    if p_dl.shape != p_hy.shape or p_dl.ndim != 3:
        raise ValueError(f"Expected matching (C, H, W) probability maps, got {p_dl.shape} vs {p_hy.shape}")

    w_light = float(np.clip(lighting_weight, 0.0, 1.0))
    c_dl = (1.0 - _normalized_entropy(p_dl, axis=0)) if certainty_dl is None else np.asarray(certainty_dl, dtype=np.float64)
    c_hy = (1.0 - _normalized_entropy(p_hy, axis=0)) if certainty_hybrid is None else np.asarray(certainty_hybrid, dtype=np.float64)

    num_hy = w_light * (c_hy + eps)
    num_dl = (1.0 - w_light) * (c_dl + eps)
    alpha_hy = num_hy / (num_hy + num_dl)

    blended = (1.0 - alpha_hy)[None, :, :] * p_dl + alpha_hy[None, :, :] * p_hy
    # Renormalize defensively for exact probability sum = 1.
    denom = np.sum(blended, axis=0, keepdims=True)
    blended = np.divide(blended, denom, out=blended, where=denom > 0.0)
    return blended.astype(np.float32), alpha_hy.astype(np.float32)


class AdaptiveHybridPipeline:
    """Quality-gated adaptive router combining fast DL-Only and glare/shadow-resilient Hybrid pipelines.

    Routes clean frames strictly to `dl_only` (fast, highest precision), glare-heavy or shadowed
    frames strictly to `hybrid` (glare inpainting + L*-CLAHE + hybrid U-Net, highest defect recall),
    and performs smooth confidence-weighted probability blending in the threshold border zone.
    """

    def __init__(
        self,
        dl_pipeline: Any,
        hybrid_pipeline: Any,
        glare_thresh: float = 0.005,
        shadow_thresh: float = 0.15,
        border_margin: float = 0.20,
        cfg: dict[str, Any] | None = None,
        min_area_px: int | None = None,
        close_kernel_size: int | None = None,
    ) -> None:
        if not (0.0 <= float(border_margin) < 0.5):
            raise ValueError(f"border_margin must be in [0.0, 0.5), got {border_margin}")
        self.dl_pipeline = dl_pipeline
        self.hybrid_pipeline = hybrid_pipeline
        self.glare_thresh = float(glare_thresh)
        self.shadow_thresh = float(shadow_thresh)
        self.border_margin = float(border_margin)
        self.cfg = cfg if cfg is not None else getattr(hybrid_pipeline, "cfg", None)
        self.min_area_px = (
            int(min_area_px)
            if min_area_px is not None
            else int(getattr(hybrid_pipeline, "min_area_px", 0))
        )
        self.close_kernel_size = (
            int(close_kernel_size)
            if close_kernel_size is not None
            else int(getattr(hybrid_pipeline, "close_kernel_size", 0))
        )
        # Inspect whether hybrid_pipeline.predict accepts `apply_postprocess`.
        sig = inspect.signature(self.hybrid_pipeline.predict)
        self._hybrid_accepts_postproc = "apply_postprocess" in sig.parameters

    @classmethod
    def from_checkpoints(
        cls,
        dl_checkpoint_path: Path,
        hybrid_checkpoint_path: Path,
        cfg: dict[str, Any],
        glare_thresh: float = 0.005,
        shadow_thresh: float = 0.15,
        border_margin: float = 0.20,
        min_area_px: int = 16,
        close_kernel_size: int = 3,
        device: torch.device | None = None,
    ) -> AdaptiveHybridPipeline:
        """Convenience constructor loading both checkpoints onto the same device."""
        dl_pipe = DLOnlyPipeline(dl_checkpoint_path, cfg, device=device)
        hy_pipe = HybridCorrosionPipeline(
            hybrid_checkpoint_path,
            cfg,
            min_area_px=min_area_px,
            close_kernel_size=close_kernel_size,
            device=device,
        )
        return cls(
            dl_pipeline=dl_pipe,
            hybrid_pipeline=hy_pipe,
            glare_thresh=glare_thresh,
            shadow_thresh=shadow_thresh,
            border_margin=border_margin,
            cfg=cfg,
            min_area_px=min_area_px,
            close_kernel_size=close_kernel_size,
        )

    def _call_dl(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = self.dl_pipeline.predict(image_bgr)
        return out[0], out[1]

    def _call_hybrid(self, image_bgr: np.ndarray, apply_postprocess: bool) -> tuple[np.ndarray, np.ndarray]:
        if self._hybrid_accepts_postproc:
            out = self.hybrid_pipeline.predict(image_bgr, apply_postprocess=apply_postprocess)
        else:
            out = self.hybrid_pipeline.predict(image_bgr)
        return out[0], out[1]

    def predict(
        self,
        image_bgr: np.ndarray,
        apply_postprocess: bool = True,
    ) -> dict[str, Any]:
        """Predict segmentation mask & calibrated routing metadata for a single BGR image."""
        diag = compute_lighting_diagnostics(image_bgr, cfg=self.cfg)
        route, lighting_weight, severity = compute_adaptive_route(
            diag,
            glare_thresh=self.glare_thresh,
            shadow_thresh=self.shadow_thresh,
            border_margin=self.border_margin,
        )

        if route == "dl_only":
            mask, probs = self._call_dl(image_bgr)
            hybrid_weight = 0.0
        elif route == "hybrid":
            mask, probs = self._call_hybrid(image_bgr, apply_postprocess=apply_postprocess)
            hybrid_weight = 1.0
        else:
            _, probs_dl = self._call_dl(image_bgr)
            _, probs_hy = self._call_hybrid(image_bgr, apply_postprocess=False)
            probs, alpha_hy = blend_probabilities_confidence_weighted(
                probs_dl, probs_hy, lighting_weight=lighting_weight
            )
            raw_mask = np.argmax(probs, axis=0).astype(np.uint8)
            if apply_postprocess and (self.min_area_px > 0 or self.close_kernel_size > 0):
                mask = morphological_postprocess(
                    raw_mask,
                    min_area_px=self.min_area_px,
                    close_kernel_size=self.close_kernel_size,
                )
            else:
                mask = raw_mask
            hybrid_weight = float(np.mean(alpha_hy))

        return {
            "mask": mask.astype(np.uint8, copy=False),
            "probs": np.asarray(probs, dtype=np.float32),
            "route": route,
            "hybrid_weight": float(hybrid_weight),
            "lighting_weight": float(lighting_weight),
            "severity": float(severity),
            "diagnostics": diag,
        }


def calibrate_adaptive_gate_on_val(
    val_diagnostics: Sequence[dict[str, float]] | Sequence[np.ndarray],
    dl_probs_list: Sequence[np.ndarray | torch.Tensor],
    hybrid_probs_list: Sequence[np.ndarray | torch.Tensor],
    val_targets_list: Sequence[np.ndarray | torch.Tensor],
    glare_grid: Sequence[float] | None = None,
    shadow_grid: Sequence[float] | None = None,
    border_margin: float = 0.20,
    num_classes: int = 3,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    recall_weight: float = 0.25,
    apply_postprocess_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Grid-search `(glare_thresh, shadow_thresh)` strictly on the validation split.

    Maximizes `(1 - recall_weight) * mIoU + recall_weight * binary_corrosion_recall`,
    with a tie-breaker favoring more `dl_only` routing (lower latency).
    """
    n = len(val_diagnostics)
    if n == 0 or not (len(dl_probs_list) == len(hybrid_probs_list) == len(val_targets_list) == n):
        raise ValueError("All validation sequences must be non-empty and equal length.")
    if not (0.0 <= float(border_margin) < 0.5):
        raise ValueError(f"border_margin must be in [0.0, 0.5), got {border_margin}")
    if not (0.0 <= float(recall_weight) <= 1.0):
        raise ValueError(f"recall_weight must be in [0.0, 1.0], got {recall_weight}")

    diag_list: list[dict[str, float]] = [
        compute_lighting_diagnostics(item, cfg=cfg) if isinstance(item, np.ndarray) else dict(item)
        for item in val_diagnostics
    ]
    dl_probs = [_to_numpy(p, dtype=np.float64) for p in dl_probs_list]
    hy_probs = [_to_numpy(p, dtype=np.float64) for p in hybrid_probs_list]
    targets = [_to_numpy(t, dtype=np.uint8) for t in val_targets_list]

    # Precompute per-image confusion matrices for pure DL-only and pure Hybrid, plus certainties.
    cm_dl_per_img: list[np.ndarray] = []
    cm_hy_per_img: list[np.ndarray] = []
    cert_dl_list: list[np.ndarray] = []
    cert_hy_list: list[np.ndarray] = []

    for p_dl, p_hy, tgt in zip(dl_probs, hy_probs, targets):
        m_dl = np.argmax(p_dl, axis=0).astype(np.uint8)
        m_hy = np.argmax(p_hy, axis=0).astype(np.uint8)
        if apply_postprocess_fn is not None:
            m_hy = apply_postprocess_fn(m_hy)
        cm_dl_per_img.append(compute_confusion_matrix([m_dl], [tgt], num_classes=num_classes))
        cm_hy_per_img.append(compute_confusion_matrix([m_hy], [tgt], num_classes=num_classes))
        cert_dl_list.append(1.0 - _normalized_entropy(p_dl, axis=0))
        cert_hy_list.append(1.0 - _normalized_entropy(p_hy, axis=0))

    class_names_list = list(class_names)
    dl_only_metrics = metrics_from_confusion_matrix(np.sum(cm_dl_per_img, axis=0), class_names_list)
    hy_only_metrics = metrics_from_confusion_matrix(np.sum(cm_hy_per_img, axis=0), class_names_list)

    glare_vals = np.array([d["glare_fraction"] for d in diag_list], dtype=np.float64)
    shadow_vals = np.array([d["shadow_fraction"] for d in diag_list], dtype=np.float64)

    if glare_grid is None:
        pos_g = glare_vals[glare_vals > 0.0]
        quant_g = list(np.quantile(pos_g, [0.25, 0.50, 0.75, 0.90])) if pos_g.size > 0 else []
        candidates_g = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 2.0] + quant_g
        glare_candidates = sorted({round(float(v), 6) for v in candidates_g if v > 0.0})
    else:
        glare_candidates = [float(v) for v in glare_grid]

    if shadow_grid is None:
        pos_s = shadow_vals[shadow_vals > 0.0]
        quant_s = list(np.quantile(pos_s, [0.25, 0.50, 0.75, 0.90])) if pos_s.size > 0 else []
        candidates_s = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 2.0] + quant_s
        shadow_candidates = sorted({round(float(v), 6) for v in candidates_s if v > 0.0})
    else:
        shadow_candidates = [float(v) for v in shadow_grid]

    best_score = -1.0
    best_dl_frac = -1.0
    best_g = glare_candidates[0]
    best_s = shadow_candidates[0]
    best_metrics: dict[str, Any] = dl_only_metrics
    best_route_counts: dict[str, int] = {"dl_only": n, "hybrid": 0, "blend": 0}

    w_rec = float(recall_weight)
    w_miou = 1.0 - w_rec

    for g_th in glare_candidates:
        for s_th in shadow_candidates:
            cm_total = np.zeros((num_classes, num_classes), dtype=np.int64)
            counts = {"dl_only": 0, "hybrid": 0, "blend": 0}

            for i in range(n):
                route, w_light, _ = compute_adaptive_route(
                    diag_list[i],
                    glare_thresh=g_th,
                    shadow_thresh=s_th,
                    border_margin=border_margin,
                )
                counts[route] += 1
                if route == "dl_only":
                    cm_total += cm_dl_per_img[i]
                elif route == "hybrid":
                    cm_total += cm_hy_per_img[i]
                else:
                    blended, _ = blend_probabilities_confidence_weighted(
                        dl_probs[i],
                        hy_probs[i],
                        lighting_weight=w_light,
                        certainty_dl=cert_dl_list[i],
                        certainty_hybrid=cert_hy_list[i],
                    )
                    m_bl = np.argmax(blended, axis=0).astype(np.uint8)
                    if apply_postprocess_fn is not None:
                        m_bl = apply_postprocess_fn(m_bl)
                    cm_total += compute_confusion_matrix([m_bl], [targets[i]], num_classes=num_classes)

            metrics = metrics_from_confusion_matrix(cm_total, class_names_list)
            score = w_miou * float(metrics["miou"]) + w_rec * float(metrics["binary_corrosion"]["recall"])
            dl_frac = float(counts["dl_only"]) / float(n)

            if (score > best_score + 1e-9) or (abs(score - best_score) <= 1e-9 and dl_frac > best_dl_frac):
                best_score = score
                best_dl_frac = dl_frac
                best_g = float(g_th)
                best_s = float(s_th)
                best_metrics = metrics
                best_route_counts = counts

    return {
        "glare_thresh": best_g,
        "shadow_thresh": best_s,
        "border_margin": float(border_margin),
        "recall_weight": w_rec,
        "best_val_score": float(best_score),
        "best_val_miou": float(best_metrics["miou"]),
        "best_val_binary_recall": float(best_metrics["binary_corrosion"]["recall"]),
        "best_val_metrics": best_metrics,
        "route_counts": best_route_counts,
        "num_val_images": int(n),
        "dl_only_val_miou": float(dl_only_metrics["miou"]),
        "hybrid_val_miou": float(hy_only_metrics["miou"]),
    }


# ---------------------------------------------------------------------------
# 5. Statistical Rigor Engine
# ---------------------------------------------------------------------------


def bootstrap_metric_ci(
    values: Sequence[float] | np.ndarray,
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute non-parametric bootstrap mean, standard error, and percentile CI.

    Returns a dict containing `mean`, `std` (bootstrap SE of the mean), `sample_std`,
    `ci_low`, `ci_high`, `ci_level`, `n_samples`, and `n_resamples`.
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("values must be non-empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values must contain only finite numbers.")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not (0.0 < float(ci) < 1.0):
        raise ValueError(f"ci must be strictly in (0, 1), got {ci}")

    n = int(arr.size)
    obs_mean = float(np.mean(arr))
    sample_std = float(np.std(arr, ddof=1)) if n > 1 else 0.0

    if n == 1 or np.all(arr == arr[0]):
        return {
            "mean": obs_mean,
            "std": 0.0,
            "sample_std": 0.0,
            "ci_low": obs_mean,
            "ci_high": obs_mean,
            "ci_level": float(ci),
            "n_samples": n,
            "n_resamples": int(n_resamples),
        }

    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(n_resamples), dtype=np.float64)
    # Chunked resampling prevents excessive peak memory for very large n.
    chunk_size = max(1, min(int(n_resamples), 5_000_000 // max(1, n)))
    offset = 0
    while offset < n_resamples:
        cur = min(chunk_size, n_resamples - offset)
        idx = rng.integers(0, n, size=(cur, n))
        boot_means[offset : offset + cur] = np.mean(arr[idx], axis=1)
        offset += cur

    alpha = 1.0 - float(ci)
    ci_low, ci_high = np.percentile(boot_means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    boot_se = float(np.std(boot_means, ddof=1)) if n_resamples > 1 else 0.0

    return {
        "mean": obs_mean,
        "std": boot_se,
        "sample_std": sample_std,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "ci_level": float(ci),
        "n_samples": n,
        "n_resamples": int(n_resamples),
    }


def paired_wilcoxon_test(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    alternative: str = "two-sided",
    zero_method: str = "wilcox",
) -> dict[str, Any]:
    """Run paired Wilcoxon signed-rank test on `(scores_a, scores_b)` with zero-diff safety.

    Computes `mean_diff = mean(scores_a - scores_b)` and handles identical arrays gracefully
    (returning `statistic=0.0`, `p_value=1.0`, `significant_05=False`).
    """
    a = np.asarray(scores_a, dtype=np.float64).ravel()
    b = np.asarray(scores_b, dtype=np.float64).ravel()
    if a.size == 0 or a.shape != b.shape:
        raise ValueError(
            f"scores_a and scores_b must be non-empty and have matching shapes "
            f"(got {a.shape} and {b.shape})."
        )
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("scores_a and scores_b must contain only finite numbers.")

    diff = a - b
    mean_diff = float(np.mean(diff))
    median_diff = float(np.median(diff))
    nonzero_count = int(np.sum(np.abs(diff) > 1e-15))

    if nonzero_count == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "mean_diff": 0.0,
            "median_diff": 0.0,
            "n_pairs": int(a.size),
            "n_nonzero_diffs": 0,
            "significant_05": False,
        }

    res = wilcoxon(a, b, zero_method=zero_method, alternative=alternative)
    stat = float(res.statistic) if np.isfinite(res.statistic) else 0.0
    pval = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0

    return {
        "statistic": stat,
        "p_value": pval,
        "mean_diff": mean_diff,
        "median_diff": median_diff,
        "n_pairs": int(a.size),
        "n_nonzero_diffs": nonzero_count,
        "significant_05": bool(pval < 0.05),
    }


def paired_bootstrap_diff_ci(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired non-parametric bootstrap CI for mean difference `mean(scores_a - scores_b)`."""
    a = np.asarray(scores_a, dtype=np.float64).ravel()
    b = np.asarray(scores_b, dtype=np.float64).ravel()
    if a.size == 0 or a.shape != b.shape:
        raise ValueError(f"scores_a and scores_b must match and be non-empty (got {a.shape} vs {b.shape}).")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("scores_a and scores_b must contain only finite numbers.")

    diff = a - b
    obs_mean = float(np.mean(diff))
    obs_median = float(np.median(diff))
    n = int(diff.size)
    if n == 1 or np.all(diff == diff[0]):
        return {
            "mean_diff": obs_mean,
            "median_diff": obs_median,
            "ci_low": obs_mean,
            "ci_high": obs_mean,
            "ci_level": float(ci),
            "prob_a_gt_b": float(1.0 if obs_mean > 0 else (0.0 if obs_mean < 0 else 0.5)),
            "excludes_zero": bool(obs_mean != 0.0),
            "n_pairs": n,
            "n_resamples": int(n_resamples),
        }

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot_diffs = np.mean(diff[idx], axis=1)
    alpha = 1.0 - float(ci)
    lo, hi = np.percentile(boot_diffs, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "mean_diff": obs_mean,
        "median_diff": obs_median,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "ci_level": float(ci),
        "prob_a_gt_b": float(np.mean(boot_diffs > 0.0)),
        "excludes_zero": bool((lo > 0.0) or (hi < 0.0)),
        "n_pairs": n,
        "n_resamples": int(n_resamples),
    }


def holm_bonferroni_correct(
    p_values: dict[str, float],
    alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Apply Holm-Bonferroni step-down family-wise error correction to a mapping of p-values."""
    if not p_values:
        return {}
    items = sorted(((str(k), float(v)) for k, v in p_values.items()), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    for rank, (key, p_raw) in enumerate(items):
        adj = min(1.0, max(running_max, p_raw * float(m - rank)))
        running_max = adj
        out[key] = {
            "p_raw": p_raw,
            "p_holm": float(adj),
            "significant_holm": bool(adj < float(alpha)),
            "rank": rank + 1,
            "n_tests": m,
        }
    return out
