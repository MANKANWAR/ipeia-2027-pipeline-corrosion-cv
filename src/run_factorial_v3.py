"""Controlled 2x2 x 3-Seed Factorial Study on Leakage-Safe Grouped Split (v3.0).

Eliminates every major confound identified in critical peer review:
  1. Leakage-safe split: `data/splits/splits_v3_grouped.json` (312/64/64, 0 shared sessions).
  2. Decoupled 2x2 factorial on identical MiT-B1 SegFormer backbone (13.68-13.69M):
       - Cell A (`segformer_noaug`):  3-ch RGB,             phys_aug=False
       - Cell B (`segformer_physaug`): 3-ch RGB,            phys_aug=True   (CRITICAL CONTROL)
       - Cell C (`corrfusion_noaug`):  6-ch PhysicsGate,    phys_aug=False  (ISOLATES GATE)
       - Cell D (`corrfusion_physaug`): 6-ch PhysicsGate,   phys_aug=True   (TESTS INTERACTION)
  3. Multi-seed replication (`seeds = 42, 137, 2027`) on identical hardware (e.g. Colab T4 CUDA).
  4. Out-of-family (OOF) corruptions never seen during training:
       defocus_blur, jpeg_compression, wb_cast_cool, steam_haze, iso_noise
     plus in-family ASME Sec. V stress tests (glare, shadow, low_lux, combined)
     and external zero-shot Ostrava industrial plants (n=105, plus natural dark-tertile slice).
  5. Corrected statistics: seed-level mean +- SD, paired bootstrap 95% CIs of differences,
     paired Wilcoxon signed-rank tests with Holm-Bonferroni family-wise error correction.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.metrics import mean_absolute_error, r2_score

from src.evaluate_breakthrough import (
    GenericArchPipeline,
    binary_metrics_from_masks,
    evaluate_ut_agreement,
    per_image_miou_and_bin_dice,
)
from src.preprocess import compute_confusion_matrix, metrics_from_confusion_matrix
from src.quantify import quantify_corrosion_mask
from src.stress_test import (
    OOF_CORRUPTIONS,
    STRESS_CONDITIONS,
    compute_image_lighting_diagnostics,
    generate_stress_variant,
)
from src.train_models_v2 import train_architecture
from src.train_segmentation import select_device
from src.uncertainty import (
    compute_ece,
    fit_temperature_scaling,
    holm_bonferroni_correct,
    paired_bootstrap_diff_ci,
    paired_wilcoxon_test,
)


FACTORIAL_CELLS_BY_FAMILY: dict[str, tuple[dict[str, Any], ...]] = {
    "transformer": (
        {"cell": "segformer_noaug", "label": "SegFormer (3-Ch, No PhysAug)", "arch": "mit_b1_segformer", "gate": 0, "phys_aug": False},
        {"cell": "segformer_physaug", "label": "SegFormer (3-Ch, +PhysAug)", "arch": "mit_b1_segformer", "gate": 0, "phys_aug": True},
        {"cell": "corrfusion_noaug", "label": "CorrFusion-Former (6-Ch, No PhysAug)", "arch": "corrfusion_former", "gate": 1, "phys_aug": False},
        {"cell": "corrfusion_physaug", "label": "CorrFusion-Former (6-Ch, +PhysAug)", "arch": "corrfusion_former", "gate": 1, "phys_aug": True},
    ),
    "cnn": (
        {"cell": "resnet34_noaug", "label": "ResNet34 U-Net (3-Ch, No PhysAug)", "arch": "dl_only", "gate": 0, "phys_aug": False},
        {"cell": "resnet34_physaug", "label": "ResNet34 U-Net (3-Ch, +PhysAug)", "arch": "dl_only", "gate": 0, "phys_aug": True},
        {"cell": "corrfusion_net_noaug", "label": "CorrFusion-Net (6-Ch, No PhysAug)", "arch": "corrfusion_net", "gate": 1, "phys_aug": False},
        {"cell": "corrfusion_net_physaug", "label": "CorrFusion-Net (6-Ch, +PhysAug)", "arch": "corrfusion_net", "gate": 1, "phys_aug": True},
    ),
}
FACTORIAL_CELLS = FACTORIAL_CELLS_BY_FAMILY["transformer"]

DEFAULT_SEEDS: tuple[int, ...] = (42, 137, 2027)


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    return obj


def _evaluate_single_checkpoint(
    pipe: GenericArchPipeline,
    cfg: dict[str, Any],
    val_bgrs: list[np.ndarray],
    val_gts: list[np.ndarray],
    test_records: list[dict[str, Any]],
    test_bgrs: list[np.ndarray],
    test_gts: list[np.ndarray],
    gt_ut_flags: list[str],
    stressed_cache: dict[str, list[np.ndarray]],
    ostrava_bgrs: list[np.ndarray],
    ostrava_gts: list[np.ndarray],
    ostrava_dark_idx: list[int],
    ostrava_nom_idx: list[int],
    class_names: list[str],
) -> dict[str, Any]:
    # 1. Validation temperature scaling (strictly on grouped val split)
    val_logits = [pipe.predict_logits(b) for b in val_bgrs]
    temp = float(fit_temperature_scaling(val_logits, val_gts, seed=42))

    # 2. Clean grouped test (n=64) + ECE before/after
    clean_preds: list[np.ndarray] = []
    raw_probs: list[np.ndarray] = []
    cal_probs: list[np.ndarray] = []
    for b in test_bgrs:
        logits = pipe.predict_logits(b)
        pred = np.argmax(logits, axis=0).astype(np.uint8)
        clean_preds.append(pred)
        sh = logits - np.max(logits, axis=0, keepdims=True)
        ex = np.exp(sh)
        raw_probs.append(ex / np.sum(ex, axis=0, keepdims=True))
        sh_t = (logits / temp) - np.max(logits / temp, axis=0, keepdims=True)
        ex_t = np.exp(sh_t)
        cal_probs.append(ex_t / np.sum(ex_t, axis=0, keepdims=True))

    ece_before = float(compute_ece(raw_probs, test_gts, n_bins=15)["ece"])
    ece_after = float(compute_ece(cal_probs, test_gts, n_bins=15)["ece"])

    cm_clean = compute_confusion_matrix(clean_preds, test_gts, num_classes=3)
    m_clean = metrics_from_confusion_matrix(cm_clean, class_names)
    img_mious_clean, img_bdices_clean = per_image_miou_and_bin_dice(clean_preds, test_gts)

    gt_pct = [100.0 * float(np.mean(t > 0)) for t in test_gts]
    pr_pct = [100.0 * float(np.mean(p > 0)) for p in clean_preds]
    ut_proxy = evaluate_ut_agreement(clean_preds, gt_ut_flags, cfg)

    # 3. In-family ASME Sec. V stress tests (glare, shadow, low_lux, combined)
    in_family: dict[str, Any] = {}
    in_fam_per_img_sum = np.zeros(len(test_gts), dtype=np.float64)
    in_fam_conds = [c for c in STRESS_CONDITIONS if c != "clean"]
    for cond in in_fam_conds:
        preds = [pipe.predict(sb)[0] for sb in stressed_cache[cond]]
        cm = compute_confusion_matrix(preds, test_gts, num_classes=3)
        m = metrics_from_confusion_matrix(cm, class_names)
        im_m, _ = per_image_miou_and_bin_dice(preds, test_gts)
        in_fam_per_img_sum += np.asarray(im_m, dtype=np.float64)
        in_family[cond] = {
            "miou": round(float(m["miou"]), 4),
            "macro_dice": round(float(m["macro_dice"]), 4),
            "active_recall": round(float(m["per_class"]["Active Surface Corrosion"]["recall"]), 4),
            "per_image_miou": [round(float(x), 5) for x in im_m],
        }
    in_fam_mean_per_img = (in_fam_per_img_sum / float(len(in_fam_conds))).tolist()
    in_family["mean_miou"] = round(float(np.mean([in_family[c]["miou"] for c in in_fam_conds])), 4)

    # 4. Out-of-family (OOF) corruptions never seen during training
    oof: dict[str, Any] = {}
    oof_per_img_sum = np.zeros(len(test_gts), dtype=np.float64)
    for cond in OOF_CORRUPTIONS:
        preds = [pipe.predict(sb)[0] for sb in stressed_cache[cond]]
        cm = compute_confusion_matrix(preds, test_gts, num_classes=3)
        m = metrics_from_confusion_matrix(cm, class_names)
        im_m, _ = per_image_miou_and_bin_dice(preds, test_gts)
        oof_per_img_sum += np.asarray(im_m, dtype=np.float64)
        oof[cond] = {
            "miou": round(float(m["miou"]), 4),
            "macro_dice": round(float(m["macro_dice"]), 4),
            "active_recall": round(float(m["per_class"]["Active Surface Corrosion"]["recall"]), 4),
            "per_image_miou": [round(float(x), 5) for x in im_m],
        }
    oof_mean_per_img = (oof_per_img_sum / float(len(OOF_CORRUPTIONS))).tolist()
    oof["mean_miou"] = round(float(np.mean([oof[c]["miou"] for c in OOF_CORRUPTIONS])), 4)

    # 5. External Zero-Shot Ostrava (n=105) + natural dark-tertile stratification
    ostrava_out: dict[str, Any] = {}
    if ostrava_bgrs:
        o_preds_bin = [(pipe.predict(b)[0] > 0).astype(np.uint8) for b in ostrava_bgrs]
        bm_all = binary_metrics_from_masks(o_preds_bin, ostrava_gts)
        bm_dark = binary_metrics_from_masks([o_preds_bin[i] for i in ostrava_dark_idx], [ostrava_gts[i] for i in ostrava_dark_idx])
        bm_nom = binary_metrics_from_masks([o_preds_bin[i] for i in ostrava_nom_idx], [ostrava_gts[i] for i in ostrava_nom_idx])
        ostrava_out = {
            "binary_dice": round(float(bm_all["binary_dice"]), 4),
            "binary_iou": round(float(bm_all["binary_iou"]), 4),
            "precision": round(float(bm_all["precision"]), 4),
            "recall": round(float(bm_all["recall"]), 4),
            "pixel_accuracy": round(float(bm_all["pixel_accuracy"]), 4),
            "area_r2": round(float(bm_all["area_r2"]), 4),
            "area_mae_pct": round(float(bm_all["area_mae_pct"]), 2),
            "dark_tertile_dice": round(float(bm_dark["binary_dice"]), 4),
            "nominal_twothirds_dice": round(float(bm_nom["binary_dice"]), 4),
            "per_image_dices": [round(float(x), 5) for x in bm_all["per_image_dices"]],
        }

    return {
        "clean": {
            "miou": round(float(m_clean["miou"]), 4),
            "macro_dice": round(float(m_clean["macro_dice"]), 4),
            "pixel_accuracy": round(float(m_clean["pixel_accuracy"]), 4),
            "degrad_iou": round(float(m_clean["per_class"]["Coating Degradation"]["iou"]), 4),
            "active_iou": round(float(m_clean["per_class"]["Active Surface Corrosion"]["iou"]), 4),
            "active_recall": round(float(m_clean["per_class"]["Active Surface Corrosion"]["recall"]), 4),
            "area_r2": round(float(r2_score(gt_pct, pr_pct)), 4),
            "area_mae_pct": round(float(mean_absolute_error(gt_pct, pr_pct)), 2),
            "visual_triage_proxy_exact_pct": ut_proxy["ut_exact_pct"],
            "visual_triage_proxy_non_undercall_pct": ut_proxy["ut_non_undercall_pct"],
            "per_image_miou": [round(float(x), 5) for x in img_mious_clean],
            "per_image_bin_dice": [round(float(x), 5) for x in img_bdices_clean],
        },
        "calibration": {
            "temperature": round(temp, 4),
            "ece_before": round(ece_before, 5),
            "ece_after": round(ece_after, 5),
            "ece_reduction_pct": round(100.0 * (ece_before - ece_after) / max(1e-8, ece_before), 2),
        },
        "in_family_stress": in_family,
        "in_family_mean_per_img_miou": [round(float(x), 5) for x in in_fam_mean_per_img],
        "oof_corruptions": oof,
        "oof_mean_per_img_miou": [round(float(x), 5) for x in oof_mean_per_img],
        "ostrava_zero_shot": ostrava_out,
    }


def _aggregate_factorial(
    run_results: dict[str, dict[str, Any]],
    seeds: tuple[int, ...],
    cells: tuple[dict[str, Any], ...] = FACTORIAL_CELLS,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Aggregate seed-level mean +- SD, 2x2 main/interaction effects, and Holm-corrected paired tests."""
    cell_summary: dict[str, Any] = {}
    cell_seed_avg_per_img: dict[str, dict[str, np.ndarray]] = {}

    def _mean_sd(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 4),
            "sd": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 4),
            "values": [round(float(v), 4) for v in arr],
        }

    for spec in cells:
        cname = spec["cell"]
        runs = [run_results[f"{cname}_s{s}"] for s in seeds if f"{cname}_s{s}" in run_results]
        if not runs:
            continue
        cell_summary[cname] = {
            "label": spec["label"],
            "arch": spec["arch"],
            "gate": spec["gate"],
            "phys_aug": spec["phys_aug"],
            "n_seeds": len(runs),
            "val_miou": _mean_sd([r["best_val_miou"] for r in runs]),
            "clean_miou": _mean_sd([r["clean"]["miou"] for r in runs]),
            "clean_macro_dice": _mean_sd([r["clean"]["macro_dice"] for r in runs]),
            "clean_active_iou": _mean_sd([r["clean"]["active_iou"] for r in runs]),
            "clean_active_recall": _mean_sd([r["clean"]["active_recall"] for r in runs]),
            "clean_area_r2": _mean_sd([r["clean"]["area_r2"] for r in runs]),
            "clean_area_mae": _mean_sd([r["clean"]["area_mae_pct"] for r in runs]),
            "triage_proxy_exact_pct": _mean_sd([r["clean"]["visual_triage_proxy_exact_pct"] for r in runs]),
            "triage_proxy_non_undercall_pct": _mean_sd([r["clean"]["visual_triage_proxy_non_undercall_pct"] for r in runs]),
            "ece_before": _mean_sd([r["calibration"]["ece_before"] for r in runs]),
            "ece_after": _mean_sd([r["calibration"]["ece_after"] for r in runs]),
            "in_fam_mean_miou": _mean_sd([r["in_family_stress"]["mean_miou"] for r in runs]),
            "glare_miou": _mean_sd([r["in_family_stress"]["glare"]["miou"] for r in runs]),
            "shadow_miou": _mean_sd([r["in_family_stress"]["shadow"]["miou"] for r in runs]),
            "low_lux_miou": _mean_sd([r["in_family_stress"]["low_lux"]["miou"] for r in runs]),
            "combined_miou": _mean_sd([r["in_family_stress"]["combined"]["miou"] for r in runs]),
            "combined_active_recall": _mean_sd([r["in_family_stress"]["combined"]["active_recall"] for r in runs]),
            "oof_mean_miou": _mean_sd([r["oof_corruptions"]["mean_miou"] for r in runs]),
            "oof_defocus_miou": _mean_sd([r["oof_corruptions"]["defocus_blur"]["miou"] for r in runs]),
            "oof_jpeg_miou": _mean_sd([r["oof_corruptions"]["jpeg_compression"]["miou"] for r in runs]),
            "oof_wb_cool_miou": _mean_sd([r["oof_corruptions"]["wb_cast_cool"]["miou"] for r in runs]),
            "oof_haze_miou": _mean_sd([r["oof_corruptions"]["steam_haze"]["miou"] for r in runs]),
            "oof_noise_miou": _mean_sd([r["oof_corruptions"]["iso_noise"]["miou"] for r in runs]),
        }
        if runs[0]["ostrava_zero_shot"]:
            cell_summary[cname]["ostrava_bin_dice"] = _mean_sd([r["ostrava_zero_shot"]["binary_dice"] for r in runs])
            cell_summary[cname]["ostrava_bin_iou"] = _mean_sd([r["ostrava_zero_shot"]["binary_iou"] for r in runs])
            cell_summary[cname]["ostrava_area_r2"] = _mean_sd([r["ostrava_zero_shot"]["area_r2"] for r in runs])
            cell_summary[cname]["ostrava_dark_dice"] = _mean_sd([r["ostrava_zero_shot"]["dark_tertile_dice"] for r in runs])
            cell_summary[cname]["ostrava_nom_dice"] = _mean_sd([r["ostrava_zero_shot"]["nominal_twothirds_dice"] for r in runs])

        # Seed-averaged per-image vectors for rigorous paired tests (one score per independent image!)
        cell_seed_avg_per_img[cname] = {
            "clean_miou": np.mean([r["clean"]["per_image_miou"] for r in runs], axis=0),
            "in_family_miou": np.mean([r["in_family_mean_per_img_miou"] for r in runs], axis=0),
            "combined_miou": np.mean([r["in_family_stress"]["combined"]["per_image_miou"] for r in runs], axis=0),
            "oof_miou": np.mean([r["oof_mean_per_img_miou"] for r in runs], axis=0),
        }
        if runs[0]["ostrava_zero_shot"]:
            cell_seed_avg_per_img[cname]["ostrava_dice"] = np.mean(
                [r["ostrava_zero_shot"]["per_image_dices"] for r in runs], axis=0
            )

    # 2x2 Factorial Main Effects & Interaction Decomposition
    c_noaug = cells[0]["cell"]
    c_physaug = cells[1]["cell"]
    c_gate_noaug = cells[2]["cell"]
    c_gate_physaug = cells[3]["cell"]
    effects: dict[str, Any] = {}
    if all(k in cell_summary for k in (c_noaug, c_physaug, c_gate_noaug, c_gate_physaug)):
        for metric in (
            "clean_miou",
            "in_fam_mean_miou",
            "combined_miou",
            "oof_mean_miou",
            "ostrava_bin_dice",
            "ostrava_dark_dice",
        ):
            if metric not in cell_summary[c_noaug]:
                continue
            a = cell_summary[c_noaug][metric]["mean"]
            b = cell_summary[c_physaug][metric]["mean"]
            c = cell_summary[c_gate_noaug][metric]["mean"]
            d = cell_summary[c_gate_physaug][metric]["mean"]
            effects[metric] = {
                "gate_main_effect": round(0.5 * ((c - a) + (d - b)), 4),
                "phys_aug_main_effect": round(0.5 * ((b - a) + (d - c)), 4),
                "interaction_gate_x_aug": round((d - c) - (b - a), 4),
                "gate_given_noaug": round(c - a, 4),
                "gate_given_physaug": round(d - b, 4),
                "aug_given_3ch": round(b - a, 4),
                "aug_given_gate": round(d - c, 4),
            }

    # Planned pairwise comparisons + Holm-Bonferroni correction across the family of tests
    contrasts = [
        ("gate_only_vs_base", c_gate_noaug, c_noaug),
        ("aug_only_vs_base", c_physaug, c_noaug),
        ("gate_plus_aug_vs_aug_only", c_gate_physaug, c_physaug),
        ("gate_plus_aug_vs_gate_only", c_gate_physaug, c_gate_noaug),
        ("gate_plus_aug_vs_base", c_gate_physaug, c_noaug),
    ]
    paired_stats: dict[str, Any] = {}
    metrics_to_test = [m for m in ("clean_miou", "in_family_miou", "combined_miou", "oof_miou", "ostrava_dice") if m in next(iter(cell_seed_avg_per_img.values()))]
    for metric in metrics_to_test:
        p_map: dict[str, float] = {}
        raw_entries: dict[str, Any] = {}
        for tag, ca, cb in contrasts:
            if ca not in cell_seed_avg_per_img or cb not in cell_seed_avg_per_img:
                continue
            va = cell_seed_avg_per_img[ca][metric]
            vb = cell_seed_avg_per_img[cb][metric]
            w = paired_wilcoxon_test(va, vb)
            bci = paired_bootstrap_diff_ci(va, vb, n_resamples=2000, ci=0.95, seed=42)
            raw_entries[tag] = {
                "model_a": ca,
                "model_b": cb,
                "wilcoxon": w,
                "bootstrap_diff_ci": bci,
            }
            p_map[tag] = float(w["p_value"])
        holm = holm_bonferroni_correct(p_map, alpha=0.05)
        for tag, entry in raw_entries.items():
            entry["holm"] = holm[tag]
        paired_stats[metric] = raw_entries

    return cell_summary, effects, paired_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 2x2 x 3-seed controlled factorial v3.0.")
    parser.add_argument("--family", choices=["transformer", "cnn"], default="transformer")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--splits-path", type=Path, default=Path("data/splits/splits_v3_grouped.json"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    cells = FACTORIAL_CELLS_BY_FAMILY[args.family]
    out_dir = args.out_dir or (Path("outputs/factorial_v3") if args.family == "transformer" else Path("outputs/factorial_v3_cnn"))

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    class_names = [cfg["classes"][i]["name"] for i in range(3)]
    ckpt_dir = out_dir / "checkpoints"
    hist_dir = out_dir / "histories"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    hist_dir.mkdir(parents=True, exist_ok=True)

    seeds = tuple(int(s) for s in args.seeds)
    t_all = time.perf_counter()

    # Phase 1: Train all 4 x len(seeds) runs (skipping completed checkpoints cleanly)
    if not args.eval_only:
        for spec in cells:
            for seed in seeds:
                run_name = f"{spec['cell']}_s{seed}"
                ckpt_path = ckpt_dir / f"{run_name}.pt"
                hist_path = hist_dir / f"train_history_{run_name}.json"
                if ckpt_path.exists() and hist_path.exists():
                    print(f"[skip-existing] {run_name} -> {ckpt_path}", flush=True)
                    continue
                train_architecture(
                    cfg=cfg,
                    arch=spec["arch"],
                    max_epochs=args.epochs,
                    patience=args.patience,
                    batch_size_override=args.batch_size,
                    phys_aug=spec["phys_aug"],
                    splits_path=args.splits_path,
                    seed_override=seed,
                    run_name=run_name,
                    ckpt_dir=ckpt_dir,
                    hist_dir=hist_dir,
                    use_amp=args.amp,
                    num_workers=args.num_workers,
                )

    # Phase 2: Preload grouped val/test, all stress/OOF variants, and Ostrava external set
    print("\n[eval-v3] Loading grouped val/test + stress + OOF + Ostrava datasets...", flush=True)
    splits = json.loads(args.splits_path.read_text(encoding="utf-8"))
    val_records = splits["splits"]["val"]
    test_records = splits["splits"]["test"]
    val_bgrs = [cv2.imread(r["image"], cv2.IMREAD_COLOR) for r in val_records]
    val_gts = [np.array(Image.open(r["mask"]), dtype=np.uint8) for r in val_records]
    test_bgrs = [cv2.imread(r["image"], cv2.IMREAD_COLOR) for r in test_records]
    test_gts = [np.array(Image.open(r["mask"]), dtype=np.uint8) for r in test_records]
    gt_ut_flags = [quantify_corrosion_mask(gt, cfg)["ut_priority_flag"] for gt in test_gts]

    stressed_cache: dict[str, list[np.ndarray]] = {}
    for cond in [c for c in STRESS_CONDITIONS if c != "clean"] + list(OOF_CORRUPTIONS):
        stressed_cache[cond] = [
            generate_stress_variant(b, cond, r["id"]) for b, r in zip(test_bgrs, test_records)
        ]

    ostrava_bgrs: list[np.ndarray] = []
    ostrava_gts: list[np.ndarray] = []
    ostrava_dark_idx: list[int] = []
    ostrava_nom_idx: list[int] = []
    om_path = Path("data/external_ostrava/manifest.json")
    if om_path.exists():
        om = json.loads(om_path.read_text(encoding="utf-8"))
        ostrava_bgrs = [cv2.imread(s["image"], cv2.IMREAD_COLOR) for s in om["samples"]]
        ostrava_gts = [np.array(Image.open(s["mask"]), dtype=np.uint8) for s in om["samples"]]
        lightness = np.array([compute_image_lighting_diagnostics(b)["mean_lightness"] for b in ostrava_bgrs])
        q33 = float(np.percentile(lightness, 33.33))
        ostrava_dark_idx = [i for i, l in enumerate(lightness) if l <= q33]
        ostrava_nom_idx = [i for i, l in enumerate(lightness) if l > q33]
        print(
            f"  [ostrava] n={len(ostrava_bgrs)} | natural dark tertile (L*<={q33:.1f}): n={len(ostrava_dark_idx)}, "
            f"nominal two-thirds: n={len(ostrava_nom_idx)}",
            flush=True,
        )

    device = select_device()
    run_results: dict[str, dict[str, Any]] = {}
    for spec in cells:
        for seed in seeds:
            run_name = f"{spec['cell']}_s{seed}"
            ckpt_path = ckpt_dir / f"{run_name}.pt"
            if not ckpt_path.exists():
                print(f"  [missing] {ckpt_path}", flush=True)
                continue
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            pipe = GenericArchPipeline(spec["arch"], ckpt_path, cfg, device=device)
            ev = _evaluate_single_checkpoint(
                pipe=pipe,
                cfg=cfg,
                val_bgrs=val_bgrs,
                val_gts=val_gts,
                test_records=test_records,
                test_bgrs=test_bgrs,
                test_gts=test_gts,
                gt_ut_flags=gt_ut_flags,
                stressed_cache=stressed_cache,
                ostrava_bgrs=ostrava_bgrs,
                ostrava_gts=ostrava_gts,
                ostrava_dark_idx=ostrava_dark_idx,
                ostrava_nom_idx=ostrava_nom_idx,
                class_names=class_names,
            )
            ev["run_name"] = run_name
            ev["cell"] = spec["cell"]
            ev["arch"] = spec["arch"]
            ev["gate"] = spec["gate"]
            ev["phys_aug"] = spec["phys_aug"]
            ev["seed"] = seed
            ev["best_epoch"] = int(ck.get("best_epoch", 0))
            ev["best_val_miou"] = round(float(ck.get("best_val_miou", 0.0)), 4)
            run_results[run_name] = ev
            o_str = f" | Ostrava={ev['ostrava_zero_shot']['binary_dice']:.4f}" if ev["ostrava_zero_shot"] else ""
            print(
                f"  [eval] {run_name:24s} | val={ev['best_val_miou']:.4f} | clean={ev['clean']['miou']:.4f} | "
                f"inFam={ev['in_family_stress']['mean_miou']:.4f} (comb={ev['in_family_stress']['combined']['miou']:.4f}) | "
                f"OOF={ev['oof_corruptions']['mean_miou']:.4f}{o_str}",
                flush=True,
            )

    cell_summary, effects, paired_stats = _aggregate_factorial(run_results, seeds, cells=cells)

    payload = _clean_json({
        "protocol": f"v3_controlled_2x2_x_3seed_factorial_{args.family}",
        "family": args.family,
        "splits_path": str(args.splits_path),
        "split_counts": splits.get("split_counts", {}),
        "device": str(device),
        "seeds": list(seeds),
        "epochs": args.epochs,
        "amp": bool(args.amp),
        "total_sec": round(time.perf_counter() - t_all, 1),
        "cell_summary": cell_summary,
        "factorial_effects": effects,
        "paired_statistics_holm": paired_stats,
        "runs": run_results,
    })

    json_path = out_dir / "factorial_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write compact CSV 1: Seed-level mean +- SD summary
    csv_summary = out_dir / "factorial_summary.csv"
    with csv_summary.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "Cell", "Gate", "PhysAug", "Val_mIoU", "Clean_mIoU", "Clean_ActIoU",
            "TriageProxy_Safe_Pct", "ECE_After", "InFam_Mean_mIoU", "Glare_mIoU",
            "Shadow_mIoU", "Combined_mIoU", "OOF_Mean_mIoU", "Ostrava_BinDice",
            "Ostrava_Dark_Dice", "Ostrava_R2",
        ])
        for spec in cells:
            c = cell_summary.get(spec["cell"])
            if not c:
                continue
            fmt = lambda k: f"{c[k]['mean']:.4f} +- {c[k]['sd']:.4f}" if k in c else "N/A"
            fmt_p = lambda k: f"{c[k]['mean']:.2f} +- {c[k]['sd']:.2f}" if k in c else "N/A"
            w.writerow([
                spec["label"], c["gate"], c["phys_aug"],
                fmt("val_miou"), fmt("clean_miou"), fmt("clean_active_iou"),
                fmt_p("triage_proxy_non_undercall_pct"), fmt("ece_after"),
                fmt("in_fam_mean_miou"), fmt("glare_miou"), fmt("shadow_miou"),
                fmt("combined_miou"), fmt("oof_mean_miou"),
                fmt("ostrava_bin_dice"), fmt("ostrava_dark_dice"), fmt("ostrava_area_r2"),
            ])

    # Write compact CSV 2: Planned paired contrasts + Holm-Bonferroni + 95% Diff CI
    csv_stats = out_dir / "factorial_paired_stats.csv"
    with csv_stats.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Metric", "Contrast", "Model_A", "Model_B", "Mean_Diff", "Diff_95CI", "p_raw", "p_holm", "Sig_Holm_05"])
        for metric, entries in paired_stats.items():
            for tag, e in entries.items():
                ci = e["bootstrap_diff_ci"]
                h = e["holm"]
                w.writerow([
                    metric, tag, e["model_a"], e["model_b"],
                    f"{ci['mean_diff']:+.4f}",
                    f"[{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}]",
                    f"{h['p_raw']:.4g}", f"{h['p_holm']:.4g}", h["significant_holm"],
                ])

    print(f"\n[DONE] Factorial v3.0 complete in {payload['total_sec']}s -> {json_path}", flush=True)
    print("\n=== 2x2 FACTORIAL MAIN EFFECTS & INTERACTION ===")
    print(json.dumps(effects, indent=2))


if __name__ == "__main__":
    main()
