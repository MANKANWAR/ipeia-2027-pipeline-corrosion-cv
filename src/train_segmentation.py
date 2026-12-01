"""Train ResNet34 U-Net for 3-class corrosion semantic segmentation.

Supports two reproducible modes:
  - dl_only: trained directly on raw RGB images (data/processed/images/)
  - hybrid:  trained on OpenCV glare-suppressed + L*-CLAHE images (data/processed/preprocessed/)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import yaml

from src.preprocess import compute_confusion_matrix, metrics_from_confusion_matrix


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def select_device() -> torch.device:
    """Choose best available compute device (MPS -> CUDA -> CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def normalize_rgb(img_rgb: np.ndarray) -> torch.Tensor:
    """Convert uint8 RGB (H, W, 3) to normalized CHW float32 tensor."""
    x = img_rgb.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    x = np.transpose(x, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))


def augment_pair(
    img_rgb: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply fast deterministic-seed geometric and mild photometric augmentations."""
    if rng.random() < 0.5:
        img_rgb = np.fliplr(img_rgb)
        mask = np.fliplr(mask)
    if rng.random() < 0.5:
        img_rgb = np.flipud(img_rgb)
        mask = np.flipud(mask)
    if rng.random() < 0.5:
        k = int(rng.integers(1, 4))
        img_rgb = np.rot90(img_rgb, k)
        mask = np.rot90(mask, k)

    if rng.random() < 0.5:
        h, w = img_rgb.shape[:2]
        angle = float(rng.uniform(-15.0, 15.0))
        scale = float(rng.uniform(0.90, 1.10))
        tx = float(rng.uniform(-0.05 * w, 0.05 * w))
        ty = float(rng.uniform(-0.05 * h, 0.05 * h))
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        img_rgb = cv2.warpAffine(
            img_rgb, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        mask = cv2.warpAffine(
            mask, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101
        )

    if rng.random() < 0.5:
        alpha = float(rng.uniform(0.88, 1.12))  # mild contrast
        beta = float(rng.uniform(-16.0, 16.0))  # mild brightness
        img_rgb = np.clip(img_rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(img_rgb), np.ascontiguousarray(mask)


class CorrosionSegDataset(Dataset):
    """RAM-cached semantic segmentation dataset for fast reproducible epochs."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        image_key: str,
        train: bool = False,
        seed: int = 42,
    ) -> None:
        self.train = train
        self.rng = np.random.default_rng(seed)
        self.images: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []
        self.ids: list[str] = []

        for rec in records:
            bgr = cv2.imread(rec[image_key], cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Could not read image: {rec[image_key]}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            msk = np.array(Image.open(rec["mask"]), dtype=np.uint8)
            self.images.append(rgb)
            self.masks.append(msk)
            self.ids.append(rec["id"])

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx]
        msk = self.masks[idx]
        if self.train:
            img, msk = augment_pair(img, msk, self.rng)
        return normalize_rgb(img), torch.from_numpy(msk.astype(np.int64))


class CombinedCEDiceLoss(nn.Module):
    """Weighted Cross-Entropy + Multi-Class Soft Dice Loss (float32 MPS-safe)."""

    def __init__(self, class_weights: list[float], smooth: float = 1.0) -> None:
        super().__init__()
        self.register_buffer("ce_weights", torch.tensor(class_weights, dtype=torch.float32))
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        ce = F.cross_entropy(logits_f, targets, weight=self.ce_weights)

        probs = torch.softmax(logits_f, dim=1)
        num_classes = probs.shape[1]
        targets_oh = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_oh, dim=dims)
        cardinality = torch.sum(probs + targets_oh, dim=dims)
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1.0 - torch.mean(dice_per_class)
        return 0.5 * ce + 0.5 * dice_loss


def build_model(cfg: dict[str, Any], encoder_weights: str | None = "imagenet") -> nn.Module:
    """Instantiate ResNet34 U-Net for 3-class corrosion segmentation."""
    dl_cfg = cfg["deep_learning"]
    return smp.Unet(
        encoder_name=str(dl_cfg["encoder_name"]),
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=3,
    )


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: list[str],
) -> tuple[float, dict[str, Any]]:
    """Run validation pass and return mean loss + confusion-matrix metrics."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += float(loss.item())
        n_batches += 1

        pred_np = torch.argmax(logits, dim=1).cpu().numpy().astype(np.uint8)
        tgt_np = y.cpu().numpy().astype(np.uint8)
        for p, t in zip(pred_np, tgt_np):
            preds.append(p)
            targets.append(t)

    cm = compute_confusion_matrix(preds, targets, num_classes=3)
    metrics = metrics_from_confusion_matrix(cm, class_names)
    return total_loss / max(1, n_batches), metrics


def train_mode(cfg: dict[str, Any], mode: str) -> dict[str, Any]:
    """Train and checkpoint ResNet34 U-Net for a single mode (dl_only or hybrid)."""
    if mode not in ("dl_only", "hybrid"):
        raise ValueError(f"Unsupported mode: {mode}")

    seed = int(cfg["seed"])
    set_seed(seed)
    device = select_device()
    image_key = "image" if mode == "dl_only" else "preprocessed"
    class_names = [cfg["classes"][i]["name"] for i in range(3)]

    splits = json.loads(Path(cfg["dataset"]["splits_path"]).read_text(encoding="utf-8"))
    train_ds = CorrosionSegDataset(splits["splits"]["train"], image_key=image_key, train=True, seed=seed)
    val_ds = CorrosionSegDataset(splits["splits"]["val"], image_key=image_key, train=False, seed=seed)

    dl_cfg = cfg["deep_learning"]
    batch_size = int(dl_cfg["batch_size"])
    max_epochs = min(35, int(dl_cfg["max_epochs"]))
    patience = int(dl_cfg["early_stopping_patience"])
    lr = float(dl_cfg["learning_rate"])
    weight_decay = float(dl_cfg["weight_decay"])

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model(cfg, encoder_weights=str(dl_cfg["encoder_weights"])).to(device)
    criterion = CombinedCEDiceLoss(class_weights=[0.70, 1.25, 1.35]).to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": lr * 0.3},
            {"params": model.decoder.parameters(), "lr": lr},
            {"params": model.segmentation_head.parameters(), "lr": lr},
        ],
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    ckpt_path = Path(f"outputs/checkpoints/unet_resnet34_{mode}.pt")
    hist_path = Path(f"outputs/tables/train_history_{mode}.json")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[train] mode={mode} | image_key={image_key} | device={device} | "
        f"train={len(train_ds)} | val={len(val_ds)} | max_epochs={max_epochs}"
    )

    best_val_miou = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        n_train_batches = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            train_loss_sum += float(loss.item())
            n_train_batches += 1

        scheduler.step()
        train_loss = train_loss_sum / max(1, n_train_batches)
        val_loss, val_metrics = evaluate_loader(model, val_loader, criterion, device, class_names)
        val_miou = float(val_metrics["miou"])
        val_dice = float(val_metrics["macro_dice"])
        val_bin_iou = float(val_metrics["binary_corrosion"]["iou"])
        ep_sec = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_miou": round(val_miou, 5),
            "val_macro_dice": round(val_dice, 5),
            "val_binary_iou": round(val_bin_iou, 5),
            "epoch_sec": round(ep_sec, 2),
        }
        history.append(row)
        print(
            f"  Epoch {epoch:02d}/{max_epochs} | tr_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_mIoU={val_miou:.4f} | "
            f"val_Dice={val_dice:.4f} | val_BinIoU={val_bin_iou:.4f} ({ep_sec:.1f}s)"
        )

        if val_miou > best_val_miou + 1e-4:
            best_val_miou = val_miou
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "mode": mode,
                    "best_epoch": best_epoch,
                    "best_val_miou": best_val_miou,
                    "best_val_metrics": val_metrics,
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[early-stop] No val mIoU improvement for {patience} epochs (best={best_val_miou:.4f} @ epoch {best_epoch}).")
                break

    total_sec = time.perf_counter() - t_start
    summary = {
        "mode": mode,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_miou": round(best_val_miou, 6),
        "total_train_sec": round(total_sec, 2),
        "history": history,
    }
    hist_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] mode={mode} | best_val_mIoU={best_val_miou:.4f} @ epoch {best_epoch} | total={total_sec:.1f}s | saved={ckpt_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResNet34 U-Net for corrosion segmentation.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--mode", choices=["dl_only", "hybrid"], required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train_mode(cfg, args.mode)


if __name__ == "__main__":
    main()
