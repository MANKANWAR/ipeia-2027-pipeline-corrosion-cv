"""Multi-architecture training suite + Physics-Informed CorrFusion-Net (IPEIA 2027 Breakthrough).

Supports reproducible training on the exact 308/66/66 split (seed=42) for:
  - mobilenetv2_unet      : Ultra-lightweight MobileNetV2 U-Net (~6.6M params)
  - mit_b1_segformer      : Vision Transformer SegFormer MiT-B1 (~13.7M params)
  - resnet34_deeplabv3plus: Multi-scale ASPP DeepLabV3+ ResNet34 (~22.4M params)
  - corrfusion_net        : Physics-Informed 6-Channel Illumination-Invariant
                            Residual-Gated ResNet34 U-Net taking
                            [R, G, B, L*_CLAHE, a*_CIELAB, b*_CIELAB]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
from PIL import Image
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import yaml

from src.preprocess import (
    apply_clahe_lab,
    compute_confusion_matrix,
    metrics_from_confusion_matrix,
    suppress_specular_glare,
)
from src.train_segmentation import (
    CombinedCEDiceLoss,
    IMAGENET_MEAN,
    IMAGENET_STD,
    augment_pair,
    normalize_rgb,
    select_device,
    set_seed,
)


def extract_physics_channels_from_rgb(img_rgb: np.ndarray, cfg: dict[str, Any] | None = None) -> np.ndarray:
    """Compute 3 illumination-invariant physics channels [L*_CLAHE, a*, b*] from uint8 RGB.

    Returns float32 array of shape (H, W, 3):
      - ch0: glare-suppressed CIELAB L* after CLAHE, scaled to [-1, 1]
      - ch1: glare-suppressed CIELAB a* (green-red iron-oxide axis), centered at 128
      - ch2: glare-suppressed CIELAB b* (blue-yellow rust axis), centered at 128
    """
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    if cfg is not None:
        gcfg = cfg["preprocessing"]["glare"]
        ccfg = cfg["preprocessing"]["clahe"]
        deglared = suppress_specular_glare(
            bgr,
            v_min=int(gcfg["v_min"]),
            s_max=int(gcfg["s_max"]),
            inpaint_radius=int(gcfg["inpaint_radius"]),
            max_region_fraction=float(gcfg.get("max_region_fraction", 0.12)),
        )
        clip_limit = float(ccfg["clip_limit"])
        tile_grid = tuple(int(x) for x in ccfg["tile_grid_size"])
    else:
        deglared = suppress_specular_glare(bgr)
        clip_limit = 2.0
        tile_grid = (8, 8)

    lab = cv2.cvtColor(deglared, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_eq = clahe.apply(l_ch)

    l_norm = (l_eq.astype(np.float32) / 255.0 - 0.5) / 0.5
    a_norm = (a_ch.astype(np.float32) - 128.0) / 64.0
    b_norm = (b_ch.astype(np.float32) - 128.0) / 64.0
    return np.stack([l_norm, a_norm, b_norm], axis=-1).astype(np.float32)


def build_physics_6ch_tensor(
    img_rgb: np.ndarray,
    phys_3ch: np.ndarray | None = None,
    cfg: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Build 6-channel float32 tensor [R_norm, G_norm, B_norm, L*_CLAHE, a*, b*]."""
    rgb_t = normalize_rgb(img_rgb)
    if phys_3ch is None:
        phys_3ch = extract_physics_channels_from_rgb(img_rgb, cfg)
    phys_t = torch.from_numpy(np.ascontiguousarray(np.transpose(phys_3ch, (2, 0, 1)), dtype=np.float32))
    return torch.cat([rgb_t, phys_t], dim=0)


class PhysicsChannelGate(nn.Module):
    """Spatially adaptive residual gate fusing 6-channel RGB + CIELAB physics cues into 3-ch backbone input.

    Zero-initialized output convolution guarantees exact identity preservation of
    ImageNet-pretrained RGB features at epoch 0 while allowing pixel-wise injection
    of shadow-recovered L*_CLAHE and iron-oxide (a*, b*) chromaticity cues.
    """

    def __init__(self, hidden_channels: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(6, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True),
        )
        # Squeeze-and-Excitation channel attention
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_channels, max(8, hidden_channels // 2), kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(8, hidden_channels // 2), hidden_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        # Pixel-wise spatial attention gate conditioned on lighting/chromaticity
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Conv2d(hidden_channels, 3, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x6: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rgb = x6[:, :3]
        feat = self.net(x6)
        feat = feat * self.se(feat)
        gate = self.spatial_gate(feat)
        residual = self.out_proj(feat) * gate
        return rgb + residual, gate


class CorrFusionNet(nn.Module):
    """Physics-Informed 6-Channel Illumination-Invariant Residual-Gated Segmentation Network."""

    def __init__(self, encoder_name: str = "resnet34", encoder_weights: str | None = "imagenet") -> None:
        super().__init__()
        self.physics_gate = PhysicsChannelGate(hidden_channels=24)
        self.backbone = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=3,
        )
        self.last_gate_map: torch.Tensor | None = None

    def forward(self, x6: torch.Tensor) -> torch.Tensor:
        fused_rgb, gate = self.physics_gate(x6)
        self.last_gate_map = gate.detach()
        return self.backbone(fused_rgb)


class CorrFusionFormer(nn.Module):
    """Physics-Informed 6-Channel Residual-Gated Vision Transformer (PhysicsChannelGate + SegFormer MiT-B1).

    Unites local illumination-invariant glare/shadow rescue (PhysicsChannelGate)
    with hierarchical self-attention for global lighting and cross-domain transfer.
    """

    def __init__(self, encoder_name: str = "mit_b1", encoder_weights: str | None = "imagenet") -> None:
        super().__init__()
        self.physics_gate = PhysicsChannelGate(hidden_channels=24)
        self.backbone = smp.Segformer(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=3,
        )
        self.last_gate_map: torch.Tensor | None = None

    def forward(self, x6: torch.Tensor) -> torch.Tensor:
        fused_rgb, gate = self.physics_gate(x6)
        self.last_gate_map = gate.detach()
        return self.backbone(fused_rgb)


def build_arch_model(arch: str, encoder_weights: str | None = "imagenet") -> nn.Module:
    """Instantiate any supported benchmark architecture."""
    if arch == "mobilenetv2_unet":
        return smp.Unet(encoder_name="mobilenet_v2", encoder_weights=encoder_weights, in_channels=3, classes=3)
    if arch == "mit_b1_segformer":
        return smp.Segformer(encoder_name="mit_b1", encoder_weights=encoder_weights, in_channels=3, classes=3)
    if arch == "resnet34_deeplabv3plus":
        return smp.DeepLabV3Plus(encoder_name="resnet34", encoder_weights=encoder_weights, in_channels=3, classes=3)
    if arch == "corrfusion_net":
        return CorrFusionNet(encoder_name="resnet34", encoder_weights=encoder_weights)
    if arch == "corrfusion_former":
        return CorrFusionFormer(encoder_name="mit_b1", encoder_weights=encoder_weights)
    if arch in ("dl_only", "hybrid"):
        return smp.Unet(encoder_name="resnet34", encoder_weights=encoder_weights, in_channels=3, classes=3)
    raise ValueError(f"Unknown architecture: {arch}")


def get_optimizer_param_groups(model: nn.Module, arch: str, base_lr: float) -> list[dict[str, Any]]:
    """Build differential learning-rate parameter groups (gentle LR on pretrained encoder)."""
    if arch in ("corrfusion_net", "corrfusion_former"):
        enc_scale = 0.25 if arch == "corrfusion_former" else 0.3
        return [
            {"params": model.physics_gate.parameters(), "lr": base_lr},
            {"params": model.backbone.encoder.parameters(), "lr": base_lr * enc_scale},
            {"params": model.backbone.decoder.parameters(), "lr": base_lr},
            {"params": model.backbone.segmentation_head.parameters(), "lr": base_lr},
        ]
    # Standard SMP model
    enc_lr = base_lr * (0.25 if "mit_" in arch else 0.3)
    return [
        {"params": model.encoder.parameters(), "lr": enc_lr},
        {"params": model.decoder.parameters(), "lr": base_lr},
        {"params": model.segmentation_head.parameters(), "lr": base_lr},
    ]


def apply_photometric_domain_rand(img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply mild directional shadow ramp or localized specular spot to uint8 RGB.

    Shared identically across 3-channel and 6-channel architectures when `phys_aug=True`
    so the 2x2 factorial cleanly isolates `PhysicsChannelGate` from photometric augmentation.
    """
    h, w = img_rgb.shape[:2]
    img_f = img_rgb.astype(np.float32)
    if rng.random() < 0.6:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        proj = (xx / w - 0.5) * np.cos(ang) + (yy / h - 0.5) * np.sin(ang)
        low_gain = float(rng.uniform(0.38, 0.62))
        ramp = low_gain + (1.0 - low_gain) / (1.0 + np.exp(-6.0 * proj))
        img_f = img_f * ramp[:, :, None]
    else:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx = float(rng.uniform(0.2 * w, 0.8 * w))
        cy = float(rng.uniform(0.2 * h, 0.8 * h))
        sx = float(rng.uniform(14.0, 38.0))
        sy = float(rng.uniform(14.0, 38.0))
        blob = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        img_f = img_f * (1.0 - 0.75 * blob[:, :, None]) + 250.0 * (0.75 * blob[:, :, None])
    return np.clip(img_f, 0, 255).astype(np.uint8)


class MultiArchCorrosionDataset(Dataset):
    """RAM-cached dataset supporting 3-ch RGB and 6-ch Physics-Fusion with decoupled `phys_aug`."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        cfg: dict[str, Any],
        use_physics_6ch: bool = False,
        phys_aug: bool | None = None,
        train: bool = False,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg
        self.use_physics_6ch = bool(use_physics_6ch)
        # Backward-compatible default when phys_aug is omitted; explicit bool overrides for factorial runs.
        self.phys_aug = bool(self.use_physics_6ch) if phys_aug is None else bool(phys_aug)
        self.train = train
        self.rng = np.random.default_rng(seed)

        self.images: list[np.ndarray] = []
        self.phys_channels: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []
        self.ids: list[str] = []

        for rec in records:
            bgr = cv2.imread(rec["image"], cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(rec["image"])
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            msk = np.array(Image.open(rec["mask"]), dtype=np.uint8)
            self.images.append(rgb)
            self.masks.append(msk)
            self.ids.append(rec["id"])
            if self.use_physics_6ch:
                self.phys_channels.append(extract_physics_channels_from_rgb(rgb, cfg))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx]
        msk = self.masks[idx]
        phys = self.phys_channels[idx] if self.use_physics_6ch else None

        if self.train:
            if self.rng.random() < 0.5:
                img = np.fliplr(img)
                msk = np.fliplr(msk)
                if phys is not None:
                    phys = np.fliplr(phys)
            if self.rng.random() < 0.5:
                img = np.flipud(img)
                msk = np.flipud(msk)
                if phys is not None:
                    phys = np.flipud(phys)
            if self.rng.random() < 0.5:
                k = int(self.rng.integers(1, 4))
                img = np.rot90(img, k)
                msk = np.rot90(msk, k)
                if phys is not None:
                    phys = np.rot90(phys, k)
            if self.rng.random() < 0.5:
                h, w = img.shape[:2]
                angle = float(self.rng.uniform(-15.0, 15.0))
                scale = float(self.rng.uniform(0.90, 1.10))
                tx = float(self.rng.uniform(-0.05 * w, 0.05 * w))
                ty = float(self.rng.uniform(-0.05 * h, 0.05 * h))
                mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
                mat[0, 2] += tx
                mat[1, 2] += ty
                img = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                msk = cv2.warpAffine(msk, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
                if phys is not None:
                    phys = cv2.warpAffine(phys, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

            photometric_changed = False
            if self.rng.random() < 0.5:
                alpha = float(self.rng.uniform(0.88, 1.12))
                beta = float(self.rng.uniform(-16.0, 16.0))
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
                photometric_changed = True
            elif self.phys_aug and self.rng.random() < 0.30:
                img = apply_photometric_domain_rand(img, self.rng)
                photometric_changed = True

            if self.use_physics_6ch and photometric_changed:
                phys = extract_physics_channels_from_rgb(img, self.cfg)

            img = np.ascontiguousarray(img)
            msk = np.ascontiguousarray(msk)
            if phys is not None:
                phys = np.ascontiguousarray(phys)

        if not self.use_physics_6ch:
            return normalize_rgb(img), torch.from_numpy(msk.astype(np.int64))

        x6 = build_physics_6ch_tensor(img, phys_3ch=phys, cfg=self.cfg)
        return x6, torch.from_numpy(msk.astype(np.int64))


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: list[str],
) -> tuple[float, dict[str, Any]]:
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
    return total_loss / max(1, n_batches), metrics_from_confusion_matrix(cm, class_names)


def train_architecture(
    cfg: dict[str, Any],
    arch: str,
    max_epochs: int = 30,
    patience: int = 8,
    batch_size_override: int | None = None,
    accum_steps: int = 1,
    phys_aug: bool | None = None,
    splits_path: Path | None = None,
    seed_override: int | None = None,
    run_name: str | None = None,
    ckpt_dir: Path | None = None,
    hist_dir: Path | None = None,
    use_amp: bool = False,
    num_workers: int = 0,
) -> dict[str, Any]:
    seed = int(seed_override if seed_override is not None else cfg["seed"])
    set_seed(seed)
    device = select_device()
    use_physics_6ch = arch in ("corrfusion_net", "corrfusion_former")
    effective_phys_aug = bool(use_physics_6ch) if phys_aug is None else bool(phys_aug)
    class_names = [cfg["classes"][i]["name"] for i in range(3)]

    sp_path = Path(splits_path) if splits_path is not None else Path(cfg["dataset"]["splits_path"])
    splits = json.loads(sp_path.read_text(encoding="utf-8"))
    train_ds = MultiArchCorrosionDataset(
        splits["splits"]["train"],
        cfg,
        use_physics_6ch=use_physics_6ch,
        phys_aug=effective_phys_aug,
        train=True,
        seed=seed,
    )
    val_ds = MultiArchCorrosionDataset(
        splits["splits"]["val"],
        cfg,
        use_physics_6ch=use_physics_6ch,
        phys_aug=False,
        train=False,
        seed=seed,
    )

    batch_size = int(batch_size_override or cfg["deep_learning"]["batch_size"])
    accum_steps = max(1, int(accum_steps))
    base_lr = float(cfg["deep_learning"]["learning_rate"])
    weight_decay = float(cfg["deep_learning"]["weight_decay"])

    gen = torch.Generator().manual_seed(seed)
    nw = max(0, int(num_workers))

    def _seed_worker(worker_id: int) -> None:
        w_seed = seed + worker_id * 1009
        np.random.seed(w_seed)
        if hasattr(train_ds, "rng"):
            train_ds.rng = np.random.default_rng(w_seed)

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=nw,
        pin_memory=pin,
        worker_init_fn=_seed_worker if nw > 0 else None,
        generator=gen,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=pin)

    model = build_arch_model(arch, encoder_weights="imagenet").to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = CombinedCEDiceLoss(class_weights=[0.70, 1.25, 1.35]).to(device)

    optimizer = torch.optim.AdamW(
        get_optimizer_param_groups(model, arch, base_lr),
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    amp_enabled = bool(use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if device.type == "cuda" else None

    tag = run_name or arch
    ckpt_path = (ckpt_dir or Path("outputs/checkpoints")) / f"{tag}.pt"
    hist_path = (hist_dir or Path("outputs/tables")) / f"train_history_{tag}.json"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[train-v2] run={tag} | arch={arch} | params={n_params/1e6:.2f}M | "
        f"physics_6ch={use_physics_6ch} | phys_aug={effective_phys_aug} | seed={seed} | "
        f"split={sp_path.name} | device={device} | amp={amp_enabled} | epochs={max_epochs}",
        flush=True,
    )

    best_val_miou = -1.0
    best_epoch = 0
    no_improve = 0
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_loss_sum = 0.0
        n_batches = 0

        optimizer.zero_grad(set_to_none=True)
        for step_idx, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=pin)
            y = y.to(device, non_blocking=pin)
            if amp_enabled and scaler is not None:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
                    loss = criterion(logits, y)
                scaler.scale(loss / accum_steps).backward()
                if step_idx % accum_steps == 0 or step_idx == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            else:
                logits = model(x)
                loss = criterion(logits, y)
                (loss / accum_steps).backward()
                if step_idx % accum_steps == 0 or step_idx == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            tr_loss_sum += float(loss.item())
            n_batches += 1

        scheduler.step()
        if device.type == "mps":
            torch.mps.empty_cache()
        tr_loss = tr_loss_sum / max(1, n_batches)
        val_loss, val_m = evaluate_epoch(model, val_loader, criterion, device, class_names)
        if device.type == "mps":
            torch.mps.empty_cache()
        val_miou = float(val_m["miou"])
        val_dice = float(val_m["macro_dice"])
        val_bin = float(val_m["binary_corrosion"]["iou"])
        ep_sec = time.perf_counter() - ep_t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_miou": round(val_miou, 5),
                "val_macro_dice": round(val_dice, 5),
                "val_binary_iou": round(val_bin, 5),
                "epoch_sec": round(ep_sec, 2),
            }
        )
        print(
            f"  Epoch {epoch:02d}/{max_epochs} | tr={tr_loss:.4f} | val={val_loss:.4f} | "
            f"val_mIoU={val_miou:.4f} | val_Dice={val_dice:.4f} | val_BinIoU={val_bin:.4f} ({ep_sec:.1f}s)",
            flush=True,
        )

        if val_miou > best_val_miou + 1e-4:
            best_val_miou = val_miou
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "run_name": tag,
                    "arch": arch,
                    "params": n_params,
                    "use_physics_6ch": use_physics_6ch,
                    "phys_aug": effective_phys_aug,
                    "seed": seed,
                    "splits_path": str(sp_path),
                    "best_epoch": best_epoch,
                    "best_val_miou": best_val_miou,
                    "best_val_metrics": val_m,
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[early-stop] {tag} stopped @ epoch {epoch} (best={best_val_miou:.4f} @ ep {best_epoch})")
                break

    total_sec = time.perf_counter() - t_start
    summary = {
        "run_name": tag,
        "arch": arch,
        "params": n_params,
        "use_physics_6ch": use_physics_6ch,
        "phys_aug": effective_phys_aug,
        "seed": seed,
        "splits_path": str(sp_path),
        "device": str(device),
        "amp": amp_enabled,
        "best_epoch": best_epoch,
        "best_val_miou": round(best_val_miou, 6),
        "total_train_sec": round(total_sec, 2),
        "history": history,
    }
    hist_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] {tag} | best_val_mIoU={best_val_miou:.4f} @ ep {best_epoch} | {total_sec:.1f}s -> {ckpt_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multi-architecture and CorrFusion corrosion models.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--arch",
        choices=["dl_only", "mobilenetv2_unet", "mit_b1_segformer", "resnet34_deeplabv3plus", "corrfusion_net", "corrfusion_former"],
        required=True,
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--phys-aug", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--splits-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    parser.add_argument("--hist-dir", type=Path, default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train_architecture(
        cfg,
        args.arch,
        max_epochs=args.epochs,
        patience=args.patience,
        batch_size_override=args.batch_size,
        accum_steps=args.accum_steps,
        phys_aug=args.phys_aug,
        splits_path=args.splits_path,
        seed_override=args.seed,
        run_name=args.run_name,
        ckpt_dir=args.ckpt_dir,
        hist_dir=args.hist_dir,
        use_amp=args.amp,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
