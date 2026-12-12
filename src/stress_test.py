"""ASME BPVC Sec. V Art. 9 Field Illumination Stress-Test Generator.

Deterministic, physically grounded photometric stress perturbations operating on
512x512 uint8 BGR pipe/steel inspection images for robustness evaluation:

1. `glare`    : 2-4 anisotropic specular highlight streaks/hotspots simulating
                direct flashlight or sunlight reflection off glossy epoxy coatings.
2. `shadow`   : directional nonlinear illumination ramp darkening half of the
                surface to 22%-35% brightness (sub-1000 lux underside pipe shadow).
3. `low_lux`  : dim overcast / sodium-vapor plant lighting (gamma=1.85 darkening +
                warm amber color-temperature shift + mild ISO sensor read noise).
4. `combined` : directional shadow gradient + moderate specular glare + slight
                handheld linear motion blur (kernel=5).
5. `clean`    : unmodified reference image.

Also exposes `compute_image_lighting_diagnostics(bgr)` returning quantitative
lighting quality metrics (`glare_fraction`, `shadow_fraction`, `mean_lightness`,
`contrast_std`) aligned with the HSV glare and CIELAB L* conventions in
`src/preprocess.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Literal

import cv2
import numpy as np


StressCondition = Literal[
    "clean",
    "glare",
    "shadow",
    "low_lux",
    "combined",
    "defocus_blur",
    "jpeg_compression",
    "wb_cast_cool",
    "steam_haze",
    "iso_noise",
]
STRESS_CONDITIONS: tuple[str, ...] = (
    "clean",
    "glare",
    "shadow",
    "low_lux",
    "combined",
)
OOF_CORRUPTIONS: tuple[str, ...] = (
    "defocus_blur",
    "jpeg_compression",
    "wb_cast_cool",
    "steam_haze",
    "iso_noise",
)
ALL_STRESS_CONDITIONS: tuple[str, ...] = STRESS_CONDITIONS + OOF_CORRUPTIONS

# Glare and CIELAB shadow diagnostic thresholds (aligned with src/preprocess.py).
GLARE_V_MIN: int = 235
GLARE_S_MAX: int = 35
GLARE_MIN_COMPONENT_AREA: int = 4
GLARE_MAX_REGION_FRACTION: float = 0.12
SHADOW_LAB_L_THRESHOLD: float = 60.0


def _validate_bgr_image(bgr: np.ndarray) -> tuple[int, int]:
    """Validate that input is a non-empty 3-channel uint8 BGR image and return (H, W)."""
    if not isinstance(bgr, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray for bgr image, got {type(bgr).__name__}")
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"Expected BGR image of shape (H, W, 3), got {bgr.shape}")
    if bgr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 BGR image, got dtype={bgr.dtype}")
    h, w = int(bgr.shape[0]), int(bgr.shape[1])
    if h == 0 or w == 0:
        raise ValueError(f"Empty image received with shape {bgr.shape}")
    return h, w


def derive_deterministic_seed(sample_id: str | int, condition: str = "") -> int:
    """Derive a cross-platform 32-bit deterministic seed from sample_id and condition."""
    payload = f"ipeia2027::stress::{sample_id}::{condition}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def apply_specular_glare(
    bgr: np.ndarray,
    seed: int,
    *,
    num_streaks: int | None = None,
    sigma_scale: float = 1.0,
    intensity: float = 1.0,
) -> np.ndarray:
    """Inject 2-4 realistic anisotropic bright low-saturation specular glare streaks.

    Simulates direct flashlight/sunlight specular lobes reflecting off glossy epoxy
    pipe coatings via a dichromatic reflection blend with smooth Gaussian cores
    reaching V ~ 250 and low saturation while preserving the surrounding surface.
    """
    h, w = _validate_bgr_image(bgr)
    rng = np.random.default_rng(int(seed))

    n_streaks = int(num_streaks) if num_streaks is not None else int(rng.integers(2, 5))
    min_dim = float(min(h, w))

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    keep_diffuse = np.ones((h, w), dtype=np.float32)

    for _ in range(n_streaks):
        cx = float(rng.uniform(0.16 * w, 0.84 * w))
        cy = float(rng.uniform(0.16 * h, 0.84 * h))
        theta = float(rng.uniform(0.0, np.pi))

        sigma_major = float(rng.uniform(0.065, 0.135)) * min_dim * float(sigma_scale)
        sigma_minor = float(rng.uniform(0.016, 0.036)) * min_dim * float(sigma_scale)

        dx = xx - cx
        dy = yy - cy
        cos_t = np.float32(np.cos(theta))
        sin_t = np.float32(np.sin(theta))
        u = dx * cos_t + dy * sin_t
        v = -dx * sin_t + dy * cos_t

        norm_sq = (u / np.float32(sigma_major)) ** 2 + (v / np.float32(sigma_minor)) ** 2
        g_core = np.exp(np.float32(-0.5) * norm_sq)

        halo_sq = (u / np.float32(1.85 * sigma_major)) ** 2 + (
            v / np.float32(2.0 * sigma_minor)
        ) ** 2
        g_halo = np.float32(0.20) * np.exp(np.float32(-0.5) * halo_sq)

        # Smooth core approaching ~0.985 reflectance at center and vanishing cleanly outside.
        alpha_core = np.float32(1.0) - np.exp(np.float32(-4.2) * np.power(g_core, np.float32(1.35)))
        alpha_k = np.clip(
            (alpha_core + g_halo * (np.float32(1.0) - g_core)) * np.float32(intensity),
            np.float32(0.0),
            np.float32(0.985),
        )
        keep_diffuse *= np.float32(1.0) - alpha_k

    alpha_total = np.float32(1.0) - keep_diffuse

    # Near-achromatic bright flashlight / sunlight specular illuminant (BGR, V ~ 251-254, S <= 6).
    illuminant_bgr = np.array(
        [
            float(rng.uniform(248.0, 251.0)),
            float(rng.uniform(250.0, 253.0)),
            float(rng.uniform(251.0, 254.5)),
        ],
        dtype=np.float32,
    ).reshape(1, 1, 3)

    img_f = bgr.astype(np.float32)
    blended = img_f * (np.float32(1.0) - alpha_total[:, :, None]) + illuminant_bgr * (
        alpha_total[:, :, None]
    )
    return np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)


def apply_pipe_shadow_gradient(
    bgr: np.ndarray,
    seed: int,
    *,
    min_gain_range: tuple[float, float] = (0.22, 0.35),
) -> np.ndarray:
    """Apply a directional nonlinear illumination ramp darkening half the surface to 22%-35%.

    Models sub-1000 lux underside pipe shadow falloff across cylindrical pipe curvature
    using a smooth directional logistic irradiance terminator.
    """
    h, w = _validate_bgr_image(bgr)
    rng = np.random.default_rng(int(seed))

    theta = float(rng.uniform(0.0, 2.0 * np.pi))
    min_gain = float(rng.uniform(float(min_gain_range[0]), float(min_gain_range[1])))
    steepness = float(rng.uniform(4.8, 7.5))
    offset = float(rng.uniform(-0.08, 0.08))

    nx = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    ny = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    xx, yy = np.meshgrid(nx, ny)

    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))
    denom = abs(cos_t) + abs(sin_t)
    proj = (xx * np.float32(cos_t) + yy * np.float32(sin_t)) / np.float32(denom)

    ramp = np.float32(1.0) / (
        np.float32(1.0) + np.exp(np.float32(-steepness) * (proj - np.float32(offset)))
    )
    gain = np.float32(min_gain) + np.float32(1.0 - min_gain) * ramp

    shaded = bgr.astype(np.float32) * gain[:, :, None]
    return np.clip(np.rint(shaded), 0.0, 255.0).astype(np.uint8)


def apply_low_lux_color_shift(
    bgr: np.ndarray,
    seed: int,
    *,
    gamma: float = 1.85,
) -> np.ndarray:
    """Simulate dim overcast / sodium-vapor industrial plant lighting.

    Applies power-law gamma darkening (`gamma=1.85`), a warm amber color-temperature
    shift (blue attenuation + warm red/amber boost), and mild Gaussian ISO read noise.
    """
    _validate_bgr_image(bgr)
    rng = np.random.default_rng(int(seed))

    img_norm = bgr.astype(np.float32) / np.float32(255.0)
    darkened = np.power(np.clip(img_norm, np.float32(0.0), np.float32(1.0)), np.float32(gamma))

    # High-pressure sodium-vapor / warm tungsten industrial color shift in BGR channel order.
    color_gains_bgr = np.array(
        [
            float(rng.uniform(0.68, 0.76)),  # B attenuated (warm amber cast)
            float(rng.uniform(0.95, 1.02)),  # G near unity
            float(rng.uniform(1.12, 1.22)),  # R boosted (warm sodium/amber)
        ],
        dtype=np.float32,
    ).reshape(1, 1, 3)

    shifted = np.clip(darkened * color_gains_bgr, np.float32(0.0), np.float32(1.0)) * np.float32(
        255.0
    )

    noise_sigma = float(rng.uniform(5.0, 8.5))
    read_noise = rng.normal(loc=0.0, scale=noise_sigma, size=shifted.shape).astype(np.float32)
    noisy = shifted + read_noise
    return np.clip(np.rint(noisy), 0.0, 255.0).astype(np.uint8)


def _build_motion_blur_kernel(kernel_size: int, angle_deg: float) -> np.ndarray:
    """Build a normalized 2D directional linear motion-blur PSF kernel."""
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be an odd integer >= 3, got {kernel_size}")
    base = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    center = kernel_size // 2
    base[center, :] = 1.0
    rot = cv2.getRotationMatrix2D((float(center), float(center)), float(angle_deg), 1.0)
    rotated = cv2.warpAffine(
        base,
        rot,
        (kernel_size, kernel_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    total = float(rotated.sum())
    if total <= 0.0:
        rotated[center, center] = 1.0
        total = 1.0
    return rotated / np.float32(total)


def apply_combined_field_stress(
    bgr: np.ndarray,
    seed: int,
    *,
    motion_blur_kernel: int = 5,
) -> np.ndarray:
    """Combine directional shadow gradient + moderate specular glare + handheld motion blur.

    Physical imaging order:
      1. Ambient directional pipe shadow gradient (`min_gain` in 26%-36%).
      2. Moderate specular glare (2 flashlight/sunlight reflection streaks).
      3. Slight handheld directional linear motion blur (`kernel=5`).
    """
    _validate_bgr_image(bgr)
    rng = np.random.default_rng(int(seed))
    shadow_seed = int(rng.integers(0, 2**31 - 1))
    glare_seed = int(rng.integers(0, 2**31 - 1))
    blur_angle = float(rng.uniform(0.0, 180.0))

    shaded = apply_pipe_shadow_gradient(bgr, shadow_seed, min_gain_range=(0.26, 0.36))
    glared = apply_specular_glare(
        shaded,
        glare_seed,
        num_streaks=2,
        sigma_scale=0.82,
        intensity=0.98,
    )
    psf = _build_motion_blur_kernel(int(motion_blur_kernel), blur_angle)
    blurred = cv2.filter2D(
        glared,
        ddepth=-1,
        kernel=psf,
        borderType=cv2.BORDER_REFLECT_101,
    )
    return blurred.astype(np.uint8)


def apply_defocus_blur(bgr: np.ndarray, seed: int, radius: int = 4) -> np.ndarray:
    """Out-of-family optical defocus (circular disk bokeh PSF, radius 3-5 px)."""
    _validate_bgr_image(bgr)
    rng = np.random.default_rng(int(seed))
    r = int(radius) if radius is not None else int(rng.integers(3, 6))
    k = 2 * r + 1
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    disk = ((xx * xx + yy * yy) <= r * r).astype(np.float32)
    disk /= float(disk.sum())
    blurred = cv2.filter2D(bgr, ddepth=-1, kernel=disk, borderType=cv2.BORDER_REFLECT_101)
    return blurred.astype(np.uint8)


def apply_jpeg_compression(bgr: np.ndarray, seed: int, quality: int = 18) -> np.ndarray:
    """Out-of-family heavy JPEG compression simulating mobile/IDMS upload degradation."""
    _validate_bgr_image(bgr)
    _ = seed  # deterministic for fixed quality
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed during stress test.")
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("JPEG decoding failed during stress test.")
    return decoded.astype(np.uint8)


def apply_wb_cast_cool(bgr: np.ndarray, seed: int) -> np.ndarray:
    """Out-of-family cool industrial LED/fluorescent blue-cyan white-balance cast."""
    _validate_bgr_image(bgr)
    rng = np.random.default_rng(int(seed))
    img_f = bgr.astype(np.float32) / 255.0
    gamma = float(rng.uniform(1.08, 1.22))
    img_f = np.power(np.clip(img_f, 0.0, 1.0), gamma)
    # BGR gains: boost blue, suppress red (shifts iron-oxide chromaticity away from warm amber)
    gains = np.array(
        [
            float(rng.uniform(1.20, 1.32)),
            float(rng.uniform(1.00, 1.06)),
            float(rng.uniform(0.74, 0.84)),
        ],
        dtype=np.float32,
    )
    shifted = np.clip(img_f * gains[None, None, :], 0.0, 1.0)
    return np.rint(shifted * 255.0).astype(np.uint8)


def apply_steam_haze(bgr: np.ndarray, seed: int) -> np.ndarray:
    """Out-of-family refinery steam / atmospheric fog veil (Koschmieder scattering model)."""
    h, w = _validate_bgr_image(bgr)
    rng = np.random.default_rng(int(seed))
    # Smooth low-frequency spatially varying transmission map t(x, y) in [0.48, 0.78]
    grid = rng.uniform(0.45, 0.80, size=(8, 8)).astype(np.float32)
    t_map = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
    t_map = np.clip(t_map, 0.48, 0.78)[:, :, None]
    airlight = np.array([228.0, 224.0, 220.0], dtype=np.float32)[None, None, :]
    hazy = bgr.astype(np.float32) * t_map + airlight * (1.0 - t_map)
    return np.clip(np.rint(hazy), 0, 255).astype(np.uint8)


def apply_iso_noise(bgr: np.ndarray, seed: int, sigma: float = 18.0) -> np.ndarray:
    """Out-of-family high-ISO Poisson-Gaussian sensor noise (low-light handheld capture)."""
    _validate_bgr_image(bgr)
    rng = np.random.default_rng(int(seed))
    img_f = bgr.astype(np.float32)
    # Signal-dependent shot noise + additive Gaussian read noise
    shot_std = np.sqrt(np.maximum(img_f, 1.0)) * 0.9
    noise = rng.normal(0.0, 1.0, size=img_f.shape).astype(np.float32) * np.sqrt(shot_std**2 + float(sigma) ** 2)
    noisy = np.clip(np.rint(img_f + noise), 0, 255).astype(np.uint8)
    return noisy


def generate_stress_variant(
    bgr: np.ndarray,
    condition: str,
    sample_id: str | int,
) -> np.ndarray:
    """Generate a deterministic field-illumination or out-of-family stress variant.

    Args:
        bgr: Input 3-channel uint8 BGR image (e.g., 512x512).
        condition: One of `ALL_STRESS_CONDITIONS` (5 ASME Sec. V + 5 OOF corruptions).
        sample_id: Stable sample identifier (str or int) used to derive the RNG seed.

    Returns:
        New uint8 BGR image of the same shape as `bgr`.
    """
    _validate_bgr_image(bgr)
    if condition not in ALL_STRESS_CONDITIONS:
        raise ValueError(
            f"Unsupported stress condition {condition!r}. "
            f"Expected one of {ALL_STRESS_CONDITIONS}."
        )

    if condition == "clean":
        return bgr.copy()

    seed = derive_deterministic_seed(sample_id, condition)
    if condition == "glare":
        return apply_specular_glare(bgr, seed)
    if condition == "shadow":
        return apply_pipe_shadow_gradient(bgr, seed)
    if condition == "low_lux":
        return apply_low_lux_color_shift(bgr, seed)
    if condition == "combined":
        return apply_combined_field_stress(bgr, seed)
    if condition == "defocus_blur":
        return apply_defocus_blur(bgr, seed)
    if condition == "jpeg_compression":
        return apply_jpeg_compression(bgr, seed)
    if condition == "wb_cast_cool":
        return apply_wb_cast_cool(bgr, seed)
    if condition == "steam_haze":
        return apply_steam_haze(bgr, seed)
    if condition == "iso_noise":
        return apply_iso_noise(bgr, seed)

    raise AssertionError(f"Unhandled stress condition: {condition!r}")


def compute_image_lighting_diagnostics(bgr: np.ndarray) -> dict[str, float]:
    """Compute physical lighting quality diagnostics for a BGR inspection image.

    Returns:
        Dictionary with float metrics:
          - `glare_fraction`: fraction of pixels with HSV `V >= 235` and `S <= 35`
            belonging to localized 8-connected components (`4 <= area <= 12%` of image).
          - `shadow_fraction`: fraction of pixels with OpenCV 8-bit CIELAB `L* < 60`.
          - `mean_lightness`: mean OpenCV 8-bit CIELAB `L*` channel value in `[0, 255]`.
          - `contrast_std`: standard deviation of OpenCV 8-bit CIELAB `L*` channel.
    """
    h, w = _validate_bgr_image(bgr)
    total_px = float(h * w)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    raw_glare = ((hsv[:, :, 2] >= GLARE_V_MIN) & (hsv[:, :, 1] <= GLARE_S_MAX)).astype(np.uint8)

    localized_glare_px = 0
    if int(raw_glare.sum()) > 0:
        max_area = int(GLARE_MAX_REGION_FRACTION * total_px)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(raw_glare, connectivity=8)
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if GLARE_MIN_COMPONENT_AREA <= area <= max_area:
                localized_glare_px += area

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].astype(np.float64)

    return {
        "glare_fraction": float(localized_glare_px) / total_px,
        "shadow_fraction": float(np.mean(l_ch < SHADOW_LAB_L_THRESHOLD)),
        "mean_lightness": float(np.mean(l_ch)),
        "contrast_std": float(np.std(l_ch)),
    }


def main(argv: list[str] | None = None) -> None:
    """CLI smoke-test utility printing lighting diagnostics across all 5 stress conditions."""
    parser = argparse.ArgumentParser(
        description="Run ASME BPVC Sec. V Art. 9 lighting stress-test diagnostics on test images."
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("data/splits/splits.json"),
        help="Path to splits.json (default: data/splits/splits.json).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=2,
        help="Number of test-split images to inspect (default: 2).",
    )
    args = parser.parse_args(argv)

    splits_data = json.loads(args.splits.read_text(encoding="utf-8"))
    test_items = splits_data["splits"]["test"][: int(args.num_samples)]

    for item in test_items:
        sample_id = str(item["id"])
        img_path = Path(item["image"])
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read test image: {img_path}")
        print(f"\n=== Sample: {sample_id} ({img_path}) ===")
        for cond in STRESS_CONDITIONS:
            variant = generate_stress_variant(bgr, cond, sample_id)
            diag = compute_image_lighting_diagnostics(variant)
            print(
                f"  {cond:8s} | glare={diag['glare_fraction']:.4f} "
                f"| shadow={diag['shadow_fraction']:.4f} "
                f"| mean_L={diag['mean_lightness']:6.2f} "
                f"| std_L={diag['contrast_std']:5.2f}"
            )


if __name__ == "__main__":
    main()
