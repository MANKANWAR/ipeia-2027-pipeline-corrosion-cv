"""Download, verify, extract, and standardize the Ostrava external corrosion dataset.

External cross-domain validation benchmark:
    "Corrosion in Industrial Complexes in Ostrava"
    Zenodo Record ID: 11235637
    DOI: 10.5281/zenodo.11235637
    API: https://zenodo.org/api/records/11235637

CLI usage:
    # Download raw archive(s) from Zenodo, verify MD5 checksums, and extract:
    python src/download_external.py --download

    # Offline post-extraction discovery, mask inspection, 512x512 resizing, and manifest:
    python src/download_external.py --build-manifest

    # Run both download/extract and manifest generation end-to-end:
    python src/download_external.py --download --build-manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import statistics
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from PIL import Image


DATASET_NAME = "Corrosion in Industrial Complexes in Ostrava"
ZENODO_RECORD_ID = 11235637
ZENODO_DOI = "10.5281/zenodo.11235637"
ZENODO_API_TEMPLATE = "https://zenodo.org/api/records/{record_id}"
USER_AGENT = "IPEIA-2027-Corrosion-Research/1.0"

DEFAULT_BASE_DIR = Path("data/external_ostrava")
DEFAULT_IMAGE_SIZE = 512

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)
LOSSY_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".webp"})
ARCHIVE_SUFFIXES: tuple[str, ...] = (".zip", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar")

# English + Czech directory/file tokens used for robust recursive pairing.
MASK_DIR_TOKENS: frozenset[str] = frozenset(
    {
        "mask",
        "masks",
        "gt",
        "groundtruth",
        "ground_truth",
        "label",
        "labels",
        "ann",
        "annot",
        "annotation",
        "annotations",
        "seg",
        "segmentation",
        "segmentations",
        "target",
        "targets",
        "truth",
        "binmask",
        "binmasks",
        "binary",
        "semantic",
        "maska",
        "masky",
        "anotace",
    }
)
IMAGE_DIR_TOKENS: frozenset[str] = frozenset(
    {
        "image",
        "images",
        "img",
        "imgs",
        "photo",
        "photos",
        "rgb",
        "raw",
        "orig",
        "original",
        "originals",
        "input",
        "inputs",
        "src",
        "source",
        "frame",
        "frames",
        "picture",
        "pictures",
        "jpegimages",
        "obrazky",
        "fotky",
        "snimky",
        "originaly",
    }
)
IGNORE_DIR_TOKENS: frozenset[str] = frozenset(
    {
        "overlay",
        "overlays",
        "vis",
        "visual",
        "visualization",
        "visualizations",
        "preview",
        "previews",
        "pred",
        "preds",
        "prediction",
        "predictions",
        "collage",
        "comparison",
    }
)

MASK_STEM_SUFFIXES: tuple[str, ...] = (
    "_binary_mask",
    "-binary-mask",
    "_bin_mask",
    "_gt_mask",
    "_seg_mask",
    "_corrosion_mask",
    "_mask",
    "-mask",
    "_masks",
    "_gt",
    "-gt",
    "_label",
    "-label",
    "_labels",
    "_seg",
    "-seg",
    "_annot",
    "_annotation",
    "_truth",
    "_target",
    "_binary",
    "_bin",
    "_maska",
    "_koroze",
)
MASK_STEM_PREFIXES: tuple[str, ...] = (
    "mask_",
    "mask-",
    "gt_",
    "gt-",
    "label_",
    "label-",
    "seg_",
    "seg-",
    "maska_",
)
IMAGE_STEM_SUFFIXES: tuple[str, ...] = ("_image", "-image", "_img", "-img", "_rgb", "_orig")
IMAGE_STEM_PREFIXES: tuple[str, ...] = ("image_", "image-", "img_", "img-", "rgb_")


def compute_file_hash(path: Path, algorithm: str = "md5", chunk_size: int = 1024 * 1024) -> str:
    """Compute hexadecimal digest (`md5` or `sha256`) for a file on disk."""
    digest = hashlib.new(algorithm)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_zenodo_checksum(checksum_raw: str | None) -> tuple[str | None, str | None]:
    """Parse Zenodo checksum strings such as `'md5:abcd1234...'`."""
    if not checksum_raw:
        return None, None
    text = checksum_raw.strip()
    if ":" in text:
        algo, hex_val = text.split(":", 1)
        algo_clean = algo.strip().lower()
        hex_clean = hex_val.strip().lower()
        if algo_clean in {"md5", "sha256"} and hex_clean:
            return algo_clean, hex_clean
        return None, None
    if len(text) == 32:
        return "md5", text.lower()
    return None, None


def fetch_zenodo_metadata(record_id: int = ZENODO_RECORD_ID, timeout: int = 30) -> dict[str, Any]:
    """Query the Zenodo REST API for a record's JSON metadata."""
    url = ZENODO_API_TEMPLATE.format(record_id=record_id)
    resp = requests.get(
        url,
        timeout=timeout,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, dict):
        raise RuntimeError(f"Unexpected non-object Zenodo API response from {url}")
    return payload


def resolve_zenodo_download_url(file_entry: dict[str, Any]) -> str:
    """Resolve the direct binary content download URL from a Zenodo file metadata entry."""
    links = file_entry.get("links") or {}
    if isinstance(links, dict):
        for key in ("content", "download", "self"):
            candidate = links.get(key)
            if isinstance(candidate, str) and candidate:
                return candidate
    raise KeyError(f"Could not resolve download URL from Zenodo file entry: {file_entry}")


def download_file_verified(
    url: str,
    dest: Path,
    expected_algo: str | None = None,
    expected_digest: str | None = None,
    expected_size: int | None = None,
    timeout: int = 60,
) -> Path:
    """Stream a remote file to disk atomically with optional checksum verification."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        if expected_algo and expected_digest:
            existing = compute_file_hash(dest, expected_algo)
            if existing.lower() == expected_digest.lower():
                print(
                    f"[skip] {dest.name} already exists and matches "
                    f"{expected_algo.upper()} {expected_digest}"
                )
                return dest
            print(f"[warn] {dest.name} failed {expected_algo.upper()} check; re-downloading.")
        elif expected_size is not None and dest.stat().st_size == expected_size:
            print(f"[skip] {dest.name} already exists with expected size ({expected_size} bytes)")
            return dest

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest}")
    with requests.get(
        url,
        stream=True,
        timeout=timeout,
        allow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    ) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0) or (expected_size or 0))
        downloaded = 0
        next_report = 10
        with tmp_dest.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                fh.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = int(100 * downloaded / total)
                    if pct >= next_report:
                        print(f"  ... {pct}% ({downloaded / 1e6:.1f} / {total / 1e6:.1f} MB)")
                        next_report += 10

    if expected_algo and expected_digest:
        actual = compute_file_hash(tmp_dest, expected_algo)
        if actual.lower() != expected_digest.lower():
            tmp_dest.unlink(missing_ok=True)
            raise RuntimeError(
                f"{expected_algo.upper()} mismatch for {dest.name}: "
                f"expected {expected_digest}, got {actual}"
            )
        print(f"[verified] {dest.name} {expected_algo.upper()} = {actual}")

    tmp_dest.replace(dest)
    return dest


def _is_ignored_member(rel_parts: tuple[str, ...]) -> bool:
    """Return True for macOS metadata or hidden archive entries."""
    for part in rel_parts:
        if not part or part in {".", ".."}:
            continue
        if part == "__MACOSX" or part.startswith("._"):
            return True
    return False


def _validate_extract_path(extract_root: Path, member_name: str) -> Path:
    """Prevent Zip-Slip / Tar-Slip path traversal outside extract_root."""
    root_resolved = extract_root.resolve()
    target = (extract_root / member_name).resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError as exc:
        raise RuntimeError(f"Unsafe archive member path detected: {member_name!r}") from exc
    return target


def _safe_extract_zip(archive_path: Path, target_dir: Path) -> list[Path]:
    """Safely extract a .zip archive into target_dir, skipping macOS metadata."""
    extracted: list[Path] = []
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            member_path = Path(info.filename)
            if _is_ignored_member(member_path.parts):
                continue
            dest = _validate_extract_path(target_dir, info.filename)
            if info.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(dest)
    return extracted


def _safe_extract_tar(archive_path: Path, target_dir: Path) -> list[Path]:
    """Safely extract a .tar/.tar.gz/.tgz/.tar.bz2/.tar.xz archive into target_dir."""
    extracted: list[Path] = []
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            member_path = Path(member.name)
            if _is_ignored_member(member_path.parts):
                continue
            if not (member.isfile() or member.isdir()):
                continue
            dest = _validate_extract_path(target_dir, member.name)
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(dest)
    return extracted


def _archive_has_single_root_dir(archive_path: Path) -> bool:
    """Check whether all non-metadata entries in an archive live under one top-level folder."""
    lower = archive_path.name.lower()
    top_levels: set[str] = set()
    has_root_file = False

    if lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                parts = [p for p in Path(info.filename).parts if p not in {"", "."}]
                if not parts or _is_ignored_member(tuple(parts)):
                    continue
                if len(parts) == 1 and not info.is_dir():
                    has_root_file = True
                top_levels.add(parts[0])
    elif lower.endswith((".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar")):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                parts = [p for p in Path(member.name).parts if p not in {"", "."}]
                if not parts or _is_ignored_member(tuple(parts)):
                    continue
                if len(parts) == 1 and member.isfile():
                    has_root_file = True
                top_levels.add(parts[0])

    return (not has_root_file) and len(top_levels) == 1


def _archive_stem(archive_path: Path) -> str:
    """Return archive stem stripping compound suffixes like .tar.gz."""
    name = archive_path.name
    lower = name.lower()
    for suffix in ARCHIVE_SUFFIXES:
        if lower.endswith(suffix):
            return name[: -len(suffix)]
    return archive_path.stem


def extract_archive(archive_path: Path, extract_dir: Path, max_nested_depth: int = 2) -> list[Path]:
    """Extract an archive cleanly to extract_dir, also unpacking nested archives."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    lower = archive_path.name.lower()
    extracted: list[Path] = []

    if lower.endswith(".zip"):
        dest_dir = (
            extract_dir
            if _archive_has_single_root_dir(archive_path)
            else extract_dir / _archive_stem(archive_path)
        )
        print(f"[extract] Unzipping {archive_path.name} -> {dest_dir}")
        extracted = _safe_extract_zip(archive_path, dest_dir)
    elif lower.endswith((".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar")):
        dest_dir = (
            extract_dir
            if _archive_has_single_root_dir(archive_path)
            else extract_dir / _archive_stem(archive_path)
        )
        print(f"[extract] Untarring {archive_path.name} -> {dest_dir}")
        extracted = _safe_extract_tar(archive_path, dest_dir)
    else:
        print(f"[info] Non-archive file left in raw directory: {archive_path.name}")
        return extracted

    if max_nested_depth > 0:
        for nested in sorted(extracted):
            if nested.is_file() and nested.name.lower().endswith(ARCHIVE_SUFFIXES):
                nested_target = nested.parent
                extracted.extend(
                    extract_archive(nested, nested_target, max_nested_depth=max_nested_depth - 1)
                )

    return extracted


def download_ostrava_dataset(
    raw_dir: Path,
    extracted_dir: Path,
    record_id: int = ZENODO_RECORD_ID,
) -> dict[str, Any]:
    """Download Ostrava dataset files from Zenodo, verify MD5s, and extract archives."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)

    api_url = ZENODO_API_TEMPLATE.format(record_id=record_id)
    print(f"[api] Querying Zenodo record {record_id}: {api_url}")
    metadata = fetch_zenodo_metadata(record_id=record_id)

    meta_path = raw_dir / "zenodo_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[saved] Zenodo API metadata -> {meta_path}")

    files = metadata.get("files", [])
    if not files:
        raise RuntimeError(f"No downloadable files listed in Zenodo record {record_id}.")

    for entry in files:
        raw_key = str(entry.get("key") or entry.get("filename") or "")
        if not raw_key:
            raise RuntimeError(f"Zenodo file entry missing filename/key: {entry}")
        filename = Path(raw_key).name
        dl_url = resolve_zenodo_download_url(entry)
        algo, expected_digest = parse_zenodo_checksum(entry.get("checksum"))
        expected_size = int(entry["size"]) if entry.get("size") is not None else None

        dest = raw_dir / filename
        download_file_verified(
            url=dl_url,
            dest=dest,
            expected_algo=algo,
            expected_digest=expected_digest,
            expected_size=expected_size,
        )

        if dest.name.lower().endswith(ARCHIVE_SUFFIXES):
            extract_archive(dest, extracted_dir)
        elif dest.suffix.lower() in IMAGE_EXTENSIONS:
            copied = extracted_dir / dest.name
            shutil.copy2(dest, copied)
            print(f"[copy] Copied loose image file -> {copied}")

    return metadata


def _tokenize_name(name: str) -> set[str]:
    """Split a directory or file stem into lowercased alphanumeric tokens."""
    return {tok for tok in re.split(r"[^a-z0-9]+", name.lower()) if tok}


def _classify_dir_component(part: str) -> str | None:
    """Classify a single directory name as `'mask'`, `'image'`, `'ignore'`, or None."""
    lower = part.lower()
    tokens = _tokenize_name(lower)
    if tokens & IGNORE_DIR_TOKENS or any(tok in lower for tok in ("overlay", "visual", "preview")):
        return "ignore"
    is_mask = bool(tokens & MASK_DIR_TOKENS) or any(
        kw in lower for kw in ("mask", "ground_truth", "groundtruth", "annot", "segment", "maska")
    )
    is_image = bool(tokens & IMAGE_DIR_TOKENS) or any(
        kw in lower for kw in ("image", "photo", "rgb", "obrazk", "fotk", "snimk")
    )
    if is_mask and is_image:
        return None
    if is_mask:
        return "mask"
    if is_image:
        return "image"
    return None


def _normalize_stem(stem: str) -> tuple[str, str | None]:
    """Strip common mask/image prefixes, suffixes, and double extensions (e.g. foo.jpg.png)."""
    lower = stem.lower()
    role: str | None = None

    for suffix in MASK_STEM_SUFFIXES:
        if lower.endswith(suffix) and len(lower) > len(suffix):
            lower = lower[: -len(suffix)]
            role = "mask"
            break
    if role is None:
        for prefix in MASK_STEM_PREFIXES:
            if lower.startswith(prefix) and len(lower) > len(prefix):
                lower = lower[len(prefix) :]
                role = "mask"
                break
    if role is None:
        for suffix in IMAGE_STEM_SUFFIXES:
            if lower.endswith(suffix) and len(lower) > len(suffix):
                lower = lower[: -len(suffix)]
                role = "image"
                break
    if role is None:
        for prefix in IMAGE_STEM_PREFIXES:
            if lower.startswith(prefix) and len(lower) > len(prefix):
                lower = lower[len(prefix) :]
                role = "image"
                break

    for ext in IMAGE_EXTENSIONS:
        if lower.endswith(ext) and len(lower) > len(ext):
            lower = lower[: -len(ext)]
            break

    return lower, role


def _mask_preference_score(path: Path, extracted_dir: Path) -> tuple[int, int, str]:
    """Deterministic preference rank (lower is better) when multiple candidate masks match."""
    rel_lower = path.relative_to(extracted_dir).as_posix().lower()
    ext = path.suffix.lower()
    lossless_rank = 0 if ext in {".png", ".bmp", ".tif", ".tiff"} else 1
    if any(kw in rel_lower for kw in ("binary", "bin_mask", "binmask")):
        kind_rank = 0
    elif any(kw in rel_lower for kw in ("mask", "gt", "ground_truth", "label", "maska")):
        kind_rank = 1
    else:
        kind_rank = 2
    return (lossless_rank, kind_rank, rel_lower)


def _estimate_image_is_mask(path: Path) -> bool:
    """Heuristic fallback: masks have far fewer unique values/colors than RGB photographs."""
    with Image.open(path) as pil_img:
        mode = pil_img.mode
        if mode in {"1", "P"}:
            return True
        # Downsample large images cheaply with nearest-neighbor to preserve discrete values.
        w, h = pil_img.size
        if max(w, h) > 256:
            scale = 256.0 / float(max(w, h))
            pil_small = pil_img.resize(
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                resample=Image.Resampling.NEAREST,
            )
        else:
            pil_small = pil_img
        arr = np.asarray(pil_small)
        if arr.ndim == 2:
            return int(np.unique(arr).size) <= 16
        rgb = arr[:, :, :3].reshape(-1, 3)
        unique_colors = np.unique(rgb, axis=0)
        return int(unique_colors.shape[0]) <= 16


def discover_image_mask_pairs(extracted_dir: Path) -> list[tuple[Path, Path]]:
    """Recursively discover paired `(image_path, mask_path)` files in `extracted_dir`.

    Supports:
    - Parallel directory trees (`images/` vs `masks/`, `train/img/` vs `train/gt/`, Czech names).
    - Co-located suffix/prefix naming (`001.jpg` + `001_mask.png`, `img_01.png` + `mask_01.png`).
    - Automatic pixel-cardinality fallback when folders lack standard image/mask keywords.
    """
    if not extracted_dir.exists():
        raise FileNotFoundError(f"Extracted directory does not exist: {extracted_dir}")

    all_files: list[Path] = sorted(
        (
            p
            for p in extracted_dir.rglob("*")
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in IMAGE_EXTENSIONS
            and not _is_ignored_member(p.relative_to(extracted_dir).parts)
        ),
        key=lambda p: p.relative_to(extracted_dir).as_posix(),
    )

    if not all_files:
        raise FileNotFoundError(f"No image files discovered under {extracted_dir}")

    images_by_key: dict[tuple[tuple[str, ...], str], list[Path]] = {}
    masks_by_key: dict[tuple[tuple[str, ...], str], list[Path]] = {}
    untagged_by_key: dict[tuple[tuple[str, ...], str], list[Path]] = {}

    for path in all_files:
        rel_parts = path.relative_to(extracted_dir).parts
        dir_parts = rel_parts[:-1]

        dir_role: str | None = None
        ignored = False
        kept_dirs: list[str] = []
        for d in dir_parts:
            cls = _classify_dir_component(d)
            if cls == "ignore":
                ignored = True
                break
            if cls in {"mask", "image"}:
                # Innermost classified directory takes precedence over outer container names.
                dir_role = cls
            else:
                kept_dirs.append(d.lower())

        if ignored:
            continue

        norm_stem, stem_role = _normalize_stem(path.stem)
        role = stem_role if stem_role is not None else dir_role
        key = (tuple(kept_dirs), norm_stem)

        if role == "mask":
            masks_by_key.setdefault(key, []).append(path)
        elif role == "image":
            images_by_key.setdefault(key, []).append(path)
        else:
            untagged_by_key.setdefault(key, []).append(path)

    # Merge untagged files with known counterpart keys (e.g., photos at root + masks/ subdir).
    for key, paths in untagged_by_key.items():
        if key in masks_by_key and key not in images_by_key:
            images_by_key.setdefault(key, []).extend(paths)
        elif key in images_by_key and key not in masks_by_key:
            masks_by_key.setdefault(key, []).extend(paths)

    pairs: list[tuple[Path, Path]] = []
    matched_keys = sorted(set(images_by_key.keys()) & set(masks_by_key.keys()))
    for key in matched_keys:
        img_candidates = sorted(
            images_by_key[key],
            key=lambda p: p.relative_to(extracted_dir).as_posix(),
        )
        msk_candidates = sorted(
            masks_by_key[key],
            key=lambda p: _mask_preference_score(p, extracted_dir),
        )
        img_path = img_candidates[0]
        msk_path = next((m for m in msk_candidates if m != img_path), None)
        if msk_path is not None:
            pairs.append((img_path, msk_path))

    # Secondary matching pass: match across different parent folder depths by unique norm_stem
    # when structural group paths differ (e.g., `dataset/raw_photos/001.jpg` + `annotations/001.png`).
    if not pairs and images_by_key and masks_by_key:
        imgs_by_stem: dict[str, list[Path]] = {}
        msks_by_stem: dict[str, list[Path]] = {}
        for (_, stem), paths in images_by_key.items():
            imgs_by_stem.setdefault(stem, []).extend(paths)
        for (_, stem), paths in masks_by_key.items():
            msks_by_stem.setdefault(stem, []).extend(paths)

        for stem in sorted(set(imgs_by_stem.keys()) & set(msks_by_stem.keys())):
            if len(imgs_by_stem[stem]) == 1:
                img_path = imgs_by_stem[stem][0]
                msk_path = sorted(
                    msks_by_stem[stem],
                    key=lambda p: _mask_preference_score(p, extracted_dir),
                )[0]
                if img_path != msk_path:
                    pairs.append((img_path, msk_path))

    # Fallback pass: non-standard folder names where pairing must use pixel-cardinality inspection.
    if not pairs:
        by_stem: dict[str, list[Path]] = {}
        for path in all_files:
            rel_parts = path.relative_to(extracted_dir).parts
            if any(_classify_dir_component(d) == "ignore" for d in rel_parts[:-1]):
                continue
            norm_stem, _ = _normalize_stem(path.stem)
            by_stem.setdefault(norm_stem, []).append(path)

        dir_mask_votes: dict[Path, list[bool]] = {}
        paired_stems = [s for s, paths in sorted(by_stem.items()) if len(paths) >= 2]
        for stem in paired_stems[:24]:
            for p in by_stem[stem]:
                dir_mask_votes.setdefault(p.parent, []).append(_estimate_image_is_mask(p))

        dir_is_mask: dict[Path, bool] = {
            d: (sum(votes) / len(votes)) >= 0.5 for d, votes in dir_mask_votes.items() if votes
        }

        for stem in paired_stems:
            candidates = sorted(
                by_stem[stem],
                key=lambda p: p.relative_to(extracted_dir).as_posix(),
            )
            mask_cands = [p for p in candidates if dir_is_mask.get(p.parent, False)]
            img_cands = [p for p in candidates if not dir_is_mask.get(p.parent, False)]
            if img_cands and mask_cands:
                pairs.append(
                    (
                        img_cands[0],
                        sorted(
                            mask_cands,
                            key=lambda p: _mask_preference_score(p, extracted_dir),
                        )[0],
                    )
                )

    pairs.sort(key=lambda pair: pair[0].relative_to(extracted_dir).as_posix())
    return pairs


def inspect_and_binarize_mask(mask_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a raw mask, inspect its exact mode/channels/unique values, and binarize to {0, 1}.

    Binarization rule:
    - Any non-zero foreground pixel maps to class `1` (Corroded), `0` = Background.
    - Handles single-channel (`1`, `L`, `I`, `I;16`), palette (`P`), `RGB`, and `RGBA` masks.
    - Guards against JPEG compression ringing if a binary mask was saved in a lossy format.
    """
    is_lossy = mask_path.suffix.lower() in LOSSY_EXTENSIONS

    with Image.open(mask_path) as pil_mask:
        mode = pil_mask.mode
        arr = np.asarray(pil_mask)

    orig_shape = [int(dim) for dim in arr.shape]
    num_channels = 1 if arr.ndim == 2 else int(arr.shape[2])
    binarization_rule = "nonzero"

    if mode == "1":
        binary = (arr.astype(np.uint8) > 0).astype(np.uint8)
        unique_values: list[Any] = [int(v) for v in np.unique(binary)]
    elif mode == "P":
        unique_vals = np.unique(arr)
        unique_values = [int(v) for v in unique_vals[:32]]
        binary = (arr > 0).astype(np.uint8)
    elif arr.ndim == 2:
        unique_vals = np.unique(arr)
        unique_values = [int(v) for v in unique_vals[:32]]
        if is_lossy and unique_vals.size > 16 and float(unique_vals.max()) > 127.0:
            binary = (arr >= 128).astype(np.uint8)
            binarization_rule = "lossy_threshold_128"
        else:
            binary = (arr > 0).astype(np.uint8)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        flat_rgb = arr.reshape(-1, 3)
        unique_rgb = np.unique(flat_rgb, axis=0)
        unique_values = [[int(c) for c in row] for row in unique_rgb[:32]]
        if is_lossy and unique_rgb.shape[0] > 16 and int(arr.max()) > 127:
            binary = np.any(arr >= 128, axis=-1).astype(np.uint8)
            binarization_rule = "lossy_rgb_threshold_128"
        else:
            binary = np.any(arr > 0, axis=-1).astype(np.uint8)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        rgb = arr[:, :, :3]
        alpha = arr[:, :, 3]
        flat_rgba = arr.reshape(-1, 4)
        unique_rgba = np.unique(flat_rgba, axis=0)
        unique_values = [[int(c) for c in row] for row in unique_rgba[:32]]

        alpha_constant = bool(np.all(alpha == alpha.flat[0]))
        if alpha_constant:
            binary = np.any(rgb > 0, axis=-1).astype(np.uint8)
            binarization_rule = "rgba_rgb_nonzero_constant_alpha"
        elif bool(np.all(rgb[alpha > 0] == 0)):
            binary = (alpha > 0).astype(np.uint8)
            binarization_rule = "rgba_alpha_nonzero"
        else:
            binary = ((alpha > 0) & np.any(rgb > 0, axis=-1)).astype(np.uint8)
            binarization_rule = "rgba_alpha_and_rgb_nonzero"
    else:
        raise ValueError(f"Unsupported mask shape {arr.shape} (mode={mode}) in {mask_path}")

    info: dict[str, Any] = {
        "mode": mode,
        "channels": num_channels,
        "orig_shape": orig_shape,
        "unique_value_count": int(len(unique_values)),
        "unique_values_sample": unique_values,
        "binarization_rule": binarization_rule,
    }
    return binary, info


def _read_bgr_image(image_path: Path) -> np.ndarray:
    """Read an image into uint8 BGR format using OpenCV with a PIL fallback."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is not None:
        return bgr
    with Image.open(image_path) as pil_img:
        rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def build_external_manifest(
    extracted_dir: Path,
    processed_dir: Path,
    manifest_path: Path,
    image_size: int = DEFAULT_IMAGE_SIZE,
    record_id: int = ZENODO_RECORD_ID,
) -> dict[str, Any]:
    """Discover pairs, standardize to 512x512 binary masks, and write manifest.json."""
    pairs = discover_image_mask_pairs(extracted_dir)
    if not pairs:
        raise RuntimeError(
            f"Could not discover any paired (image, mask) files under {extracted_dir}. "
            "Check the extracted folder structure."
        )

    out_img_dir = processed_dir / "images"
    out_msk_dir = processed_dir / "masks"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_msk_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    samples: list[dict[str, Any]] = []
    observed_modes: set[str] = set()
    observed_channels: set[int] = set()
    observed_rules: set[str] = set()
    observed_unique_values: list[Any] = []
    seen_unique_repr: set[str] = set()

    total_pixels_all = 0
    corroded_pixels_all = 0
    corroded_image_count = 0
    per_image_pcts: list[float] = []
    shape_mismatch_warnings: list[str] = []

    for idx, (src_img_path, src_msk_path) in enumerate(pairs, start=1):
        sample_id = f"ostrava_{idx:04d}"

        bgr = _read_bgr_image(src_img_path)
        orig_img_shape = [int(d) for d in bgr.shape]

        binary_mask, mask_info = inspect_and_binarize_mask(src_msk_path)
        orig_msk_hw = (int(binary_mask.shape[0]), int(binary_mask.shape[1]))
        orig_img_hw = (int(bgr.shape[0]), int(bgr.shape[1]))

        if orig_img_hw != orig_msk_hw:
            shape_mismatch_warnings.append(
                f"{sample_id}: image={orig_img_hw} vs mask={orig_msk_hw} "
                f"({src_img_path.name}, {src_msk_path.name})"
            )

        observed_modes.add(str(mask_info["mode"]))
        observed_channels.add(int(mask_info["channels"]))
        observed_rules.add(str(mask_info["binarization_rule"]))
        for val in mask_info["unique_values_sample"]:
            key_repr = json.dumps(val)
            if key_repr not in seen_unique_repr and len(observed_unique_values) < 64:
                seen_unique_repr.add(key_repr)
                observed_unique_values.append(val)

        if orig_img_hw != (image_size, image_size):
            bgr_resized = cv2.resize(
                bgr, (image_size, image_size), interpolation=cv2.INTER_LINEAR
            )
        else:
            bgr_resized = bgr

        if orig_msk_hw != (image_size, image_size):
            mask_resized = cv2.resize(
                binary_mask, (image_size, image_size), interpolation=cv2.INTER_NEAREST
            )
        else:
            mask_resized = binary_mask

        mask_resized = (mask_resized > 0).astype(np.uint8)

        out_img_path = out_img_dir / f"{sample_id}.png"
        out_msk_path = out_msk_dir / f"{sample_id}.png"

        if not cv2.imwrite(str(out_img_path), bgr_resized):
            raise RuntimeError(f"Failed to write resized image: {out_img_path}")
        Image.fromarray(mask_resized, mode="L").save(out_msk_path)

        total_px = int(mask_resized.size)
        corroded_px = int(np.count_nonzero(mask_resized == 1))
        corrosion_pct = 100.0 * float(corroded_px) / float(total_px)

        total_pixels_all += total_px
        corroded_pixels_all += corroded_px
        if corroded_px > 0:
            corroded_image_count += 1
        per_image_pcts.append(corrosion_pct)

        samples.append(
            {
                "id": sample_id,
                "source_stem": src_img_path.stem,
                "source_image": src_img_path.as_posix(),
                "source_mask": src_msk_path.as_posix(),
                "orig_image_shape": orig_img_shape,
                "orig_mask_shape": mask_info["orig_shape"],
                "orig_mask_mode": mask_info["mode"],
                "orig_mask_channels": mask_info["channels"],
                "orig_mask_unique_values": mask_info["unique_values_sample"],
                "binarization_rule": mask_info["binarization_rule"],
                "image": out_img_path.as_posix(),
                "mask": out_msk_path.as_posix(),
                "total_pixels": total_px,
                "corrosion_pixels": corroded_px,
                "corrosion_pct": round(corrosion_pct, 4),
                "has_corrosion": corroded_px > 0,
            }
        )

    overall_corrosion_pct = (
        100.0 * float(corroded_pixels_all) / float(total_pixels_all)
        if total_pixels_all > 0
        else 0.0
    )

    manifest: dict[str, Any] = {
        "dataset_name": DATASET_NAME,
        "zenodo_record_id": record_id,
        "doi": ZENODO_DOI,
        "zenodo_api_url": ZENODO_API_TEMPLATE.format(record_id=record_id),
        "image_size": image_size,
        "classes": {
            "0": "Background / Intact",
            "1": "Corroded",
        },
        "extracted_dir": extracted_dir.as_posix(),
        "processed_dir": processed_dir.as_posix(),
        "total_pairs": len(samples),
        "corroded_image_count": corroded_image_count,
        "background_only_image_count": len(samples) - corroded_image_count,
        "total_pixels": total_pixels_all,
        "corroded_pixels": corroded_pixels_all,
        "background_pixels": total_pixels_all - corroded_pixels_all,
        "overall_corrosion_pixel_pct": round(overall_corrosion_pct, 4),
        "per_image_corrosion_pct_stats": {
            "mean": round(float(statistics.fmean(per_image_pcts)), 4),
            "median": round(float(statistics.median(per_image_pcts)), 4),
            "min": round(float(min(per_image_pcts)), 4),
            "max": round(float(max(per_image_pcts)), 4),
        },
        "raw_mask_inspection": {
            "modes": sorted(observed_modes),
            "channels": sorted(observed_channels),
            "binarization_rules": sorted(observed_rules),
            "unique_values_sample": observed_unique_values,
            "shape_mismatch_count": len(shape_mismatch_warnings),
            "shape_mismatch_warnings": shape_mismatch_warnings[:20],
        },
        "samples": samples,
    }

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[manifest] Processed {len(samples)} pairs -> {manifest_path} "
        f"(overall corrosion={overall_corrosion_pct:.2f}%, "
        f"corroded images={corroded_image_count}/{len(samples)}, "
        f"raw mask modes={sorted(observed_modes)})"
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Download and/or build a standardized 512x512 binary manifest for the "
            "Ostrava external industrial corrosion dataset (Zenodo 11235637)."
        )
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Query Zenodo API, verify MD5 checksums, download files, and extract archives.",
    )
    parser.add_argument(
        "--build-manifest",
        action="store_true",
        help=(
            "Offline step: recursively discover (image, mask) pairs in extracted_dir, "
            "binarize masks to {0, 1}, resize to 512x512, and write manifest.json."
        ),
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=DEFAULT_BASE_DIR,
        help="Base output directory (default: data/external_ostrava).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Override raw download directory (default: <base-dir>/raw).",
    )
    parser.add_argument(
        "--extracted-dir",
        type=Path,
        default=None,
        help="Override extracted dataset directory (default: <base-dir>/extracted).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Override resized 512x512 output directory (default: <base-dir>/processed).",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=None,
        help="Override output manifest JSON path (default: <base-dir>/manifest.json).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help="Target square image/mask size in pixels (default: 512).",
    )
    parser.add_argument(
        "--zenodo-record-id",
        type=int,
        default=ZENODO_RECORD_ID,
        help="Zenodo record ID to query (default: 11235637).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    run_download = bool(args.download)
    run_manifest = bool(args.build_manifest)
    if not run_download and not run_manifest:
        run_download = True
        run_manifest = True

    base_dir: Path = args.base_dir
    raw_dir: Path = args.raw_dir if args.raw_dir is not None else base_dir / "raw"
    extracted_dir: Path = (
        args.extracted_dir if args.extracted_dir is not None else base_dir / "extracted"
    )
    processed_dir: Path = (
        args.processed_dir if args.processed_dir is not None else base_dir / "processed"
    )
    manifest_path: Path = (
        args.manifest_path if args.manifest_path is not None else base_dir / "manifest.json"
    )

    if run_download:
        meta = download_ostrava_dataset(
            raw_dir=raw_dir,
            extracted_dir=extracted_dir,
            record_id=int(args.zenodo_record_id),
        )
        title = (meta.get("metadata") or {}).get("title", DATASET_NAME)
        print(f"[done] Downloaded and extracted: {title}")

    if run_manifest:
        build_external_manifest(
            extracted_dir=extracted_dir,
            processed_dir=processed_dir,
            manifest_path=manifest_path,
            image_size=int(args.image_size),
            record_id=int(args.zenodo_record_id),
        )


if __name__ == "__main__":
    main()
