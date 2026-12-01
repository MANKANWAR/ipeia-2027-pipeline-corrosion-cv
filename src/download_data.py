"""Download and extract the open-access Corrosion Condition State dataset.

Primary source:
    Bianchi, E., & Hebdon, M. (2021). Corrosion Condition State Semantic
    Segmentation Dataset. University Libraries, Virginia Tech.
    DOI: 10.7294/16624663 (Figshare article ID 16624663).

Fallback source (only used if primary API is unavailable):
    Zenodo record 11235637 (Corrosion in Industrial Complexes in Ostrava).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import requests
import yaml


FIGSHARE_API_URLS = [
    "https://api.figshare.com/v2/articles/{article_id}",
    "https://data.lib.vt.edu/api/articles/{article_id}",
]
ZENODO_FALLBACK_URL = "https://zenodo.org/api/records/11235637"


def md5_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hexadecimal MD5 digest for a downloaded file."""
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_json(url: str, timeout: int = 30) -> dict[str, Any]:
    """Fetch JSON payload from a REST API endpoint."""
    resp = requests.get(
        url,
        timeout=timeout,
        headers={"User-Agent": "IPEIA-2027-Corrosion-Research/1.0"},
    )
    resp.raise_for_status()
    return resp.json()


def download_file(url: str, dest: Path, expected_md5: str | None = None) -> Path:
    """Stream a remote file to disk with optional MD5 verification."""
    if dest.exists() and expected_md5:
        if md5_file(dest).lower() == expected_md5.lower():
            print(f"[skip] {dest.name} already exists and matches MD5 {expected_md5}")
            return dest

    print(f"[download] {url} -> {dest}")
    with requests.get(
        url,
        stream=True,
        timeout=60,
        allow_redirects=True,
        headers={"User-Agent": "IPEIA-2027-Corrosion-Research/1.0"},
    ) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        next_report = 10
        with dest.open("wb") as fh:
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

    if expected_md5:
        actual = md5_file(dest)
        if actual.lower() != expected_md5.lower():
            raise RuntimeError(
                f"MD5 mismatch for {dest}: expected {expected_md5}, got {actual}"
            )
        print(f"[verified] {dest.name} MD5 = {actual}")
    return dest


def extract_archive(archive_path: Path, extract_dir: Path) -> None:
    """Extract .zip or .tar.* archives into extract_dir."""
    name = archive_path.name.lower()
    if name.endswith(".zip"):
        print(f"[extract] Unzipping {archive_path.name} -> {extract_dir}")
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(extract_dir)
    elif name.endswith((".tar.gz", ".tgz", ".tar")):
        print(f"[extract] Untarring {archive_path.name} -> {extract_dir}")
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(extract_dir)
    else:
        print(f"[info] Non-archive file kept as-is: {archive_path.name}")


def download_primary_figshare(article_id: int, raw_dir: Path) -> dict[str, Any]:
    """Query Figshare / Virginia Tech repository API and download dataset files."""
    metadata: dict[str, Any] | None = None
    last_err: Exception | None = None
    for tmpl in FIGSHARE_API_URLS:
        url = tmpl.format(article_id=article_id)
        try:
            print(f"[api] Querying {url}")
            metadata = fetch_json(url)
            break
        except Exception as exc:
            last_err = exc
            print(f"[warn] API query failed for {url}: {exc}")

    if metadata is None:
        raise RuntimeError(f"All Figshare API endpoints failed: {last_err}")

    meta_path = raw_dir / "dataset_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[saved] Metadata -> {meta_path}")

    files = metadata.get("files", [])
    if not files:
        raise RuntimeError("No files found in Figshare metadata response.")

    extract_dir = raw_dir / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)

    for entry in files:
        fname = entry["name"]
        dl_url = entry["download_url"]
        expected_md5 = entry.get("computed_md5") or entry.get("supplied_md5")
        dest = raw_dir / fname
        download_file(dl_url, dest, expected_md5=expected_md5)
        extract_archive(dest, extract_dir)

    return metadata


def download_zenodo_fallback(raw_dir: Path) -> dict[str, Any]:
    """Fallback downloader for Zenodo record 11235637."""
    print(f"[api] Querying Zenodo fallback {ZENODO_FALLBACK_URL}")
    metadata = fetch_json(ZENODO_FALLBACK_URL)
    meta_path = raw_dir / "dataset_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    extract_dir = raw_dir / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)

    for entry in metadata.get("files", []):
        fname = entry["key"]
        dl_url = entry["links"]["self"]
        checksum = entry.get("checksum", "")
        expected_md5 = checksum.split("md5:")[-1] if checksum.startswith("md5:") else None
        dest = raw_dir / fname
        download_file(dl_url, dest, expected_md5=expected_md5)
        extract_archive(dest, extract_dir)

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Download open-access corrosion dataset.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw_dir = Path(cfg["dataset"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    article_id = int(cfg["dataset"]["figshare_article_id"])

    try:
        meta = download_primary_figshare(article_id, raw_dir)
        print(
            f"[done] Downloaded primary dataset: {meta.get('title')} "
            f"(License: {meta.get('license', {}).get('name', 'unknown')})"
        )
    except Exception as primary_exc:
        print(f"[warn] Primary Figshare download failed: {primary_exc}")
        print("[fallback] Trying Zenodo record 11235637...")
        meta = download_zenodo_fallback(raw_dir)
        print(f"[done] Downloaded Zenodo fallback dataset: {meta.get('metadata', {}).get('title')}")


if __name__ == "__main__":
    main()
