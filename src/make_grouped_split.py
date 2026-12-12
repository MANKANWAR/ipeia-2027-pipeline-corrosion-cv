"""Leakage-safe, inspection-session-grouped 70/15/15 split for the VT corrosion dataset.

Motivation (see docs/research_review): the VT dataset is drawn from VDOT bridge
inspection reports and contains consecutive frames of the same bearing / girder
captured in one session (e.g. `vt_train_119` and `vt_train_120`). The original
image-level stratified split (`data/splits/splits.json`) places 36/66 test images
in the same session as at least one training image, which inflates in-domain
scores. This script groups images into inspection sessions and splits by group.

Session grouping heuristic (conservative, documented):
  1. Images are numbered in collection order within each source folder. A
     *session run* is a maximal run of consecutive file numbers that share the
     identical original camera resolution (different reports used different
     cameras / export settings, so a resolution change marks a session boundary).
  2. Any two images whose ImageNet ResNet34 global embeddings have cosine
     similarity >= `--emb-thresh` (default 0.90, above the 99.9th percentile of
     all pairs) are additionally linked, catching revisits across runs.
  3. Connected components of (1) U (2) are the groups.

Groups are then assigned to train/val/test with a deterministic search over
seeded permutations that (a) hits the 308/66/66 image budget within +-2 images
and (b) best matches the overall per-split mean degradation / active-corrosion
pixel fractions and strat-label proportions.

Outputs:
  - data/splits/session_groups.json
  - data/splits/splits_v3_grouped.json  (same record schema as splits.json)
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


ORIG_ROOT = Path("data/raw/extracted/Corrosion Condition State Classification/original")


def original_size(rec_id: str) -> tuple[int, int]:
    src = "Train" if rec_id.startswith("vt_train") else "Test"
    num = int(rec_id.split("_")[-1])
    cands = list((ORIG_ROOT / src / "images").glob(f"{num}.*"))
    if len(cands) != 1:
        raise FileNotFoundError(f"Original image for {rec_id} not found uniquely: {cands}")
    with Image.open(cands[0]) as im:
        return im.size


def compute_embeddings(records: list[dict[str, Any]]) -> np.ndarray:
    import segmentation_models_pytorch as smp
    import torch

    from src.train_segmentation import normalize_rgb

    enc = smp.encoders.get_encoder("resnet34", in_channels=3, depth=5, weights="imagenet").eval()
    feats = []
    with torch.no_grad():
        for r in records:
            rgb = cv2.cvtColor(cv2.resize(cv2.imread(r["image"]), (256, 256)), cv2.COLOR_BGR2RGB)
            f = enc(normalize_rgb(rgb)[None])[-1]
            g = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)[0]
            feats.append(torch.nn.functional.normalize(g, dim=0).numpy())
    return np.stack(feats)


class UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {i: i for i in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def build_groups(records: list[dict[str, Any]], emb_thresh: float) -> tuple[dict[str, str], dict[str, Any]]:
    ids = [r["id"] for r in records]
    sizes = {i: original_size(i) for i in ids}
    uf = UnionFind(ids)

    n_run_links = 0
    for prefix in ("vt_train", "vt_test"):
        ordered = sorted([i for i in ids if i.startswith(prefix)], key=lambda s: int(s.split("_")[-1]))
        for a, b in zip(ordered[:-1], ordered[1:]):
            consecutive = int(b.split("_")[-1]) == int(a.split("_")[-1]) + 1
            if consecutive and sizes[a] == sizes[b]:
                uf.union(a, b)
                n_run_links += 1

    emb = compute_embeddings(records)
    sim = emb @ emb.T
    n_emb_links = 0
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if sim[i, j] >= emb_thresh:
                if uf.find(ids[i]) != uf.find(ids[j]):
                    n_emb_links += 1
                uf.union(ids[i], ids[j])

    roots = {i: uf.find(i) for i in ids}
    canon = {r: f"g{k:03d}" for k, r in enumerate(sorted(set(roots.values())))}
    groups = {i: canon[roots[i]] for i in ids}
    diag = {
        "n_images": len(ids),
        "n_groups": len(set(groups.values())),
        "n_run_links": n_run_links,
        "n_extra_embedding_links": n_emb_links,
        "embedding_threshold": emb_thresh,
        "group_size_histogram": dict(sorted(collections.Counter(collections.Counter(groups.values()).values()).items())),
        "original_sizes": {i: list(s) for i, s in sizes.items()},
    }
    return groups, diag


def search_group_split(
    records: list[dict[str, Any]],
    groups: dict[str, str],
    seed: int,
    targets: tuple[int, int, int] = (308, 66, 66),
    n_trials: int = 20000,
    tol: int = 2,
) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    by_group: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        by_group[groups[r["id"]]].append(r)
    gkeys = sorted(by_group)

    def stats(recs: list[dict[str, Any]]) -> np.ndarray:
        labels = collections.Counter(r["strat_label"] for r in recs)
        n = max(1, len(recs))
        return np.array([
            np.mean([r["pct_degradation"] for r in recs]) / 100.0,
            np.mean([r["pct_active"] for r in recs]) / 100.0,
            labels["0_intact"] / n,
            labels["1_degrad"] / n,
            labels["2_active"] / n,
        ])

    overall = stats(records)
    best, best_cost = None, np.inf
    for _ in range(n_trials):
        perm = rng.permutation(len(gkeys))
        assign: dict[str, list[str]] = {"test": [], "val": [], "train": []}
        counts = {"test": 0, "val": 0}
        for gi in perm:
            g = gkeys[gi]
            sz = len(by_group[g])
            if counts["test"] + sz <= targets[2] + tol and counts["test"] < targets[2] - tol:
                assign["test"].append(g)
                counts["test"] += sz
            elif counts["val"] + sz <= targets[1] + tol and counts["val"] < targets[1] - tol:
                assign["val"].append(g)
                counts["val"] += sz
            else:
                assign["train"].append(g)
        if abs(counts["test"] - targets[2]) > tol or abs(counts["val"] - targets[1]) > tol:
            continue
        cost = 0.0
        for s in ("val", "test"):
            recs = [r for g in assign[s] for r in by_group[g]]
            cost += float(np.sum((stats(recs) - overall) ** 2))
        cost += 1e-4 * (abs(counts["test"] - targets[2]) + abs(counts["val"] - targets[1]))
        if cost < best_cost:
            best_cost, best = cost, assign
    if best is None:
        raise RuntimeError("No feasible grouped split found; increase n_trials or tol.")
    return {s: sorted(r["id"] for g in best[s] for r in by_group[g]) for s in best}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-splits", type=Path, default=Path("data/splits/splits.json"))
    ap.add_argument("--out", type=Path, default=Path("data/splits/splits_v3_grouped.json"))
    ap.add_argument("--groups-out", type=Path, default=Path("data/splits/session_groups.json"))
    ap.add_argument("--emb-thresh", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    base = json.loads(args.base_splits.read_text(encoding="utf-8"))
    records = [r for s in ("train", "val", "test") for r in base["splits"][s]]
    rec_by_id = {r["id"]: r for r in records}

    groups, diag = build_groups(records, args.emb_thresh)
    split_ids = search_group_split(records, groups, seed=args.seed)

    # Leakage audit for old vs new split
    def leak(split_map: dict[str, list[str]]) -> dict[str, int]:
        train_groups = {groups[i] for i in split_map["train"]}
        return {s: int(sum(groups[i] in train_groups for i in split_map[s])) for s in ("val", "test")}

    old_map = {s: [r["id"] for r in base["splits"][s]] for s in ("train", "val", "test")}
    diag["old_split_images_sharing_session_with_train"] = leak(old_map)
    diag["new_split_images_sharing_session_with_train"] = leak(split_ids)

    out = {
        "seed": args.seed,
        "protocol": "v3_session_grouped",
        "grouping": "consecutive-number same-resolution runs U ImageNet-R34 cosine>=%.2f" % args.emb_thresh,
        "split_counts": {s: len(v) for s, v in split_ids.items()},
        "splits": {s: [rec_by_id[i] for i in split_ids[s]] for s in ("train", "val", "test")},
    }
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    args.groups_out.write_text(json.dumps({"groups": groups, "diagnostics": diag}, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in diag.items() if k != "original_sizes"}, indent=2))
    print("split_counts:", out["split_counts"])
    for s in ("train", "val", "test"):
        recs = out["splits"][s]
        print(
            f"  {s:5s} n={len(recs):3d} | mean degr={np.mean([r['pct_degradation'] for r in recs]):.2f}% "
            f"| mean active={np.mean([r['pct_active'] for r in recs]):.2f}% "
            f"| labels={dict(collections.Counter(r['strat_label'] for r in recs))}"
        )


if __name__ == "__main__":
    main()
