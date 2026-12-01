"""Decode the four benchmarks once into uint8 .npy caches and write the split manifests (deblur/datasets.py).

  python scripts/prep_datasets.py                                   # all datasets, train and test
  python scripts/prep_datasets.py --datasets gopro
  python scripts/prep_datasets.py --datasets realblur_j --splits test
  python scripts/prep_datasets.py --check_only                      # no writing: counts, sizes, input PSNR

For each dataset/split: discover the official pairs (deblur.datasets.discover), check the pair count against the
published split size, verify that every blur image has a ground truth of the same size, write
<cache>/<dataset>/<split>/<key>.{blur,sharp}.npy (HWC uint8 RGB; atomic rename; existing files are kept unless
--force) and then the manifest <cache>/<dataset>/<split>.tsv. Prints counts, image-size statistics and the input
baseline (blur vs sharp PSNR / SSIM on a sample). For GoPro it also checks the dev / train_nodev split.

Raw archives are untrusted data: only image files are read (PIL), nothing in them is executed.
"""
import argparse
import collections
import csv
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deblur.datasets import (CACHED_SPLITS, DATASETS, GOPRO_DEV_SEQS, SPLIT_SIZES, cache_path,  # noqa: E402
                             discover, list_items, load_pair, load_rgb_u8, manifest_path)
from deblur.metrics import psnr_ssim_np  # noqa: E402


def _save_atomic(path, arr):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def _job(a):
    """Load one pair, check sizes, write the caches. Returns (key, blur shape, sharp shape, status)."""
    dataset, split, key, b_src, s_src, force, write = a
    pb, ps = cache_path(dataset, split, key, "blur"), cache_path(dataset, split, key, "sharp")
    if write and not force and pb.is_file() and ps.is_file():
        b, s = np.load(pb, mmap_mode="r"), np.load(ps, mmap_mode="r")
        return key, b.shape, s.shape, "kept"
    b, s = load_rgb_u8(b_src), load_rgb_u8(s_src)
    if write and b.shape == s.shape:
        pb.parent.mkdir(parents=True, exist_ok=True)
        _save_atomic(pb, b)
        _save_atomic(ps, s)
    return key, b.shape, s.shape, "written" if write else "read"


def prep(dataset, split, args):
    pairs = discover(dataset, split)
    if len(pairs) != SPLIT_SIZES[(dataset, split)]:
        raise RuntimeError(f"{dataset}/{split}: {len(pairs)} pairs, expected {SPLIT_SIZES[(dataset, split)]}")
    print(f"\n== {dataset}/{split}: {len(pairs)} pairs  (e.g. {pairs[0][0]}: {pairs[0][1]})", flush=True)
    if dataset == "hide":  # cross-check the directory scan against the official HIDE_dataset/{train,test}.txt
        lst = Path(pairs[0][2]).parent.parent / f"{split}.txt"
        names = {ln.strip() for ln in lst.read_text().splitlines() if ln.strip()}
        assert names == {Path(b).name for _, b, _ in pairs}, f"{dataset}/{split} differs from {lst}"
        print(f"  matches official {lst.name} ({len(names)} names)", flush=True)
    jobs = [(dataset, split, k, str(b), str(s), args.force, not args.check_only) for k, b, s in pairs]
    with Pool(args.workers) as pool:
        res = pool.map(_job, jobs, chunksize=4)
    bad = [(k, bs, ss) for k, bs, ss, _ in res if bs != ss or len(bs) != 3 or bs[2] != 3]
    if bad:
        raise RuntimeError(f"{dataset}/{split}: {len(bad)} blur/GT size mismatches, e.g. {bad[:5]}")
    st = collections.Counter(r[3] for r in res)
    sizes = collections.Counter(f"{r[1][1]}x{r[1][0]}" for r in res)  # W x H
    hs, ws = np.array([r[1][0] for r in res]), np.array([r[1][1] for r in res])
    print(f"  status {dict(st)}; all blur/GT sizes match", flush=True)
    print(f"  H min/median/max {hs.min()}/{int(np.median(hs))}/{hs.max()}, W {ws.min()}/{int(np.median(ws))}/{ws.max()};"
          f" {len(sizes)} distinct sizes, top: {sizes.most_common(4)}; <256 px side: {int(((hs < 256) | (ws < 256)).sum())}")
    if not args.check_only:
        mf = manifest_path(dataset, split)
        mf.parent.mkdir(parents=True, exist_ok=True)
        tmp = mf.with_suffix(".tsv.tmp")
        with open(tmp, "w", newline="") as f:
            csv.writer(f, delimiter="\t", lineterminator="\n").writerows([(k, str(b), str(s)) for k, b, s in pairs])
        os.replace(tmp, mf)
        print(f"  manifest {mf}", flush=True)


def _psnr_item(it):
    b, s = load_pair(it) if Path(it["blur"]).is_file() else (load_rgb_u8(it["blur_src"]), load_rgb_u8(it["sharp_src"]))
    return psnr_ssim_np(b, s)


def input_baseline(dataset, split, args):
    try:
        items = list_items(dataset, split)
    except FileNotFoundError:  # --check_only before any cache exists: read the raw images
        items = [{"blur": Path("/nonexistent"), "blur_src": b, "sharp_src": s} for _, b, s in discover(dataset, split)]
    sel = items[:: max(1, len(items) // args.psnr_n)][: args.psnr_n]
    with Pool(args.workers) as pool:
        r = np.array(pool.map(_psnr_item, sel))
    print(f"  input baseline {dataset}/{split} (blur vs sharp, {len(sel)}/{len(items)} imgs): "
          f"PSNR {r[:, 0].mean():.2f} dB  SSIM {r[:, 1].mean():.4f}", flush=True)


def gopro_split_check():
    """dev / train_nodev partition the training set and share no scene (GOPR id) with each other or with test."""
    print("\n== GoPro dev / train_nodev split", flush=True)
    dev, nodev, tr = (list_items("gopro", s) for s in ("dev", "train_nodev", "train"))
    assert sorted({it["key"].split("/")[0] for it in dev}) == sorted(GOPRO_DEV_SEQS)
    assert len(dev) + len(nodev) == len(tr) and not {it["key"] for it in dev} & {it["key"] for it in nodev}
    scenes = lambda its: {it["key"][:8] for it in its}  # noqa: E731
    assert not scenes(dev) & scenes(nodev) and not scenes(dev) & scenes(list_items("gopro", "test")), "scene leak"
    per = collections.Counter(it["key"].split("/")[0] for it in dev)
    print(f"  dev {len(dev)} ({dict(per)}), train_nodev {len(nodev)}; dev scenes disjoint from train_nodev and test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--splits", nargs="+", default=["train", "test"], choices=["train", "test"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true", help="rewrite existing cache files")
    ap.add_argument("--check_only", action="store_true", help="read and verify only, write nothing")
    ap.add_argument("--psnr_n", type=int, default=200, help="images per split for the input-baseline PSNR")
    args = ap.parse_args()
    for ds, sp in CACHED_SPLITS:
        if ds in args.datasets and sp in args.splits:
            prep(ds, sp, args)
            input_baseline(ds, sp, args)
    if "gopro" in args.datasets and {"train", "test"} <= set(args.splits) and not args.check_only:
        gopro_split_check()
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
