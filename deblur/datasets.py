"""Paired data layer for the four single-image motion deblurring benchmarks.

  DATASETS = gopro, hide, realblur_j, realblur_r        (each is trained and tested on its own split)

  list_items(dataset, split) -> [{'key', 'blur', 'sharp', 'blur_src', 'sharp_src'}, ...]
      key        unique id: '<sequence>/<frame>' (GoPro), '<name>' / '<subset>/<name>' (HIDE train / test),
                 '<scene>/<idx>' (RealBlur)
      blur/sharp cached HWC uint8 RGB .npy arrays (np.load(..., mmap_mode='r') friendly)
      *_src      original image files (provenance only)
  load_pair(item) -> (blur_u8, sharp_u8) HWC numpy
  PairCropDataset(dataset, split, patch=256) -> random (blur, sharp) crops with flip / transpose augmentation

Splits:
  gopro       train (2103) / test (1111): GOPRO_Large/{train,test}/<seq>/{blur,sharp}/*.png (blur_gamma unused).
              train_nodev / dev split the 22 training sequences: dev = GOPRO_DEV_SEQS (250 pairs), used for the
              learning-curve experiment so that the test set is never used for decisions.
  hide        train (6397: HIDE_dataset/train/*.png, GT in HIDE_dataset/GT) /
              test (2025: test/test-close-ups + test/test-long-shot, GT in HIDE_dataset/GT).
  realblur_j  train (3758) / test (980): official RealBlur_J_{train,test}_list.txt, exactly.
  realblur_r  train (3758) / test (980): official RealBlur_R_{train,test}_list.txt, exactly.

scripts/prep_datasets.py decodes every pair once into <cache>/<dataset>/<split>/<key>.{blur,sharp}.npy and pins
the split in a manifest <cache>/<dataset>/<split>.tsv (key, blur_src, sharp_src; discovery order), so training
and evaluation never touch the raw images again and always see the same item order.

Paths (environment variables, all optional):
  DEBLUR_ROOT   working directory holding data/, runs/, results/   (default: the repository directory)
  GOPRO         raw GoPro directory                                 (default: $DEBLUR_ROOT/data/GOPRO_Large)
  HIDE          directory containing HIDE_dataset                   (default: $DEBLUR_ROOT/data/HIDE)
  REALBLUR      directory containing the RealBlur lists and images  (default: $DEBLUR_ROOT/data/RealBlur)
  DEBLUR_CACHE  cache directory                                     (default: $DEBLUR_ROOT/data/cache)
"""
import csv
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(os.environ.get("DEBLUR_ROOT", Path(__file__).resolve().parents[1]))
GOPRO_ROOT = Path(os.environ.get("GOPRO", ROOT / "data/GOPRO_Large"))
HIDE_ROOT = Path(os.environ.get("HIDE", ROOT / "data/HIDE"))
REALBLUR_ROOT = Path(os.environ.get("REALBLUR", ROOT / "data/RealBlur"))
CACHE = Path(os.environ.get("DEBLUR_CACHE", ROOT / "data/cache"))

DATASETS = ("gopro", "hide", "realblur_j", "realblur_r")
SPLITS = {"gopro": ("train", "test", "train_nodev", "dev"), "hide": ("train", "test"),
          "realblur_j": ("train", "test"), "realblur_r": ("train", "test")}
# Splits that have their own cache directory and manifest (GoPro dev / train_nodev are subsets of train).
CACHED_SPLITS = tuple((d, s) for d in DATASETS for s in ("train", "test"))
SPLIT_SIZES = {("gopro", "train"): 2103, ("gopro", "test"): 1111, ("hide", "train"): 6397, ("hide", "test"): 2025,
               ("realblur_j", "train"): 3758, ("realblur_j", "test"): 980,
               ("realblur_r", "train"): 3758, ("realblur_r", "test"): 980}

# GoPro dev sequences: two long-blur tails and one short-blur sequence; no scene (GOPR id) of these occurs in
# the rest of train or in test.
GOPRO_DEV_SEQS = ("GOPR0477_11_00", "GOPR0380_11_00", "GOPR0378_13_00")


def _check(dataset, split):
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {DATASETS}")
    if split not in SPLITS[dataset]:
        raise ValueError(f"unknown split {split!r} for {dataset}; expected one of {SPLITS[dataset]}")


def _base_split(dataset, split):
    """The cached split that holds the items of `split`."""
    return "train" if dataset == "gopro" and split in ("train_nodev", "dev") else split


def _in_split(dataset, split, key):
    if dataset == "gopro" and split in ("train_nodev", "dev"):
        return (key.split("/")[0] in GOPRO_DEV_SEQS) == (split == "dev")
    return True


# ----------------------------------------------------------------------------------------------------------
# Raw pair discovery (used by scripts/prep_datasets.py; returns [(key, blur_src, sharp_src)] in a fixed order)
# ----------------------------------------------------------------------------------------------------------

def _find_dir(root, name):
    """The unique directory called `name` under root (archives may add a top-level folder)."""
    if (root / name).is_dir():
        return root / name
    hits = sorted(p for p in root.rglob(name) if p.is_dir())
    if len(hits) != 1:
        raise FileNotFoundError(f"expected exactly one '{name}' directory under {root}, found {hits}")
    return hits[0]


def _find_file(root, name):
    if (root / name).is_file():
        return root / name
    hits = sorted(p for p in root.rglob(name) if p.is_file())
    if len(hits) != 1:
        raise FileNotFoundError(f"expected exactly one '{name}' under {root}, found {hits}")
    return hits[0]


def _discover_gopro(split):
    """GOPRO_Large/<split>/<seq>/blur/<f>.png with sharp/<f>.png (the pairing rule of check_dataset.py),
    sequences and frames in sorted order."""
    out = []
    for seq in sorted(p for p in (GOPRO_ROOT / split).iterdir() if p.is_dir()):
        for b in sorted((seq / "blur").glob("*.png")):
            s = seq / "sharp" / b.name
            if not s.is_file():
                raise FileNotFoundError(s)
            out.append((f"{seq.name}/{b.stem}", b, s))
    return out


def _discover_hide(split):
    """HIDE_dataset/{train, test/test-close-ups, test/test-long-shot}/*.png, GT with the same name in GT/."""
    root = _find_dir(HIDE_ROOT, "GT").parent
    gt = root / "GT"
    subdirs = [root / "train"] if split == "train" else [root / "test" / "test-close-ups", root / "test" / "test-long-shot"]
    out = []
    for d in subdirs:
        if not d.is_dir():
            raise FileNotFoundError(d)
        for b in sorted(d.glob("*.png")):
            s = gt / b.name
            if not s.is_file():
                raise FileNotFoundError(f"no GT for {b}: {s}")
            key = b.stem if split == "train" else f"{d.name}/{b.stem}"
            out.append((key, b, s))
    return out


def _discover_realblur(variant, split):
    """Official list: one line per pair, '<gt path> <blur path>' relative to the RealBlur root.
    Key '<scene>/<idx>' from .../<scene>/blur/blur_<idx>.png."""
    lst = _find_file(REALBLUR_ROOT, f"RealBlur_{variant}_{split}_list.txt")
    root = lst.parent
    out = []
    for ln in lst.read_text().splitlines():
        if not ln.strip():
            continue
        gt_rel, blur_rel = ln.split()[:2]
        b, s = root / blur_rel, root / gt_rel
        if not (b.is_file() and s.is_file()):
            raise FileNotFoundError(f"{lst}: missing {b if not b.is_file() else s}")
        scene = b.parent.parent.name
        idx = b.stem.split("_")[-1]
        assert s.parent.parent == b.parent.parent and s.stem.split("_")[-1] == idx, ln
        out.append((f"{scene}/{idx}", b, s))
    return out


def discover(dataset, split):
    """Raw pairs [(key, blur_src, sharp_src)] of a cached split (train / test), in a deterministic order."""
    if (dataset, split) not in CACHED_SPLITS:
        raise ValueError(f"discover: {dataset}/{split} is not one of {CACHED_SPLITS}")
    if dataset == "gopro":
        out = _discover_gopro(split)
    elif dataset == "hide":
        out = _discover_hide(split)
    else:
        out = _discover_realblur(dataset[-1].upper(), split)
    keys = [k for k, _, _ in out]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate keys in {dataset}/{split}")
    if not out:
        raise ValueError(f"no pairs for {dataset}/{split}")
    return out


# ----------------------------------------------------------------------------------------------------------
# Cached items
# ----------------------------------------------------------------------------------------------------------

def cache_path(dataset, split, key, kind):
    """Cache file of an item of a cached split; kind in {blur, sharp}."""
    return CACHE / dataset / split / f"{key}.{kind}.npy"


def manifest_path(dataset, split):
    return CACHE / dataset / f"{split}.tsv"


def list_items(dataset, split):
    _check(dataset, split)
    base = _base_split(dataset, split)
    mf = manifest_path(dataset, base)
    if not mf.is_file():
        raise FileNotFoundError(f"{mf} (run scripts/prep_datasets.py --datasets {dataset} first)")
    with open(mf, newline="") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    return [{"key": k, "blur": cache_path(dataset, base, k, "blur"), "sharp": cache_path(dataset, base, k, "sharp"),
             "blur_src": Path(b), "sharp_src": Path(s)} for k, b, s in rows if _in_split(dataset, split, k)]


def load_pair(item):
    """(blur, sharp) HWC uint8 RGB arrays of an item (fully loaded)."""
    return np.load(item["blur"]), np.load(item["sharp"])


def load_rgb_u8(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _to_tensor_u8(a):  # HWC uint8 -> CHW uint8
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)


def _to_tensor_float(a):  # HWC uint8 -> CHW float [0, 1]
    return _to_tensor_u8(a).float().div_(255.0)


def _pad_to(a, p):
    """Reflect-pad an HWC array (bottom/right) so that both sides are >= p."""
    H, W, _ = a.shape
    ph, pw = max(p - H, 0), max(p - W, 0)
    return np.pad(a, ((0, ph), (0, pw), (0, 0)), mode="reflect") if ph or pw else a


def worker_init(wid):
    """DataLoader worker_init_fn: seeds numpy (which draws the crops) from the worker's torch seed."""
    np.random.seed((torch.initial_seed() + wid) % 2**32)


class PairCropDataset(Dataset):
    """Random paired P x P crops with hflip / vflip / transpose augmentation (p = 0.5 each).

    Per sample: np.random.randint(N) picks the image, randint(H-P+1) / randint(W-P+1) the crop, then three
    np.random.rand() draws decide the flips, in this order. The eight flip / transpose combinations are the
    eight elements of D4, so the training distribution is D4-symmetric for both architectures. Images smaller
    than the patch are reflect-padded (bottom/right; blur and sharp identically) before cropping. `length` is
    the nominal epoch length (default: number of images); u8=True returns uint8 CHW tensors (4x smaller
    host->GPU copies; .float().div_(255) on the GPU gives the same values).
    """

    def __init__(self, dataset, split, patch=256, length=None, u8=False):
        self.dataset, self.split = dataset, split
        self.items = list_items(dataset, split)
        for it in self.items[:1] + self.items[-1:]:
            for k in ("blur", "sharp"):
                if not Path(it[k]).is_file():
                    raise FileNotFoundError(f"{it[k]} (run scripts/prep_datasets.py first)")
        self.patch, self.u8 = patch, u8
        self.length = length or len(self.items)

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        it = self.items[np.random.randint(len(self.items))]
        b = np.load(it["blur"], mmap_mode="r")
        s = np.load(it["sharp"], mmap_mode="r")
        p = self.patch
        if b.shape[0] < p or b.shape[1] < p:
            b, s = _pad_to(b, p), _pad_to(s, p)
        H, W, _ = b.shape
        y, x = np.random.randint(0, H - p + 1), np.random.randint(0, W - p + 1)
        sl = (slice(y, y + p), slice(x, x + p))
        conv = _to_tensor_u8 if self.u8 else _to_tensor_float
        out = [conv(b[sl]), conv(s[sl])]
        if np.random.rand() < 0.5:
            out = [t.flip(-1) for t in out]
        if np.random.rand() < 0.5:
            out = [t.flip(-2) for t in out]
        if np.random.rand() < 0.5:
            out = [t.transpose(-1, -2) for t in out]
        return tuple(t.contiguous() for t in out)
