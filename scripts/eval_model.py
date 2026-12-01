"""Full-resolution evaluation of a trained checkpoint on any of the four benchmarks (deblur.datasets).
Protocol: TLC (test-time local converter) variant of the model, fp32, outputs quantised to 8 bit.

  python scripts/eval_model.py --ckpt runs/<tag>/final.pth                          # GoPro test -> results/<tag>/
  python scripts/eval_model.py --ckpt runs/<tag>/final.pth --dataset gopro --split dev
  python scripts/eval_model.py --ckpt runs/<tag>/final.pth --dataset hide
  python scripts/eval_model.py --ckpt runs/<tag>/final.pth --dataset realblur_j --workers 12
  python scripts/eval_model.py --ckpt weights/NAFNet-GoPro-width32.pth --name official_nafnet32

Metrics per image (8-bit prediction vs the cached 8-bit ground truth):
  gopro / hide        psnr, ssim     deblur/metrics.py: skimage PSNR, SSIM with a 7x7 uniform window and sample
                                     covariance, RGB, no crop (the settings of evaluate_baseline.py)
                      ssim_matlab    Gaussian-window SSIM (sigma 1.5, population covariance, data_range 1)
  realblur_j / _r     psnr, ssim     official RealBlur protocol (deblur/eval_realblur.py: global intensity scale,
                                     ECC homography alignment to the GT, masked PSNR, masked Gaussian SSIM with
                                     the 5-px crop), identical to evaluate_RealBlur.py of MPRNet / Restormer
                      psnr_noalign, ssim_noalign   GoPro-protocol numbers without alignment (reference only)
                      ecc_ok, ecc_cc, valid_frac   ECC convergence (0 = identity-warp fallback), correlation,
                                     fraction of valid (in-frame) pixels after warping
  all                 psnr_in        8-bit PSNR of the blurry input vs GT (unaligned)
Image sizes need not be multiples of 16: every model pads internally and crops back.

The architecture is rebuilt from the checkpoint metadata ("arch", "arch_args"); checkpoints without it (the
official NAFNet weights) are NAFNet-w32.

Outputs in results/<name>/ (name defaults to the checkpoint's run directory):
  <dataset>_<split>[_strideK][_pad<mode>]_summary.json   dataset means
  <dataset>_<split>[_strideK][_pad<mode>]_metrics.csv    one row per image
"""
import argparse
import csv
import json
import sys
import threading
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deblur.datasets import DATASETS, ROOT, list_items  # noqa: E402
from deblur.metrics import psnr_ssim_np, quantize  # noqa: E402
from deblur.models import load_checkpoint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--dataset", default="gopro", choices=DATASETS)
ap.add_argument("--split", default="test", help="test (default); gopro also dev / train / train_nodev")
ap.add_argument("--name", default=None, help="default: the checkpoint's run directory name")
ap.add_argument("--stride", type=int, default=1, help="score every k-th image (smoke tests only)")
ap.add_argument("--workers", type=int, default=6, help="CPU scoring processes (RealBlur ECC is the slow part)")
ap.add_argument("--fp16", action="store_true", help="fp16 autocast (default fp32, as the official protocol)")
ap.add_argument("--pad_mode", default=None, choices=["constant", "replicate", "reflect"],
                help="override the checkpoint's padding mode (default: as trained). Only inputs whose sides are "
                     "not multiples of 16 (RealBlur) are affected; use one mode for all compared models")
args = ap.parse_args()
realblur = args.dataset.startswith("realblur")

dev = torch.device("cuda")
# 256 training crops are never padded, so --pad_mode only changes the test-time padding
model, meta = load_checkpoint(args.ckpt, local=True,
                              arch_args_override={"pad_mode": args.pad_mode} if args.pad_mode else None)
model = model.to(dev).eval()
ckpt_path = Path(args.ckpt).resolve()
name = args.name or ckpt_path.parent.name
out = ROOT / "results" / name
out.mkdir(parents=True, exist_ok=True)
items = list_items(args.dataset, args.split)[:: args.stride]


def _init_worker():
    if realblur:  # one OpenCV thread per scoring process (the pool provides the parallelism)
        import cv2
        cv2.setNumThreads(1)


def score(job):
    key, pred, gt, extra = job
    if realblur:
        from deblur.eval_realblur import realblur_metrics
        m = realblur_metrics(pred, gt)
        p0, s0 = psnr_ssim_np(pred, gt)
        sc = {"psnr": m["psnr"], "ssim": m["ssim"], "psnr_noalign": p0, "ssim_noalign": s0,
              "ecc_ok": m["ecc_ok"], "ecc_cc": m["ecc_cc"], "valid_frac": m["valid_frac"]}
    else:
        from deblur.eval_realblur import ssim_matlab_np
        p, s = psnr_ssim_np(pred, gt)
        sc = {"psnr": p, "ssim": s, "ssim_matlab": ssim_matlab_np(pred, gt)}
    return key, {**sc, **extra}


# Back-pressure: at most this many predictions wait for CPU scoring (Pool.imap drains the generator eagerly).
inflight = threading.BoundedSemaphore(4 * args.workers + 4)


def gen():
    for it in items:
        inflight.acquire()
        s8 = np.load(it["sharp"])
        b8 = np.load(it["blur"])
        assert b8.shape == s8.shape, (it["key"], b8.shape, s8.shape)
        mse_in = np.mean((b8.astype(np.float64) - s8.astype(np.float64)) ** 2)
        b = torch.from_numpy(b8).permute(2, 0, 1)[None].float().div(255).to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=args.fp16):
            o = model(b)
        assert o.shape == b.shape, (it["key"], tuple(o.shape), tuple(b.shape))  # padding cropped back
        yield it["key"], quantize(o.float()), s8, {"psnr_in": float(10 * np.log10(255.0 ** 2 / max(mse_in, 1e-10)))}


prefix = f"{args.dataset}_{args.split}"
sfx = (f"_stride{args.stride}" if args.stride > 1 else "") + (f"_pad{args.pad_mode}" if args.pad_mode else "")
rows = {}
with Pool(args.workers, initializer=_init_worker) as pool:
    for i, (key, sc) in enumerate(pool.imap(score, gen(), chunksize=2), 1):
        inflight.release()
        rows[key] = sc
        if realblur and not sc["ecc_ok"]:
            print(f"WARNING: ECC did not converge for {key}; scored with the identity warp", flush=True)
        if i % 100 == 0:
            print(f"{i}/{len(items)}", flush=True)
cols = list(next(iter(rows.values())).keys())
with open(out / f"{prefix}{sfx}_metrics.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["key"] + cols)
    for k, sc in rows.items():
        w.writerow([k] + [f"{sc[c]:.6f}" for c in cols])
try:
    ckpt_rel = str(ckpt_path.relative_to(ROOT.resolve()))
except ValueError:
    ckpt_rel = str(ckpt_path)
summ = {"name": name, "dataset": args.dataset, "split": args.split, "n": len(rows), "stride": args.stride,
        "ckpt": ckpt_rel, "arch": meta["arch"], "arch_args": meta["arch_args"], "fp16": args.fp16,
        "step": meta["step"], "pad_mode": getattr(model, "pad_mode", None),
        "protocol": "realblur_ecc" if realblur else "standard"}
for c in cols:  # ecc_cc is NaN for ECC fallbacks (reported separately as ecc_fail)
    summ[c] = float((np.nanmean if c == "ecc_cc" else np.mean)([v[c] for v in rows.values()]))
if realblur:
    summ["ecc_fail"] = int(sum(1 - v["ecc_ok"] for v in rows.values()))
(out / f"{prefix}{sfx}_summary.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))
