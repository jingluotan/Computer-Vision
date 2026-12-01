"""Self-ensemble reference: how much does averaging 8 views of one model help?

Two ensembles of one model (TLC), per image:
  --mode dihedral  the 8 flip / transpose views (the classical x8 geometric self-ensemble). For a D4-equivariant
                   model all 8 views are the same image, so this also checks equivariance on trained weights.
  --mode shift     8 translations of the content against the 16-px downsampling grid, SHIFTS (dy, dx) below
                   (reflect padding by 16 px, the net sees an (H+16) x (W+16) input, the output window is
                   shifted back): a generic variance-averaging ensemble that is not tied to D4.
Reported per image: PSNR of each view (v0 = identity), of the uniform mean (mean8) and median, of the per-image
oracle best view, of a 32x32-block oracle that picks the best view per block, and the RMS disagreement between
the views (in 8-bit levels).

  python scripts/tta_views.py --weights runs/<tag>/ckpt_10000.pth --name <tag>_10k --split dev --fp32
  python scripts/tta_views.py --weights runs/<tag>/final.pth --name <tag> --split dev --fp32 --mode shift
  python scripts/tta_views.py --weights weights/NAFNet-GoPro-width32.pth --name official --shard 0 --nshards 8

Precision: fp16 autocast by default; --fp32 = the scripts/eval_model.py protocol.
Output: results/{tta|shift}_<name>_<dataset>_<split>[_fp32]/shard<k>.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deblur.datasets import DATASETS, ROOT, list_items  # noqa: E402
from deblur.models import load_checkpoint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--block", type=int, default=32)
ap.add_argument("--mode", default="dihedral", choices=["dihedral", "shift"],
                help="dihedral: 8 flip/transpose views; shift: 8 sub-16px translations (grid-phase ensemble)")
ap.add_argument("--dataset", default="gopro", choices=DATASETS)
ap.add_argument("--split", default="test", help="deblur.datasets split (gopro: train / test / train_nodev / dev)")
ap.add_argument("--fp32", action="store_true", help="fp32 (eval_model.py protocol) instead of fp16 autocast")
args = ap.parse_args()
dihedral = args.mode == "dihedral"

dev = torch.device("cuda")
w = Path(args.weights)
net, meta = load_checkpoint(w if w.is_absolute() else ROOT / w, local=True)
net = net.to(dev).eval()
print(f"{w}: arch={meta['arch']} arch_args={meta['arch_args']} step={meta['step']} mode={args.mode} "
      f"{args.dataset}/{args.split} {'fp32' if args.fp32 else 'fp16'}", flush=True)
TF = [(h, v, t) for t in (0, 1) for v in (0, 1) for h in (0, 1)]  # TF[0] = identity
SHIFTS = [(0, 0), (1, 9), (3, 5), (5, 13), (7, 3), (9, 11), (11, 7), (13, 15)]  # SHIFTS[0] = identity


def shifted(b, dy, dx, P=16):
    """Run the net with the content shifted by (dy, dx) relative to its 16-px downsampling grid."""
    H, W = b.shape[-2:]
    xp = F.pad(b, (P, P, P, P), mode="reflect")[..., P - dy: P - dy + H + P, P - dx: P - dx + W + P]
    return net(xp)[..., dy: dy + H, dx: dx + W]


def tf(x, h, v, t, inv=False):
    if not inv:
        x = x.flip(-1) if h else x
        x = x.flip(-2) if v else x
        return x.transpose(-1, -2) if t else x
    x = x.transpose(-1, -2) if t else x
    x = x.flip(-2) if v else x
    return x.flip(-1) if h else x


def q(t):
    return (t.clamp(0, 1) * 255.0).round()


def psnr_from_mse(mse):
    return 10 * np.log10(255.0 ** 2 / max(mse, 1e-10))


sfx = f"_{args.dataset}_{args.split}" + ("_fp32" if args.fp32 else "")
out_dir = ROOT / "results" / (f"tta_{args.name}{sfx}" if dihedral else f"shift_{args.name}{sfx}")
out_dir.mkdir(parents=True, exist_ok=True)
rows = []
pairs = list_items(args.dataset, args.split)[args.shard:: args.nshards]
for i, it in enumerate(pairs):
    b = torch.from_numpy(np.load(it["blur"])).permute(2, 0, 1)[None].float().div(255).to(dev)
    s255 = torch.from_numpy(np.load(it["sharp"])).permute(2, 0, 1)[None].float().to(dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=not args.fp32):
        if dihedral:
            views = torch.cat([tf(net(tf(b, *k)).float(), *k, inv=True) for k in TF])  # 8,3,H,W
        else:
            views = torch.cat([shifted(b, dy, dx).float() for dy, dx in SHIFTS])
    views = views.float()
    se = (q(views) - s255).pow(2)  # 8,3,H,W
    r = {"key": it["key"]}
    view_mse = se.mean(dim=(1, 2, 3))
    for j in range(8):
        r[f"v{j}"] = psnr_from_mse(view_mse[j].item())
    r["mean8"] = psnr_from_mse((q(views.mean(0, keepdim=True)) - s255).pow(2).mean().item())
    r["median8"] = psnr_from_mse((q(views.median(0, keepdim=True).values) - s255).pow(2).mean().item())
    r["oracle_img"] = psnr_from_mse(view_mse.min().item())
    bse = F.avg_pool2d(se.mean(1, keepdim=True), args.block, ceil_mode=True)  # 8,1,h,w per-block mse
    r["oracle_block"] = psnr_from_mse(bse.min(0).values.mean().item())  # (edge blocks weighted ~equally)
    r["disagree"] = (views - views.mean(0, keepdim=True)).pow(2).mean().sqrt().item() * 255
    rows.append(r)
    if i % 50 == 0:
        print(i, len(pairs), {k: round(v, 3) for k, v in r.items() if k != "key"}, flush=True)

with open(out_dir / f"shard{args.shard}.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    wr.writeheader()
    wr.writerows(rows)
means = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "key"}
print("done", len(rows), out_dir / f"shard{args.shard}.csv", {k: round(v, 4) for k, v in means.items()})
