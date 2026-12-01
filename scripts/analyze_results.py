"""Tables of experiments/README.md, recomputed from the per-image results in experiments/results/.

  python scripts/analyze_results.py                                # print all tables (Markdown)
  python scripts/analyze_results.py --out experiments/RESULTS.md   # also write them to a file

Paired comparison of the two arms of a setting (same dataset, budget and seed; D4-NAFNet minus NAFNet):
  * mean PSNR / SSIM of each arm and their difference,
  * share of test images on which D4 has the higher PSNR,
  * number of clusters whose mean difference is positive, and a 95 % cluster-bootstrap interval of the mean
    PSNR difference (clusters resampled with replacement, --boot resamples, fixed seed). Images of one video
    sequence / scene are strongly correlated, so the cluster is the unit: the GoPro sequence (11 in the test set),
    the GoPro recording id of a HIDE image (12), the RealBlur scene (50).
  The interval covers test-set sampling only. Every run is one training seed, so it does not cover the
  seed-to-seed variation of training.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1] / "experiments"
RES = EXP / "results"
DS_NAME = {"gopro": "GoPro", "hide": "HIDE", "realblur_j": "RealBlur-J", "realblur_r": "RealBlur-R"}
BUDGETS = [("main_100k_b16", "100k x 16"), ("main_200k_b32", "200k x 32")]


def load(group, name, dataset, split="test"):
    with open(RES / group / name / f"{dataset}_{split}_metrics.csv") as f:
        return {r["key"]: r for r in csv.DictReader(f)}


def cluster(dataset, key):
    if dataset == "hide":  # '<subset>/<n>fromGOPR<id>': the GoPro recording the frame was taken from
        return re.search(r"GOPR\d+", key).group(0)
    return key.split("/")[0]  # GoPro sequence / RealBlur scene


def paired(group, dataset, boot, a="nafnet32_s0", b="d4w32_s0", split="test"):
    A, B = load(group, f"{dataset}_{a}", dataset, split), load(group, f"{dataset}_{b}", dataset, split)
    keys = sorted(A)
    assert keys == sorted(B), (group, dataset)
    col = lambda R, c: np.array([float(R[k][c]) for k in keys])  # noqa: E731
    pa, pb, sa, sb = col(A, "psnr"), col(B, "psnr"), col(A, "ssim"), col(B, "ssim")
    d = pb - pa
    cl = np.array([cluster(dataset, k) for k in keys])
    idx = [np.where(cl == u)[0] for u in np.unique(cl)]
    rng = np.random.default_rng(0)
    bs = np.empty(boot)
    for i in range(boot):
        pick = np.concatenate([idx[j] for j in rng.integers(0, len(idx), len(idx))])
        bs[i] = d[pick].mean()
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"keys": keys, "n": len(keys), "pa": pa, "pb": pb, "sa": sa, "sb": sb, "d": d, "pin": col(B, "psnr_in"),
            "win": float(np.mean(d > 0)), "cl_win": int(sum(d[i].mean() > 0 for i in idx)), "cl_n": len(idx),
            "lo": lo, "hi": hi}


def monitor(group, name):
    with open(RES / group / name / "monitor.csv") as f:
        return {int(r["step"]): float(r["psnr"]) for r in csv.DictReader(f)}


def ensemble(name):
    with open(RES / "self_ensemble" / f"{name}.csv") as f:
        rows = list(csv.DictReader(f))
    v = np.array([[float(r[f"v{j}"]) for j in range(8)] for r in rows])
    return {"v0": v[:, 0].mean(), "view_mean": v.mean(), "mean8": np.mean([float(r["mean8"]) for r in rows]),
            "spread": (v.max(1) - v.min(1)).mean(), "n": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000, help="cluster-bootstrap resamples")
    ap.add_argument("--out", default=None, help="also write the tables to this Markdown file")
    args = ap.parse_args()
    L = []
    P = {(g, ds): paired(g, ds, args.boot) for g, _ in BUDGETS for ds in DS_NAME}

    for g, label in BUDGETS[::-1]:
        L += [f"### Test results, {label} (iterations x batch), seed 0", "",
              "| Dataset | NAFNet-w32 PSNR / SSIM | D4-NAFNet-w32 PSNR / SSIM | ΔPSNR (dB) | ΔSSIM | images D4 > NAFNet | "
              "clusters D4 > NAFNet | 95 % CI of ΔPSNR |", "|---|---|---|---|---|---|---|---|"]
        for ds, nm in DS_NAME.items():
            p = P[(g, ds)]
            L.append(f"| {nm} ({p['n']}) | {p['pa'].mean():.2f} / {p['sa'].mean():.4f} | "
                     f"{p['pb'].mean():.2f} / {p['sb'].mean():.4f} | {p['d'].mean():+.2f} | "
                     f"{(p['sb'] - p['sa']).mean():+.4f} | {100 * p['win']:.0f} % | {p['cl_win']} / {p['cl_n']} | "
                     f"[{p['lo']:+.2f}, {p['hi']:+.2f}] |")
        L.append("")

    ref = json.loads((RES / "reference/gopro_official_nafnet32/gopro_test_summary.json").read_text())
    p = P[("main_200k_b32", "gopro")]
    L += ["### Reference: official NAFNet-w32 GoPro weights under the same evaluation", "",
          "| Model (GoPro test) | PSNR | SSIM | parameters |", "|---|---|---|---|",
          f"| NAFNet-w32, official weights | {ref['psnr']:.2f} | {ref['ssim']:.4f} | 17.11M |",
          f"| NAFNet-w32, this code, 200k x 32 | {p['pa'].mean():.2f} | {p['sa'].mean():.4f} | 17.11M |",
          f"| D4-NAFNet-w32, this code, 200k x 32 | {p['pb'].mean():.2f} | {p['sb'].mean():.4f} | 2.14M |", ""]

    L += ["### Effect of the training budget (test PSNR)", "",
          "| Dataset | NAFNet-w32 100k x 16 → 200k x 32 | gain | D4-NAFNet-w32 100k x 16 → 200k x 32 | gain | "
          "ΔPSNR 100k x 16 | ΔPSNR 200k x 32 |", "|---|---|---|---|---|---|---|"]
    for ds, nm in DS_NAME.items():
        lo, hi = P[("main_100k_b16", ds)], P[("main_200k_b32", ds)]
        L.append(f"| {nm} | {lo['pa'].mean():.2f} → {hi['pa'].mean():.2f} | {hi['pa'].mean() - lo['pa'].mean():+.2f} | "
                 f"{lo['pb'].mean():.2f} → {hi['pb'].mean():.2f} | {hi['pb'].mean() - lo['pb'].mean():+.2f} | "
                 f"{lo['d'].mean():+.2f} | {hi['d'].mean():+.2f} |")
    L.append("")

    L += ["### ΔPSNR (D4 − NAFNet) by blur strength", "",
          "Test images are split into four equal groups by the PSNR of the blurry input (lowest = heaviest blur).",
          "", "| Dataset | budget | heaviest blur | 2nd | 3rd | lightest blur |", "|---|---|---|---|---|---|"]
    for ds, nm in DS_NAME.items():
        for g, label in BUDGETS:
            p = P[(g, ds)]
            q = np.digitize(p["pin"], np.quantile(p["pin"], [0.25, 0.5, 0.75]))
            cells = " | ".join(f"{p['d'][q == j].mean():+.2f}" for j in range(4))
            L.append(f"| {nm} | {label} | {cells} |")
    L.append("")
    p = P[("main_200k_b32", "gopro")]
    q = np.digitize(p["pin"], np.quantile(p["pin"], [0.25, 0.5, 0.75]))
    L += ["Mean input PSNR of the four GoPro groups: " + ", ".join(f"{p['pin'][q == j].mean():.1f}" for j in range(4))
          + " dB.", ""]

    L += ["### Learning curves: GoPro train_nodev (1853 images) → dev (250 held-out images), 40k x 16", "",
          "| Model | parameters | seed | 10k | 20k | 30k | 40k |", "|---|---|---|---|---|---|---|"]
    curves = {}
    for nm, run, par in (("NAFNet-w32", "gopro_nafnet32_s0", "17.11M"), ("D4-NAFNet-w32", "gopro_d4w32_s0", "2.14M"),
                         ("NAFNet-w32", "gopro_nafnet32_s1", "17.11M"), ("D4-NAFNet-w32", "gopro_d4w32_s1", "2.14M"),
                         ("NAFNet-w48", "gopro_nafnet48_s0", "38.29M"), ("D4-NAFNet-w48", "gopro_d4w48_s0", "4.79M")):
        m = curves[run] = monitor("curve_40k_b16", run)
        L.append(f"| {nm} | {par} | {run[-1]} | " + " | ".join(f"{m[s]:.2f}" for s in (10000, 20000, 30000, 40000)) + " |")
    L += ["", "| ΔPSNR on dev (D4 − NAFNet, same width and seed) | 10k | 20k | 30k | 40k |", "|---|---|---|---|---|"]
    for nm, a, b in (("w32, seed 0", "gopro_nafnet32_s0", "gopro_d4w32_s0"), ("w32, seed 1", "gopro_nafnet32_s1", "gopro_d4w32_s1"),
                     ("w48, seed 0", "gopro_nafnet48_s0", "gopro_d4w48_s0")):
        L.append(f"| {nm} | " + " | ".join(f"{curves[b][s] - curves[a][s]:+.2f}" for s in (10000, 20000, 30000, 40000)) + " |")
    L.append("")

    L += ["### Self-ensemble references (GoPro dev, the 40k x 16 seed-0 models; fp32)", "",
          "| Model | single view | x8 flip / transpose ensemble | gain | PSNR spread between the 8 views (mean over images) |",
          "|---|---|---|---|---|"]
    for nm, f in (("NAFNet-w32", "dihedral_gopro_dev_nafnet32_s0_40k"), ("NAFNet-w48", "dihedral_gopro_dev_nafnet48_s0_40k"),
                  ("D4-NAFNet-w32", "dihedral_gopro_dev_d4w32_s0_40k")):
        e = ensemble(f)
        L.append(f"| {nm} | {e['v0']:.2f} | {e['mean8']:.2f} | {round(e['mean8'] - e['v0'], 2) + 0.0:+.2f} | "
                 f"{e['spread']:.4f} dB |")
    L += ["", "| NAFNet-w32 checkpoint | 10k | 20k | 30k | 40k |", "|---|---|---|---|---|"]
    es = [ensemble(f"dihedral_gopro_dev_nafnet32_s0_{k}k") for k in (10, 20, 30, 40)]
    L.append("| NAFNet-w32 + x8 flip / transpose ensemble | " + " | ".join(f"{e['mean8']:.2f}" for e in es) + " |")
    L.append("| D4-NAFNet-w32, single view | " + " | ".join(
        f"{curves['gopro_d4w32_s0'][s]:.2f}" for s in (10000, 20000, 30000, 40000)) + " |")
    L += ["", "| x8 grid-shift ensemble (generic variance averaging) | mean single shifted view | ensemble | gain |",
          "|---|---|---|---|"]
    for nm, f in (("NAFNet-w32", "shift_gopro_dev_nafnet32_s0_40k"), ("D4-NAFNet-w32", "shift_gopro_dev_d4w32_s0_40k")):
        e = ensemble(f)
        L.append(f"| {nm} | {e['view_mean']:.2f} | {e['mean8']:.2f} | {e['mean8'] - e['view_mean']:+.2f} |")
    e = ensemble("dihedral_gopro_test_official_nafnet32_fp16")
    L += ["", f"Official NAFNet-w32 weights on the GoPro test set (fp16): single view {e['v0']:.2f}, x8 flip / transpose "
          f"ensemble {e['mean8']:.2f} ({e['mean8'] - e['v0']:+.2f} dB).", ""]

    text = "\n".join(L)
    print(text)
    if args.out:
        Path(args.out).write_text("<!-- generated by scripts/analyze_results.py; do not edit by hand -->\n\n" + text)


if __name__ == "__main__":
    main()
