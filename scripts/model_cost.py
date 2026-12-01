"""Parameters and multiply-adds of the registered architectures (CPU, no data needed).

  python scripts/model_cost.py                    # nafnet32, nafnet32_d4 at 256 x 256
  python scripts/model_cost.py --width 48

Multiply-adds are counted over all convolutions (output elements x kernel area x input channels / groups) for
one 3 x 256 x 256 input. The D4-equivariant model runs the same convolutions as NAFNet with tied weights, so its
multiply-adds are identical; only the number of independent parameters drops.
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deblur.models import build, count_params  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--width", type=int, default=32)
ap.add_argument("--size", type=int, default=256)
args = ap.parse_args()
for arch in ("nafnet32", "nafnet32_d4"):
    net = build(arch, arch_args={"width": args.width} if args.width != 32 else None).eval()
    macs = [0]

    def hook(m, inp, out):
        macs[0] += out[0].numel() * m.kernel_size[0] * m.kernel_size[1] * m.in_channels // m.groups

    hs = [m.register_forward_hook(hook) for m in net.modules() if isinstance(m, nn.Conv2d)]
    with torch.no_grad():
        net(torch.zeros(1, 3, args.size, args.size))
    for h in hs:
        h.remove()
    print(f"{arch:12s} width {args.width}: {count_params(net) / 1e6:.2f}M parameters, "
          f"{macs[0] / 1e9:.2f} G multiply-adds at {args.size} x {args.size}")
