"""Architecture registry.

  nafnet32      NAFNet-w32 (deblur/nafnet_arch.py), the baseline: 17.11M parameters, 15.96 GMAC at 256 x 256.
                arch_args are NAFNet keyword arguments merged over NAF32, e.g. {"width": 48} for NAFNet-w48;
                {} is the unchanged NAFNet-w32.
  nafnet32_d4   D4-equivariant NAFNet (deblur/equi.py): the same layout with every tensor tied over the 8
                rotations / flips of the image. 2.14M parameters, the same multiply-adds as NAFNet-w32.
                arch_args are merged over equi.D4_DEFAULTS (unknown keys raise):
                  width      32         multiple of 8 (48 = D4-w48)
                  tie        True       False: untied stock weights with the D4 padding / TLC
                  tlc_odd    True       odd TLC pool kernels (k + 1)
                  pad_mode   'constant' centred padding to a multiple of 16
                  end_scale  1/sqrt(8)  init multiplier of ending.weight
                  odd_avg    True       odd H / W: mean over the two 1-px placements per odd axis

Every model's forward(b) takes the blurry image (B, 3, H, W) in [0, 1] and returns the restored image.
build(arch, local=True) gives the TLC variant used at test time (full-resolution inference of a model trained on
256 x 256 crops). Checkpoints store the architecture next to the weights:
{'params': state_dict, 'arch': arch, 'arch_args': model.arch_args, 'step': step} (checkpoint_dict()).

Both architectures are built from the same global RNG draws: nafnet32_d4 is constructed as a stock NAFNet and
tied afterwards without using the RNG, so for a given seed both arms start from the same initial weights
(at the orbit representatives) and leave the global RNG in the same state.
"""
import copy

import torch

from .equi import NAFNetD4, NAFNetD4Local
from .nafnet_arch import NAFNet, NAFNetLocal

NAF32 = dict(width=32, middle_blk_num=1, enc_blk_nums=[1, 1, 1, 28], dec_blk_nums=[1, 1, 1, 1])

ARCHS = {"nafnet32": (NAFNet, NAFNetLocal), "nafnet32_d4": (NAFNetD4, NAFNetD4Local)}


def build(arch, local=False, arch_args=None):
    """Model of `arch` (a key of ARCHS); local=True -> TLC (test-time) variant."""
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}; expected one of {sorted(ARCHS)}")
    cls = ARCHS[arch][1 if local else 0]
    kw = dict(arch_args or {})
    if arch == "nafnet32":
        kw = {"img_channel": 3, **NAF32, **kw}
    model = cls(**kw)
    if not hasattr(model, "arch_args"):  # nafnet32: the given kwargs are its arch_args
        model.arch_args = dict(arch_args or {})
    return model


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def checkpoint_dict(model, arch, step):
    """{'params', 'arch', 'arch_args', 'step'} as scripts/eval_model.py expects (DDP / compile prefixes off)."""
    m = getattr(model, "module", model)
    m = getattr(m, "_orig_mod", m)
    return {"params": m.state_dict(), "arch": arch, "arch_args": copy.deepcopy(getattr(m, "arch_args", {})),
            "step": step}


def load_checkpoint(path, local=True, arch_args_override=None):
    """(model, {'arch', 'arch_args', 'step'}) from a checkpoint file. Files written by scripts/train.py carry
    their architecture; files without that metadata (the official NAFNet-GoPro-width32.pth) are NAFNet-w32."""
    ck = torch.load(path, map_location="cpu")
    meta = isinstance(ck, dict) and "arch" in ck
    arch = ck["arch"] if meta else "nafnet32"
    arch_args = dict(ck.get("arch_args", {})) if meta else {}
    arch_args.update(arch_args_override or {})
    sd = ck.get("params", ck.get("net", ck))
    sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in sd.items()}
    model = build(arch, local=local, arch_args=arch_args)
    model.load_state_dict(sd, strict=True)
    return model, {"arch": arch, "arch_args": arch_args, "step": ck.get("step") if meta else None}
