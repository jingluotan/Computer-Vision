"""Unit tests and timing for the D4-equivariant NAFNet (deblur/equi.py, arch 'nafnet32_d4').

  python scripts/test_equi.py                       # CPU: tests 1, 2, 7, 8 (+ 3 at 256^2 only)
  python scripts/test_equi.py --gpu                 # all of 1-8 (3-6 on cuda, fp32 with TF32 off)
  python scripts/test_equi.py --timing              # 9: compiled fp16 step time, batch 4, 256 crops (GPU)
  python scripts/test_equi.py --gpu --only 3 4 5 6 --ckpt runs/<tag>/final.pth   # 3-6 with trained weights
  python scripts/test_equi.py --gpu --only 3 4 5 6 --ckpt proj_official   # official NAFNet-w32 orbit-averaged

Tests
  1  every expanded (tied) tensor is bitwise invariant under both generators (R = rot90, M = flip).
  2  per layer (intro, ending, 1x1 / depthwise / SCA convs, LayerNorm, SimpleGate, 2x2 down, PixelShuffle up)
     and per NAFBlock, random base parameters, non-zero beta / gamma, all 8 elements:
     max |L(g.x) - g.L(x)| / max |L(x)| < 1e-5 (fp32).
  3  whole network, all 8 elements, 256^2, 720x1280, 1280x720: max |f(T_g x) - T_g f(x)| < 1e-4 (fp32);
     positive control: a stock NAFNet with the same treatment must give >= 1e-2.
  4  TLC (NAFNetD4Local, odd pool kernels) at 720x1280: < 1e-4; even kernels (tlc_odd False) and stock
     NAFNetLocal are reported as controls.
  5  odd sizes 683x1021, 763x670, 763x669 (RealBlur's typical sizes): odd_avg (default, mean over the two 1-px
     placements per odd axis) must be exact (< 1e-4, plain and Local); odd_avg False (one centred placement) is
     reported as the approximate control; at an even size odd_avg True / False are bitwise equal.
  6  fp16 autocast forward + backward finite; 8-bit outputs of all 8 views: agreement is reported (and whether it
     reaches 99.9 %); pass = agreement >= the fp16-vs-fp32 agreement of a single view and max |diff| <= 1/255.
  7  checkpoint_dict -> torch.save -> build(local=True) strict load round trip; export_plain / plain checkpoint
     (tie False) and a stock NAFNet loading it compute the same function.
  8  parameter counts (D4-w32 ~ 2.14M) and RNG pairing with nafnet32 of the same seed (global RNG state equal,
     base = stock init at the orbit representatives, ending.weight = end_scale x stock init); default nafnet32
     unchanged.
  9  (--timing) compiled fp16 train step: nafnet32, nafnet32 width 48, nafnet32_d4, nafnet32_d4 width 48.
"""
import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import parametrize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deblur import equi  # noqa: E402
from deblur.datasets import ROOT  # noqa: E402
from deblur.equi import G, M, R, act_feat, act_param, export_plain, plain_checkpoint_dict, spatial  # noqa: E402
from deblur.models import NAF32, build, checkpoint_dict, count_params  # noqa: E402
from deblur.nafnet_arch import NAFBlock, NAFNet, SimpleGate  # noqa: E402

FAILS = []


def check(ok, msg):
    print(("    ok    " if ok else "    FAIL  ") + msg, flush=True)
    if not ok:
        FAILS.append(msg)


def randomize(m, seed=1, scale=None, bg=0.2):
    """Random base parameters (tied models: the base vectors), non-zero beta / gamma / LayerNorm affine."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            r = torch.randn(p.shape, generator=g)
            if any(k in n for k in ("beta", "gamma")):
                p.copy_(bg * r)
            elif "norm" in n and "weight" in n:
                p.copy_(1 + 0.2 * r)
            elif scale is None:
                p.add_(0.02 * r)  # keep the init scale, perturb everything (biases become non-zero)
            else:
                p.copy_(scale * r)
    return m


def tied_tensors(m):
    for name, mod in m.named_modules():
        if parametrize.is_parametrized(mod):
            for pn, plist in mod.parametrizations.items():
                yield f"{name}.{pn}", mod, pn, plist[0].spec


def test_image(B=1, H=64, W=96, seed=0):
    """A real GoPro dev crop when the cache is there (structured content), else smooth noise."""
    try:
        from deblur.datasets import list_items
        it = list_items("gopro", "dev")[7]
        a = np.load(it["blur"])
        assert a.shape[0] >= H and a.shape[1] >= W
        x = torch.from_numpy(np.ascontiguousarray(a[:H, :W])).permute(2, 0, 1)[None].float().div(255)
        return x.repeat(B, 1, 1, 1)
    except Exception:
        g = torch.Generator().manual_seed(seed)
        x = torch.rand(B, 3, H // 4 + 1, W // 4 + 1, generator=g)
        return F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)


def max_err(f, x, kind_in="triv", kind_out="triv"):
    """max_g |f(g.x) - g.f(x)| and max |f(x)|."""
    with torch.no_grad():
        y = f(x)
        e = 0.0
        for g in range(G):
            e = max(e, (f(act_feat(g, x, kind_in)) - act_feat(g, y, kind_out)).abs().max().item())
    return e, y.abs().max().item()


# ------------------------------------------------------------------------------------------------- tests
def test1_invariant():
    print("[1] expanded tensors bitwise invariant under R and M")
    torch.manual_seed(0)
    m = randomize(build("nafnet32_d4"), scale=1.0)
    n, bad, sizes = 0, [], {}
    with torch.no_grad():
        for name, mod, pn, spec in tied_tensors(m):
            full = getattr(mod, pn)
            n += 1
            for g in (R, M):
                if not torch.equal(act_param(g, full, spec), full):
                    bad.append((name, g))
            orb = mod.parametrizations[pn][0].orbit
            cnt = torch.bincount(orb)
            for c in cnt.unique().tolist():
                sizes[c] = sizes.get(c, 0) + int((cnt == c).sum())
    check(not bad, f"{n} tied tensors invariant (violations: {bad[:3]}); orbit sizes {dict(sorted(sizes.items()))}")
    # every orbit of a tensor with a regular output axis is free (size 8), except depthwise / vector ones
    # where pi_g acts freely too -> all orbits of size 8 unless the output is trivial (ending)
    check(set(sizes) <= {1, 2, 4, 8}, "orbit sizes divide |D4| = 8")


def test2_layers():
    print("[2] per-layer / per-NAFBlock equivariance (random base params, fp32, all 8 elements)")
    torch.manual_seed(0)
    m = randomize(build("nafnet32_d4"), scale=0.3).eval()
    torch.manual_seed(1)
    H, W = 16, 24
    reg = lambda C: torch.randn(2, C, H, W)  # noqa: E731
    blk = m.encoders[1][0]  # C = 64
    layers = [("intro (RGB->reg 3x3)", m.intro, torch.randn(2, 3, H, W), "triv", "reg"),
              ("ending (reg->RGB 3x3)", m.ending, reg(32), "reg", "triv"),
              ("conv1 1x1", blk.conv1, reg(64), "reg", "reg"),
              ("conv2 depthwise 3x3", blk.conv2, reg(128), "reg", "reg"),
              ("conv3 1x1", blk.conv3, reg(64), "reg", "reg"),
              ("sca (pool + 1x1)", blk.sca, reg(64), "reg", "reg"),
              ("conv4 / conv5", lambda x: blk.conv5(blk.conv4(x)[:, :64]), reg(64), "reg", "reg"),
              ("norm1 LayerNorm2d", blk.norm1, reg(64), "reg", "reg"),
              ("SimpleGate", SimpleGate(), reg(128), "reg", "reg")]
    for i, d in enumerate(m.downs):
        c = 32 * 2 ** i
        layers.append((f"downs.{i} 2x2 s2 ({c}->{2 * c})", d, reg(c), "reg", "reg"))
    for i, u in enumerate(m.ups):
        c = 512 // 2 ** i
        layers.append((f"ups.{i} 1x1+PixelShuffle ({c}->{c // 2})", u, reg(c), "reg", "reg"))
    for nm, mod in [("NAFBlock enc0 (C=32)", m.encoders[0][0]), ("NAFBlock enc3.5 (C=256)", m.encoders[3][5]),
                    ("NAFBlock middle (C=512)", m.middle_blks[0]), ("NAFBlock dec3 (C=32)", m.decoders[3][0])]:
        layers.append((nm, mod, reg(mod.conv1.in_channels), "reg", "reg"))
    assert all(float(b.beta.abs().min()) > 0 and float(b.gamma.abs().min()) > 0
               for b in m.modules() if isinstance(b, NAFBlock))
    for nm, f, x, ki, ko in layers:
        e, s = max_err(f, x, ki, ko)
        check(e / s < 1e-5, f"{nm:38s} rel err {e / s:.2e}")
    # negative control: a stock (untied) 1x1 conv / NAFBlock is not equivariant
    torch.manual_seed(2)
    e, s = max_err(randomize(NAFBlock(64), scale=0.3), reg(64), "reg", "reg")
    check(e / s > 1e-2, f"{'control: stock NAFBlock(64)':38s} rel err {e / s:.2e} (must be large)")


def full_net_errs(net, x):
    """[(g, max abs err)] of f(T_g x) vs T_g f(x)."""
    with torch.no_grad():
        y = net(x)
        return [(g, (net(spatial(g, x)) - spatial(g, y)).abs().max().item()) for g in range(G)], y


def test3_full(dev, sizes, ckpt=None):
    print(f"[3] whole network, all 8 elements, sizes {sizes} ({dev}, fp32)")
    for H, W in sizes:
        x = test_image(1, H, W).to(dev)
        for arch, thr, cmp in (("nafnet32_d4", 1e-4, "<"), ("nafnet32", 1e-2, ">=")):
            torch.manual_seed(0)
            net = load_or_randomize(arch, ckpt if arch == "nafnet32_d4" else None).to(dev).eval()
            errs, y = full_net_errs(net, x)
            e = max(v for _, v in errs)
            ok = e < thr if cmp == "<" else e >= thr
            check(ok, f"{arch:12s} {H}x{W}: max err {e:.2e} (need {cmp} {thr:g}); per g "
                      + " ".join(f"{v:.1e}" for _, v in errs) + f"; |out-in| max {(y - x).abs().max().item():.3f}")
            del net


def project_official(net, path=ROOT / "weights/NAFNet-GoPro-width32.pth"):
    """Orbit-average the official NAFNet-w32 weights into a tied model (realistic weight magnitudes)."""
    sd = torch.load(path, map_location="cpu")
    sd = sd.get("params", sd)
    with torch.no_grad():
        for n, mod, pn, _ in tied_tensors(net):
            tie = mod.parametrizations[pn][0]
            base = torch.zeros(tie.reps.numel()).index_add_(0, tie.orbit, sd[n].reshape(-1).float())
            mod.parametrizations[pn].original.copy_(base / torch.bincount(tie.orbit).float())
        for k, v in net.state_dict().items():
            if ".parametrizations." not in k:
                v.copy_(sd[k])
    return net


def load_or_randomize(arch, ckpt=None, local=False, **aa):
    if ckpt == "proj_official":  # official NAFNet-w32 projected onto the D4-tied subspace
        return project_official(build(arch, local=local, arch_args=aa or None))
    if ckpt:
        ck = torch.load(ckpt, map_location="cpu")
        net = build(ck["arch"], local=local, arch_args={**ck["arch_args"], **aa})
        net.load_state_dict(ck["params"], strict=True)
        return net
    torch.manual_seed(0)
    return randomize(build(arch, local=local, arch_args=aa or None))


def test4_tlc(dev, ckpt=None):
    print(f"[4] TLC Local at 720x1280 ({dev}, fp32)")
    x = test_image(1, 720, 1280).to(dev)
    for nm, arch, aa, thr in (("D4Local odd kernels", "nafnet32_d4", {}, 1e-4),
                              ("D4Local even kernels (tlc_odd False)", "nafnet32_d4", {"tlc_odd": False}, None),
                              ("stock NAFNetLocal", "nafnet32", {}, None)):
        net = load_or_randomize(arch, ckpt if arch == "nafnet32_d4" else None, local=True, **aa).to(dev).eval()
        ks = sorted({tuple(p.kernel_size) for p in net.modules() if isinstance(p, equi.AvgPool2d)})
        errs, _ = full_net_errs(net, x)
        e = max(v for _, v in errs)
        msg = f"{nm:38s} max err {e:.2e}; pool kernels {ks}"
        if thr is None:
            print("    info  " + msg)
        else:
            check(e < thr, msg + f" (need < {thr:g})")
        del net


def test5_odd(dev, ckpt=None):
    print(f"[5] odd sizes: odd_avg (placement mean, exact) vs a single centred placement (approximate) ({dev}, fp32)")
    q8 = lambda t: (t.clamp(0, 1) * 255).round()  # noqa: E731
    for H, W in ((683, 1021), (763, 670), (763, 669)):
        x = test_image(1, H, W).to(dev)
        for local in (False, True):
            for odd_avg in (True, False):
                net = load_or_randomize("nafnet32_d4", ckpt, local=local, odd_avg=odd_avg).to(dev).eval()
                with torch.no_grad():
                    y = net(x)
                    mx, mean, p8 = [], 0.0, 0.0
                    for g in range(1, G):
                        yg = net(spatial(g, x))
                        d = (yg - spatial(g, y)).abs()
                        mx.append(d.max().item())
                        mean += d.mean().item() / (G - 1)
                        p8 += (q8(yg) != spatial(g, q8(y))).float().mean().item() / (G - 1)
                msg = (f"{H}x{W} {'Local' if local else 'plain'} odd_avg {odd_avg!s:5s}: max err {max(mx):.2e}, mean "
                       f"|err| {mean:.2e}, 8-bit values differing {100 * p8:.3f} %")
                if odd_avg:
                    check(max(mx) < 1e-4, msg + " (need < 1e-4)")
                else:
                    print("    info  " + msg, flush=True)
                del net
    x = test_image(1, 256, 256).to(dev)
    with torch.no_grad():
        a = load_or_randomize("nafnet32_d4", ckpt, odd_avg=True).to(dev).eval()(x)
        b = load_or_randomize("nafnet32_d4", ckpt, odd_avg=False).to(dev).eval()(x)
    check(torch.equal(a, b), "256x256 (even): odd_avg True == False bitwise")


def test6_fp16(dev, ckpt=None):
    print(f"[6] fp16 autocast forward + backward, 8-bit view agreement ({dev})")
    net = load_or_randomize("nafnet32_d4", ckpt).to(dev)
    net.train()
    x = test_image(2, 256, 256).to(dev)
    with torch.autocast("cuda", dtype=torch.float16):
        y = net(x)
    loss = (y.float() - x).pow(2).mean()
    loss.backward()
    fin = torch.isfinite(y).all().item() and all(torch.isfinite(p.grad).all().item()
                                                  for p in net.parameters() if p.grad is not None)
    check(fin and torch.isfinite(loss).item(), f"fp16 forward + backward finite (loss {loss.item():.4e})")
    net.eval()
    q8 = lambda t: (t.float().clamp(0, 1) * 255).round()  # noqa: E731
    for H, W in ((256, 256), (720, 1280)):
        x = test_image(1, H, W).to(dev)
        with torch.no_grad():
            q32 = q8(net(x))
            with torch.autocast("cuda", dtype=torch.float16):
                q0 = q8(net(x))
                eq, mx = [], 0.0
                for g in range(1, G):
                    qg = q8(net(spatial(g, x)))
                    eq.append((qg == spatial(g, q0)).float().mean().item())
                    mx = max(mx, (qg - spatial(g, q0)).abs().max().item())
        floor = (q0 == q32).float().mean().item()  # fp16 rounding noise alone (same view, fp16 vs fp32)
        # 99.9 % agreement is reported; the pass criterion is "views agree at least as well as fp16 agrees with
        # fp32 on one view, never by more than 1/255" (fp16 rounding alone already moves > 0.1 % of the 8-bit values)
        check(min(eq) >= floor and mx <= 1,
              f"{H}x{W}: fp16 8-bit view agreement min over g {100 * min(eq):.3f} % (mean "
              f"{100 * sum(eq) / len(eq):.3f} %; >= 99.9 %: {'yes' if min(eq) >= 0.999 else 'no'}), max "
              f"|diff| {mx:.0f}/255; noise floor fp16-vs-fp32 same view {100 * floor:.3f} %")


def test7_ckpt():
    print("[7] checkpoint round trip, export_plain")
    x = test_image(1, 64, 96)
    with tempfile.TemporaryDirectory() as td:
        for aa in ({}, {"width": 48}):
            torch.manual_seed(0)
            m = randomize(build("nafnet32_d4", arch_args=aa)).eval()
            sd = m.state_dict()
            check(not any(k.endswith((".orbit", ".reps")) for k in sd), "no index buffers in the state_dict")
            p = Path(td) / "ck.pth"
            torch.save(checkpoint_dict(m, "nafnet32_d4", 7), p)
            ck = torch.load(p, map_location="cpu")
            m2 = build(ck["arch"], local=True, arch_args=ck["arch_args"])
            m2.load_state_dict(ck["params"], strict=True)
            with torch.no_grad():
                y = m(x)
                d = (m2.eval()(x) - y).abs().max().item()
            check(ck["step"] == 7 and d == 0.0, f"{json.dumps(ck['arch_args'])}: tied ckpt -> Local strict load, "
                                                f"|diff| {d:.1e}")
            torch.save(plain_checkpoint_dict(m, 7), p)
            pk = torch.load(p, map_location="cpu")
            ref = NAFNet(img_channel=3, **{**NAF32, "width": m.arch_args["width"]})
            check(list(pk["params"]) == list(ref.state_dict()) and
                  all(pk["params"][k].shape == v.shape for k, v in ref.state_dict().items()),
                  "export_plain keys / shapes / order == stock NAFNet state_dict")
            m3 = build(pk["arch"], local=True, arch_args=pk["arch_args"])
            m3.load_state_dict(pk["params"], strict=True)
            ref.load_state_dict(pk["params"], strict=True)
            with torch.no_grad():
                d3 = (m3.eval()(x) - y).abs().max().item()
                dr = (ref.eval()(x) - y).abs().max().item()
            check(d3 == 0.0 and dr == 0.0, f"plain ckpt (tie False) |diff| {d3:.1e}; stock NAFNet on the export "
                                           f"|diff| {dr:.1e} (64x96 needs no padding)")
            full = dict(export_plain(m))
            check(all(torch.equal(full[n], getattr(mod, pn)) for n, mod, pn, _ in tied_tensors(m)),
                  "export_plain tensors == expanded tensors")


def test8_params_rng():
    print("[8] parameter counts and RNG pairing")
    for aa, want in (({}, 2.14), ({"width": 48}, 4.79)):
        for seed in (0, 3):
            torch.manual_seed(1000 + 100 * seed)
            ref = build("nafnet32", arch_args=aa or None)
            st_ref = torch.get_rng_state()
            torch.manual_seed(1000 + 100 * seed)
            m = build("nafnet32_d4", arch_args=aa)
            st = torch.get_rng_state()
            rsd = ref.state_dict()
            sc = m.arch_args["end_scale"]
            same = all(torch.equal(mod.parametrizations[pn].original,
                                   (rsd[n] * sc if n == "ending.weight" else rsd[n]).reshape(-1)[
                                       mod.parametrizations[pn][0].reps])
                       for n, mod, pn, _ in tied_tensors(m))
            untied = [k for k in rsd if k in m.state_dict()]
            same_untied = all(torch.equal(rsd[k], m.state_dict()[k]) for k in untied)
            sd_full = export_plain(m)
            stds = [(k, rsd[k].std().item(), sd_full[k].std().item()) for k in rsd
                    if rsd[k].numel() > 1000 and k != "ending.weight"]
            worst = max(abs(a / b - 1) for _, a, b in stds)
            check(torch.equal(st, st_ref) and same and same_untied,
                  f"width {m.arch_args['width']} seed {seed}: RNG state after build == nafnet32's, base == stock "
                  f"init at representatives (ending.weight x {sc:.4f}; {len(untied)} untied tensors equal); "
                  f"expanded/stock weight std worst rel diff {worst:.3f}")
            torch.manual_seed(1000 + 100 * seed)
            m1 = build("nafnet32_d4", arch_args={**aa, "end_scale": 1.0})
            check(torch.equal(torch.get_rng_state(), st_ref) and
                  all(torch.equal(mod.parametrizations[pn].original,
                                  rsd[n].reshape(-1)[mod.parametrizations[pn][0].reps])
                      for n, mod, pn, _ in tied_tensors(m1)),
                  f"width {m.arch_args['width']} seed {seed} end_scale 1: base == stock init at representatives")
        n = count_params(m) / 1e6
        check(abs(n - want) < 0.01, f"nafnet32_d4 {json.dumps(aa)}: {n:.4f}M params (expected {want}M); stock "
                                    f"{count_params(ref) / 1e6:.2f}M")
    torch.manual_seed(5)
    a = build("nafnet32")
    torch.manual_seed(5)
    b = NAFNet(img_channel=3, width=32, middle_blk_num=1, enc_blk_nums=[1, 1, 1, 28], dec_blk_nums=[1, 1, 1, 1])
    check(all(torch.equal(u, v) for u, v in zip(a.state_dict().values(), b.state_dict().values()))
          and list(a.state_dict()) == list(b.state_dict()), "default nafnet32 == stock NAFNet-w32 (bitwise)")


# ------------------------------------------------------------------------------------------------ timing
def time_one(arch, aa, iters=60, warm=15, bs=4, patch=256):
    import torch._dynamo
    from torch._dynamo.utils import counters
    tag = arch
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(0)
    net = build(arch, arch_args=aa or None).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3, betas=(0.9, 0.9))
    scaler = torch.cuda.amp.GradScaler()
    fwd = torch.compile(net)
    b = torch.rand(bs, 3, patch, patch, device=dev)
    s = torch.rand(bs, 3, patch, patch, device=dev)
    scale = 10 / math.log(10)
    with torch.autocast("cuda", dtype=torch.float16):  # compiled == eager before training
        d = (fwd(b).float() - net(b).float()).abs().max().item()

    def step():
        with torch.autocast("cuda", dtype=torch.float16):
            pred = fwd(b)
        loss = scale * torch.log((pred.float() - s).pow(2).mean(dim=(1, 2, 3)) + 1e-8).mean()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.01)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        return loss

    t0 = time.time()
    for _ in range(warm):
        step()
    torch.cuda.synchronize()
    tc = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(iters):
        t = time.time()
        loss = step()
        torch.cuda.synchronize()
        ts.append(time.time() - t)
    ts.sort()
    # cost of expanding the tied tensors (forward gathers only, eager)
    texp = None
    if arch == "nafnet32_d4":
        names = list(tied_tensors(net))
        for _ in range(3):
            [getattr(mod, pn) for _, mod, pn, _ in names]
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(20):
            [getattr(mod, pn) for _, mod, pn, _ in names]
        torch.cuda.synchronize()
        texp = (time.time() - t) / 20
    out = {"arch": tag, "arch_args": aa, "params_M": count_params(net) / 1e6, "s_per_it": ts[len(ts) // 2],
           "s_per_it_mean": sum(ts) / len(ts), "peak_mem_GB": torch.cuda.max_memory_allocated() / 2 ** 30,
           "warmup_s": tc, "loss_finite": bool(torch.isfinite(loss)), "compiled_vs_eager_fp16": d,
           "graph_breaks": int(sum(counters["graph_break"].values())), "eager_expand_s": texp,
           "gpu": torch.cuda.get_device_name()}
    print("TIMING " + json.dumps(out), flush=True)


def parse_cfg(c):
    arch, _, js = c.partition(":")
    return arch, json.loads(js) if js else {}


DEFAULT_TIMING = ["nafnet32", 'nafnet32:{"width":48}', "nafnet32_d4", 'nafnet32_d4:{"width":48}']

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true", help="run tests 3-6 on cuda (all sizes)")
    ap.add_argument("--only", nargs="*", type=int, default=None, help="subset of tests 1..8")
    ap.add_argument("--ckpt", default=None, help="trained nafnet32_d4 checkpoint for tests 3-6 (else random)")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--configs", nargs="*", default=DEFAULT_TIMING, help="arch[:json arch_args]")
    ap.add_argument("--iters", type=int, default=60, help="timed steps per config (median reported)")
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.one:
        time_one(*parse_cfg(args.one), iters=args.iters)
        sys.exit(0)
    if args.timing:  # each config in a fresh process (clean compile + peak-memory accounting)
        rows = []
        for c in args.configs:
            r = subprocess.run([sys.executable, __file__, "--one", c, "--iters", str(args.iters)],
                               capture_output=True, text=True)
            line = [l for l in r.stdout.splitlines() if l.startswith("TIMING ")]
            if not line:
                print(f"{c}: FAILED\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}")
                continue
            rows.append(json.loads(line[0][7:]))
            print(line[0], flush=True)
        base = next((r["s_per_it"] for r in rows if r["arch"] == "nafnet32" and not r["arch_args"]), None)
        print(f"\n{'config':32s} {'params':>8s} {'s/it':>7s} {'xNAF':>6s} {'peakGB':>7s} {'breaks':>6s}")
        for r in rows:
            name = r["arch"] + (json.dumps(r["arch_args"]) if r["arch_args"] else "")
            rel = r["s_per_it"] / base if base else float("nan")
            print(f"{name:32s} {r['params_M']:7.3f}M {r['s_per_it']:7.4f} {rel:6.3f} {r['peak_mem_GB']:7.2f} "
                  f"{r['graph_breaks']:6d}")
        sys.exit(0)
    dev = torch.device("cuda" if args.gpu else "cpu")
    run = args.only or [1, 2, 3, 4, 5, 6, 7, 8]
    t0 = time.time()
    for i in run:
        if i == 1:
            test1_invariant()
        elif i == 2:
            test2_layers()
        elif i == 3:
            test3_full(dev, [(256, 256), (720, 1280), (1280, 720)] if args.gpu else [(256, 256)], args.ckpt)
        elif i == 4 and args.gpu:
            test4_tlc(dev, args.ckpt)
        elif i == 5 and args.gpu:
            test5_odd(dev, args.ckpt)
        elif i == 6 and args.gpu:
            test6_fp16(dev, args.ckpt)
        elif i == 7:
            test7_ckpt()
        elif i == 8:
            test8_params_rng()
    print(f"\n{len(FAILS)} FAILED ({time.time() - t0:.0f}s): {FAILS}" if FAILS else
          f"\nALL TESTS PASSED ({time.time() - t0:.0f}s)")
    sys.exit(1 if FAILS else 0)
