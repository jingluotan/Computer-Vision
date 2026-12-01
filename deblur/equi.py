"""D4-equivariant NAFNet ('nafnet32_d4'): NAFNet-w32 with every tensor tied so that the network commutes exactly
with the 8 rotations / flips of the image (the dihedral group D4 = p4m point group).

Group. Element g in 0..7, g = 4 s + k, acts on the last two (spatial) dims of any tensor as
    T_g(x) = rot90(flip_W^s(x), k)          (flip_W = x.flip(-1), rot90 = torch.rot90(., k, dims=(-2, -1)))
Generators: R = 1 (rot90), M = 4 (flip). The composition table MUL[a][b] = c  <=>  T_a(T_b(x)) = T_c(x) and the
inverses are derived numerically from T (never written by hand), so the index conventions below cannot drift
from the spatial action.

Features (field-major regular representation). A feature map with C = 8 F channels holds F regular fields;
channel c = 8 f + h. The group acts as
    (g.x)_{f,h}(p) = x_{f, g^-1 h}(M_g^-1 p)    i.e.  g.x = T_g(x)[:, IDX_g],  IDX_g[8 f + h] = 8 f + MUL[g^-1][h].
RGB images (and the RGB output) carry the trivial representation: g.x = T_g(x).

Weights. A (strided / transposed) convolution W[o, i, d] is equivariant iff W[pi_g o, pi_g i, A_g d] = W[o, i, d]
for every g, i.e. iff W is a fixed point of
    (g.W) = T_g(W)[IDX_g (if o regular)][:, IDX_g (if i regular)]
with T_g acting on the kernel's (kh, kw) plane (rotation / flip about the kernel centre). The same formula holds
  * for odd kernels (3x3 intro / depthwise / ending, 1x1),
  * for the 2x2 stride-2 downsampling conv: on an even-sized map T_g maps 2x2 blocks to 2x2 blocks and acts
    inside each block exactly as T_g on the 2x2 kernel,
  * for conv1x1 + PixelShuffle(2) ups, viewed as a 2x2 stride-2 transposed conv
    W_eff[c', i, a, b] = W[4 c' + 2 a + b, i, 0, 0] (PixelShuffle: out[c', 2y + a, 2x + b] = in[4 c' + 2 a + b, y, x]).
Depthwise convs use (C, 1, kh, kw) with o regular and i trivial; vectors (biases, LayerNorm affine, beta, gamma)
use (C, 1, 1, 1) with o regular (tied per field); ending.bias (RGB) is untied. scripts/test_equi.py checks every
layer, every NAFBlock and the whole network numerically against these definitions for all 8 elements.

Tying. For each parameter the index tensor arange(numel) is pushed through the two generators; the connected
components (orbits) of k ~ (g.I)[k] are exactly the sets of entries that must be equal. The parameter becomes a
1-D base vector (one entry per orbit) and the full tensor is base[orbit] (torch.nn.utils.parametrize, D4Tie with
non-persistent int64 index buffers). right_inverse takes the orbit representative (smallest flat index), so the
model is built as a stock NAFNet (identical global RNG draws as nafnet32 of the same seed) and every base entry
equals the stock init at its representative: the expanded weights keep the stock init distribution and the
global RNG afterwards equals nafnet32's. One exception, end_scale: the ending conv (regular -> RGB) sums 8 tied
copies of each kernel over the 8 channels of a field, and at init those channels carry transformed copies of the
same response, so the copies add coherently and the initial residual f(x) - x is ~1.1-2.9x a stock NAFNet's of the
same seed (GoPro 256 crops, seeds 0-3, w32: residual std 0.16-0.44 vs 0.08-0.23, init PSNR 6.6-15.3 dB vs
12.2-20.4 dB). The ending weight is therefore multiplied by end_scale = 1/sqrt(8) (the fully coherent bound) before tying; this uses
no RNG, so the pairing is unchanged. After it the residual std ratio D4 / NAFNet is 0.67-1.31 (w32) and
0.42-0.73 (w48) on the same crops and seeds.

Other pieces: SimpleGate's chunk(2) splits whole fields (C/2 is a multiple of 8) and the gate product of two
regular fields is equivariant; SCA's global pool and LayerNorm statistics are permutation invariant;
check_image_size pads centred (exact when H and W are even: the padded multiple-of-16 grid is then symmetric).
An odd side cannot be placed symmetrically on the stride-2 grid (the two 1-px placements are swapped by the flip
along that axis, and with random weights the error is O(1), not "1 px"; RealBlur-J/R test: 728 of 980 images have
an odd side). With odd_avg (default) the output is the mean over both placements of every odd axis (2 forwards for
one odd side, 4 for two); the group permutes that set of placements, so the result is exactly equivariant at any
size. Even sizes (all GoPro / HIDE images, all training crops) run one forward, bit-identical to odd_avg False;
NAFNetD4Local (TLC) uses odd pool kernels k + 1 so every window is centred on its
pixel (the stock even k = 1.5 x train size windows are off-centre by half a pixel, which breaks the flips).

arch_args (defaults D4_DEFAULTS; unknown keys raise):
    width      32          multiple of 8 (32 = 4 regular fields at full resolution; 48 = 6)
    tie        True        False = stock (untied) NAFNet weights with the D4 padding / TLC: loads export_plain()
    tlc_odd    True        odd TLC pool kernels (NAFNetD4Local)
    pad_mode   'constant'  F.pad mode of the centred check_image_size padding
    end_scale  1/sqrt(8)   init multiplier of ending.weight before tying (no effect on loaded checkpoints)
    odd_avg    True        odd H / W: average the two 1-px placements per odd axis (exact; 2-4x inference cost);
                           False = single centred placement (approximate on odd sizes, one forward)

Training cost: the expansion is a gather per tied tensor; under torch.compile inductor fuses each gather into its
consumer (GPU kernel time per step = stock NAFNet's, RTX 6000 batch 4) and the backward is one small index-add
kernel per tensor, so the extra cost is CPU-side launch / runtime overhead. Measured scripts/train.py step times
(compiled fp16, batch 4 per GPU, 256 crops): 1 GPU 0.167-0.172 s/it vs 0.115 (~1.45x); 4-GPU DDP (slurm/train.sbatch,
mean of the 50-step windows 100-300): NAFNet-w32 0.133, D4-w32 0.142 (1.07x), NAFNet-w48 0.144, D4-w48 0.149
s/it. The step is launch-bound at batch 4, so the 2.25x FLOPs of the w48 arms barely show. A single fused gather
of all tensors + torch.func.functional_call was tried and is slower (dynamo still evaluates the parametrizations,
and the 17M-entry index_select / index_add costs ~14 ms GPU per step).

State dict: parametrized tensors are stored as '<module>.parametrizations.<name>.original' (base vectors).
export_plain(model) gives the stock NAFNet 'params' state_dict (expanded tensors, stock key names);
plain_checkpoint_dict() wraps it with arch 'nafnet32_d4' + arch_args tie=False (same function as the tied model,
loads into any NAFNet / NAFNetLocal with strict=True).
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

from .nafnet_arch import AvgPool2d, LayerNorm2d, Local_Base, NAFBlock, NAFNet

NAF_BLOCKS = dict(middle_blk_num=1, enc_blk_nums=[1, 1, 1, 28], dec_blk_nums=[1, 1, 1, 1])
D4_DEFAULTS = dict(width=32, tie=True, tlc_odd=True, pad_mode="constant", end_scale=8 ** -0.5, odd_avg=True)
G = 8
R, M = 1, 4  # generators: rot90, flip


# ----------------------------------------------------------------------------------------------- group
def spatial(g, x):
    """T_g on the last two dims: flip W (if g >= 4), then rot90 (g % 4) times."""
    s, k = divmod(int(g), 4)
    if s:
        x = x.flip(-1)
    return torch.rot90(x, k, dims=(-2, -1)) if k else x


def _table():
    probe = torch.randn(5, 5, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    imgs = [spatial(g, probe) for g in range(G)]
    assert all(not torch.equal(imgs[a], imgs[b]) for a in range(G) for b in range(a)), "T_g not distinct"
    mul = [[next(c for c in range(G) if torch.equal(spatial(a, spatial(b, probe)), imgs[c])) for b in range(G)]
           for a in range(G)]
    inv = [next(b for b in range(G) if mul[a][b] == 0) for a in range(G)]
    return mul, inv


MUL, INV = _table()


def chan_idx(g, C):
    """IDX_g for a C-channel regular feature: (g.x) = T_g(x)[:, IDX_g]."""
    assert C % G == 0, C
    perm = torch.tensor([MUL[INV[g]][h] for h in range(G)])
    return (torch.arange(C // G)[:, None] * G + perm[None, :]).reshape(-1)


def act_feat(g, x, kind="reg"):
    """Group action on a (B, C, H, W) feature: 'reg' (field-major regular) or 'triv' (RGB)."""
    y = spatial(g, x)
    return y[:, chan_idx(g, x.shape[1]).to(x.device)] if kind == "reg" else y


def act_weight(g, W, otype, itype):
    """g.W for a canonical (O, I, kh, kw) weight: T_g on the kernel plane, IDX_g on regular channel axes."""
    y = spatial(g, W)
    if otype == "reg":
        y = y[chan_idx(g, y.shape[0]).to(y.device)]
    if itype == "reg":
        y = y[:, chan_idx(g, y.shape[1]).to(y.device)]
    return y


# --------------------------------------------------------------------------- canonical views of parameters
def to_canon(t, view):
    if view == "conv":
        return t
    if view == "vec":  # (C,) or (1, C, 1, 1)
        return t.reshape(-1, 1, 1, 1)
    if view == "shuffle":  # conv1x1 (4 Co, Ci, 1, 1) before PixelShuffle(2) -> transposed-conv kernel (Co, Ci, 2, 2)
        o4, ci = t.shape[:2]
        return t.reshape(o4 // 4, 2, 2, ci).permute(0, 3, 1, 2)
    raise ValueError(view)


def from_canon(c, view, shape):
    if view == "shuffle":
        return c.permute(0, 2, 3, 1).reshape(shape)
    return c.reshape(shape)


def act_param(g, t, spec):
    """g acting on a parameter tensor in its own shape. spec = (otype, itype, view)."""
    otype, itype, view = spec
    return from_canon(act_weight(g, to_canon(t, view), otype, itype), view, t.shape)


def orbit_index(shape, spec):
    """(orbit id per entry (shape), representative flat index per orbit) under <R, M>."""
    n = 1
    for s in shape:
        n *= s
    idx = torch.arange(n).reshape(shape)
    perms = []
    for g in (R, M):
        p = act_param(g, idx, spec).reshape(-1)
        assert torch.equal(p.sort().values, torch.arange(n)), "group action is not a permutation"
        q = torch.empty_like(p)
        q[p] = torch.arange(n)
        perms += [p, q]
    lab = torch.arange(n)
    while True:  # min-label propagation; orbits have <= 8 elements
        new = lab
        for p in perms:
            new = torch.minimum(new, new[p])
        if torch.equal(new, lab):
            break
        lab = new
    reps, orbit = torch.unique(lab, return_inverse=True)  # reps = smallest flat index of each orbit
    return orbit.reshape(shape), reps


class D4Tie(nn.Module):
    """Parametrization: full = base[orbit]; right_inverse(full) = full at the orbit representatives."""

    def __init__(self, shape, spec):
        super().__init__()
        orbit, reps = orbit_index(tuple(shape), spec)
        self.register_buffer("orbit", orbit.reshape(-1), persistent=False)
        self.register_buffer("reps", reps, persistent=False)
        self.shape = tuple(shape)
        self.spec = spec

    def forward(self, base):
        return base.index_select(0, self.orbit).view(self.shape)

    def right_inverse(self, full):
        return full.reshape(-1).index_select(0, self.reps.to(full.device))

    def extra_repr(self):
        return f"shape={self.shape}, spec={self.spec}, orbits={self.reps.numel()}"


# ------------------------------------------------------------------------------------- NAFNet tying specs
def tie_specs(net):
    """[(module, param name, spec)] for every parameter of a stock NAFNet; spec None = left untied (trivial)."""
    out, seen = [], set()
    ups = {id(seq[0]) for seq in net.ups}
    for mname, mod in net.named_modules():
        if isinstance(mod, nn.Conv2d):
            ti = "triv" if mod.in_channels == 3 else "reg"
            to = "triv" if mod.out_channels == 3 else "reg"
            if id(mod) in ups:
                ws = ("reg", "reg", "shuffle")
            elif mod.groups > 1:
                assert mod.groups == mod.in_channels == mod.out_channels, mname
                ws = ("reg", "triv", "conv")  # depthwise (C, 1, kh, kw)
            else:
                assert mod.groups == 1, mname
                ws = (to, ti, "conv")
            out.append((mname, mod, "weight", ws))
            if mod.bias is not None:
                out.append((mname, mod, "bias", None if to == "triv" else ("reg", "triv", "vec")))
        elif isinstance(mod, LayerNorm2d):
            out += [(mname, mod, n, ("reg", "triv", "vec")) for n in ("weight", "bias")]
        elif isinstance(mod, NAFBlock):
            out += [(mname, mod, n, ("reg", "triv", "vec")) for n in ("beta", "gamma")]
    for mname, mod, pn, _ in out:
        seen.add(f"{mname}.{pn}" if mname else pn)
    allp = {n for n, _ in net.named_parameters()}
    assert seen == allp, f"tie_specs: uncovered {sorted(allp - seen)[:5]} / unknown {sorted(seen - allp)[:5]}"
    return [(mname, mod, pn, spec) for mname, mod, pn, spec in out]


def tie_d4(net):
    """Register D4Tie on every parameter of a stock NAFNet (in place; no RNG use). Returns tie_specs(net)."""
    specs = tie_specs(net)
    for _, mod, pn, spec in specs:
        if spec is not None:
            parametrize.register_parametrization(mod, pn, D4Tie(getattr(mod, pn).shape, spec))
    return specs


def _merge(arch_args):
    a = dict(arch_args or {})
    bad = set(a) - set(D4_DEFAULTS)
    if bad:
        raise ValueError(f"nafnet32_d4: unknown arch_args {sorted(bad)}; allowed {sorted(D4_DEFAULTS)}")
    a = copy.deepcopy({**D4_DEFAULTS, **a})
    if a["width"] % G:
        raise ValueError(f"nafnet32_d4: width must be a multiple of {G}, got {a['width']}")
    return a


def _unwrap(model):
    m = getattr(model, "module", model)
    return getattr(m, "_orig_mod", m)


# ------------------------------------------------------------------------------------------------ models
class NAFNetD4(NAFNet):
    def __init__(self, **arch_args):
        a = _merge(arch_args)
        super().__init__(img_channel=3, width=a["width"], **copy.deepcopy(NAF_BLOCKS), pad_mode=a["pad_mode"])
        self.arch_args = a
        if a["end_scale"] != 1:
            with torch.no_grad():
                self.ending.weight.mul_(a["end_scale"])
        if a["tie"]:
            tie_d4(self)
            # the int64 index buffers are constants: keep DDP (broadcast_buffers=True) from re-broadcasting
            # ~150 MB from rank 0 on every forward
            self._ddp_params_and_buffers_to_ignore = [n for n, _ in self.named_buffers()
                                                      if n.endswith((".orbit", ".reps"))]

    def _axis(self, n):
        """[(before, after)] padding placements of one axis to a multiple of 16 (two when the padding is odd)."""
        p = self.padder_size
        P = (p - n % p) % p
        out = [(P // 2, P - P // 2)]
        if P % 2 and self.arch_args["odd_avg"]:
            out.append((P - P // 2, P // 2))
        return out

    def _pads(self, h, w):
        """Centred placement (top, bottom, left, right); bottom / right get the extra pixel of an odd padding."""
        (t, b), (l, r) = self._axis(h)[0], self._axis(w)[0]
        return t, b, l, r

    def _pad(self, x, t, b, l, r):
        if not (t or b or l or r):
            return x
        if self.pad_mode == "constant":
            return F.pad(x, (l, r, t, b))
        return F.pad(x, (l, r, t, b), mode=self.pad_mode)

    def check_image_size(self, x):
        """Centred padding to a multiple of 16 (symmetric when the padding per axis is even)."""
        return self._pad(x, *self._pads(*x.shape[-2:]))

    def _net(self, inp):
        x = self.intro(inp)
        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encs.append(x)
            x = down(x)
        x = self.middle_blks(x)
        for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            x = up(x)
            x = x + enc_skip
            x = decoder(x)
        x = self.ending(x)
        return x + inp

    def _forward(self, inp):
        H, W = inp.shape[-2:]
        out = None
        places = [(t, b, l, r) for t, b in self._axis(H) for l, r in self._axis(W)]
        for t, b, l, r in places:  # one placement for even H, W; the mean over 2 / 4 for odd sides
            y = self._net(self._pad(inp, t, b, l, r))[:, :, t:t + H, l:l + W]
            out = y if out is None else out + y
        return out if len(places) == 1 else out / len(places)

    def forward(self, inp):
        if (self.arch_args["tie"] and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
                and not parametrize._cache_enabled):
            with parametrize.cached():  # inference: expand every tied tensor once per call
                return self._forward(inp)
        return self._forward(inp)


def odd_tlc_kernels(model):
    """TLC AvgPool2d kernels k -> k + 1 when k is even (windows centred on their pixel)."""
    for m in model.modules():
        if isinstance(m, AvgPool2d) and m.kernel_size is not None:
            m.kernel_size = [k + 1 if k % 2 == 0 else k for k in m.kernel_size]


class NAFNetD4Local(Local_Base, NAFNetD4):
    def __init__(self, train_size=(1, 3, 256, 256), fast_imp=False, **arch_args):
        Local_Base.__init__(self)
        NAFNetD4.__init__(self, **arch_args)
        N, C, H, W = train_size
        self.eval()
        with torch.no_grad():
            self.convert(base_size=(int(H * 1.5), int(W * 1.5)), train_size=train_size, fast_imp=fast_imp)
        if self.arch_args["tlc_odd"]:
            odd_tlc_kernels(self)


# ------------------------------------------------------------------------------------------------ export
@torch.no_grad()
def export_plain(model):
    """Stock NAFNet state_dict (expanded tensors, stock key names) of a (possibly DDP / compiled) NAFNetD4."""
    m = _unwrap(model)
    full = {}
    for name, mod in m.named_modules():
        if parametrize.is_parametrized(mod):
            for pn in mod.parametrizations.keys():
                full[f"{name}.parametrizations.{pn}.original"] = (f"{name}.{pn}" if name else pn,
                                                                    getattr(mod, pn).detach().clone())
    sd = {}
    for k, v in m.state_dict().items():
        if k in full:
            sd[full[k][0]] = full[k][1]
        else:
            assert ".parametrizations." not in k, k
            sd[k] = v.detach().clone()
    with torch.random.fork_rng(devices=[]), torch.device("meta"):  # stock key order (no RNG / memory use)
        order = list(NAFNet(img_channel=3, width=m.arch_args["width"], **copy.deepcopy(NAF_BLOCKS)).state_dict())
    assert sorted(order) == sorted(sd), "export_plain: keys differ from a stock NAFNet"
    return {k: sd[k] for k in order}


def plain_checkpoint_dict(model, step):
    """{'params': export_plain, 'arch': 'nafnet32_d4', 'arch_args': {..., tie: False}, 'step'}: the same function
    as the tied model under scripts/eval_model.py; 'params' also loads into a stock NAFNet(Local)."""
    m = _unwrap(model)
    return {"params": export_plain(m), "arch": "nafnet32_d4", "arch_args": {**copy.deepcopy(m.arch_args),
                                                                             "tie": False}, "step": step}
