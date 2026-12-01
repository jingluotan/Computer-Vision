"""Trainer: any deblur.models arch on any deblur.datasets dataset, multi-GPU (DDP).

Recipe (the official NAFNet GoPro recipe): PSNR loss, AdamW lr 1e-3, weight decay 1e-3, betas 0.9/0.9, cosine
decay to 1e-7 over --iters, global grad-norm clip 0.01, random 256 x 256 crops with flip + transpose augmentation.
Two engineering additions are used for every arm alike: fp16 autocast and torch.compile.
The final model is the last checkpoint (runs/<tag>/final.pth). The periodic TLC PSNR (GoPro dev, or k fixed
images of the dataset's TRAIN split) is monitoring only: it never touches a test split and selects nothing.

  torchrun --nproc_per_node 4 scripts/train.py --tag gopro_naf --dataset gopro --arch nafnet32
  torchrun --nproc_per_node 4 scripts/train.py --tag gopro_d4 --dataset gopro --arch nafnet32_d4
  torchrun --nproc_per_node 4 scripts/train.py --tag rbj_d4 --dataset realblur_j --arch nafnet32_d4 \
      --arch_args '{"odd_avg": false}'
The total batch is --bs_per_gpu x number of processes. Resumes automatically from runs/<tag>/state.pt.

Pairing of the two arms (same --seed):
  * torch / numpy global seeds are 1000 + rank + 100 * seed. nafnet32_d4 is built from the same RNG draws as
    nafnet32 (deblur/equi.py), so both arms start from the same initial weights; this is checked at start-up
    (the global RNG state after the build must equal the state after building a reference NAFNet of the same
    width; a mismatch is logged as a WARNING).
  * The DataLoader gets an explicit torch.Generator set to the state after building a reference nafnet32. The
    loader draws its worker base seed from it and the workers seed numpy from that (worker_init), so the crop
    stream depends only on (seed, rank, workers), never on the architecture: both arms see the same crops.
  * Resume: the generator is reseeded from (seed, rank, step), so a resumed run gets a fresh deterministic crop
    stream (it differs from the stream of an uninterrupted run).

--keep_every N keeps runs/<tag>/ckpt_<step>.pth every N steps (for learning curves; for nafnet32_d4 also
ckpt_<step>_plain.pth = deblur.equi.plain_checkpoint_dict: the expanded stock-NAFNet tensors, tie=False).

Logged every --log_every steps (also to runs/<tag>/stats.jsonl): loss, lr, s/it, data time, peak memory, mean
global grad norm before clipping, and the number of steps skipped by GradScaler in the window.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deblur.datasets import DATASETS, ROOT, PairCropDataset, list_items, load_pair, worker_init  # noqa: E402
from deblur.equi import plain_checkpoint_dict  # noqa: E402
from deblur.metrics import psnr_torch  # noqa: E402
from deblur.models import ARCHS, build, checkpoint_dict, count_params  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True, help="run name: outputs go to runs/<tag>/")
ap.add_argument("--dataset", default="gopro", choices=DATASETS)
ap.add_argument("--subset", default="train", choices=["train", "train_nodev"], help="train_nodev: GoPro only")
ap.add_argument("--arch", default="nafnet32", choices=sorted(ARCHS))
ap.add_argument("--arch_args", default="{}", help="JSON dict merged over the arch defaults (deblur/models.py)")
ap.add_argument("--seed", type=int, default=0, help="offsets all RNG seeds (model init, crops)")
ap.add_argument("--iters", type=int, default=100000)
ap.add_argument("--bs_per_gpu", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--eta_min", type=float, default=1e-7)
ap.add_argument("--wd", type=float, default=1e-3)
ap.add_argument("--clip", type=float, default=0.01)
ap.add_argument("--workers", type=int, default=3, help="loader workers per process (part of the crop stream)")
ap.add_argument("--patch", type=int, default=256)
ap.add_argument("--eval_split", default="auto", choices=["auto", "dev", "train", "none"],
                help="monitoring images: GoPro dev, or fixed images of the dataset's TRAIN split (auto: dev for "
                     "GoPro, train otherwise). Never a test split; no checkpoint selection")
ap.add_argument("--eval_n", type=int, default=50, help="evenly spaced monitoring images (0 = all)")
ap.add_argument("--eval_every", type=int, default=10000)
ap.add_argument("--save_every", type=int, default=2000)
ap.add_argument("--log_every", type=int, default=200)
ap.add_argument("--keep_every", type=int, default=0, help="keep ckpt_<step>.pth every N steps (0 = off)")
ap.add_argument("--no_compile", action="store_true")
args = ap.parse_args()
arch_args = json.loads(args.arch_args)
assert isinstance(arch_args, dict), "--arch_args must be a JSON object"
assert args.subset == "train" or args.dataset == "gopro", "train_nodev exists for GoPro only"
eval_split = args.eval_split if args.eval_split != "auto" else ("dev" if args.dataset == "gopro" else "train")
assert eval_split != "dev" or args.dataset == "gopro", "dev split exists for GoPro only"

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
local = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local)
dev = torch.device("cuda", local)
SEED = 1000 + rank + 100 * args.seed
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.backends.cudnn.benchmark = True

run = ROOT / "runs" / args.tag
if rank == 0:
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(args) | {"world": world}, indent=1))


def log(msg):
    if rank == 0:
        msg = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(msg, flush=True)
        with open(run / "train.log", "a") as f:
            f.write(msg + "\n")


# --- model (initial weights paired with nafnet32 of the same seed; see module docstring) ----------------------
with torch.random.fork_rng(devices=[]):
    build("nafnet32")
    ref_state = torch.get_rng_state()  # global RNG after building nafnet32 from SEED
net = build(args.arch, arch_args=arch_args)
init_paired = torch.equal(torch.get_rng_state(), ref_state)
if arch_args.get("width", 32) != 32:
    # width-matched pairing check (NAFNet-w48 <-> D4-w48); the crop stream still uses the w32 ref_state above
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        build("nafnet32", arch_args={"width": arch_args["width"]})
        ref_w = torch.get_rng_state()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        build(args.arch, arch_args=arch_args)
        init_paired = torch.equal(torch.get_rng_state(), ref_w)
net = net.to(dev)
train_params = list(net.parameters())
opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.9))
scaler = torch.cuda.amp.GradScaler()

# DataLoader generator = reference state (architecture independent); reseeded from the step on resume
gen = torch.Generator()
gen.set_state(ref_state)
step = 0
state_path = run / "state.pt"
if state_path.is_file():
    st = torch.load(state_path, map_location="cpu")
    net.load_state_dict(st["net"])
    opt.load_state_dict(st["opt"])
    scaler.load_state_dict(st["scaler"])
    step = st["step"]
    gen.manual_seed(SEED + 1_000_003 * step)
    log(f"resumed from step {step} (fresh crop stream seeded from step)")

ddp = DDP(net, device_ids=[local])
fwd = ddp if args.no_compile else torch.compile(ddp)

# --- data ---------------------------------------------------------------------------------------------------
ds = PairCropDataset(args.dataset, args.subset, args.patch, length=10**9, u8=True)
dl = iter(DataLoader(ds, batch_size=args.bs_per_gpu, num_workers=args.workers, worker_init_fn=worker_init,
                     pin_memory=True, persistent_workers=True, prefetch_factor=4, generator=gen))
SCALE = 10 / math.log(10)


def lr_at(s):  # cosine annealing from lr to eta_min over all iterations
    return args.eta_min + (args.lr - args.eta_min) * 0.5 * (1 + math.cos(math.pi * s / args.iters))


# --- monitoring ---------------------------------------------------------------------------------------------
if eval_split == "none":
    eval_items = []
else:
    _all = list_items(args.dataset, eval_split)
    n = len(_all) if args.eval_n <= 0 else min(args.eval_n, len(_all))
    eval_items = [_all[int(i * len(_all) / n)] for i in range(n)]


@torch.no_grad()
def evaluate():
    """PSNR (8-bit) with TLC (Local variant, as at test time), fp32, full resolution. Monitoring only."""
    with torch.random.fork_rng(devices=[]):  # building must not move the global RNG
        m = build(args.arch, local=True, arch_args=arch_args)
    m.load_state_dict(checkpoint_dict(net, args.arch, step)["params"])
    m = m.to(dev).eval()
    ps = []
    for it in eval_items:
        bu, su = load_pair(it)
        b = torch.from_numpy(bu).permute(2, 0, 1)[None].float().div(255).to(dev)
        s = torch.from_numpy(su).permute(2, 0, 1)[None].float().div(255).to(dev)
        ps += psnr_torch(m(b), s)
    del m
    torch.cuda.empty_cache()
    return float(np.mean(ps))


def keep():
    """runs/<tag>/ckpt_<step>.pth (+ _plain for nafnet32_d4), rank 0, atomic."""
    if rank == 0:
        cks = [(f"ckpt_{step}.pth", checkpoint_dict(net, args.arch, step))]
        if args.arch == "nafnet32_d4":
            cks.append((f"ckpt_{step}_plain.pth", plain_checkpoint_dict(net, step)))
        for name, ck in cks:
            tmp = run / (name + ".tmp")
            torch.save(ck, tmp)
            tmp.rename(run / name)


def save(name="state.pt"):
    if rank == 0:
        tmp = run / (name + ".tmp")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step,
                    "arch": args.arch, "arch_args": net.arch_args}, tmp)
        tmp.rename(run / name)


log(f"{args.arch} ({count_params(net)/1e6:.2f}M) arch_args={json.dumps(net.arch_args)} "
    f"{args.dataset}/{args.subset}: {len(ds.items)} train images, world={world}, batch={args.bs_per_gpu * world}, "
    f"iters={args.iters}, seed={args.seed}, monitor={eval_split}-{len(eval_items)}")
if not init_paired:
    log("WARNING: the global RNG after building this arch differs from NAFNet's: initial weights may not be paired")
tw = time.time()
acc = {"loss": 0.0, "n_loss": 0, "n": 0, "data": 0.0, "gnorm": 0.0, "n_gn": 0}
bad_streak = 0
while step < args.iters:
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    td = time.time()
    d = next(dl)
    b = d[0].to(dev, non_blocking=True).float().div_(255)
    s = d[1].to(dev, non_blocking=True).float().div_(255)
    acc["data"] += time.time() - td
    with torch.autocast("cuda", dtype=torch.float16):
        pred = fwd(b)
    loss = SCALE * torch.log((pred.float() - s).pow(2).mean(dim=(1, 2, 3)) + 1e-8).mean()  # PSNR loss
    if os.environ.get("DEBLUR_TEST_NAN_AT") == f"{rank}:{step}":  # test hook for the skip path below
        loss = loss * float("nan")
    loss_ok = bool(torch.isfinite(loss))
    if loss_ok:
        bad_streak = 0
    else:
        # A rare fp16 forward overflow on one rank's batch. Its non-finite grads reach every rank through DDP's
        # all-reduce, so GradScaler skips this step on all ranks alike (as for any inf-grad step). Only a streak
        # of such steps means divergence. A run that never hits this path is unchanged by it.
        bad_streak += 1
        print(f"[rank {rank}] step {step}: nonfinite loss, step skipped by GradScaler (streak {bad_streak})",
              flush=True)
        if bad_streak >= 20:
            print(f"[rank {rank}] NON-FINITE LOSS for {bad_streak} consecutive steps at step {step}", flush=True)
            sys.exit(3)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    gn_f = float(torch.nn.utils.clip_grad_norm_(train_params, args.clip))
    finite = math.isfinite(gn_f)  # inf / nan on GradScaler-skipped steps: keep them out of the averages
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    step += 1
    if loss_ok:
        acc["loss"] += loss.item()
        acc["n_loss"] += 1
    acc["gnorm"] += gn_f if finite else 0.0
    acc["n_gn"] += finite
    acc["n"] += 1
    if step % args.log_every == 0:
        k = acc["n"]
        el = (time.time() - tw) / k  # s/it over this logging window (excludes earlier compile time)
        tw = time.time()
        rec = {"step": step, "loss": acc["loss"] / max(acc["n_loss"], 1), "lr": lr_at(step), "s_it": el,
               "mem_gb": torch.cuda.max_memory_allocated() / 2**30, "gnorm": acc["gnorm"] / max(acc["n_gn"], 1),
               "skipped": k - acc["n_gn"]}
        log(f"step {step}/{args.iters} loss={rec['loss']:.3f} (train ~{-rec['loss']:.2f}dB) lr={rec['lr']:.2e} "
            f"{el:.3f}s/it data={acc['data']/k:.3f}s gnorm={rec['gnorm']:.3f} skip={rec['skipped']} "
            f"eta={el*(args.iters-step)/3600:.2f}h mem={rec['mem_gb']:.1f}G")
        if rank == 0:
            with open(run / "stats.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
        acc = {key: 0 * v for key, v in acc.items()}
    if step % args.save_every == 0 or step == args.iters:
        save()
    if args.keep_every and step % args.keep_every == 0:
        keep()
    if eval_items and (step % args.eval_every == 0 or step == args.iters):
        if rank == 0:
            log(f"EVAL step {step} {args.dataset}-{eval_split}-{len(eval_items)} TLC PSNR {evaluate():.4f} "
                f"(monitoring only)")
        dist.barrier()
        tw = time.time()
if rank == 0:
    torch.save(checkpoint_dict(net, args.arch, step) | {"args": vars(args)}, run / "final.pth")
log("DONE")
dist.destroy_process_group()
