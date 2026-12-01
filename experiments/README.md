# Experiments

Everything reported for this project: what was run, with which settings, and what came out. The tables are in
[RESULTS.md](RESULTS.md); `python scripts/analyze_results.py` rebuilds them from the per-image results stored
under [results/](results/).

| Experiment | Question | Runs | Files |
|---|---|---|---|
| A. Correctness | Is the network exactly D4-equivariant? | unit tests | `results/unit_tests/` |
| B. Learning curves | Does D4 help at equal iterations, and is it more than a self-ensemble? | 6 models, GoPro train_nodev → dev, 40k x 16 | `results/curve_40k_b16/`, `results/self_ensemble/` |
| C. Four benchmarks, 100k x 16 | Does the gain hold on every dataset? | 8 models | `results/main_100k_b16/` |
| D. Four benchmarks, 200k x 32 | Does it hold at the official NAFNet budget? | 8 models | `results/main_200k_b32/`, `results/reference/` |

"100k x 16" means 100,000 iterations at a total batch of 16 crops.

## Settings shared by all runs

**Models** (`deblur/models.py`)

| Name | `--arch` | Parameters | Multiply-adds at 256 x 256 |
|---|---|---|---|
| NAFNet-w32 (baseline) | `nafnet32` | 17.11M | 15.96 G |
| D4-NAFNet-w32 (ours) | `nafnet32_d4` | 2.14M | 15.96 G |
| NAFNet-w48 | `nafnet32 --arch_args '{"width": 48}'` | 38.29M | 35.61 G |
| D4-NAFNet-w48 | `nafnet32_d4 --arch_args '{"width": 48}'` | 4.79M | 35.61 G |

All use the NAFNet-w32 layout: encoder blocks [1, 1, 1, 28], 1 middle block, decoder blocks [1, 1, 1, 1].

**Training recipe** (`scripts/train.py`; the official NAFNet GoPro recipe)

| Setting | Value |
|---|---|
| Loss | PSNR loss |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-3, betas (0.9, 0.9) |
| Schedule | cosine decay from 1e-3 to 1e-7 over all iterations, no warm-up |
| Gradient clipping | global norm 0.01 |
| Input | random 256 x 256 crops; horizontal flip, vertical flip, transpose, each with probability 0.5 |
| Precision | fp16 autocast with GradScaler, `torch.compile` (both arms alike) |
| Checkpoint used | the last one; no selection on any validation or test set |

**Pairing.** For a given `--seed`, the two arms start from the same initial weights (the D4 model is built from
the same random draws as NAFNet and tied afterwards) and see the same sequence of training crops (the crop
stream does not depend on the architecture). The trainer verifies the first property at start-up.

**Data.** Each dataset is trained and tested on its own official split; no other data, no extra frames.

| Dataset | Train pairs | Test pairs | Image size |
|---|---|---|---|
| GoPro | 2,103 | 1,111 | 1280 x 720 |
| HIDE | 6,397 | 2,025 | 1280 x 720 |
| RealBlur-J | 3,758 | 980 | about 670 x 760, varies |
| RealBlur-R | 3,758 | 980 | about 670 x 760, varies |

For experiment B the GoPro training set is split by scene: `dev` = sequences GOPR0477_11_00, GOPR0380_11_00 and
GOPR0378_13_00 (250 pairs), `train_nodev` = the other 1,853 pairs. No scene of `dev` occurs in `train_nodev`
or in the test set.

**Monitoring during training** never uses a test set: GoPro dev images, or 50 fixed images of the training
split for the other datasets. It is logged only (`monitor.csv`).

**Evaluation** (`scripts/eval_model.py`): full-resolution inference with TLC, fp32, output rounded to 8 bit.

| Dataset | PSNR / SSIM protocol |
|---|---|
| GoPro, HIDE | PSNR over RGB; SSIM per channel with a uniform 7 x 7 window and sample covariance; no cropping (the settings of `evaluate_baseline.py`). A Gaussian-window SSIM is stored as `ssim_matlab`. |
| RealBlur-J, RealBlur-R | official RealBlur protocol as in MPRNet / Restormer: global intensity scale, ECC homography alignment of the output to the ground truth, masked PSNR and masked Gaussian SSIM. Alignment converged on all 980 images of both sets for every model. Unaligned numbers are stored as `psnr_noalign`, `ssim_noalign`. |

**Hardware and software.** Quadro RTX 6000 (24 GB) GPUs, distributed data-parallel training; Python 3.11,
PyTorch 2.5.1 (CUDA 12.1), scikit-image 0.26, OpenCV 4.14.

## Settings per experiment

| Experiment | Dataset | Iterations | Total batch | GPUs x crops per GPU | Seeds |
|---|---|---|---|---|---|
| B | GoPro train_nodev → dev | 40k | 16 | 4 x 4 | w32: 0 and 1; w48: 0 |
| C | GoPro, HIDE, RealBlur-J, RealBlur-R | 100k | 16 | 4 x 4 | 0 |
| D | GoPro | 200k | 32 | 8 x 4 | 0 |
| D | HIDE, RealBlur-R | 200k | 32 | 4 x 8 | 0 |
| D | RealBlur-J | 200k | 32 | 2 x 16 | 0 |

Within one dataset and budget both arms always use the same GPU layout. The exact trainer arguments of every
run are in its `args.json`; [runs.json](runs.json) lists all runs.

On RealBlur the D4 model is trained and tested with `--arch_args '{"odd_avg": false}'`: one forward pass with
centred padding, the same inference cost as NAFNet. See the limitations below.

## Results

### A. Correctness

`python scripts/test_equi.py --gpu` passes; the saved output is
[results/unit_tests/test_equi_gpu.txt](results/unit_tests/test_equi_gpu.txt).

| Check (all 8 group elements, fp32) | D4-NAFNet-w32 | NAFNet-w32 |
|---|---|---|
| max abs. equivariance error, random weights, 720 x 1280 | 1.5e-6 | 1.1 |
| same, trained GoPro weights (200k x 32) | 5.4e-7 | not applicable |
| with TLC (odd pooling windows), 720 x 1280 | 1.3e-6 | 1.1 |
| odd image size 683 x 1021, `odd_avg` on | 6.6e-7 | not applicable |
| PSNR spread between the 8 views on GoPro dev (trained, 40k) | 0.0000 dB | 0.28 dB |

Under fp16 the 8-bit outputs of the eight views agree on 97.6 to 97.7 % of the values with random weights and
on 99.5 to 99.7 % with trained weights, never differing by more than one grey level. That is the level of fp16
rounding noise itself (fp16 versus fp32 on a single view: 96.8 to 97.0 % and 99.3 to 99.6 %).

### B. Learning curves on GoPro dev (PSNR, dB)

| Model | Parameters | Seed | 10k | 20k | 30k | 40k |
|---|---|---|---|---|---|---|
| NAFNet-w32 | 17.11M | 0 | 30.82 | 32.17 | 32.82 | 33.00 |
| D4-NAFNet-w32 | 2.14M | 0 | 32.19 | 33.16 | 33.56 | 33.65 |
| NAFNet-w32 | 17.11M | 1 | 31.01 | 32.17 | 32.82 | 33.04 |
| D4-NAFNet-w32 | 2.14M | 1 | 32.44 | 33.25 | 33.62 | 33.68 |
| NAFNet-w48 | 38.29M | 0 | 30.94 | 32.29 | 33.07 | 33.28 |
| D4-NAFNet-w48 | 4.79M | 0 | 32.70 | 33.57 | 33.98 | 34.07 |

- D4 minus NAFNet at 10k / 20k / 30k / 40k: +1.38 / +0.99 / +0.74 / +0.65 (w32, seed 0), +1.43 / +1.08 / +0.80 /
  +0.64 (w32, seed 1), +1.75 / +1.27 / +0.91 / +0.79 (w48).
- **More than a self-ensemble.** Averaging the 8 flipped / transposed outputs of NAFNet-w32 (8 forward passes)
  gives 31.37 / 32.58 / 33.20 / 33.31 dB at the four checkpoints. One forward pass of the D4 model is higher at
  each of them (33.65 versus 33.31 at 40k).
- **Not a variance-averaging effect.** An ensemble over 8 sub-grid shifts, which has nothing to do with D4,
  gains the same for both models (+0.24 dB over the mean single shifted view), so the D4 model keeps the
  generic ensemble gain on top of its own advantage.

### C and D. Test results (PSNR in dB / SSIM)

| Dataset | Budget | NAFNet-w32 | D4-NAFNet-w32 | ΔPSNR | Images D4 > NAFNet | Clusters D4 > NAFNet | 95 % CI of ΔPSNR |
|---|---|---|---|---|---|---|---|
| GoPro | 100k x 16 | 31.94 / 0.9265 | 32.52 / 0.9344 | +0.58 | 99 % | 11 / 11 | [+0.49, +0.67] |
| HIDE | 100k x 16 | 29.80 / 0.9042 | 30.54 / 0.9158 | +0.75 | 99 % | 12 / 12 | [+0.69, +0.79] |
| RealBlur-J | 100k x 16 | 30.23 / 0.8909 | 30.47 / 0.9028 | +0.24 | 64 % | 36 / 50 | [+0.05, +0.42] |
| RealBlur-R | 100k x 16 | 38.19 / 0.9623 | 38.81 / 0.9662 | +0.62 | 81 % | 45 / 50 | [+0.48, +0.77] |
| GoPro | 200k x 32 | 32.86 / 0.9380 | 32.97 / 0.9394 | +0.11 | 76 % | 11 / 11 | [+0.07, +0.18] |
| HIDE | 200k x 32 | 30.92 / 0.9205 | 31.10 / 0.9227 | +0.18 | 91 % | 12 / 12 | [+0.14, +0.23] |
| RealBlur-J | 200k x 32 | 30.72 / 0.9099 | 30.83 / 0.9100 | +0.11 | 56 % | 33 / 50 | [-0.09, +0.31] |
| RealBlur-R | 200k x 32 | 38.48 / 0.9652 | 39.11 / 0.9689 | +0.63 | 78 % | 44 / 50 | [+0.47, +0.79] |

A cluster is a GoPro test sequence, the GoPro recording a HIDE frame comes from, or a RealBlur scene. The
interval is a cluster bootstrap of the mean PSNR difference.

Reference on the GoPro test set: the official pretrained NAFNet-w32 weights give 32.87 / 0.9380 under this
evaluation, our NAFNet-w32 at the same budget (200k x 32) gives 32.86 / 0.9380.

**ΔPSNR by blur strength** (test images in four equal groups by the PSNR of the blurry input):

| Dataset | Budget | Heaviest blur | 2nd | 3rd | Lightest blur |
|---|---|---|---|---|---|
| GoPro | 100k x 16 | +0.69 | +0.64 | +0.55 | +0.46 |
| GoPro | 200k x 32 | +0.04 | +0.07 | +0.14 | +0.20 |
| HIDE | 100k x 16 | +0.85 | +0.79 | +0.71 | +0.63 |
| HIDE | 200k x 32 | +0.18 | +0.14 | +0.16 | +0.25 |
| RealBlur-J | 100k x 16 | -0.09 | +0.03 | +0.27 | +0.74 |
| RealBlur-J | 200k x 32 | -0.60 | -0.16 | +0.11 | +1.10 |
| RealBlur-R | 100k x 16 | +0.46 | +0.61 | +0.78 | +0.63 |
| RealBlur-R | 200k x 32 | +0.53 | +0.55 | +0.76 | +0.66 |

### What the results show

1. **Exact symmetry at one eighth of the parameters, at no extra multiply-adds.** Training steps took 1.07 to
   1.28 times as long as NAFNet's on the same GPUs.
2. **Higher test PSNR than NAFNet-w32 in all eight comparisons.** In seven the bootstrap interval excludes
   zero. The two +0.11 dB margins at 200k x 32 (GoPro, RealBlur-J) are of the same order as the variation
   between training runs (see the limitations).
3. **The gain is largest when training is short.** From 100k x 16 to 200k x 32 NAFNet gains +0.92 dB (GoPro)
   and +1.12 dB (HIDE); the D4 model gains +0.45 and +0.55. The margin falls from +0.58 to +0.11 (GoPro) and
   from +0.75 to +0.18 (HIDE).
4. **Where the margin goes.** At 100k x 16 the GoPro and HIDE gains are largest on heavy blur. At 200k x 32
   they are largest on light blur: with more training NAFNet catches up on heavy blur first.
5. **RealBlur-R** keeps the full margin at the larger budget (+0.62 → +0.63), in every blur group.
6. **RealBlur-J** is the weak case. At 200k x 32 the mean gain is +0.11 dB with an interval that contains
   zero: the D4 model loses on heavy blur (-0.60) and wins on light blur (+1.10). Without the alignment step of
   the RealBlur protocol its PSNR is 0.13 dB below NAFNet's (28.72 versus 28.85).

## Deviations and limitations

- **One training seed** per model in experiments C and D (two seeds for w32 in B). The intervals cover
  test-set sampling only.
- **GoPro, 200k x 32, NAFNet-w32:** the first attempt stopped at about step 86k when one process hit a
  non-finite fp16 loss. The trainer was changed to skip such a step (`GradScaler`), and the run was resumed
  from its step-86,000 state; from there it uses a fresh crop stream. No run logged a non-finite loss after
  that change.
- **Variation between training runs.** Training is not bit-reproducible (fp16, `torch.compile`, several
  GPUs). The GoPro 100k x 16 NAFNet-w32 baseline was trained three times during the project: 31.94 dB with
  `scripts/train.py` (the run reported here), and 32.01 dB (seed 0) and 31.93 dB (seed 1) with an earlier
  revision of the trainer that used the same recipe. In experiment B the two seeds of each w32 model differ by
  0.03 to 0.04 dB on dev at 40k. A difference of about 0.1 dB between two single runs is therefore not
  established; this concerns the GoPro and RealBlur-J margins at 200k x 32.
- **RealBlur-J, 200k x 32** ran on 2 GPUs with 16 crops each instead of 4 x 8 (both arms).
- **Odd image sizes on RealBlur.** 728 of the 980 RealBlur test images have an odd side. With `odd_avg` off,
  as used for the RealBlur runs, the D4 model's output on those images is only approximately equivariant.
  The exact mode (`odd_avg` on, 2 to 4 forward passes) was not evaluated on RealBlur.
- **Step time** was measured on shared nodes and includes their load.
- **Not done:** more seeds at the full budget, wider D4 models at the full budget, an ablation that separates
  the weight tying from the padding and pooling changes.

## Reproducing

Prepare the data (Step 3 of the main README), then, for one pair of runs:

```bash
# B: learning curve (evaluate the kept checkpoints on dev)
EVAL_EXTRA="--split dev" sbatch -J curve_d4_s0 slurm/train.sbatch --dataset gopro --subset train_nodev \
    --iters 40000 --eval_n 0 --keep_every 10000 --arch nafnet32_d4 --seed 0

# C: 100k x 16
sbatch -J c_hide_naf slurm/train.sbatch --dataset hide --arch nafnet32
sbatch -J c_hide_d4  slurm/train.sbatch --dataset hide --arch nafnet32_d4
sbatch -J c_rbj_d4   slurm/train.sbatch --dataset realblur_j --arch nafnet32_d4 --arch_args '{"odd_avg": false}'

# D: 200k x 32
sbatch --gres=gpu:8 -J d_gopro_d4 slurm/train.sbatch --dataset gopro --arch nafnet32_d4 --iters 200000
sbatch -J d_hide_d4 slurm/train.sbatch --dataset hide --arch nafnet32_d4 --iters 200000 --bs_per_gpu 8

# self-ensemble references on dev
python scripts/tta_views.py --weights runs/curve_naf_s0/ckpt_40000.pth --name naf_40k --split dev --fp32
python scripts/tta_views.py --weights runs/curve_naf_s0/ckpt_40000.pth --name naf_40k --split dev --fp32 --mode shift
```

Use the same commands with `--arch nafnet32` for the baseline arm.

## Files

```text
runs.json                                  one entry per run: setting, PSNR, SSIM
RESULTS.md                                 all tables, generated by scripts/analyze_results.py
results/<experiment>/<dataset>_<model>_s<seed>/
    args.json                              trainer arguments of the run
    <dataset>_<split>_summary.json         dataset means
    <dataset>_<split>_metrics.csv          one row per image: key, psnr, ssim, ..., psnr_in (blurry input)
    train_curve.csv                        every 1,000 steps: loss, lr, gradient norm, skipped steps, s / step
    monitor.csv                            training-time monitoring PSNR (never a test set)
results/reference/gopro_official_nafnet32/ official NAFNet-w32 weights under the same evaluation
results/self_ensemble/*.csv                per image: PSNR of each of 8 views (v0 = plain forward pass) and of
                                           their mean; dihedral_* = flips / transposes, shift_* = grid shifts
results/unit_tests/test_equi_gpu.txt       saved output of the test suite
```
