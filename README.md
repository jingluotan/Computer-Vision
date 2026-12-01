# Motion Deblurring with a D4-Equivariant NAFNet

Computer vision project by Keyu Chen (kchen190), Yukun Zhong (yzhong54), and Siyang Qin (sqin12).

## Summary

**Task.** Single-image motion deblurring. Models are trained only on pairs of a blurry image and its sharp
ground truth, separately on each of four benchmarks: GoPro, HIDE, RealBlur-J and RealBlur-R.

**Method.** NAFNet with every weight tied over the eight rotations and reflections of the image (the dihedral
group D4). The network then commutes exactly with these transforms: deblurring a rotated or flipped image gives
the rotated or flipped result. The layout and the number of multiply-adds are those of NAFNet-w32; the number
of independent parameters drops from 17.11M to 2.14M.

**Result.** Trained with the same code, recipe, data, seed and number of iterations, the D4-equivariant model
has the higher test PSNR than NAFNet-w32 on all four benchmarks at both training budgets. PSNR in dB / SSIM,
last checkpoint, one training seed per model:

| Dataset | Budget (iterations x batch) | NAFNet-w32 | D4-NAFNet-w32 | ΔPSNR | 95 % CI of ΔPSNR |
|---|---|---|---|---|---|
| GoPro | 100k x 16 | 31.94 / 0.9265 | **32.52 / 0.9344** | +0.58 | [+0.49, +0.67] |
| HIDE | 100k x 16 | 29.80 / 0.9042 | **30.54 / 0.9158** | +0.75 | [+0.69, +0.79] |
| RealBlur-J | 100k x 16 | 30.23 / 0.8909 | **30.47 / 0.9028** | +0.24 | [+0.05, +0.42] |
| RealBlur-R | 100k x 16 | 38.19 / 0.9623 | **38.81 / 0.9662** | +0.62 | [+0.48, +0.77] |
| GoPro | 200k x 32 | 32.86 / 0.9380 | **32.97 / 0.9394** | +0.11 | [+0.07, +0.18] |
| HIDE | 200k x 32 | 30.92 / 0.9205 | **31.10 / 0.9227** | +0.18 | [+0.14, +0.23] |
| RealBlur-J | 200k x 32 | 30.72 / 0.9099 | **30.83 / 0.9100** | +0.11 | [-0.09, +0.31] |
| RealBlur-R | 200k x 32 | 38.48 / 0.9652 | **39.11 / 0.9689** | +0.63 | [+0.47, +0.79] |

200k x 32 is the official NAFNet training budget. Our NAFNet-w32 at that budget (32.86 / 0.9380) matches the
official pretrained NAFNet-w32 weights evaluated by the same script (32.87 / 0.9380).

How to read these numbers:

- **The gain is mainly sample efficiency.** On GoPro and HIDE the margin shrinks as the budget grows (GoPro
  +0.58 → +0.11, HIDE +0.75 → +0.18), because NAFNet gains about twice as much as the D4 model from the larger
  budget. On a held-out GoPro dev set the margin is +1.38 dB after 10k iterations and +0.65 dB after 40k.
- **RealBlur-R keeps its margin** at the larger budget (+0.62 → +0.63).
- **RealBlur-J at 200k x 32 is not a significant win.** The interval contains zero. The D4 model is 0.60 dB
  worse on the quarter of images with the heaviest blur and 1.10 dB better on the quarter with the lightest.
- The intervals are cluster-bootstrap intervals over test sequences / scenes. They cover test-set sampling,
  not the variation between training runs (one seed per model). Repeated training runs of one configuration
  differed by up to 0.08 dB, so the two +0.11 dB margins at 200k x 32 need more seeds to be confirmed.

All settings, per-image results, further tables and known limitations are in
[experiments/README.md](experiments/README.md).

## Method

Motion blur formation commutes with rotating or flipping the scene, and the standard training augmentation
(horizontal flip, vertical flip, transpose) already presents every training crop in all eight orientations. The
best deblurring function for this training distribution is therefore D4-equivariant. A standard network has to
learn that from data; here it holds by construction, so one set of filters serves all eight orientations.

Implementation ([deblur/equi.py](deblur/equi.py)):

- Feature maps hold regular representations of D4: channel `8 f + h` is copy `h` of field `f`, and a group
  element both transforms the map spatially and permutes the eight copies.
- A layer is equivariant exactly when its weight tensor is unchanged by the group acting on its kernel and
  channel axes. For every tensor of NAFNet (3x3 and 1x1 convolutions, depthwise convolutions, the 2x2 stride-2
  downsampling, the 1x1 + PixelShuffle upsampling, LayerNorm affine terms, the per-block scales) the entries
  that must be equal form orbits; the model stores one value per orbit and expands it to the full tensor with
  an index lookup (`torch.nn.utils.parametrize`).
- The remaining operations are equivariant as they are: SimpleGate multiplies two regular fields, the
  channel-attention pooling and LayerNorm statistics do not depend on the channel order.
- Test-time details that would otherwise break the symmetry: padding to a multiple of 16 is centred, TLC
  pooling windows have odd size so that they are centred on their pixel, and for odd image sizes the output can
  be averaged over the two one-pixel placements (`odd_avg`).

| | NAFNet-w32 | D4-NAFNet-w32 |
|---|---|---|
| Independent parameters | 17.11M | 2.14M |
| Multiply-adds at 256 x 256 | 15.96 G | 15.96 G |
| Training step time, same GPUs and batch | 1x | 1.07x to 1.28x |
| Equivariance error, 8 transforms, 720 x 1280, fp32 | about 1 (not equivariant) | 1.5e-6 |

## Repository layout

```text
check_dataset.py, evaluate_baseline.py, Makefile   Steps 1-2: dataset inspection, blurry-input baseline
deblur/                                            models, data layer, metrics
  nafnet_arch.py                                   NAFNet and TLC, vendored from megvii-research/NAFNet (MIT)
  equi.py                                          D4-equivariant NAFNet
  models.py                                        architecture registry and checkpoints
  datasets.py                                      GoPro / HIDE / RealBlur-J / RealBlur-R pairs and crops
  metrics.py, eval_realblur.py                     evaluation protocols
scripts/
  prep_datasets.py                                 Step 3: decode the datasets into caches
  train.py                                         Step 4: multi-GPU training
  eval_model.py                                    Step 5: full-resolution test evaluation
  test_equi.py                                     unit tests of the equivariance
  tta_views.py                                     self-ensemble references
  analyze_results.py                               rebuilds every result table from per-image results
  model_cost.py                                    parameters and multiply-adds
slurm/                                             Slurm job script and watchdog used for the experiments
experiments/                                       settings, per-image results and tables of all experiments
```

## Dataset and download

We use the GoPro dataset introduced by Nah et al. (CVPR 2017).

- [Official dataset page](https://seungjunnah.github.io/Datasets/gopro.html)
- [Download GOPRO_Large.zip: paired blurry and sharp images](https://huggingface.co/datasets/snah/GOPRO_Large/resolve/main/GOPRO_Large.zip)
- [Download page and file information](https://huggingface.co/datasets/snah/GOPRO_Large/blob/main/GOPRO_Large.zip)

**Download `GOPRO_Large.zip` for the current scripts.** The download is approximately 9.54 GB. `GOPRO_Large_all.zip` contains all sharp frames used to generate blur; it is a different version and is not directly compatible with the paired-data workflow below.

| Split | Sequences | Blur/sharp pairs |
| --- | ---: | ---: |
| Training | 22 | 2,103 |
| Test | 11 | 1,111 |
| Total | 33 | 3,214 |

Images have a resolution of 1280 x 720. Extract the archive so the directory layout is:

```text
GOPRO_Large/
  train/
    GOPR0372_07_00/
      blur/
        000047.png
      blur_gamma/
        000047.png
      sharp/
        000047.png
    ...
  test/
    GOPR0384_11_00/
      blur/
        000001.png
      blur_gamma/
        000001.png
      sharp/
        000001.png
    ...
```

The current scripts use `blur` as input and the matching file in `sharp` as ground truth. They do not use `blur_gamma`.

Dataset files are excluded from Git. Download them separately. The dataset is released under CC BY 4.0; see the official page for licensing and attribution.

The training experiments also use three further benchmarks, each with its official split:

| Dataset | Train / test pairs | Source |
| --- | ---: | --- |
| HIDE (Shen et al., ICCV 2019) | 6,397 / 2,025 | [github.com/joanshen0508/HA_deblur](https://github.com/joanshen0508/HA_deblur) |
| RealBlur-J (Rim et al., ECCV 2020) | 3,758 / 980 | [RealBlur project page](http://cg.postech.ac.kr/research/realblur/) |
| RealBlur-R (Rim et al., ECCV 2020) | 3,758 / 980 | [RealBlur project page](http://cg.postech.ac.kr/research/realblur/) |

## Setup

Clone the repository and enter its directory:

```powershell
git clone https://github.com/jingluotan/Computer-Vision.git
cd Computer-Vision
```

Create a virtual environment on Windows:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install pillow matplotlib numpy scikit-image
```

Steps 1 and 2 need only these packages. Training and evaluating models (Steps 3 to 5) need a CUDA GPU and the
packages in `requirements.txt`; the experiments ran on Linux with Python 3.11 and PyTorch 2.5.1 (CUDA 12.1):

```bash
python -m pip install -r requirements.txt
```

Set `DATA_ROOT` in **both** `check_dataset.py` and `evaluate_baseline.py` to your extracted dataset directory. The current scripts contain a machine-specific path, which must be changed if your dataset is elsewhere. For example:

```python
DATA_ROOT = Path(r"D:\datasets\GOPRO_Large")
```

## Step 1: Inspect dataset pairs

**Purpose:** confirm image pairing and visually inspect representative blurry/sharp images before running experiments.

In `check_dataset.py`, choose the split:

```python
SPLIT = "test"  # Use "train" to inspect training data.
```

Run:

```powershell
python check_dataset.py
```

The script prints the number of pairs, opens up to four randomly selected pairs, checks their dimensions, and saves `test_pairs.png` or `train_pairs.png` beside the script. The random seed is fixed for repeatable sampling. It does not open and validate every image.

## Step 2: Evaluate the original blurry inputs

**Purpose:** establish reference PSNR and SSIM scores before applying any deblurring method.

Run:

```powershell
python evaluate_baseline.py
```

The script compares all 1,111 blurry test images against their sharp references and saves:

```text
results/
  baseline_test_metrics.csv
  baseline_test_summary.txt
```

Evaluation settings:

- RGB images with pixel values scaled to [0, 1].
- No border cropping.
- PSNR over RGB pixels, reported in dB.
- SSIM computed per channel with a uniform 7 x 7 window and sample covariance.
- Dataset scores are the arithmetic means of per-image scores.

### Recorded baseline

| Method | Mean PSNR (dB) | Mean SSIM |
| --- | ---: | ---: |
| Original blurry input | 25.640138 | 0.779467 |

These are scores for the unprocessed inputs, not a deblurring model. Higher scores indicate closer agreement with the reference under these metrics. Use the same settings when comparing later methods; published results may use different evaluation protocols.

## Step 3: Prepare the training data

**Purpose:** decode every image pair once into arrays that the trainer can crop from quickly, and fix the
order of the images in each split.

The scripts of Steps 3 to 5 find their files through environment variables (all optional):

| Variable | Meaning | Default |
| --- | --- | --- |
| `DEBLUR_ROOT` | working directory with `data/`, `runs/`, `results/` | the repository directory |
| `GOPRO` | extracted `GOPRO_Large` directory | `$DEBLUR_ROOT/data/GOPRO_Large` |
| `HIDE` | directory containing `HIDE_dataset` | `$DEBLUR_ROOT/data/HIDE` |
| `REALBLUR` | directory with the RealBlur images and list files | `$DEBLUR_ROOT/data/RealBlur` |
| `DEBLUR_CACHE` | where the decoded arrays are written | `$DEBLUR_ROOT/data/cache` |

```bash
python scripts/prep_datasets.py                    # all four datasets
python scripts/prep_datasets.py --datasets gopro   # GoPro only
```

The script checks each split against its published size (for example 2,103 / 1,111 pairs for GoPro), checks
that every blurry image has a sharp image of the same size, and prints the PSNR of the blurry inputs.

## Step 4: Train

**Purpose:** train NAFNet-w32 (`--arch nafnet32`) or the D4-equivariant model (`--arch nafnet32_d4`) on one
dataset.

```bash
# 100k iterations x batch 16 on 4 GPUs (the default: 4 images per GPU)
torchrun --nproc_per_node 4 scripts/train.py --tag gopro_naf --dataset gopro --arch nafnet32
torchrun --nproc_per_node 4 scripts/train.py --tag gopro_d4  --dataset gopro --arch nafnet32_d4

# 200k iterations x batch 32
torchrun --nproc_per_node 8 scripts/train.py --tag gopro_d4_200k --dataset gopro --arch nafnet32_d4 --iters 200000
```

Outputs go to `runs/<tag>/`: `final.pth` (the last checkpoint, which is the evaluated model), `train.log`,
`stats.jsonl` and `state.pt` (the run resumes from it when restarted). Both models use the official NAFNet
recipe; the exact settings are listed in [experiments/README.md](experiments/README.md). With the same
`--seed`, the two models start from the same initial weights and see the same sequence of training crops.

On a Slurm cluster, `slurm/train.sbatch` runs training followed by the test evaluation:

```bash
mkdir -p logs
sbatch -p <partition> -J gopro_d4 slurm/train.sbatch --dataset gopro --arch nafnet32_d4
```

## Step 5: Evaluate

**Purpose:** score a trained model on a full-resolution test set.

```bash
python scripts/eval_model.py --ckpt runs/gopro_d4/final.pth                         # GoPro test
python scripts/eval_model.py --ckpt runs/hide_d4/final.pth --dataset hide
python scripts/eval_model.py --ckpt runs/rbj_d4/final.pth --dataset realblur_j
```

The script writes `results/<tag>/<dataset>_test_summary.json` (means) and `..._metrics.csv` (one row per
image). GoPro and HIDE use the settings of Step 2. RealBlur uses the official RealBlur protocol, which first
aligns the output to the ground truth, because the two cameras of that dataset are not pixel-aligned.

## Tests and result tables

```bash
python scripts/test_equi.py                # CPU subset of the equivariance tests
python scripts/test_equi.py --gpu          # all tests
python scripts/analyze_results.py          # rebuild every table from experiments/results/
python scripts/model_cost.py               # parameters and multiply-adds
```

`test_equi.py` checks, for all eight group elements, that every tied tensor is invariant, that every layer and
the whole network are equivariant (also with trained weights and at test resolution), that checkpoints
round-trip, and that both models start from the same initial weights. A saved run of the full test suite is in
[experiments/results/unit_tests/test_equi_gpu.txt](experiments/results/unit_tests/test_equi_gpu.txt).

## Makefile shortcuts

GNU Make must be installed separately. On Windows, it can be installed with:

```powershell
winget install --id ezwinports.make --exact --source winget
```

Restart VS Code after installation and check `make --version`. Run the tasks from the repository directory:

```powershell
make
make check
make evaluate
```

Each experiment target installs its dependencies before running its Python script. The Makefile defaults to the Windows `py` launcher. To explicitly use the active virtual environment's Python:

```powershell
make check PYTHON=python
make evaluate PYTHON=python
```

The Makefile covers Steps 1 and 2 only.

## References

1. S. Nah, T. H. Kim, and K. M. Lee, "Deep Multi-Scale Convolutional Neural Network for Dynamic Scene Deblurring," CVPR, 2017, pp. 3883-3891. [Paper](https://openaccess.thecvf.com/content_cvpr_2017/html/Nah_Deep_Multi-Scale_Convolutional_CVPR_2017_paper.html)
2. L. Chen, X. Chu, X. Zhang, and J. Sun, "Simple Baselines for Image Restoration," ECCV, 2022. [Code](https://github.com/megvii-research/NAFNet)
3. X. Chu, L. Chen, C. Chen, and X. Lu, "Improving Image Restoration by Revisiting Global Information Aggregation," ECCV, 2022 (TLC).
4. T. Cohen and M. Welling, "Group Equivariant Convolutional Networks," ICML, 2016.
5. Z. Shen et al., "Human-Aware Motion Deblurring," ICCV, 2019 (HIDE).
6. J. Rim, H. Lee, J. Won, and S. Cho, "Real-World Blur Dataset for Learning and Benchmarking Deblurring Algorithms," ECCV, 2020 (RealBlur).
