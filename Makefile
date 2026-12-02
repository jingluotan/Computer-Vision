# Motion deblurring project tasks

ifeq ($(OS),Windows_NT)
PYTHON ?= py
else
PYTHON ?= python3
endif

DATASET ?= gopro
ARCH ?= nafnet32
TAG ?= $(DATASET)_$(ARCH)
GPUS ?= 4
ITERS ?= 100000
BS_PER_GPU ?= 4
SPLIT ?= test
CKPT ?= $(or $(DEBLUR_ROOT),.)/runs/$(TAG)/final.pth
# tta_views.py resolves relative weights paths against DEBLUR_ROOT.
WEIGHTS ?= runs/$(TAG)/final.pth

TRAIN_OPTIONS = --dataset "$(DATASET)" --arch "$(ARCH)" --iters $(ITERS) \
	--bs_per_gpu $(BS_PER_GPU) $(TRAIN_ARGS)

.DEFAULT_GOAL := help
.PHONY: help install check evaluate prep train eval-model test test-gpu model-cost analyze tta submit

# List the available targets and show an example training command.
# Running make without a target displays this help.
help:
	@echo make install    - Install dependencies from requirements.txt
	@echo make check      - Inspect paired GoPro images
	@echo make evaluate   - Score the original blurry GoPro inputs
	@echo make prep       - Cache datasets, optionally with DATASETS=gopro
	@echo make train      - Train locally with CUDA and NCCL
	@echo make eval-model - Evaluate a trained checkpoint
	@echo make test       - Run the CPU equivariance tests
	@echo make test-gpu   - Run the full equivariance suite on CUDA
	@echo make model-cost - Count parameters and multiply-adds
	@echo make analyze    - Rebuild tables from the saved experiment results
	@echo make tta        - Evaluate the eight-view self-ensemble
	@echo make submit     - Submit training and evaluation to Slurm
	@echo Example: make train DATASET=gopro ARCH=nafnet32_d4 TAG=gopro_d4 GPUS=4

# Install the project dependencies using the selected Python interpreter.
install:
	$(PYTHON) -m pip install -r requirements.txt

# Sample paired blurry and sharp GoPro images and check their dimensions.
# Save and display a side-by-side comparison, such as test_pairs.png.
check:
	$(PYTHON) -m pip install pillow matplotlib
	$(PYTHON) check_dataset.py

# Score the original blurry GoPro test inputs against their sharp references.
# Write a per-image CSV and a summary with mean PSNR and SSIM to results/.
evaluate:
	$(PYTHON) -m pip install pillow matplotlib numpy scikit-image
	$(PYTHON) evaluate_baseline.py

# Verify image pairs and cache decoded arrays for training and evaluation.
# Set DATASETS=gopro to prepare only GoPro. The default covers all four datasets.
prep:
	$(PYTHON) scripts/prep_datasets.py $(if $(strip $(DATASETS)),--datasets $(DATASETS)) $(PREP_ARGS)

# Train the selected model on the selected dataset using CUDA and NCCL.
# Save logs and checkpoints to runs/<tag>/ and resume from saved state for that tag.
train:
	$(PYTHON) -m torch.distributed.run --standalone --nproc_per_node=$(GPUS) scripts/train.py --tag "$(TAG)" $(TRAIN_OPTIONS)

# Evaluate a checkpoint on full-resolution images from the selected split.
# Save per-image metrics and a summary JSON under results/.
eval-model:
	$(PYTHON) scripts/eval_model.py --ckpt "$(CKPT)" --dataset "$(DATASET)" --split "$(SPLIT)" $(EVAL_ARGS)

# Run the CPU checks for D4 equivariance and checkpoint loading.
test:
	$(PYTHON) scripts/test_equi.py $(TEST_ARGS)

# Run the full equivariance suite, including GPU checks at test resolution.
test-gpu:
	$(PYTHON) scripts/test_equi.py --gpu $(TEST_ARGS)

# Compare the parameter counts and multiply-adds of NAFNet and D4-NAFNet.
model-cost:
	$(PYTHON) scripts/model_cost.py $(COST_ARGS)

# Rebuild and print the experiment tables from the saved per-image scores.
# Pass --out through ANALYZE_ARGS to also save the tables as Markdown.
analyze:
	$(PYTHON) -X utf8 scripts/analyze_results.py $(ANALYZE_ARGS)

# Compare the model's single-view result with an eight-view self-ensemble.
# Use TTA_ARGS to select geometric transforms or grid shifts.
tta:
	$(PYTHON) scripts/tta_views.py --weights "$(WEIGHTS)" --name "$(TAG)" --dataset "$(DATASET)" --split "$(SPLIT)" $(TTA_ARGS)

# Submit a Slurm job that trains the model and evaluates its final checkpoint.
# The Slurm job name is used as the training tag.
submit:
	mkdir -p logs
	sbatch --job-name="$(TAG)" --gres=gpu:$(GPUS) $(SBATCH_ARGS) slurm/train.sbatch $(TRAIN_OPTIONS)