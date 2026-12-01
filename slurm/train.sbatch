#!/bin/bash
#SBATCH -N 1 --gres=gpu:4 -c 6 --mem=40G -t 23:00:00
#SBATCH -o logs/%x_%j.log --open-mode=append
#SBATCH --signal=B:USR1@600 --requeue
# Train one model and evaluate its last checkpoint on the dataset's test split.
#
#   cd <repository>; mkdir -p logs
#   sbatch -p <partition> -J <tag> slurm/train.sbatch --dataset hide --arch nafnet32_d4 --seed 0 [trainer args]
#
# Slurm options (-p, -w, --gres=gpu:8, ...) go BEFORE the script name; everything after it is passed to
# scripts/train.py. The job name is the run tag: runs/<tag>/ (resumes from runs/<tag>/state.pt), then
# scripts/eval_model.py writes results/<tag>/. One trainer process per allocated GPU; the total batch is
# --bs_per_gpu x GPUs (default 4 x 4 = 16; the 200k x 32 runs used --gres=gpu:8, or --bs_per_gpu 8 on 4 GPUs).
# 10 min before the time limit the job requeues itself (same job id, log appended) and resumes from state.pt.
# Re-submitting the same command also resumes; a finished run skips straight to the evaluation.
# Environment: DEBLUR_ROOT (data/, runs/, results/; default: the repository), DEBLUR_ENV (optional file to
# source, e.g. one that activates the Python environment), EVAL_EXTRA (appended to the eval_model.py call,
# e.g. EVAL_EXTRA='--stride 50' for smoke tests).
[ -n "$DEBLUR_ENV" ] && source "$DEBLUR_ENV"
REPO=${DEBLUR_REPO:-$SLURM_SUBMIT_DIR}
cd "$REPO" || exit 1
ROOT=${DEBLUR_ROOT:-$REPO}
export OMP_NUM_THREADS=1   # 6 cores for 4 trainers + 12 loader workers
TAG=$SLURM_JOB_NAME
DS=gopro
prev=""
for a in "$@"; do   # pick the dataset out of the trainer arguments
  [ "$prev" = "--dataset" ] && DS=$a
  case $a in --dataset=*) DS=${a#--dataset=} ;; esac
  prev=$a
done
echo "[$(date)] job $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname): tag=$TAG dataset=$DS args: $*"
trap 'echo "[$(date)] time limit near: requeue $SLURM_JOB_ID"; kill -TERM $PID 2>/dev/null; scontrol requeue $SLURM_JOB_ID; exit 0' USR1
torchrun --standalone --nproc_per_node ${SLURM_GPUS_ON_NODE:-4} scripts/train.py --tag $TAG "$@" &
PID=$!
wait $PID || { echo "TRAINING FAILED (exit $?)"; exit 1; }
CKPT=$ROOT/runs/$TAG/final.pth
[ -f "$CKPT" ] || { echo "no $CKPT"; exit 1; }
python -W ignore scripts/eval_model.py --ckpt "$CKPT" --dataset $DS --workers 6 $EVAL_EXTRA || exit 1
echo ALLDONE
