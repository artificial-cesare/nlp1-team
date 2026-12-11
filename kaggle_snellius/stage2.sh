#!/bin/bash
#SBATCH --job-name=stage2
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=kaggle_snellius/logs/stage2_%j.out

# Stage 2 of a finished stage-1 reader <tag>: continue training on our passages, 6 short runs in a row.
#   <tag>-fold0 .. <tag>-fold4   on each CV fold's training part (out-of-fold predictions for kaggle_snellius.score)
#   <tag>-all                    on all 2,699 passages: the model for the Kaggle notebook
# Fixed epochs, no early stopping (our passages choose between methods; they never stop training).
# Arguments after the tag are added to every run and override the defaults below. Submit from the repo root:
#   sbatch --dependency=afterok:<jobid>_6 kaggle_snellius/stage2.sh m2-q3-14b --lr 2e-5 --grad_ckpt
#   sbatch --dependency=afterok:<jobid>_5 --time=05:00:00 kaggle_snellius/stage2.sh m1-q3.8-27b --lr 2e-5 --grad_ckpt
# Expected time: about 1 h for the 14B, 2-3 h for the 27B.

date '+[%H:%M:%S-%d/%m/%y]'
cd "${SLURM_SUBMIT_DIR}" || exit 1
TAG=$1
shift
if [ -z "${TAG}" ] || [ ! -f "outputs/kaggle/finetune/${TAG}/trained.pt" ]; then
  echo "usage: sbatch kaggle_snellius/stage2.sh <finished stage-1 tag> [arguments]"
  exit 1
fi
source .venv/bin/activate
export HF_HOME=${HF_HOME:-/scratch-shared/$USER/hf}
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for PART in fold0 fold1 fold2 fold3 fold4 all; do
  echo "=== ${TAG}-${PART}"
  python -u -m kaggle_snellius.finetune_external --tag "${TAG}-${PART}" --init_from "${TAG}" --train_on "${PART}" \
    --lr 5e-5 --epochs 2 --batch_size 16 --eval_every 1000000 "$@" || exit 1
done

date '+[%H:%M:%S-%d/%m/%y]'
