#!/bin/bash
#SBATCH --job-name=ft-ext
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=kaggle_snellius/logs/finetune_%A_%a.out

# Array task N runs line N of kaggle_snellius/finetune-configs.txt ("<tag> <arguments>"; comments and empty
# lines skipped). Anything after the script name is added to the run, e.g. a smoke test that also times a step:
#   sbatch --array=1 --time=00:30:00 kaggle_snellius/finetune.sh --max_steps 300 --eval_every 150
# H100 by default: about 3x an A100's speed for 1.5x the SBU, so cheaper for these runs. The 27B (task 5) needs it.
# If a run hits its time limit, the best checkpoint is already saved: embed with it in a short job:
#   sbatch --array=5 --time=01:00:00 kaggle_snellius/finetune.sh --embed_only   # task 5 = the 27B
# Submit from the repo root. Setup: kaggle_snellius/README.md.

date '+[%H:%M:%S-%d/%m/%y]'
cd "${SLURM_SUBMIT_DIR}" || exit 1
source .venv/bin/activate
export HF_HOME=${HF_HOME:-/scratch-shared/$USER/hf}  # models were downloaded here on the login node
export HF_HUB_OFFLINE=1

CONFIG=$(grep -vE '^\s*(#|$)' kaggle_snellius/finetune-configs.txt | sed -n "${SLURM_ARRAY_TASK_ID}p")
if [ -z "${CONFIG}" ]; then
  echo "no config on line ${SLURM_ARRAY_TASK_ID}"
  exit 1
fi
read -r TAG ARGS <<< "${CONFIG}"
echo "Config ${SLURM_ARRAY_TASK_ID}: ${TAG}: ${ARGS} $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ARGS is unquoted on purpose: it holds several arguments
python -u -m kaggle_snellius.finetune_external --tag "${TAG}" ${ARGS} "$@" || exit 1

date '+[%H:%M:%S-%d/%m/%y]'
