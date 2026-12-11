#!/bin/bash
#SBATCH --job-name=frozen
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=03:00:00
#SBATCH --output=kaggle_snellius/logs/frozen_%A_%a.out

# Array task N runs line N of kaggle_snellius/frozen-configs.txt (comments and empty lines skipped).
# Anything after the script name is added to the run, e.g. a 2-minute smoke test:
#   sbatch --array=1 --time=00:15:00 kaggle_snellius/frozen.sh --limit 64
# Line 9 (27B) needs the H100 partition; options on the command line override the #SBATCH lines:
#   sbatch --array=9 --partition=gpu_h100 --cpus-per-task=16 kaggle_snellius/frozen.sh
# Submit from the repo root. Setup: kaggle_snellius/README.md.

date '+[%H:%M:%S-%d/%m/%y]'
cd "${SLURM_SUBMIT_DIR}" || exit 1
source .venv/bin/activate
export HF_HOME=${HF_HOME:-/scratch-shared/$USER/hf}  # models were downloaded here on the login node
export HF_HUB_OFFLINE=1

CONFIG=$(grep -vE '^\s*(#|$)' kaggle_snellius/frozen-configs.txt | sed -n "${SLURM_ARRAY_TASK_ID}p")
if [ -z "${CONFIG}" ]; then
  echo "no config on line ${SLURM_ARRAY_TASK_ID}"
  exit 1
fi
echo "Config ${SLURM_ARRAY_TASK_ID}: ${CONFIG} $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# CONFIG is unquoted on purpose: it holds several arguments
python -u -m kaggle_snellius.embed_frozen ${CONFIG} "$@" || exit 1

date '+[%H:%M:%S-%d/%m/%y]'
