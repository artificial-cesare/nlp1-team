#!/bin/bash
#SBATCH --job-name=step1
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --output=part3/logs/step1_%A_%a.out

# Step 1 sweep: array task N runs line N of part3/step1-configs.txt (comments and empty lines
# skipped). Setup: see part3/README.md, "Snellius setup". Submit from the repo root, after
# `mkdir -p part3/logs`:
#   sbatch --array=1-$(grep -cvE '^\s*(#|$)' part3/step1-configs.txt) part3/generate-step1.sh
# Anything after the script name is added to every run, e.g. a quick try on the dev fold:
#   sbatch --array=1-2 part3/generate-step1.sh --fold 0

date '+[%H:%M:%S-%d/%m/%y]'

# Runs from the folder you submitted from (the repo root), with the repo's uv venv (`uv sync`)
cd "${SLURM_SUBMIT_DIR}" || exit 1
source .venv/bin/activate

CONFIG=$(grep -vE '^\s*(#|$)' part3/step1-configs.txt | sed -n "${SLURM_ARRAY_TASK_ID}p")
if [ -z "${CONFIG}" ]; then
  echo "no config on line ${SLURM_ARRAY_TASK_ID}"
  exit 1
fi
echo "Config ${SLURM_ARRAY_TASK_ID}: ${CONFIG} $*"

# CONFIG is unquoted on purpose: it holds several arguments
python3 part3/utils/generate.py \
  --input_path part3/data/cross_validation_sets.pkl \
  --output_path part3/predictions \
  ${CONFIG} "$@"

date '+[%H:%M:%S-%d/%m/%y]'
