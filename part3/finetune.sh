#!/bin/bash
#SBATCH --job-name=ft
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=part3/logs/ft_%A_%a.out

# Question 2: array task N fine-tunes line N of part3/finetune-configs.txt (comments and empty lines
# skipped; a line is "<tag> <fine_tuning.py arguments>"), then predicts with the adapters.
# Environment variables choose the data and seed:
#   SET   inner (tuning, default) | cv (all 5 folds) | heldout
#   SEED  training seed (default 0)
#   FOLD  one fold only (default: every fold in the set)
# Submit from the repo root, after `mkdir -p part3/logs`:
#   sbatch --array=2 part3/finetune.sh                 # line 2 on the inner split
#   SET=cv SEED=1 sbatch --array=2 part3/finetune.sh   # line 2 on the 5 CV folds, seed 1
# Adapters go to part3/adapters/$SET/<tag>-s$SEED/, predictions to part3/predictions/ft/$SET/ as
# qwen-0.5b-instruct-ft-<tag>-s$SEED_0-shot-minimal_<fold>.json.

date '+[%H:%M:%S-%d/%m/%y]'
cd "${SLURM_SUBMIT_DIR}" || exit 1
source .venv/bin/activate

SET=${SET:-inner}
SEED=${SEED:-0}
case "${SET}" in
  inner) DATA=part3/data/inner_set.pkl ;;
  cv) DATA=part3/data/cross_validation_sets.pkl ;;
  heldout) DATA=part3/data/heldout_set.pkl ;;
  *) echo "unknown SET=${SET}"; exit 1 ;;
esac
FOLD_ARG=${FOLD:+--fold ${FOLD}}

CONFIG=$(grep -vE '^\s*(#|$)' part3/finetune-configs.txt | sed -n "${SLURM_ARRAY_TASK_ID}p")
if [ -z "${CONFIG}" ]; then
  echo "no config on line ${SLURM_ARRAY_TASK_ID}"
  exit 1
fi
read -r TAG ARGS <<< "${CONFIG}"
RUN="${TAG}-s${SEED}"
ADAPTERS="part3/adapters/${SET}/${RUN}"
echo "Config ${SLURM_ARRAY_TASK_ID}: ${RUN} on ${SET} ${FOLD_ARG}: ${ARGS}"

# ARGS and FOLD_ARG are unquoted on purpose: they hold several arguments, or none
SECONDS=0
python3 part3/utils/fine_tuning.py --input_path "${DATA}" --output_dir "${ADAPTERS}" \
  --seed "${SEED}" ${FOLD_ARG} ${ARGS} || exit 1
echo "train_seconds_total=${SECONDS}"

SECONDS=0
python3 part3/utils/generate.py --model_name "qwen-0.5b-instruct-ft-${RUN}" \
  --adapter_path "${ADAPTERS}" --input_path "${DATA}" --output_path "part3/predictions/ft/${SET}" \
  ${FOLD_ARG} || exit 1
echo "generate_seconds_total=${SECONDS}"

date '+[%H:%M:%S-%d/%m/%y]'
