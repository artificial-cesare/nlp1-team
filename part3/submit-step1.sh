#!/bin/bash
# Submit the step-1 sweep: every run in part3/step1-configs.txt, all 5 folds.
# Run with bash (not sbatch), from anywhere in the repo:
#   bash part3/submit-step1.sh            # start now
#   bash part3/submit-step1.sh 1234567    # wait for job 1234567 (e.g. the fold-0 test) to finish
#                                         # without errors; the sweep is cancelled if it fails
# The job id is the number before "_" in `squeue -u $USER` (1234567_[1-2] -> 1234567).
set -e
cd "$(dirname "$0")/.."  # repo root: generate-step1.sh runs from the folder it's submitted from

N=$(grep -cvE '^\s*(#|$)' part3/step1-configs.txt)
mkdir -p part3/logs

DEP=()
if [ -n "$1" ]; then
  # afterok on an array job: wait until every task has ended with exit code 0
  DEP=(--dependency=afterok:"$1" --kill-on-invalid-dep=yes)
fi

echo "Submitting ${N} runs from part3/step1-configs.txt ${1:+(after job $1)}"
sbatch "${DEP[@]}" --array=1-"${N}" part3/generate-step1.sh
