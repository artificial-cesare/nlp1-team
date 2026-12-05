#!/bin/bash
# Submit every question-4 run (see question4_ood.ipynb). Run with bash (not sbatch), from anywhere
# in the repo, after the pickles are in part3/data and DIPPER is downloaded:
#   bash part3/submit-q4.sh
#   CONFIG_LINES=1 MODELS=qwen-0.5b-instruct bash part3/submit-q4.sh    # fewer runs
#   J_INSTR=<id> J_CONT=<id> bash part3/submit-q4.sh   # reuse DIPPER jobs already submitted
# CONFIG_LINES: config lines of part3/step1-configs.txt (default: 0-shot generate, 0-shot score, few-shot k=1).
set -e
cd "$(dirname "$0")/.."  # repo root: the job scripts run from the folder they're submitted from
mkdir -p part3/logs

# not LINES: bash sets that to the terminal height
CONFIG_LINES=${CONFIG_LINES:-1,4,7}
MODELS=${MODELS:-"qwen-0.5b-instruct llama-1b-instruct"}
GEN=(--array="$CONFIG_LINES" --time=04:00:00 part3/generate-step1.sh)

J_INSTR=${J_INSTR:-$(sbatch --parsable part3/dipper.sh --mode instruction)}
J_CONT=${J_CONT:-$(sbatch --parsable part3/dipper.sh --mode content)}
echo "DIPPER: instruction job $J_INSTR, content job $J_CONT"

# afterok: wait for the DIPPER job; the waiting jobs are cancelled if it fails
AFTER_INSTR=(--dependency=afterok:"$J_INSTR" --kill-on-invalid-dep=yes)
AFTER_CONT=(--dependency=afterok:"$J_CONT" --kill-on-invalid-dep=yes)

for M in $MODELS; do
  for SET in heldout ood heldout_swap_quotes heldout_remove_em_dashes; do
    sbatch "${GEN[@]}" --model_name "$M" \
      --input_path part3/data/${SET}_set.pkl --output_path part3/predictions/${SET}
  done
  sbatch "${AFTER_CONT[@]}" "${GEN[@]}" --model_name "$M" \
    --input_path part3/data/heldout_dipper_set.pkl --output_path part3/predictions/heldout_dipper
  sbatch "${GEN[@]}" --model_name "$M" --instruction_variant minimal-shuffled \
    --input_path part3/data/heldout_set.pkl --output_path part3/predictions/heldout
  for V in minimal-p1 minimal-p2 minimal-p3 minimal-p4; do
    sbatch "${AFTER_INSTR[@]}" "${GEN[@]}" --model_name "$M" --instruction_variant "$V" \
      --input_path part3/data/heldout_set.pkl --output_path part3/predictions/heldout
  done
done
echo "Check the paraphrases before the p-variants start: tail part3/logs/dipper_${J_INSTR}.out"
