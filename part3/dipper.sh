#!/bin/bash
#SBATCH --job-name=dipper
#SBATCH --time=04:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --output=part3/logs/dipper_%j.out

# Question 4: sbatch part3/dipper.sh --mode instruction   (or --mode content)
# Submit from the repo root. DIPPER (T5-XXL, 11B) needs ~45 GB of disk: point HF_HOME at scratch.

date '+[%H:%M:%S-%d/%m/%y]'
cd "${SLURM_SUBMIT_DIR}" || exit 1
source .venv/bin/activate
export HF_HOME=${HF_HOME:-/scratch-shared/$USER/hf_cache}
export NLTK_DATA=${NLTK_DATA:-$HOME/nltk_data}

python3 part3/utils/dipper.py "$@"
date '+[%H:%M:%S-%d/%m/%y]'
