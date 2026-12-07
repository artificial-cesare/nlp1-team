#!/bin/bash
#SBATCH --job-name=setup
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --output=kaggle_snellius/logs/setup_%j.out

# One-time environment build and GPU check (installs happen in a job, not on the login node). Submit from the repo
# root after the downloads in README step 1:  sbatch kaggle_snellius/setup.sh
# Good result: the last line is "SETUP OK". If `uv sync` fails with a network error, compute nodes have no internet:
# run the two uv lines below on the login node instead (they only download and unpack), then resubmit this job.

date '+[%H:%M:%S-%d/%m/%y]'
cd "${SLURM_SUBMIT_DIR}" || exit 1
export PATH="$HOME/.local/bin:$PATH"
uv sync --inexact || exit 1                                  # --inexact keeps part 2's extra packages
uv pip install flash-linear-attention==0.6.1 || exit 1       # Triton kernels for Qwen3.5/3.8 linear attention
source .venv/bin/activate
export HF_HOME=${HF_HOME:-/scratch-shared/$USER/hf}
export HF_HUB_OFFLINE=1
nvidia-smi

CHECK=kaggle_snellius/logs/setup_check_${SLURM_JOB_ID}.txt
python -u - > "${CHECK}" 2>&1 <<'EOF'
import torch, torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available(),
      torch.cuda.get_device_name(0))
assert torch.cuda.is_available() and torch.version.cuda, "no CUDA build or no GPU"

# the fused attention transformers uses by default (sdpa): force its FlashAttention backend once
q = torch.randn(2, 8, 256, 128, device="cuda", dtype=torch.bfloat16)
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    F.scaled_dot_product_attention(q, q, q, is_causal=True)
print("sdpa FlashAttention backend: OK")

from transformers.utils.import_utils import is_flash_linear_attention_available
print("flash-linear-attention available:", is_flash_linear_attention_available())
assert is_flash_linear_attention_available()

# a real forward and backward pass through the Qwen3.5 architecture (that of Qwen3.8-27B) with the fast kernels
from kaggle_snellius.finetune_external import Net
from kaggle_snellius.common import labelled, pad, tokenize
from transformers import AutoTokenizer
net = Net("Qwen/Qwen3.5-0.8B-Base", 8, 8, 0.1, "cuda", readout="mix").cuda()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B-Base")
inp, mask = pad(tokenize(tok, labelled()[1][:16], 512), tok.pad_token_id, "cuda")
with torch.autocast("cuda", dtype=torch.bfloat16):
    z = net.pooled(inp, mask)
net.head(z).sum().backward()
print("Qwen3.5 forward + backward:", tuple(z.shape), "OK")
EOF
STATUS=$?
cat "${CHECK}"
[ "${STATUS}" -eq 0 ] || { echo "SETUP FAILED (see the error above)"; exit 1; }
# causal_conv1d's fallback is a cheap convolution; the linear-attention one is what would make the 27B slow
if grep -q "chunk_gated_delta_rule.*falling back" "${CHECK}"; then
  echo "SETUP FAILED: flash-linear-attention is installed but transformers did not use it"
  exit 1
fi
echo "SETUP OK"
date '+[%H:%M:%S-%d/%m/%y]'
